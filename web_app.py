from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import AppConfig, MultimodalGeminiClient, PROJECT_ROOT
from generate_demo_samples import generate_samples
from modules.curator import curate_photos, curate_videos
from modules.director import build_edit_plan
from modules.photo_processor import process_and_export_photos
from modules.prefilter import PHOTO_EXTS, VIDEO_EXTS, run_prefilter
from modules.video_renderer import render_and_verify_video
from schemas import EditPlan


WEB_DIR = PROJECT_ROOT / "web"
JOBS_ROOT = PROJECT_ROOT / "web_jobs"
WEB_DIR.mkdir(parents=True, exist_ok=True)
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="LumiereClip — AI Photo & Video Highlight Studio")

# In-memory job registry backed by on-disk web_jobs/<job_id>/
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def _rel_media_url(job_id: str, file_path: Optional[str | Path]) -> Optional[str]:
    if not file_path:
        return None
    p = Path(file_path).resolve()
    job_root = (JOBS_ROOT / job_id).resolve()
    try:
        rel = p.relative_to(job_root).as_posix()
        return f"/jobs_media/{job_id}/{rel}"
    except ValueError:
        return None


def _serialize_plan_for_web(job_id: str, plan: EditPlan) -> Dict[str, Any]:
    photos_payload = []
    for p in plan.curated_photos:
        if not p.keep:
            continue
        card_url = None
        if p.exported_photo_path:
            exp_p = Path(p.exported_photo_path)
            # Check matching card in photos/cards/
            cards_dir = exp_p.parent / "cards"
            if cards_dir.exists():
                prefix = exp_p.name.split("_score")[0]
                matches = list(cards_dir.glob(f"{prefix}*_card.jpg"))
                if matches:
                    card_url = _rel_media_url(job_id, matches[0])

        photos_payload.append(
            {
                "asset_id": p.asset_id,
                "filename": p.filename,
                "score": p.score,
                "caption": p.caption,
                "reason": p.reason,
                "subject_center": list(p.subject_center),
                "photo_url": _rel_media_url(job_id, p.exported_photo_path),
                "card_url": card_url or _rel_media_url(job_id, p.exported_photo_path),
            }
        )

    clips_payload = []
    for c in plan.curated_clips:
        clips_payload.append(
            {
                "clip_id": c.clip_id,
                "filename": c.filename,
                "start_sec": c.start_sec,
                "end_sec": c.end_sec,
                "duration": c.duration,
                "score": c.score,
                "keep_original_audio": c.keep_original_audio,
                "caption": c.caption,
                "reason": c.reason,
                "clip_url": _rel_media_url(job_id, c.exported_clip_path),
            }
        )

    timeline_payload = [
        {
            "index": t.index + 1,
            "item_type": t.item_type,
            "ref_id": t.ref_id,
            "filename": Path(t.source_path).name,
            "in_sec": t.in_sec,
            "out_sec": t.out_sec,
            "duration": t.duration,
            "timeline_start": t.timeline_start,
            "timeline_end": t.timeline_end,
            "motion_effect": t.motion_effect,
            "transition": t.transition,
            "keep_original_audio": t.keep_original_audio,
            "caption": t.caption,
            "score": t.score,
        }
        for t in plan.timeline
    ]

    ver = plan.verification
    return {
        "theme_title": plan.theme_title,
        "aspect_ratio": plan.aspect_ratio,
        "resolution": list(plan.target_resolution),
        "bpm": plan.bpm,
        "final_video_url": _rel_media_url(job_id, plan.final_video_path),
        "contact_sheet_url": _rel_media_url(
            job_id, ver.contact_sheet_path if ver else None
        ),
        "verification": {
            "passed": ver.passed if ver else True,
            "summary": ver.summary if ver else "",
            "issues": ver.issues if ver else [],
        },
        "photos": photos_payload,
        "clips": clips_payload,
        "timeline": timeline_payload,
    }


def _update_job(job_id: str, **kwargs: Any) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            if "log_entry" in kwargs:
                entry = kwargs.pop("log_entry")
                JOBS[job_id]["logs"].append(
                    {"ts": round(time.time(), 2), "msg": entry}
                )
            JOBS[job_id].update(kwargs)
            JOBS[job_id]["updated_at"] = time.time()


def _run_pipeline_worker(
    job_id: str,
    input_dir: Path,
    output_dir: Path,
    bgm_path: Optional[Path],
    prompt: str,
    aspect_ratio: str,
    max_photos: int,
    max_clips: int,
) -> None:
    t0 = time.time()
    work_dir = output_dir / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        config = AppConfig.from_env(
            aspect_ratio=aspect_ratio,
            max_photos=max_photos,
            max_clips=max_clips,
        )
        llm = MultimodalGeminiClient(config)

        _update_job(
            job_id,
            status="running",
            step=1,
            progress=12,
            step_label="本地初筛与视频物理分镜",
            log_entry="正在执行 EXIF 方向校正、拉普拉斯清晰度过滤、pHash 连拍去重与视频镜头切分...",
        )
        photo_cands, video_cands = run_prefilter(input_dir, work_dir, config)
        total_shots = sum(len(v.video_shots) for v in video_cands)
        if not photo_cands and not video_cands:
            raise ValueError("未检测到可处理的有效照片或视频文件，请检查上传格式。")

        _update_job(
            job_id,
            step=2,
            progress=34,
            step_label="Gemini 多模态审美选片",
            log_entry=f"初筛通过 {len(photo_cands)} 张照片、{len(video_cands)} 段视频（{total_shots} 个分镜），正在调用 {llm.active_model} 选出高光瞬间...",
        )
        curated_photos = curate_photos(photo_cands, llm, config, user_prompt=prompt)
        curated_clips = curate_videos(video_cands, llm, config, user_prompt=prompt)
        kept_photos = [p for p in curated_photos if p.keep]

        _update_job(
            job_id,
            step=3,
            progress=56,
            step_label="导演叙事与音乐鼓点卡点",
            log_entry=f"AI 选出 {len(kept_photos)} 张高光照片与 {len(curated_clips)} 段精彩视频，正在分析音乐节拍并编排故事时间线...",
        )
        plan = build_edit_plan(
            curated_photos=curated_photos,
            curated_clips=curated_clips,
            llm=llm,
            config=config,
            work_dir=work_dir,
            user_prompt=prompt,
            bgm_path=bgm_path,
        )

        _update_job(
            job_id,
            step=4,
            progress=72,
            step_label="精选照片美化与画幅适配",
            log_entry=f"已生成《{plan.theme_title}》（{plan.bpm} BPM，共 {len(plan.timeline)} 个镜头），正在精修照片并生成毛玻璃自适应相框...",
        )
        plan = process_and_export_photos(plan, output_dir, work_dir)

        _update_job(
            job_id,
            step=5,
            progress=86,
            step_label="FFmpeg 运镜合成与 Look 抽帧自检",
            log_entry="正在执行超采样 Ken Burns 推拉运镜、xfade 转场、智能闪避混音与九宫格视觉质检...",
        )
        plan = render_and_verify_video(plan, output_dir, work_dir, config, llm)

        (output_dir / "edit_plan.json").write_text(
            plan.model_dump_json(indent=2), encoding="utf-8"
        )
        shutil.rmtree(work_dir, ignore_errors=True)

        elapsed = round(time.time() - t0, 1)
        result_payload = _serialize_plan_for_web(job_id, plan)
        _update_job(
            job_id,
            status="completed",
            step=5,
            progress=100,
            elapsed_sec=elapsed,
            step_label="剪辑完成",
            result=result_payload,
            log_entry=f"全部完成（耗时 {elapsed}s）！Look 质检：{result_payload['verification']['summary']}",
        )
    except Exception as exc:
        shutil.rmtree(work_dir, ignore_errors=True)
        _update_job(
            job_id,
            status="failed",
            step_label="处理失败",
            error=str(exc),
            log_entry=f"错误：{exc}",
        )


@app.post("/api/jobs")
async def create_job(
    files: List[UploadFile] = File(default=[]),
    bgm: Optional[UploadFile] = File(default=None),
    use_demo_samples: bool = Form(default=False),
    prompt: str = Form(default=""),
    aspect_ratio: str = Form(default="9:16"),
    max_photos: int = Form(default=8),
    max_clips: int = Form(default=6),
) -> Dict[str, Any]:
    if aspect_ratio not in ("9:16", "16:9", "1:1"):
        aspect_ratio = "9:16"

    job_id = time.strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
    job_dir = JOBS_ROOT / job_id
    input_dir = job_dir / "input"
    output_dir = job_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_count = 0
    if use_demo_samples:
        demo_src = PROJECT_ROOT / "demo_input"
        if not demo_src.exists() or not any(demo_src.iterdir()):
            generate_samples(demo_src)
        for item in demo_src.iterdir():
            if item.is_file() and not item.name.startswith("."):
                shutil.copy2(item, input_dir / item.name)
                saved_count += 1
        if not prompt.strip():
            prompt = "户外山海露营与烟花之夜"
    else:
        for idx, up in enumerate(files):
            if not up.filename:
                continue
            ext = Path(up.filename).suffix.lower()
            if ext not in PHOTO_EXTS and ext not in VIDEO_EXTS:
                continue
            safe_name = f"{idx + 1:03d}_{Path(up.filename).name}"
            dest = input_dir / safe_name
            content = await up.read()
            if content:
                dest.write_bytes(content)
                saved_count += 1

    if saved_count == 0:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail="请至少上传一张照片（JPG/PNG/WEBP/HEIC）或一段视频（MP4/MOV/WEBM），或点击「体验示例素材」。",
        )

    bgm_saved: Optional[Path] = None
    if bgm and bgm.filename:
        bgm_bytes = await bgm.read()
        if bgm_bytes:
            bgm_saved = job_dir / f"bgm_{Path(bgm.filename).name}"
            bgm_saved.write_bytes(bgm_bytes)

    now = time.time()
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "step": 0,
            "progress": 4,
            "step_label": "已接收素材，准备启动任务",
            "created_at": now,
            "updated_at": now,
            "elapsed_sec": 0.0,
            "input_count": saved_count,
            "aspect_ratio": aspect_ratio,
            "prompt": prompt,
            "logs": [{"ts": round(now, 2), "msg": f"已载入 {saved_count} 个媒体文件"}],
            "result": None,
            "error": None,
        }

    worker = threading.Thread(
        target=_run_pipeline_worker,
        args=(
            job_id,
            input_dir,
            output_dir,
            bgm_saved,
            prompt.strip(),
            aspect_ratio,
            max(1, min(20, max_photos)),
            max(1, min(15, max_clips)),
        ),
        daemon=True,
    )
    worker.start()
    return {"job_id": job_id, "input_count": saved_count}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return json.loads(json.dumps(job))


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    async def event_generator():
        last_stamp = 0.0
        while True:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                snapshot = json.loads(json.dumps(job)) if job else None
            if not snapshot:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                break
            if snapshot["updated_at"] != last_stamp:
                last_stamp = snapshot["updated_at"]
                yield f"data: {json.dumps(snapshot, ensure_ascii=False)}\n\n"
            if snapshot["status"] in ("completed", "failed"):
                break
            await asyncio.sleep(0.45)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/jobs/{job_id}/download-zip")
async def download_job_bundle(job_id: str) -> FileResponse:
    job_dir = JOBS_ROOT / job_id / "output"
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Output not found")

    zip_path = JOBS_ROOT / job_id / f"highlight_bundle_{job_id}.zip"
    if not zip_path.exists():
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in job_dir.rglob("*"):
                if item.is_file() and ".work" not in item.parts:
                    zf.write(item, item.relative_to(job_dir))

    return FileResponse(
        path=zip_path,
        filename=f"AI_Highlight_{job_id}.zip",
        media_type="application/zip",
    )


app.mount("/jobs_media", StaticFiles(directory=str(JOBS_ROOT)), name="jobs_media")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> FileResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html missing")
    return FileResponse(index_file)
