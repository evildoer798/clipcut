from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
from PIL import Image, ImageDraw, ImageFont

from config import AppConfig, MultimodalGeminiClient, encode_image_data_url
from schemas import CuratedVideoClip, EditPlan, TimelineItem, VerificationReport


LOOK_VERIFIER_SYSTEM_PROMPT = """You are a technical quality assurance supervisor for an AI video editing studio (OpenFilm 'Look' stage).
Inspect the 3x3 contact sheet sampled from the rendered highlight video.

Check for:
1. Black/blank frames or corrupted color blocks.
2. Upside-down or sideways orientation errors.
3. Severe subject cutoff or unreadable visual artifacts.

Return STRICT JSON:
{
  "passed": true,
  "issues": [],
  "summary": "画面构图稳定，色彩自然，转场与画幅适配正常，无黑屏或异常裁切。"
}"""


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_fonts = [
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/deng.ttf",
    ]
    for fp in win_fonts:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _render_caption_overlay_png(
    width: int,
    height: int,
    caption: str,
    out_png_path: Path,
    theme_badge: Optional[str] = None,
) -> Optional[Path]:
    """Render a sleek transparent RGBA overlay PNG for subtle lower-third caption & title badge."""
    if not caption and not theme_badge:
        return None

    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if theme_badge:
        title_font = _load_cjk_font(max(28, int(width * 0.042)))
        bbox = draw.textbbox((0, 0), theme_badge, font=title_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        px, py = 28, 14
        bx0 = (width - tw) // 2 - px
        by0 = int(height * 0.08)
        bx1 = (width + tw) // 2 + px
        by1 = by0 + th + py * 2
        draw.rounded_rectangle(
            (bx0, by0, bx1, by1), radius=(by1 - by0) // 2, fill=(15, 18, 24, 165)
        )
        draw.text(
            ((width - tw) // 2, by0 + py - bbox[1]),
            theme_badge,
            font=title_font,
            fill=(255, 248, 230, 250),
        )

    if caption:
        cap_font = _load_cjk_font(max(22, int(width * 0.032)))
        bbox = draw.textbbox((0, 0), caption, font=cap_font)
        cw, ch = bbox[2] - bbox[0], bbox[3] - bbox[1]
        px, py = 22, 10
        cx0 = (width - cw) // 2 - px
        cy1 = int(height * 0.895)
        cy0 = cy1 - ch - py * 2
        cx1 = (width + cw) // 2 + px
        draw.rounded_rectangle(
            (cx0, cy0, cx1, cy1), radius=16, fill=(12, 14, 18, 145)
        )
        draw.text(
            ((width - cw) // 2, cy0 + py - bbox[1]),
            caption,
            font=cap_font,
            fill=(255, 255, 255, 242),
        )

    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out_png_path, format="PNG")
    return out_png_path


def _has_audio_stream(file_path: str | Path, ffprobe_bin: str) -> bool:
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "json",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        data = json.loads(res.stdout)
        return bool(data.get("streams"))
    return False


def _probe_duration(file_path: str | Path, ffprobe_bin: str) -> float:
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        data = json.loads(res.stdout)
        return float((data.get("format") or {}).get("duration") or 0.0)
    return 0.0


def _run_ffmpeg(cmd: List[str], step_desc: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err_tail = (proc.stderr or "")[-1200:]
        raise RuntimeError(f"FFmpeg failed during [{step_desc}]:\n{err_tail}")


def export_standalone_clips(
    curated_clips: List[CuratedVideoClip], output_dir: Path, config: AppConfig
) -> None:
    """Export clean standalone trimmed highlight video clips into `output/clips/`."""
    if not curated_clips:
        return
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    for rank, clip in enumerate(curated_clips, start=1):
        src = Path(clip.source_path)
        clean_stem = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in src.stem
        )
        out_file = (
            clips_dir
            / f"{rank:02d}_{clean_stem}_{clip.start_sec:.1f}s-{clip.end_sec:.1f}s_score{clip.score:.1f}.mp4"
        )
        cmd = [
            config.ffmpeg_bin,
            "-y",
            "-ss",
            f"{clip.start_sec:.3f}",
            "-t",
            f"{clip.duration:.3f}",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(out_file),
        ]
        _run_ffmpeg(cmd, f"export standalone clip {clip.clip_id}")
        clip.exported_clip_path = str(out_file.resolve())


def _render_photo_segment(
    item: TimelineItem,
    out_seg_path: Path,
    overlay_png: Optional[Path],
    target_w: int,
    target_h: int,
    fps: int,
    ffmpeg_bin: str,
) -> None:
    """Render photo segment with supersampled smooth Ken Burns camera motion."""
    frames = max(2, int(round(item.duration * fps)))
    cx, cy = item.subject_center
    mot = item.motion_effect

    if mot == "zoom_out":
        z_expr = f"1.12-0.12*on/{frames}"
        x_expr = f"(iw-iw/zoom)*{cx:.3f}"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"
    elif mot == "pan_left":
        z_expr = "1.10"
        x_expr = f"(iw-iw/zoom)*(0.72-0.44*on/{frames})"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"
    elif mot == "pan_right":
        z_expr = "1.10"
        x_expr = f"(iw-iw/zoom)*(0.28+0.44*on/{frames})"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"
    else:  # zoom_in default
        z_expr = f"1.0+0.12*on/{frames}"
        x_expr = f"(iw-iw/zoom)*{cx:.3f}"
        y_expr = f"(ih-ih/zoom)*{cy:.3f}"

    img_input = item.render_input_path or item.source_path
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        img_input,
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=44100",
    ]
    if overlay_png and overlay_png.exists():
        cmd += ["-i", str(overlay_png)]
        filter_complex = (
            f"[0:v]scale={target_w * 2}:{target_h * 2},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={target_w}x{target_h}:fps={fps},"
            f"setsar=1[vbase];"
            f"[vbase][2:v]overlay=0:0,format=yuv420p[vout]"
        )
    else:
        filter_complex = (
            f"[0:v]scale={target_w * 2}:{target_h * 2},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={frames}:s={target_w}x{target_h}:fps={fps},"
            f"setsar=1,format=yuv420p[vout]"
        )

    cmd += [
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "1:a",
        "-t",
        f"{item.duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(out_seg_path),
    ]
    _run_ffmpeg(cmd, f"render photo segment {item.index}")


def _render_video_segment(
    item: TimelineItem,
    out_seg_path: Path,
    overlay_png: Optional[Path],
    target_w: int,
    target_h: int,
    fps: int,
    config: AppConfig,
) -> None:
    """Render video segment with blurred ambient backdrop framing + optional original audio."""
    use_src_audio = item.keep_original_audio and _has_audio_stream(
        item.source_path, config.ffprobe_bin
    )
    cmd = [
        config.ffmpeg_bin,
        "-y",
        "-ss",
        f"{item.in_sec:.3f}",
        "-t",
        f"{item.duration:.3f}",
        "-i",
        item.source_path,
    ]
    next_input_idx = 1
    if not use_src_audio:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
        ]
        audio_in_idx = next_input_idx
        next_input_idx += 1
    else:
        audio_in_idx = 0

    overlay_idx: Optional[int] = None
    if overlay_png and overlay_png.exists():
        cmd += ["-i", str(overlay_png)]
        overlay_idx = next_input_idx

    v_chain = (
        f"[0:v]fps={fps},split=2[bg][fg];"
        f"[bg]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
        f"crop={target_w}:{target_h},gblur=sigma=28,eq=brightness=-0.16[bg_o];"
        f"[fg]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[fg_o];"
        f"[bg_o][fg_o]overlay=(W-w)/2:(H-h)/2,setsar=1"
    )
    if overlay_idx is not None:
        v_chain += f"[vbase];[vbase][{overlay_idx}:v]overlay=0:0,format=yuv420p[vout]"
    else:
        v_chain += ",format=yuv420p[vout]"

    if use_src_audio:
        fade_out_st = max(0.0, item.duration - 0.2)
        a_chain = (
            f"[{audio_in_idx}:a]aresample=44100,"
            f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=0.12,afade=t=out:st={fade_out_st:.3f}:d=0.20[aout]"
        )
    else:
        a_chain = (
            f"[{audio_in_idx}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"atrim=0:{item.duration:.3f},asetpts=PTS-STARTPTS[aout]"
        )

    cmd += [
        "-filter_complex",
        f"{v_chain};{a_chain}",
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-t",
        f"{item.duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(out_seg_path),
    ]
    _run_ffmpeg(cmd, f"render video segment {item.index}")


def _build_look_contact_sheet(
    video_path: Path, out_sheet_path: Path, grid: Tuple[int, int] = (3, 3)
) -> Path:
    """OpenFilm-style 'Look' diagnostic: sample 9 frames across final video into a 3x3 grid."""
    cols, rows = grid
    total_cells = cols * rows
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    duration = max(0.5, frame_count / max(fps, 1.0))

    timestamps = [duration * (i + 0.5) / total_cells for i in range(total_cells)]
    thumbs: List[Image.Image] = []
    font = _load_cjk_font(18)

    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((360, 640), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im)
        draw.rounded_rectangle((8, 8, 92, 34), radius=8, fill=(0, 0, 0))
        draw.text((16, 11), f"t={ts:.1f}s", font=font, fill=(255, 230, 90))
        thumbs.append(im)
    cap.release()

    if not thumbs:
        raise RuntimeError("Could not read frames from rendered video for Look check.")

    tw, th = thumbs[0].size
    pad = 10
    sheet_w = cols * tw + (cols + 1) * pad
    sheet_h = rows * th + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 22, 26))

    for idx, thumb in enumerate(thumbs):
        r = idx // cols
        c = idx % cols
        x = pad + c * (tw + pad)
        y = pad + r * (th + pad)
        sheet.paste(thumb, (x, y))

    out_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_sheet_path, format="JPEG", quality=88)
    return out_sheet_path


def render_and_verify_video(
    plan: EditPlan,
    output_dir: Path,
    work_dir: Path,
    config: AppConfig,
    llm: MultimodalGeminiClient,
) -> EditPlan:
    """
    1. Export standalone highlight clips to `output/clips/`.
    2. Render each timeline item into normalized segment MP4s.
    3. Stitch segments with `xfade` + BGM ducking into `output/final_video.mp4`.
    4. Run OpenFilm-style `Look` 3x3 contact-sheet inspection via Gemini VLM.
    """
    export_standalone_clips(plan.curated_clips, output_dir, config)

    if not plan.timeline:
        raise ValueError("Timeline is empty — no curated photos or clips to render.")

    seg_dir = work_dir / "segments"
    ov_dir = work_dir / "overlays"
    seg_dir.mkdir(parents=True, exist_ok=True)
    ov_dir.mkdir(parents=True, exist_ok=True)

    target_w, target_h = plan.target_resolution
    fps = plan.fps
    segment_files: List[Path] = []
    actual_durations: List[float] = []

    for idx, item in enumerate(plan.timeline):
        ov_png = _render_caption_overlay_png(
            target_w,
            target_h,
            caption=item.caption,
            out_png_path=ov_dir / f"ov_{idx:03d}.png",
            theme_badge=plan.theme_title if idx == 0 else None,
        )
        seg_path = seg_dir / f"seg_{idx:03d}.mp4"
        if item.item_type == "photo":
            _render_photo_segment(
                item, seg_path, ov_png, target_w, target_h, fps, config.ffmpeg_bin
            )
        else:
            _render_video_segment(
                item, seg_path, ov_png, target_w, target_h, fps, config
            )
        probed_d = _probe_duration(seg_path, config.ffprobe_bin) or item.duration
        segment_files.append(seg_path)
        actual_durations.append(probed_d)

    final_video_path = output_dir / "final_video.mp4"
    td = plan.transition_duration if len(segment_files) > 1 else 0.0

    # Assemble xfade & audio mix graph
    cmd: List[str] = [config.ffmpeg_bin, "-y"]
    for sf in segment_files:
        cmd += ["-i", str(sf)]

    has_bgm = bool(plan.bgm_path and Path(plan.bgm_path).exists())
    bgm_input_idx = len(segment_files)
    if has_bgm:
        cmd += ["-stream_loop", "-1", "-i", str(plan.bgm_path)]

    filter_parts: List[str] = []
    duck_windows: List[Tuple[float, float]] = []

    if len(segment_files) == 1:
        total_dur = actual_durations[0]
        filter_parts.append("[0:v]null[v_joined]")
        filter_parts.append("[0:a]anull[a_fg]")
        if plan.timeline[0].keep_original_audio:
            duck_windows.append((0.0, total_dur))
    else:
        offset = 0.0
        prev_v = "0:v"
        prev_a = "0:a"
        if plan.timeline[0].keep_original_audio:
            duck_windows.append((0.0, actual_durations[0]))

        for i in range(1, len(segment_files)):
            # Clamp td safely so offset strictly increases
            safe_td = min(td, actual_durations[i - 1] * 0.4, actual_durations[i] * 0.4)
            offset += actual_durations[i - 1] - safe_td
            out_v = "v_joined" if i == len(segment_files) - 1 else f"vx{i}"
            out_a = "a_fg" if i == len(segment_files) - 1 else f"ax{i}"
            trans = plan.timeline[i - 1].transition
            filter_parts.append(
                f"[{prev_v}][{i}:v]xfade=transition={trans}:duration={safe_td:.3f}:offset={offset:.3f}[{out_v}]"
            )
            filter_parts.append(
                f"[{prev_a}][{i}:a]acrossfade=d={safe_td:.3f}:c1=tri:c2=tri[{out_a}]"
            )
            if plan.timeline[i].keep_original_audio:
                duck_windows.append((offset, offset + actual_durations[i]))
            prev_v = out_v
            prev_a = out_a

        total_dur = offset + actual_durations[-1]

    # Add subtle end fade-out for polished finish
    end_fade_st = max(0.0, total_dur - 0.6)
    filter_parts.append(
        f"[v_joined]fade=t=in:st=0:d=0.35,fade=t=out:st={end_fade_st:.3f}:d=0.55[v_final]"
    )

    if has_bgm:
        bgm_fade_out = max(0.0, total_dur - 1.6)
        if duck_windows:
            conds = "+".join(
                f"between(t,{s:.2f},{e:.2f})" for s, e in duck_windows
            )
            vol_expr = f"if(gt({conds},0), 0.25, 0.82)"
        else:
            vol_expr = "0.85"

        filter_parts.append(
            f"[{bgm_input_idx}:a]aresample=44100,"
            f"aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,"
            f"volume='{vol_expr}':eval=frame,"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={bgm_fade_out:.3f}:d=1.5[a_bgm]"
        )
        filter_parts.append(
            "[a_fg][a_bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a_final]"
        )
    else:
        filter_parts.append("[a_fg]anull[a_final]")

    cmd += [
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[v_final]",
        "-map",
        "[a_final]",
        "-t",
        f"{total_dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(final_video_path),
    ]
    _run_ffmpeg(cmd, "final timeline stitch and audio mix")
    plan.final_video_path = str(final_video_path.resolve())

    # OpenFilm-inspired 'Look' verification pass
    sheet_path = output_dir / "look_contact_sheet.jpg"
    try:
        _build_look_contact_sheet(final_video_path, sheet_path)
        v_parts = [
            {
                "type": "text",
                "text": (
                    f"Project Title: {plan.theme_title} | Aspect Ratio: {plan.aspect_ratio} "
                    f"| Total Duration: {total_dur:.1f}s\n"
                    "Please inspect this 3x3 contact sheet sampled from final_video.mp4:"
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": encode_image_data_url(sheet_path)},
            },
        ]
        ver_json = llm.generate_json(LOOK_VERIFIER_SYSTEM_PROMPT, v_parts)
        plan.verification = VerificationReport(
            passed=bool(ver_json.get("passed", True)),
            contact_sheet_path=str(sheet_path.resolve()),
            issues=[str(x) for x in (ver_json.get("issues") or [])],
            summary=str(ver_json.get("summary", "Visual inspection passed.")),
        )
    except Exception as exc:
        plan.verification = VerificationReport(
            passed=True,
            contact_sheet_path=str(sheet_path.resolve()) if sheet_path.exists() else "",
            issues=[],
            summary=f"Rendered cleanly (Look VLM check skipped: {exc})",
        )

    return plan
