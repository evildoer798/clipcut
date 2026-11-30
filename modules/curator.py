from __future__ import annotations

from typing import Any, Dict, List, Tuple

from config import AppConfig, MultimodalGeminiClient, encode_image_data_url
from schemas import AssetCandidate, CuratedPhoto, CuratedVideoClip, ShotSegment


PHOTO_CURATOR_SYSTEM_PROMPT = """You are a senior photography editor and visual storyteller.
Review the candidate photos provided and select the most compelling, sharpest, and most emotionally engaging ones.

Rules:
1. Evaluate composition, lighting, facial expression / subject clarity, and relevance to the user's theme.
2. Estimate `subject_center` as [cx, cy] in normalized coordinates (0.0 to 1.0, where [0.5, 0.5] is center, [0.5, 0.3] is upper-middle face/subject). Accurate subject_center ensures portrait framing never cuts off heads!
3. Give each photo a `score` from 0.0 to 10.0 and boolean `keep` (true for strong photos >= 6.5, false for dull/redundant/awkward ones).
4. Write a short, vivid Chinese `caption` (<= 18 chars) and brief `reason`.

Return STRICT JSON matching this format:
{
  "photos": [
    {
      "asset_id": "photo_001",
      "keep": true,
      "score": 8.6,
      "subject_center": [0.5, 0.38],
      "caption": "夕阳下的海边漫步",
      "reason": "光线温暖，人物姿态自然主体突出"
    }
  ]
}"""


VIDEO_CURATOR_SYSTEM_PROMPT = """You are a senior AI video editor specializing in highlight extraction (like OpusClip + Apple Memories).
You will see horizontal contact-strip images for video shots. Each frame in a contact strip has a yellow timestamp badge (e.g. `2.4s`) in its top-left corner.

Rules:
1. Pick the most dynamic, joyful, scenic, or meaningful highlight moments across the shots.
2. Pinpoint exact `start_sec` and `end_sec` (clip duration MUST be between 1.8s and 6.0s, staying strictly within the shot's [start_sec, end_sec] boundaries).
3. Estimate `subject_center` as [cx, cy] in normalized [0.0, 1.0] coordinates for framing the main subject.
4. Set `keep_original_audio` to true ONLY if the visual suggests meaningful speech, laughter, cheering, or pleasant live sound AND `audio_rms` > 0.015; otherwise false.
5. Score each highlight from 0.0 to 10.0. Omit boring, shaky, or repetitive shots.

Return STRICT JSON matching this format:
{
  "highlights": [
    {
      "shot_id": "video_001_s01",
      "asset_id": "video_001",
      "start_sec": 1.2,
      "end_sec": 4.5,
      "score": 9.0,
      "subject_center": [0.5, 0.42],
      "keep_original_audio": false,
      "caption": "浪花拍岸瞬间",
      "reason": "动态感强，适合作为节奏高光切入"
    }
  ]
}"""


def _clamp_center(val: Any) -> Tuple[float, float]:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        try:
            cx = max(0.1, min(0.9, float(val[0])))
            cy = max(0.1, min(0.9, float(val[1])))
            return (round(cx, 3), round(cy, 3))
        except Exception:
            pass
    return (0.5, 0.5)


def curate_photos(
    candidates: List[AssetCandidate],
    llm: MultimodalGeminiClient,
    config: AppConfig,
    user_prompt: str = "",
) -> List[CuratedPhoto]:
    if not candidates:
        return []

    cand_map: Dict[str, AssetCandidate] = {c.asset_id: c for c in candidates}
    results_map: Dict[str, CuratedPhoto] = {}

    batch_size = 8
    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        user_parts: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"User Theme / Prompt: {user_prompt or '精选生活高光瞬间'}\n"
                    f"Target Aspect Ratio: {config.aspect_ratio}\n"
                    f"Please evaluate these {len(batch)} candidate photos:"
                ),
            }
        ]
        for cand in batch:
            user_parts.append(
                {
                    "type": "text",
                    "text": (
                        f"Asset ID: {cand.asset_id} | Filename: {cand.filename} "
                        f"| Resolution: {cand.width}x{cand.height} | Sharpness: {cand.sharpness_score}"
                    ),
                }
            )
            user_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(cand.preview_path)},
                }
            )

        try:
            payload = llm.generate_json(PHOTO_CURATOR_SYSTEM_PROMPT, user_parts)
            items = payload.get("photos", []) if isinstance(payload, dict) else payload
            for item in items:
                aid = str(item.get("asset_id", ""))
                if aid not in cand_map:
                    continue
                c = cand_map[aid]
                score = max(0.0, min(10.0, float(item.get("score", 7.0))))
                results_map[aid] = CuratedPhoto(
                    asset_id=aid,
                    source_path=c.source_path,
                    filename=c.filename,
                    keep=bool(item.get("keep", score >= 6.5)),
                    score=round(score, 2),
                    subject_center=_clamp_center(item.get("subject_center")),
                    caption=str(item.get("caption", ""))[:30],
                    reason=str(item.get("reason", "")),
                )
        except Exception as exc:
            print(f"[Curator] Warning: VLM batch evaluation fallback due to: {exc}")

    # Fill any missing items deterministically
    for c in candidates:
        if c.asset_id not in results_map:
            results_map[c.asset_id] = CuratedPhoto(
                asset_id=c.asset_id,
                source_path=c.source_path,
                filename=c.filename,
                keep=True,
                score=7.0,
                subject_center=(0.5, 0.5),
                caption=c.filename,
                reason="Fallback technical selection",
            )

    all_evaluated = sorted(
        results_map.values(), key=lambda x: (x.keep, x.score), reverse=True
    )
    kept = [p for p in all_evaluated if p.keep]
    if not kept and all_evaluated:
        # Ensure at least top photos are selected even if VLM was overly strict
        kept = all_evaluated[: min(3, len(all_evaluated))]
        for p in kept:
            p.keep = True

    selected = kept[: config.max_photos_selected]
    selected_ids = {p.asset_id for p in selected}
    for p in all_evaluated:
        p.keep = p.asset_id in selected_ids
    return all_evaluated


def curate_videos(
    candidates: List[AssetCandidate],
    llm: MultimodalGeminiClient,
    config: AppConfig,
    user_prompt: str = "",
) -> List[CuratedVideoClip]:
    if not candidates:
        return []

    all_shots: List[Tuple[AssetCandidate, ShotSegment]] = []
    shot_lookup: Dict[str, Tuple[AssetCandidate, ShotSegment]] = {}
    for cand in candidates:
        for shot in cand.video_shots:
            all_shots.append((cand, shot))
            shot_lookup[shot.shot_id] = (cand, shot)

    if not all_shots:
        return []

    curated_clips: List[CuratedVideoClip] = []
    batch_size = 6
    clip_counter = 0

    for i in range(0, len(all_shots), batch_size):
        batch = all_shots[i : i + batch_size]
        user_parts: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"User Theme / Prompt: {user_prompt or '精选生活高光瞬间'}\n"
                    f"Target Aspect Ratio: {config.aspect_ratio}\n"
                    f"Review these {len(batch)} video shot contact strips and pick highlight clips:"
                ),
            }
        ]
        for cand, shot in batch:
            user_parts.append(
                {
                    "type": "text",
                    "text": (
                        f"Shot ID: {shot.shot_id} | Asset ID: {cand.asset_id} | File: {cand.filename} "
                        f"| Valid Window: [{shot.start_sec:.2f}s - {shot.end_sec:.2f}s] "
                        f"| Motion: {shot.motion_score} | Audio RMS: {shot.audio_rms}"
                    ),
                }
            )
            user_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(shot.contact_strip_path)},
                }
            )

        try:
            payload = llm.generate_json(VIDEO_CURATOR_SYSTEM_PROMPT, user_parts)
            highlights = (
                payload.get("highlights", []) if isinstance(payload, dict) else payload
            )
            for h in highlights:
                sid = str(h.get("shot_id", ""))
                if sid not in shot_lookup:
                    continue
                cand, shot = shot_lookup[sid]
                raw_s = float(h.get("start_sec", shot.start_sec))
                raw_e = float(h.get("end_sec", shot.end_sec))
                s_sec = max(shot.start_sec, min(raw_s, shot.end_sec - 0.8))
                e_sec = min(shot.end_sec, max(raw_e, s_sec + 1.2))
                if e_sec - s_sec > 6.5:
                    e_sec = s_sec + 5.5

                clip_counter += 1
                score = max(0.0, min(10.0, float(h.get("score", 7.5))))
                curated_clips.append(
                    CuratedVideoClip(
                        clip_id=f"clip_{clip_counter:03d}",
                        asset_id=cand.asset_id,
                        source_path=cand.source_path,
                        filename=cand.filename,
                        start_sec=round(s_sec, 2),
                        end_sec=round(e_sec, 2),
                        duration=round(e_sec - s_sec, 2),
                        score=round(score, 2),
                        subject_center=_clamp_center(h.get("subject_center")),
                        keep_original_audio=bool(
                            h.get("keep_original_audio", False) and shot.audio_rms > 0.01
                        ),
                        caption=str(h.get("caption", ""))[:30],
                        reason=str(h.get("reason", "")),
                    )
                )
        except Exception as exc:
            print(f"[Curator] Warning: Video batch fallback due to: {exc}")

    if not curated_clips and all_shots:
        # Fallback: pick highest-motion sharpest shot
        best_cand, best_shot = max(
            all_shots, key=lambda x: x[1].sharpness_score + x[1].motion_score * 2.0
        )
        s_sec = best_shot.start_sec
        e_sec = min(best_shot.end_sec, s_sec + 3.5)
        curated_clips.append(
            CuratedVideoClip(
                clip_id="clip_001",
                asset_id=best_cand.asset_id,
                source_path=best_cand.source_path,
                filename=best_cand.filename,
                start_sec=round(s_sec, 2),
                end_sec=round(e_sec, 2),
                duration=round(e_sec - s_sec, 2),
                score=7.5,
                subject_center=(0.5, 0.5),
                keep_original_audio=False,
                caption=best_cand.filename,
                reason="Fallback motion/sharpness highlight",
            )
        )

    curated_clips.sort(key=lambda c: c.score, reverse=True)
    return curated_clips[: config.max_clips_selected]
