from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import imagehash
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFont, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

from config import AppConfig
from schemas import AssetCandidate, ShotSegment

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def _extract_exif_timestamp(img: Image.Image, fallback_path: Path) -> float:
    try:
        exif = img.getexif()
        if exif:
            tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            for key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                if key in tag_map:
                    dt = datetime.strptime(str(tag_map[key]), "%Y:%m:%d %H:%M:%S")
                    return dt.timestamp()
    except Exception:
        pass
    return fallback_path.stat().st_mtime


def _compute_sharpness_and_brightness(rgb_array: np.ndarray) -> Tuple[float, float]:
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    # Resize to standard width so Laplacian variance is resolution-independent
    h, w = gray.shape
    scale = 640.0 / max(w, h, 1)
    if scale < 1.0:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    return sharpness, brightness


def _probe_video_info(video_path: Path, ffprobe_bin: str) -> Tuple[int, int, float, bool]:
    """Return (width, height, duration_sec, has_audio) accounting for rotation metadata."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        data = json.loads(res.stdout)
        streams = data.get("streams", [])
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        width = int(v_stream.get("width") or 1080)
        height = int(v_stream.get("height") or 1920)

        # Check displaymatrix / rotation tags
        rotation = 0
        tags = v_stream.get("tags") or {}
        if "rotate" in tags:
            rotation = abs(int(float(tags["rotate"])))
        for sd in v_stream.get("side_data_list", []):
            if "rotation" in sd:
                rotation = abs(int(float(sd["rotation"])))
        if rotation in (90, 270):
            width, height = height, width

        duration = float(
            v_stream.get("duration")
            or (data.get("format") or {}).get("duration")
            or 0.0
        )
        if duration > 0:
            return width, height, duration, has_audio

    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1080)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1920)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    duration = frames / max(fps, 1.0)
    return width, height, duration, False


def _detect_video_shots(video_path: Path, duration: float) -> List[Tuple[float, float]]:
    """Split video into physical shots using PySceneDetect + max-window subdivision."""
    raw_ranges: List[Tuple[float, float]] = []
    try:
        from scenedetect import ContentDetector, detect

        scenes = detect(str(video_path), ContentDetector(threshold=27.0))
        for start_tc, end_tc in scenes:
            s, e = start_tc.get_seconds(), end_tc.get_seconds()
            if e - s >= 0.8:
                raw_ranges.append((s, e))
    except Exception:
        pass

    if not raw_ranges and duration >= 0.5:
        raw_ranges = [(0.0, duration)]

    # Subdivide long continuous shots (>10s) into ~8s windows so VLM pinpoints moments accurately
    final_ranges: List[Tuple[float, float]] = []
    max_window = 10.0
    target_chunk = 8.0
    for s, e in raw_ranges:
        seg_len = e - s
        if seg_len <= max_window:
            final_ranges.append((round(s, 2), round(e, 2)))
        else:
            cur = s
            while cur < e - 0.8:
                nxt = min(cur + target_chunk, e)
                if e - nxt < 1.5:
                    nxt = e
                final_ranges.append((round(cur, 2), round(nxt, 2)))
                cur = nxt
    return final_ranges[:12]


def _extract_audio_rms_per_window(
    video_path: Path,
    ffmpeg_bin: str,
    windows: List[Tuple[float, float]],
    has_audio: bool,
) -> List[float]:
    if not has_audio or not windows:
        return [0.0 for _ in windows]
    try:
        import librosa

        tmp_wav = video_path.parent / f".tmp_audio_{video_path.stem}.wav"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "quiet",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=False)
        if not tmp_wav.exists():
            return [0.0 for _ in windows]
        y, sr = librosa.load(str(tmp_wav), sr=16000, mono=True)
        tmp_wav.unlink(missing_ok=True)
        rms_values: List[float] = []
        for s, e in windows:
            i0 = max(0, int(s * sr))
            i1 = min(len(y), int(e * sr))
            if i1 > i0:
                rms_values.append(float(np.sqrt(np.mean(y[i0:i1] ** 2))))
            else:
                rms_values.append(0.0)
        return rms_values
    except Exception:
        return [0.0 for _ in windows]


def _build_shot_contact_strip(
    video_path: Path,
    shot_id: str,
    start_sec: float,
    end_sec: float,
    strip_out_path: Path,
    num_frames: int = 5,
) -> Tuple[float, float]:
    """Sample keyframes, stamp exact timestamps, stitch into a horizontal filmstrip."""
    cap = cv2.VideoCapture(str(video_path))
    duration = max(0.1, end_sec - start_sec)
    timestamps = [
        start_sec + duration * (i + 0.5) / num_frames for i in range(num_frames)
    ]

    pil_frames: List[Image.Image] = []
    sharpness_vals: List[float] = []
    gray_small_frames: List[np.ndarray] = []

    for ts in timestamps:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        sharp, _ = _compute_sharpness_and_brightness(frame_rgb)
        sharpness_vals.append(sharp)

        small_gray = cv2.resize(
            cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), (160, 160)
        )
        gray_small_frames.append(small_gray)

        pil_im = Image.fromarray(frame_rgb)
        pil_im.thumbnail((360, 360), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(pil_im)
        label = f"{ts:.1f}s"
        draw.rectangle((6, 6, 78, 30), fill=(0, 0, 0))
        draw.text((12, 10), label, fill=(255, 230, 80))
        pil_frames.append(pil_im)

    cap.release()
    if not pil_frames:
        return 0.0, 0.0

    motion_diffs: List[float] = []
    for idx in range(1, len(gray_small_frames)):
        diff = np.abs(
            gray_small_frames[idx].astype(np.float32)
            - gray_small_frames[idx - 1].astype(np.float32)
        ).mean()
        motion_diffs.append(float(diff))

    fw, fh = pil_frames[0].size
    pad = 6
    header_h = 28
    strip_w = len(pil_frames) * fw + (len(pil_frames) + 1) * pad
    strip_h = fh + header_h + pad * 2
    canvas = Image.new("RGB", (strip_w, strip_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 6),
        f"{shot_id} | {video_path.name} [{start_sec:.1f}s - {end_sec:.1f}s]",
        fill=(220, 220, 230),
    )
    for i, frame in enumerate(pil_frames):
        x = pad + i * (fw + pad)
        canvas.paste(frame, (x, header_h + pad))

    strip_out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(strip_out_path, format="JPEG", quality=85)
    mean_sharpness = float(np.mean(sharpness_vals)) if sharpness_vals else 0.0
    mean_motion = float(np.mean(motion_diffs)) if motion_diffs else 0.0
    return mean_sharpness, mean_motion


def run_prefilter(
    input_dir: Path, work_dir: Path, config: AppConfig
) -> Tuple[List[AssetCandidate], List[AssetCandidate]]:
    """
    Scan input_dir, run EXIF normalization, blur/exposure filtering, burst pHash deduplication,
    and video shot segmentation. Returns (photo_candidates, video_candidates).
    """
    preview_dir = work_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
    )
    raw_photos: List[Tuple[AssetCandidate, imagehash.ImageHash]] = []
    video_candidates: List[AssetCandidate] = []

    p_idx = 0
    v_idx = 0

    for file_path in all_files:
        ext = file_path.suffix.lower()
        if ext in PHOTO_EXTS:
            try:
                with Image.open(file_path) as raw_im:
                    capture_ts = _extract_exif_timestamp(raw_im, file_path)
                    im = ImageOps.exif_transpose(raw_im).convert("RGB")
                    w, h = im.size
                    rgb_np = np.array(im)
                    sharpness, brightness = _compute_sharpness_and_brightness(rgb_np)
                    phash = imagehash.phash(im)

                    p_idx += 1
                    asset_id = f"photo_{p_idx:03d}"
                    preview_path = preview_dir / f"{asset_id}.jpg"
                    preview_im = im.copy()
                    preview_im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                    preview_im.save(preview_path, format="JPEG", quality=85)

                    cand = AssetCandidate(
                        asset_id=asset_id,
                        source_path=str(file_path.resolve()),
                        filename=file_path.name,
                        media_type="photo",
                        width=w,
                        height=h,
                        capture_time=capture_ts,
                        sharpness_score=round(sharpness, 2),
                        brightness=round(brightness, 2),
                        preview_path=str(preview_path.resolve()),
                    )
                    raw_photos.append((cand, phash))
            except Exception as exc:
                print(f"[Prefilter] Skipping unreadable image {file_path.name}: {exc}")

        elif ext in VIDEO_EXTS:
            try:
                w, h, duration, has_audio = _probe_video_info(
                    file_path, config.ffprobe_bin
                )
                if duration < 0.6:
                    continue
                v_idx += 1
                asset_id = f"video_{v_idx:03d}"
                shot_windows = _detect_video_shots(file_path, duration)
                rms_list = _extract_audio_rms_per_window(
                    file_path, config.ffmpeg_bin, shot_windows, has_audio
                )

                shots: List[ShotSegment] = []
                for s_i, (s_sec, e_sec) in enumerate(shot_windows, start=1):
                    shot_id = f"{asset_id}_s{s_i:02d}"
                    strip_path = preview_dir / f"{shot_id}_strip.jpg"
                    sharp, motion = _build_shot_contact_strip(
                        file_path, shot_id, s_sec, e_sec, strip_path
                    )
                    if strip_path.exists():
                        shots.append(
                            ShotSegment(
                                shot_id=shot_id,
                                start_sec=s_sec,
                                end_sec=e_sec,
                                duration=round(e_sec - s_sec, 2),
                                sharpness_score=round(sharp, 2),
                                motion_score=round(motion, 2),
                                audio_rms=round(rms_list[s_i - 1], 4),
                                contact_strip_path=str(strip_path.resolve()),
                            )
                        )

                if shots:
                    video_candidates.append(
                        AssetCandidate(
                            asset_id=asset_id,
                            source_path=str(file_path.resolve()),
                            filename=file_path.name,
                            media_type="video",
                            width=w,
                            height=h,
                            duration=round(duration, 2),
                            capture_time=file_path.stat().st_mtime,
                            sharpness_score=max(s.sharpness_score for s in shots),
                            preview_path=shots[0].contact_strip_path,
                            video_shots=shots,
                        )
                    )
            except Exception as exc:
                print(f"[Prefilter] Skipping unreadable video {file_path.name}: {exc}")

    # Filter pitch-black / blown-out / blurry photos with fallback safety net
    quality_photos = [
        (c, h)
        for c, h in raw_photos
        if 12.0 <= c.brightness <= 248.0
        and c.sharpness_score >= config.photo_blur_threshold
    ]
    if not quality_photos and raw_photos:
        # Keep top 70% sharpest if user uploaded soft/stylized images
        sorted_raw = sorted(
            raw_photos, key=lambda x: x[0].sharpness_score, reverse=True
        )
        keep_n = max(1, int(np.ceil(len(sorted_raw) * 0.7)))
        quality_photos = sorted_raw[:keep_n]

    # Burst clustering via pHash Hamming distance
    clusters: List[List[Tuple[AssetCandidate, imagehash.ImageHash]]] = []
    for cand, phash in quality_photos:
        placed = False
        for cluster in clusters:
            rep_hash = cluster[0][1]
            if abs(phash - rep_hash) <= config.phash_cluster_threshold:
                cluster.append((cand, phash))
                placed = True
                break
        if not placed:
            clusters.append([(cand, phash)])

    deduped_photos: List[AssetCandidate] = []
    for c_idx, cluster in enumerate(clusters):
        cluster_sorted = sorted(
            cluster, key=lambda item: item[0].sharpness_score, reverse=True
        )
        best_cand = cluster_sorted[0][0]
        best_cand.cluster_id = c_idx
        deduped_photos.append(best_cand)

    return deduped_photos, video_candidates
