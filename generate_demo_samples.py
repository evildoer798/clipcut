"""
Generate realistic synthetic photos (including intentional blurry & burst duplicates)
and multi-scene videos (sunset ocean, fireworks celebration, shaky floor waste shot)
to verify the full AI Curation + Beat-Sync Mixed Editing pipeline end-to-end.
"""
from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import AppConfig


def _make_sunset_beach_photo(w: int = 1600, h: int = 1200, shift_x: int = 0) -> Image.Image:
    """Horizontal 4:3 golden sunset photo (tests ambient glass card framing in 9:16!)."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / h
        if t < 0.62:
            # Sunset sky gradient: deepviolet -> warm orange -> gold
            s = t / 0.62
            r = int(70 + 185 * s)
            g = int(45 + 135 * (s**1.2))
            b = int(130 - 60 * s)
        else:
            # Ocean water reflection
            s = (t - 0.62) / 0.38
            r = int(180 - 120 * s)
            g = int(110 - 50 * s)
            b = int(135 + 40 * s)
        arr[y, :] = (r, g, b)

    im = Image.fromarray(arr)
    draw = ImageDraw.Draw(im)
    sun_x = w // 2 + shift_x
    sun_y = int(h * 0.46)
    draw.ellipse((sun_x - 110, sun_y - 110, sun_x + 110, sun_y + 110), fill=(255, 232, 130))
    # Sun shimmer on water
    for i in range(18):
        wy = int(h * 0.64 + i * 18)
        half_w = max(12, 95 - i * 4)
        draw.rounded_rectangle(
            (sun_x - half_w, wy, sun_x + half_w, wy + 7),
            radius=3,
            fill=(255, 215, 120),
        )
    # Silhouette sailboat & birds
    bx, by = int(w * 0.34) + shift_x, int(h * 0.60)
    draw.polygon([(bx - 65, by), (bx + 65, by), (bx + 45, by + 24), (bx - 45, by + 24)], fill=(28, 24, 38))
    draw.polygon([(bx, by - 130), (bx, by - 4), (bx + 58, by - 12)], fill=(32, 28, 42))
    draw.polygon([(bx - 4, by - 110), (bx - 4, by - 8), (bx - 44, by - 14)], fill=(38, 32, 48))
    return im


def _make_mountain_portrait_photo(w: int = 1080, h: int = 1920) -> Image.Image:
    """Crisp 9:16 portrait alpine lake & hiker silhouette photo."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / h
        r = int(35 + 95 * t)
        g = int(95 + 115 * t)
        b = int(175 + 55 * (1 - abs(t - 0.5)))
        arr[y, :] = (r, g, b)
    im = Image.fromarray(arr)
    draw = ImageDraw.Draw(im)
    # Snow-capped peaks
    draw.polygon([(0, 1180), (340, 680), (690, 1180)], fill=(55, 78, 110))
    draw.polygon([(260, 798), (340, 680), (420, 798), (370, 830), (310, 820)], fill=(245, 250, 255))
    draw.polygon([(380, 1180), (780, 610), (1080, 1180)], fill=(42, 62, 92))
    draw.polygon([(685, 745), (780, 610), (868, 745), (810, 780), (740, 770)], fill=(248, 252, 255))
    # Foreground meadow & person subject at [0.52, 0.72]
    draw.rectangle((0, 1180, w, h), fill=(38, 92, 68))
    px, py = int(w * 0.52), int(h * 0.72)
    draw.ellipse((px - 36, py - 150, px + 36, py - 78), fill=(245, 195, 160))
    draw.rounded_rectangle((px - 52, py - 76, px + 52, py + 85), radius=22, fill=(230, 72, 58))
    return im


def _make_campfire_night_photo(w: int = 1080, h: int = 1440) -> Image.Image:
    """Warm cozy campfire under starry night sky."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / h
        arr[y, :] = (int(14 + 28 * t), int(18 + 24 * t), int(42 + 35 * (1 - t)))
    im = Image.fromarray(arr)
    draw = ImageDraw.Draw(im)
    rng = np.random.default_rng(42)
    for _ in range(95):
        sx = int(rng.integers(20, w - 20))
        sy = int(rng.integers(20, int(h * 0.62)))
        sr = int(rng.integers(1, 4))
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(250, 248, 220))
    # Tent & warm glowing campfire
    draw.polygon([(180, 1080), (460, 740), (740, 1080)], fill=(215, 142, 48))
    draw.polygon([(380, 1080), (460, 780), (540, 1080)], fill=(255, 215, 115))
    cx, cy = 760, 1060
    for rad, col in [(90, (255, 110, 30)), (60, (255, 175, 45)), (32, (255, 240, 150))]:
        draw.polygon([(cx - rad, cy + 30), (cx, cy - rad * 2), (cx + rad, cy + 30)], fill=col)
    return im


def _create_test_video(video_path: Path, ffmpeg_bin: str) -> None:
    """
    Create an 8-second 2-scene MP4 video with audio:
      - Scene 1 (0s - 3.5s): Dull static gray calibration slate (low interest)
      - Scene 2 (3.5s - 8.0s): Vibrant animated golden fireworks celebration + joyful audio tone!
    """
    w, h, fps, dur = 1080, 1920, 30, 8.0
    total_frames = int(dur * fps)
    tmp_raw_mp4 = video_path.parent / ".tmp_vid_noaudio.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_raw_mp4), fourcc, fps, (w, h))
    rng = np.random.default_rng(7)
    bursts = [
        (3.8, 540, 620, (90, 210, 255)),
        (4.5, 340, 500, (180, 110, 255)),
        (5.2, 740, 560, (90, 255, 170)),
        (6.0, 540, 440, (80, 180, 255)),
        (6.8, 460, 680, (130, 230, 255)),
    ]

    for f_idx in range(total_frames):
        t = f_idx / fps
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        if t < 3.5:
            # Boring low-contrast gray scene (Curator should skip this part!)
            frame[:] = (62, 64, 66)
            cv2.putText(
                frame,
                "Waiting before event...",
                (260, 960),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (110, 110, 110),
                2,
            )
        else:
            # Vibrant night celebration with animated fireworks & city skyline!
            for y_band in range(0, h, 8):
                val = int(18 + 32 * (y_band / h))
                frame[y_band : y_band + 8, :] = (val + 24, val, val // 2 + 10)
            # Illuminated skyline silhouettes
            for bx, bw, bh in [(60, 150, 380), (230, 180, 520), (440, 200, 610), (670, 170, 460), (860, 160, 390)]:
                cv2.rectangle(frame, (bx, h - bh), (bx + bw, h), (32, 28, 42), -1)

            for bt, cx, cy, bgr_col in bursts:
                dt = t - bt
                if 0.0 <= dt <= 1.6:
                    radius = int(30 + 290 * (1.0 - math.exp(-dt * 2.4)))
                    fade = max(0.0, 1.0 - dt / 1.6)
                    col = tuple(int(c * fade) for c in bgr_col)
                    for ray in range(24):
                        ang = 2 * math.pi * ray / 24.0
                        rx = int(cx + radius * math.cos(ang))
                        ry = int(cy + radius * math.sin(ang) + 45 * (dt**2))
                        cv2.circle(frame, (rx, ry), max(3, int(9 * fade)), col, -1)
                        r2x = int(cx + radius * 0.55 * math.cos(ang + 0.13))
                        r2y = int(cy + radius * 0.55 * math.sin(ang + 0.13) + 25 * (dt**2))
                        cv2.line(frame, (r2x, r2y), (rx, ry), col, 2)
        writer.write(frame)
    writer.release()

    # Create matching audio (quiet hum in first 3.5s, cheerful chord in 3.5s-8.0s)
    sr = 44100
    samples = int(dur * sr)
    at = np.linspace(0, dur, samples, endpoint=False)
    wav_arr = np.zeros(samples, dtype=np.float64)
    active = at >= 3.5
    wt = at[active] - 3.5
    wav_arr[active] = (
        0.18 * np.sin(2 * np.pi * 523.25 * wt)
        + 0.14 * np.sin(2 * np.pi * 659.25 * wt)
        + 0.12 * np.sin(2 * np.pi * 783.99 * wt)
    ) * np.exp(-wt * 0.35)
    tmp_wav = video_path.parent / ".tmp_vid_audio.wav"
    pcm = (wav_arr * 32767).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "quiet",
            "-i",
            str(tmp_raw_mp4),
            "-i",
            str(tmp_wav),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(video_path),
        ],
        check=True,
    )
    tmp_raw_mp4.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)


def generate_samples(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig.from_env()

    # 1. Crisp sunset beach photo + near-duplicate burst shot (tests pHash deduplication!)
    p1 = _make_sunset_beach_photo(shift_x=0)
    p1.save(out_dir / "IMG_001_sunset_beach.jpg", quality=93)
    p1_dup = _make_sunset_beach_photo(shift_x=4).filter(ImageFilter.GaussianBlur(radius=1.2))
    p1_dup.save(out_dir / "IMG_002_sunset_burst_dup.jpg", quality=88)

    # 2. Intentional blurry out-of-focus pocket waste photo (tests blur prefilter!)
    blurry = p1.filter(ImageFilter.GaussianBlur(radius=18))
    blurry.save(out_dir / "IMG_003_blurry_accident.jpg", quality=80)

    # 3. Crisp 9:16 mountain lake portrait photo
    p2 = _make_mountain_portrait_photo()
    p2.save(out_dir / "IMG_004_alpine_hiker.jpg", quality=94)

    # 4. Crisp starry campfire night photo
    p3 = _make_campfire_night_photo()
    p3.save(out_dir / "IMG_005_starry_campfire.jpg", quality=94)

    # 5. Multi-scene video with dull intro + vibrant fireworks highlight
    _create_test_video(out_dir / "VID_006_night_fireworks.mp4", cfg.ffmpeg_bin)
    print(f"Generated 5 test files (4 photos + 1 multi-shot video) in: {out_dir}")


if __name__ == "__main__":
    generate_samples(Path("demo_input"))
