from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import AppConfig, MultimodalGeminiClient
from schemas import (
    CuratedPhoto,
    CuratedVideoClip,
    EditPlan,
    MotionEffect,
    TimelineItem,
    TransitionType,
)


DIRECTOR_SYSTEM_PROMPT = """You are a master film director and short-form video editor.
Given a set of curated highlight photos and highlight video clips, design a cohesive, emotionally engaging mixed-media edit plan.

Editing Principles:
1. Hook First: Open with the strongest dynamic video clip (or highest-scoring visual) to grab attention in the first 2 seconds.
2. Rhythm & Contrast: Alternate naturally between dynamic video clips and high-aesthetic photos so the pacing breathes.
3. Motion Variety: Assign varied camera motions to photos (`zoom_in`, `zoom_out`, `pan_left`, `pan_right`) so consecutive photos never feel repetitive.
4. Tasteful Transitions: Use `fade` most of the time, with occasional `smoothleft`, `smoothright`, or `fadewhite` at energetic moments.

Return STRICT JSON matching this structure:
{
  "theme_title": "夏日微风与高光时刻",
  "sequence": [
    {
      "item_type": "video",
      "ref_id": "clip_001",
      "target_duration": 3.2,
      "motion_effect": "none",
      "transition": "fade"
    },
    {
      "item_type": "photo",
      "ref_id": "photo_002",
      "target_duration": 2.4,
      "motion_effect": "zoom_in",
      "transition": "smoothleft"
    }
  ]
}"""


VALID_MOTIONS = {"zoom_in", "zoom_out", "pan_left", "pan_right", "none"}
VALID_TRANSITIONS = {
    "fade",
    "fadeblack",
    "fadewhite",
    "smoothleft",
    "smoothright",
    "circleopen",
}


def synthesize_default_bgm(
    out_wav_path: Path, duration_sec: float = 45.0, bpm: float = 112.0
) -> Tuple[float, List[float]]:
    """
    Generate a pleasant warm ambient chord + soft rhythmic pulse soundtrack
    when the user does not supply an external BGM file.
    """
    sr = 44100
    total_samples = int(sr * max(15.0, duration_sec))
    t = np.linspace(0, total_samples / sr, total_samples, endpoint=False)

    beat_interval = 60.0 / bpm
    beat_times = list(np.arange(0.0, duration_sec, beat_interval))

    # Warm Cmaj7 -> Am7 -> Fmaj7 -> G6 chord progression (4 beats per bar)
    chords = [
        [261.63, 329.63, 392.00, 493.88],  # Cmaj7
        [220.00, 261.63, 329.63, 392.00],  # Am7
        [174.61, 220.00, 261.63, 329.63],  # Fmaj7
        [196.00, 246.94, 293.66, 329.63],  # G6
    ]
    bar_dur = beat_interval * 4.0
    audio = np.zeros(total_samples, dtype=np.float64)

    for bar_idx in range(int(np.ceil(duration_sec / bar_dur))):
        b_start = int(bar_idx * bar_dur * sr)
        b_end = min(total_samples, int((bar_idx + 1) * bar_dur * sr))
        if b_end <= b_start:
            break
        seg_t = np.linspace(0, (b_end - b_start) / sr, b_end - b_start, endpoint=False)
        freqs = chords[bar_idx % len(chords)]
        env = np.minimum(1.0, seg_t / 0.15) * np.exp(-seg_t * 0.45)
        chord_wave = sum(np.sin(2 * np.pi * f * seg_t) for f in freqs) / len(freqs)
        audio[b_start:b_end] += 0.22 * chord_wave * env

    # Add gentle soft kick + bell pulse on beats for crisp beat-sync feel
    for b_idx, bt in enumerate(beat_times):
        s0 = int(bt * sr)
        pulse_len = min(int(0.22 * sr), total_samples - s0)
        if pulse_len <= 0:
            break
        pt = np.linspace(0, pulse_len / sr, pulse_len, endpoint=False)
        # Soft sub kick
        kick_freq = 55.0 + 75.0 * np.exp(-pt * 28.0)
        kick = 0.20 * np.sin(2 * np.pi * kick_freq * pt) * np.exp(-pt * 14.0)
        audio[s0 : s0 + pulse_len] += kick
        # Subtle high chime on bar downbeats
        if b_idx % 2 == 0:
            chime = 0.06 * np.sin(2 * np.pi * 783.99 * pt) * np.exp(-pt * 18.0)
            audio[s0 : s0 + pulse_len] += chime

    # Stereo subtle widening & fade-in / fade-out
    fade_in = min(int(0.8 * sr), total_samples // 4)
    fade_out = min(int(1.8 * sr), total_samples // 3)
    if fade_in > 0:
        audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    if fade_out > 0:
        audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    peak = max(np.max(np.abs(audio)), 1e-6)
    pcm16 = np.clip(audio / peak * 0.75 * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.column_stack([pcm16, pcm16]).ravel()

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())

    return bpm, [round(float(x), 3) for x in beat_times]


def analyze_bgm_beats(bgm_path: Path) -> Tuple[float, List[float]]:
    """Extract BPM and beat timestamps from user BGM via librosa."""
    try:
        import librosa

        y, sr = librosa.load(str(bgm_path), sr=22050, mono=True)
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        bpm_val = float(np.atleast_1d(tempo)[0])
        if bpm_val <= 0:
            bpm_val = 112.0
        beat_secs = librosa.frames_to_time(beat_frames, sr=sr)
        beats = [round(float(b), 3) for b in beat_secs if b >= 0.0]
        if len(beats) >= 4:
            return round(bpm_val, 1), beats
    except Exception as exc:
        print(f"[Director] Beat detection fallback to 112 BPM grid: {exc}")

    # Fallback uniform grid
    interval = 60.0 / 112.0
    return 112.0, [round(i * interval, 3) for i in range(120)]


def _snap_step_to_beats(
    desired_effective_dur: float,
    bpm: float,
    min_eff: float,
    max_eff: float,
) -> float:
    beat_sec = 60.0 / max(bpm, 60.0)
    # Snap to nearest 2-beat or 1-beat multiple
    n_beats = max(2, round(desired_effective_dur / beat_sec))
    snapped = n_beats * beat_sec
    if snapped < min_eff:
        snapped = max(min_eff, np.ceil(min_eff / beat_sec) * beat_sec)
    if snapped > max_eff:
        snapped = max(min_eff, min(max_eff, np.floor(max_eff / beat_sec) * beat_sec))
    return round(float(snapped), 2)


def build_edit_plan(
    curated_photos: List[CuratedPhoto],
    curated_clips: List[CuratedVideoClip],
    llm: MultimodalGeminiClient,
    config: AppConfig,
    work_dir: Path,
    user_prompt: str = "",
    bgm_path: Optional[Path] = None,
) -> EditPlan:
    selected_photos = [p for p in curated_photos if p.keep]
    photo_map: Dict[str, CuratedPhoto] = {p.asset_id: p for p in selected_photos}
    clip_map: Dict[str, CuratedVideoClip] = {c.clip_id: c for c in curated_clips}

    # Prepare summary catalog for Gemini Director
    catalog_lines: List[str] = []
    for c in curated_clips:
        catalog_lines.append(
            f"- [VIDEO] ref_id={c.clip_id} | duration={c.duration:.2f}s | score={c.score} "
            f"| keep_audio={c.keep_original_audio} | caption='{c.caption}'"
        )
    for p in selected_photos:
        catalog_lines.append(
            f"- [PHOTO] ref_id={p.asset_id} | score={p.score} | caption='{p.caption}'"
        )

    theme_title = "AI 精选高光混剪"
    raw_sequence: List[Dict[str, Any]] = []

    if catalog_lines:
        user_msg = [
            {
                "type": "text",
                "text": (
                    f"User Prompt: {user_prompt or '温馨有节奏感的高光回忆混剪'}\n"
                    f"Available Curated Assets ({len(catalog_lines)} total):\n"
                    + "\n".join(catalog_lines)
                    + "\nPlease arrange ALL or the best subset of these into an engaging sequence."
                ),
            }
        ]
        try:
            plan_json = llm.generate_json(DIRECTOR_SYSTEM_PROMPT, user_msg)
            if isinstance(plan_json, dict):
                theme_title = str(plan_json.get("theme_title") or theme_title)
                raw_sequence = plan_json.get("sequence") or []
        except Exception as exc:
            print(f"[Director] Warning: Director LLM fallback ordering due to: {exc}")

    # Validate or construct deterministic interleaved sequence if LLM omitted items
    used_refs = set()
    validated_seq: List[Dict[str, Any]] = []
    for entry in raw_sequence:
        itype = str(entry.get("item_type", ""))
        ref = str(entry.get("ref_id", ""))
        if ref in used_refs:
            continue
        if itype == "video" and ref in clip_map:
            used_refs.add(ref)
            validated_seq.append(entry)
        elif itype == "photo" and ref in photo_map:
            used_refs.add(ref)
            validated_seq.append(entry)

    # Append any top selected items that weren't placed yet (interleaving clips & photos)
    rem_clips = [c for c in curated_clips if c.clip_id not in used_refs]
    rem_photos = [p for p in selected_photos if p.asset_id not in used_refs]
    motion_cycle: List[MotionEffect] = ["zoom_in", "zoom_out", "pan_left", "pan_right"]
    m_i = 0
    while rem_clips or rem_photos:
        if rem_clips:
            c = rem_clips.pop(0)
            validated_seq.append(
                {
                    "item_type": "video",
                    "ref_id": c.clip_id,
                    "target_duration": c.duration,
                    "motion_effect": "none",
                    "transition": "fade",
                }
            )
        if rem_photos:
            p = rem_photos.pop(0)
            validated_seq.append(
                {
                    "item_type": "photo",
                    "ref_id": p.asset_id,
                    "target_duration": 2.4,
                    "motion_effect": motion_cycle[m_i % len(motion_cycle)],
                    "transition": "fade" if m_i % 2 == 0 else "smoothleft",
                }
            )
            m_i += 1

    # Analyze user BGM or synthesize built-in rhythmic BGM
    est_total_dur = max(15.0, len(validated_seq) * 3.5 + 5.0)
    if bgm_path and bgm_path.exists():
        active_bgm = str(bgm_path.resolve())
        bpm, beat_times = analyze_bgm_beats(bgm_path)
    else:
        synth_wav = work_dir / "generated_bgm.wav"
        bpm, beat_times = synthesize_default_bgm(synth_wav, duration_sec=est_total_dur)
        active_bgm = str(synth_wav.resolve())

    td = 0.35 if len(validated_seq) > 1 else 0.0
    timeline: List[TimelineItem] = []
    cursor = 0.0

    for idx, entry in enumerate(validated_seq):
        itype = entry["item_type"]
        ref_id = entry["ref_id"]
        trans_raw = str(entry.get("transition", "fade"))
        transition: TransitionType = (
            trans_raw if trans_raw in VALID_TRANSITIONS else "fade"  # type: ignore[assignment]
        )

        if itype == "photo":
            p = photo_map[ref_id]
            mot_raw = str(entry.get("motion_effect", "zoom_in"))
            if mot_raw not in VALID_MOTIONS or mot_raw == "none":
                mot_raw = motion_cycle[idx % len(motion_cycle)]
            motion: MotionEffect = mot_raw  # type: ignore[assignment]

            desired_dur = float(entry.get("target_duration", 2.4))
            eff_dur = _snap_step_to_beats(desired_dur - td, bpm, 1.6, 3.6)
            clip_dur = round(eff_dur + (td if idx < len(validated_seq) - 1 else 0.0), 2)

            timeline.append(
                TimelineItem(
                    index=idx,
                    item_type="photo",
                    ref_id=ref_id,
                    source_path=p.source_path,
                    in_sec=0.0,
                    out_sec=clip_dur,
                    duration=clip_dur,
                    timeline_start=round(cursor, 2),
                    timeline_end=round(cursor + clip_dur, 2),
                    subject_center=p.subject_center,
                    motion_effect=motion,
                    transition=transition,
                    keep_original_audio=False,
                    caption=p.caption,
                    score=p.score,
                )
            )
            cursor += clip_dur - (td if idx < len(validated_seq) - 1 else 0.0)

        else:
            c = clip_map[ref_id]
            avail_dur = max(1.2, c.end_sec - c.start_sec)
            desired_dur = min(avail_dur, float(entry.get("target_duration", avail_dur)))
            max_eff = max(1.0, avail_dur - (td if idx < len(validated_seq) - 1 else 0.0))
            eff_dur = _snap_step_to_beats(desired_dur, bpm, min(1.4, max_eff), max_eff)
            clip_dur = round(
                min(avail_dur, eff_dur + (td if idx < len(validated_seq) - 1 else 0.0)),
                2,
            )

            timeline.append(
                TimelineItem(
                    index=idx,
                    item_type="video",
                    ref_id=ref_id,
                    source_path=c.source_path,
                    in_sec=c.start_sec,
                    out_sec=round(c.start_sec + clip_dur, 2),
                    duration=clip_dur,
                    timeline_start=round(cursor, 2),
                    timeline_end=round(cursor + clip_dur, 2),
                    subject_center=c.subject_center,
                    motion_effect="none",
                    transition=transition,
                    keep_original_audio=c.keep_original_audio,
                    caption=c.caption,
                    score=c.score,
                )
            )
            cursor += clip_dur - (td if idx < len(validated_seq) - 1 else 0.0)

    return EditPlan(
        theme_title=theme_title,
        user_prompt=user_prompt,
        aspect_ratio=config.aspect_ratio,  # type: ignore[arg-type]
        target_resolution=config.target_resolution,
        fps=config.fps,
        transition_duration=td,
        bgm_path=active_bgm,
        bpm=bpm,
        beat_times=beat_times[:80],
        curated_photos=curated_photos,
        curated_clips=curated_clips,
        timeline=timeline,
    )
