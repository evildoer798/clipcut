from __future__ import annotations

from typing import List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


MediaType = Literal["photo", "video"]
AspectRatio = Literal["9:16", "16:9", "1:1"]
MotionEffect = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "none"]
TransitionType = Literal[
    "fade", "fadeblack", "fadewhite", "smoothleft", "smoothright", "circleopen"
]


class ShotSegment(BaseModel):
    """Physical shot detected inside a raw video."""

    shot_id: str
    start_sec: float
    end_sec: float
    duration: float
    sharpness_score: float = 0.0
    motion_score: float = 0.0
    audio_rms: float = 0.0
    contact_strip_path: str = ""
    keyframe_paths: List[str] = Field(default_factory=list)


class AssetCandidate(BaseModel):
    """Candidate photo or video passing the local pre-filter funnel."""

    asset_id: str
    source_path: str
    filename: str
    media_type: MediaType
    width: int
    height: int
    duration: float = 0.0
    capture_time: float = 0.0
    sharpness_score: float = 0.0
    brightness: float = 0.0
    cluster_id: Optional[int] = None
    preview_path: str = ""
    video_shots: List[ShotSegment] = Field(default_factory=list)


class CuratedPhoto(BaseModel):
    """AI curator evaluation of a candidate photo."""

    asset_id: str
    source_path: str
    filename: str
    keep: bool = True
    score: float = Field(ge=0.0, le=10.0)
    subject_center: Tuple[float, float] = (0.5, 0.5)
    caption: str = ""
    reason: str = ""
    exported_photo_path: Optional[str] = None
    framed_canvas_path: Optional[str] = None


class CuratedVideoClip(BaseModel):
    """AI curator highlight selection from a candidate video."""

    clip_id: str
    asset_id: str
    source_path: str
    filename: str
    start_sec: float
    end_sec: float
    duration: float
    score: float = Field(ge=0.0, le=10.0)
    subject_center: Tuple[float, float] = (0.5, 0.5)
    keep_original_audio: bool = False
    caption: str = ""
    reason: str = ""
    exported_clip_path: Optional[str] = None


class TimelineItem(BaseModel):
    """Single beat-aligned clip/photo in the declarative timeline."""

    index: int
    item_type: MediaType
    ref_id: str
    source_path: str
    render_input_path: str = ""
    in_sec: float = 0.0
    out_sec: float = 0.0
    duration: float = 2.5
    timeline_start: float = 0.0
    timeline_end: float = 2.5
    subject_center: Tuple[float, float] = (0.5, 0.5)
    motion_effect: MotionEffect = "zoom_in"
    transition: TransitionType = "fade"
    keep_original_audio: bool = False
    caption: str = ""
    score: float = 0.0


class VerificationReport(BaseModel):
    """OpenFilm-style 'Look' contact-sheet verification report."""

    passed: bool = True
    contact_sheet_path: str = ""
    issues: List[str] = Field(default_factory=list)
    summary: str = ""


class EditPlan(BaseModel):
    """Single source of truth for curated outputs and final highlight video."""

    theme_title: str = "AI Highlight Memories"
    user_prompt: str = ""
    aspect_ratio: AspectRatio = "9:16"
    target_resolution: Tuple[int, int] = (1080, 1920)
    fps: int = 30
    transition_duration: float = 0.35
    bgm_path: Optional[str] = None
    bpm: Optional[float] = None
    beat_times: List[float] = Field(default_factory=list)
    curated_photos: List[CuratedPhoto] = Field(default_factory=list)
    curated_clips: List[CuratedVideoClip] = Field(default_factory=list)
    timeline: List[TimelineItem] = Field(default_factory=list)
    verification: Optional[VerificationReport] = None
    final_video_path: Optional[str] = None
