from __future__ import annotations

import base64
import glob
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import dotenv_values
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parent

RESOLUTION_MAP: Dict[str, Tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}


def _discover_binary(binary_name: str) -> str:
    """Locate ffmpeg / ffprobe on PATH or common Windows WinGet directories."""
    found = shutil.which(binary_name)
    if found:
        return found

    exe_name = f"{binary_name}.exe" if os.name == "nt" else binary_name
    local_appdata = os.environ.get("LOCALAPPDATA", "")
    search_patterns = [
        os.path.join(local_appdata, "Microsoft", "WinGet", "Packages", "*FFmpeg*", "**", exe_name),
        os.path.join("C:\\", "ffmpeg*", "**", exe_name),
        os.path.join("D:\\", "ffmpeg*", "**", exe_name),
    ]
    for pattern in search_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return sorted(matches)[-1]

    raise FileNotFoundError(
        f"Cannot find '{binary_name}'. Please install FFmpeg or add it to PATH."
    )


def load_env_config(env_path: Optional[Path] = None) -> Dict[str, str]:
    """Load .env safely, stripping spaces around keys and values."""
    target = env_path or (PROJECT_ROOT / ".env")
    result: Dict[str, str] = {}
    if target.exists():
        raw = dotenv_values(target)
        for k, v in raw.items():
            if k is not None and v is not None:
                result[k.strip()] = v.strip()
    for k in ("URL", "KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "BASE_URL", "MODEL_NAME"):
        if k in os.environ and k not in result:
            result[k] = os.environ[k].strip()
    return result


@dataclass
class AppConfig:
    api_base_url: str
    api_key: str
    model_candidates: List[str] = field(
        default_factory=lambda: [
            "gemini-2.5-flash",
            "gemini-3-flash",
            "gemini-3.5-flash",
        ]
    )
    ffmpeg_bin: str = ""
    ffprobe_bin: str = ""
    aspect_ratio: str = "9:16"
    fps: int = 30
    max_photos_selected: int = 8
    max_clips_selected: int = 6
    photo_blur_threshold: float = 35.0
    phash_cluster_threshold: int = 8

    @property
    def target_resolution(self) -> Tuple[int, int]:
        return RESOLUTION_MAP.get(self.aspect_ratio, (1080, 1920))

    @classmethod
    def from_env(
        cls,
        aspect_ratio: str = "9:16",
        model_override: Optional[str] = None,
        max_photos: int = 8,
        max_clips: int = 6,
    ) -> "AppConfig":
        env = load_env_config()
        raw_url = env.get("URL") or env.get("BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai"
        base_url = raw_url.rstrip("/")
        if not base_url.endswith("/v1") and "openai" not in base_url:
            base_url = f"{base_url}/v1"

        api_key = env.get("KEY") or env.get("GEMINI_API_KEY") or env.get("OPENAI_API_KEY") or ""
        if not api_key:
            raise ValueError("Missing API KEY in .env (expected KEY=... or GEMINI_API_KEY=...)")

        candidates = ["gemini-2.5-flash", "gemini-3-flash", "gemini-3.5-flash"]
        custom_model = model_override or env.get("MODEL_NAME")
        if custom_model:
            candidates = [custom_model] + [m for m in candidates if m != custom_model]

        return cls(
            api_base_url=base_url,
            api_key=api_key,
            model_candidates=candidates,
            ffmpeg_bin=_discover_binary("ffmpeg"),
            ffprobe_bin=_discover_binary("ffprobe"),
            aspect_ratio=aspect_ratio,
            max_photos_selected=max_photos,
            max_clips_selected=max_clips,
        )


def encode_image_data_url(image_path: str | Path) -> str:
    path = Path(image_path)
    ext = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'jpeg'}"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def extract_json_payload(text: str) -> Any:
    """Robustly extract JSON object or array from LLM markdown/text output."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Find outermost { ... } or [ ... ]
    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    starts = [idx for idx in (obj_start, arr_start) if idx != -1]
    if not starts:
        raise ValueError(f"No JSON found in model output:\n{text[:400]}")
    start = min(starts)
    end_char = "}" if cleaned[start] == "{" else "]"
    end = cleaned.rfind(end_char)
    if end == -1 or end <= start:
        raise ValueError(f"Incomplete JSON in model output:\n{text[:400]}")
    return json.loads(cleaned[start : end + 1])


class MultimodalGeminiClient:
    """Unified Gemini client over OpenAI-compatible gateway with automatic model fallback."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.api_base_url,
            timeout=90.0,
        )
        self.active_model: str = config.model_candidates[0]

    def generate_json(
        self,
        system_prompt: str,
        user_parts: List[Dict[str, Any]],
        temperature: float = 0.2,
    ) -> Any:
        last_err: Optional[Exception] = None
        candidates = [self.active_model] + [
            m for m in self.config.model_candidates if m != self.active_model
        ]
        for model_name in candidates:
            try:
                resp = self.client.chat.completions.create(
                    model=model_name,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_parts},
                    ],
                )
                content = resp.choices[0].message.content or ""
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                    )
                parsed = extract_json_payload(content)
                self.active_model = model_name
                return parsed
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(
            f"All Gemini candidate models failed ({candidates}). Last error: {last_err}"
        ) from last_err
