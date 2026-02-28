"""Runtime configuration for the Vision Learning Assistant."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# vision_learning_assistant.config
LOGGER = logging.getLogger(__name__)

YOLO_MODEL_CANDIDATES: tuple[str, ...] = (
    "yolo26n-pose.pt",
    "yolo8n-pose.pt",
    "yolov8n-pose.pt",
)


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean value from environment variables."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    """Read an integer value from environment variables."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        LOGGER.warning(
            "Invalid integer for %s: %s. Using default: %d",
            name,
            raw_value,
            default,
        )
        return default


def _env_float(name: str, default: float) -> float:
    """Read a float value from environment variables."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        LOGGER.warning(
            "Invalid float for %s: %s. Using default: %f",
            name,
            raw_value,
            default,
        )
        return default


def _first_existing_path(candidates: Iterable[Path]) -> Path | None:
    """Return the first existing file path from candidates."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def resolve_yolo_model_path(preferred_path: str | None = None) -> str:
    """Resolve the YOLO model path with a local-file fallback strategy."""
    cwd = Path.cwd()

    if preferred_path:
        preferred = Path(preferred_path)
        if preferred.exists():
            return str(preferred)
        preferred_in_cwd = cwd / preferred_path
        if preferred_in_cwd.exists():
            return str(preferred_in_cwd)
        LOGGER.warning(
            "Preferred YOLO model path not found: %s. Falling back to local defaults.",
            preferred_path,
        )

    candidate_paths = [cwd / model_name for model_name in YOLO_MODEL_CANDIDATES]
    existing = _first_existing_path(candidate_paths)
    if existing is not None:
        return str(existing)

    fallback = preferred_path or YOLO_MODEL_CANDIDATES[0]
    LOGGER.warning(
        "No local YOLO pose model found. Using fallback value: %s",
        fallback,
    )
    return fallback


@dataclass(frozen=True)
class AssistantConfig:
    """Configuration values for pipeline, models, and runtime behavior."""

    agent_user_id: str
    agent_user_name: str
    log_level: str
    no_demo: bool
    gemini_model: str
    gemini_video_fps: int
    gemini_frame_buffer_seconds: int
    deepgram_stt_model: str
    deepgram_tts_model: str
    deepgram_eager_turn_detection: bool
    yolo_model_path: str
    yolo_confidence_threshold: float
    yolo_image_size: int
    yolo_device: str
    yolo_fps: int
    yolo_max_workers: int
    feedback_interval_seconds: float
    enable_proactive_feedback: bool

    @classmethod
    def from_env(cls) -> "AssistantConfig":
        """Build configuration from environment variables."""
        preferred_model = os.getenv("VISION_YOLO_MODEL_PATH")
        model_path = resolve_yolo_model_path(preferred_model)

        return cls(
            agent_user_id=os.getenv("VISION_AGENT_USER_ID", "vision-learning-assistant"),
            agent_user_name=os.getenv(
                "VISION_AGENT_USER_NAME",
                "Vision Learning Assistant",
            ),
            log_level=os.getenv("VISION_LOG_LEVEL", "INFO"),
            no_demo=_env_bool("VISION_NO_DEMO", False),
            gemini_model=os.getenv("VISION_GEMINI_MODEL", "gemini-3-flash-preview"),
            gemini_video_fps=_env_int("VISION_GEMINI_VIDEO_FPS", 1),
            gemini_frame_buffer_seconds=_env_int(
                "VISION_GEMINI_FRAME_BUFFER_SECONDS",
                10,
            ),
            deepgram_stt_model=os.getenv(
                "VISION_DEEPGRAM_STT_MODEL",
                "flux-general-en",
            ),
            deepgram_tts_model=os.getenv(
                "VISION_DEEPGRAM_TTS_MODEL",
                "aura-2-thalia-en",
            ),
            deepgram_eager_turn_detection=_env_bool(
                "VISION_DEEPGRAM_EAGER_TURN_DETECTION",
                True,
            ),
            yolo_model_path=model_path,
            yolo_confidence_threshold=_env_float("VISION_YOLO_CONFIDENCE", 0.45),
            yolo_image_size=_env_int("VISION_YOLO_IMAGE_SIZE", 512),
            yolo_device=os.getenv("VISION_YOLO_DEVICE", "cpu"),
            yolo_fps=_env_int("VISION_YOLO_FPS", 12),
            yolo_max_workers=_env_int("VISION_YOLO_MAX_WORKERS", 4),
            feedback_interval_seconds=_env_float(
                "VISION_FEEDBACK_INTERVAL_SECONDS",
                8.0,
            ),
            enable_proactive_feedback=_env_bool(
                "VISION_ENABLE_PROACTIVE_FEEDBACK",
                True,
            ),
        )
