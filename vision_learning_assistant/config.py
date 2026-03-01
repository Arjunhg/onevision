"""Runtime configuration for the Vision Learning Assistant."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

LOGGER = logging.getLogger(__name__)

YOLO_MODEL_CANDIDATES: tuple[str, ...] = (
    "yolo26n-pose.pt",
    "yolo8n-pose.pt",
    "yolov8n-pose.pt",
)

# Supported assistant modes
MODE_CAMERA = "camera"
MODE_SCREEN_SHARE = "screen_share"
MODE_AUTO = "auto"
VALID_MODES = {MODE_CAMERA, MODE_SCREEN_SHARE, MODE_AUTO}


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

    # General
    assistant_mode: str
    agent_user_id: str
    agent_user_name: str
    log_level: str
    no_demo: bool

    # LLM provider: "gemini", "openrouter", or "nvidia"
    llm_provider: str

    # OpenRouter VLM (uses ChatCompletionsVLM with OpenRouter base URL)
    openrouter_model: str

    # Gemini VLM
    gemini_model: str
    gemini_video_fps: int
    gemini_frame_buffer_seconds: int

    # Nvidia VLM
    nvidia_model: str
    nvidia_video_fps: int
    nvidia_frame_buffer_seconds: int

    # Deepgram
    deepgram_stt_model: str
    deepgram_tts_model: str
    deepgram_eager_turn_detection: bool

    # YOLO (camera mode)
    yolo_model_path: str
    yolo_confidence_threshold: float
    yolo_image_size: int
    yolo_device: str
    yolo_fps: int
    yolo_max_workers: int

    # Proactive feedback
    feedback_interval_seconds: float
    enable_proactive_feedback: bool

    # Echo suppression (prevents agent TTS re-entering STT loop)
    echo_guard_enabled: bool
    echo_guard_window_seconds: float
    echo_guard_similarity_threshold: float
    echo_guard_min_words: int

    # Screen share mode
    screen_share_fps: float
    screen_share_change_threshold: float

    @property
    def is_screen_share_mode(self) -> bool:
        """Return True when the assistant is in screen-share mode."""
        return self.assistant_mode == MODE_SCREEN_SHARE

    @property
    def is_auto_mode(self) -> bool:
        """Return True when mode should be selected from live track events."""
        return self.assistant_mode == MODE_AUTO

    @classmethod
    def from_env(cls, mode_override: str | None = None) -> "AssistantConfig":
        """Build configuration from environment variables.

        Args:
            mode_override: Optional mode override from CLI.
                Accepted values: "camera", "screen_share", "auto".
        """
        preferred_model = os.getenv("VISION_YOLO_MODEL_PATH")
        model_path = resolve_yolo_model_path(preferred_model)

        raw_mode = (mode_override or os.getenv("VISION_ASSISTANT_MODE", MODE_AUTO)).strip().lower()
        if raw_mode not in VALID_MODES:
            LOGGER.warning(
                "Unknown assistant mode '%s'. Falling back to '%s'.",
                raw_mode,
                MODE_CAMERA,
            )
            raw_mode = MODE_CAMERA

        return cls(
            assistant_mode=raw_mode,
            agent_user_id=os.getenv("VISION_AGENT_USER_ID", "vision-learning-assistant"),
            agent_user_name=os.getenv("VISION_AGENT_USER_NAME", "Vision Learning Assistant"),
            log_level=os.getenv("VISION_LOG_LEVEL", "INFO"),
            no_demo=_env_bool("VISION_NO_DEMO", False),
            llm_provider=os.getenv("VISION_LLM_PROVIDER", "gemini").strip().lower(),
            openrouter_model=os.getenv(
                "VISION_OPENROUTER_MODEL",
                "anthropic/claude-3.7-sonnet",
            ),
            gemini_model=os.getenv("VISION_GEMINI_MODEL", "gemini-2.0-flash"),
            gemini_video_fps=_env_int("VISION_GEMINI_VIDEO_FPS", 1),
            gemini_frame_buffer_seconds=_env_int("VISION_GEMINI_FRAME_BUFFER_SECONDS", 10),
            nvidia_model=os.getenv(
                "VISION_NVIDIA_MODEL",
                "meta/llama-3.2-11b-vision-instruct",
            ),
            nvidia_video_fps=_env_int("VISION_NVIDIA_VIDEO_FPS", 1),
            # Keep 1 frame by default to avoid "multi image" confusion on some models.
            nvidia_frame_buffer_seconds=_env_int("VISION_NVIDIA_FRAME_BUFFER_SECONDS", 1),
            deepgram_stt_model=os.getenv("VISION_DEEPGRAM_STT_MODEL", "flux-general-en"),
            deepgram_tts_model=os.getenv("VISION_DEEPGRAM_TTS_MODEL", "aura-2-thalia-en"),
            deepgram_eager_turn_detection=_env_bool(
                "VISION_DEEPGRAM_EAGER_TURN_DETECTION",
                False,  # Disabled: eager detection causes mid-sentence interrupts
            ),
            yolo_model_path=model_path,
            yolo_confidence_threshold=_env_float("VISION_YOLO_CONFIDENCE", 0.45),
            yolo_image_size=_env_int("VISION_YOLO_IMAGE_SIZE", 512),
            yolo_device=os.getenv("VISION_YOLO_DEVICE", "cpu"),
            yolo_fps=_env_int("VISION_YOLO_FPS", 12),
            yolo_max_workers=_env_int("VISION_YOLO_MAX_WORKERS", 4),
            feedback_interval_seconds=_env_float("VISION_FEEDBACK_INTERVAL_SECONDS", 45.0),
            enable_proactive_feedback=_env_bool("VISION_ENABLE_PROACTIVE_FEEDBACK", True),
            echo_guard_enabled=_env_bool("VISION_ECHO_GUARD_ENABLED", True),
            echo_guard_window_seconds=_env_float("VISION_ECHO_GUARD_WINDOW_SECONDS", 30.0),
            echo_guard_similarity_threshold=_env_float(
                "VISION_ECHO_GUARD_SIMILARITY_THRESHOLD",
                0.55,  # Lowered: STT garbles TTS output heavily ("npm" → "n p m")
            ),
            echo_guard_min_words=_env_int("VISION_ECHO_GUARD_MIN_WORDS", 2),
            screen_share_fps=_env_float("VISION_SCREEN_SHARE_FPS", 2.0),
            screen_share_change_threshold=_env_float(
                "VISION_SCREEN_SHARE_CHANGE_THRESHOLD",
                0.05,
            ),
        )
