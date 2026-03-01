"""Vision Learning Assistant package."""

from .config import AssistantConfig, MODE_AUTO, MODE_CAMERA, MODE_SCREEN_SHARE, VALID_MODES
from .pipeline import VisionLearningPipeline
from .screen_share import ScreenContentEvent, ScreenChangeDetectedEvent, ScreenShareProcessor

# __all__ defines what gets exported when someone writes: from vision_learning_assistant import *
__all__ = [
    "AssistantConfig",
    "VisionLearningPipeline",
    "ScreenShareProcessor",
    "ScreenContentEvent",
    "ScreenChangeDetectedEvent",
    "MODE_AUTO",
    "MODE_CAMERA",
    "MODE_SCREEN_SHARE",
    "VALID_MODES",
]
