"""YOLO pose inference module."""

from __future__ import annotations

import logging

from vision_agents.plugins import ultralytics

from .config import AssistantConfig

LOGGER = logging.getLogger(__name__)


def create_pose_processor(config: AssistantConfig) -> ultralytics.YOLOPoseProcessor:
    """Create the YOLO pose processor used in the video pipeline."""
    LOGGER.info(
        "Initializing YOLO pose processor with model=%s device=%s fps=%s",
        config.yolo_model_path,
        config.yolo_device,
        config.yolo_fps,
    )
    return ultralytics.YOLOPoseProcessor(
        model_path=config.yolo_model_path,
        conf_threshold=config.yolo_confidence_threshold,
        imgsz=config.yolo_image_size,
        device=config.yolo_device,
        fps=config.yolo_fps,
        max_workers=config.yolo_max_workers,
    )
