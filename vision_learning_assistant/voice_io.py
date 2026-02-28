"""Deepgram voice I/O module."""

from __future__ import annotations

import logging
from typing import Any, Optional

from vision_agents.core.edge.types import Participant
from vision_agents.plugins import deepgram

from .config import AssistantConfig

LOGGER = logging.getLogger(__name__)

NO_FEEDBACK_SENTINEL = "NO_FEEDBACK"


class FilteredDeepgramTTS(deepgram.TTS):
    """Deepgram TTS wrapper that suppresses sentinel non-speech messages."""

    async def send(
        self,
        text: str,
        participant: Optional[Participant] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Send synthesized speech unless the message is the no-feedback sentinel."""
        if text.strip().upper() == NO_FEEDBACK_SENTINEL:
            LOGGER.debug("Skipping TTS output for no-feedback sentinel")
            return
        await super().send(text, participant, *args, **kwargs)


def create_speech_to_text(config: AssistantConfig) -> deepgram.STT:
    """Create the Deepgram STT service used for user voice input."""
    return deepgram.STT(
        model=config.deepgram_stt_model,
        eager_turn_detection=config.deepgram_eager_turn_detection,
    )


def create_text_to_speech(config: AssistantConfig) -> FilteredDeepgramTTS:
    """Create the Deepgram TTS service used for verbal feedback."""
    return FilteredDeepgramTTS(model=config.deepgram_tts_model)
