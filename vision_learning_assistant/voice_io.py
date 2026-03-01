"""Deepgram voice I/O module."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from vision_agents.core.edge.types import Participant
from vision_agents.plugins import deepgram

from .config import AssistantConfig

LOGGER = logging.getLogger(__name__)

NO_FEEDBACK_SENTINEL = "NO_FEEDBACK"


def _participant_key(participant: Optional[Participant]) -> Optional[str]:
    """Build a stable key for participant-level suppression state."""
    if participant is None:
        return None
    return participant.id or participant.user_id or None


class EchoAwareDeepgramSTT(deepgram.STT):
    """Deepgram STT wrapper that suppresses transcripts likely echoed from TTS."""

    def __init__(
        self,
        should_ignore_transcript: Optional[Callable[[str], bool]] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize STT with an optional transcript ignore callback."""
        super().__init__(**kwargs)
        self._should_ignore_transcript = should_ignore_transcript or (lambda _text: False)
        self._suppressed_participants: set[str] = set()

    def _mark_suppressed(self, participant: Optional[Participant]) -> None:
        """Flag participant so turn events for current utterance are ignored."""
        key = _participant_key(participant)
        if key is not None:
            self._suppressed_participants.add(key)

    def _is_suppressed(self, participant: Optional[Participant]) -> bool:
        """Check whether current participant is under suppression."""
        key = _participant_key(participant)
        if key is None:
            return False
        return key in self._suppressed_participants

    def _clear_suppressed(self, participant: Optional[Participant]) -> None:
        """Clear suppression state after turn completion."""
        key = _participant_key(participant)
        if key is None:
            return
        self._suppressed_participants.discard(key)

    def _emit_partial_transcript_event(
        self,
        text: str,
        participant: Participant,
        response: Any,
    ) -> None:
        """Skip partial transcripts when they match recent assistant speech."""
        if self._should_ignore_transcript(text):
            self._mark_suppressed(participant)
            LOGGER.debug("Echo guard suppressed partial transcript: %s", text[:120])
            return
        super()._emit_partial_transcript_event(text, participant, response)

    def _emit_transcript_event(
        self,
        text: str,
        participant: Participant,
        response: Any,
    ) -> None:
        """Skip final transcripts when they match recent assistant speech."""
        if self._should_ignore_transcript(text):
            self._mark_suppressed(participant)
            LOGGER.info("Echo guard suppressed final transcript: %s", text[:160])
            return
        super()._emit_transcript_event(text, participant, response)

    def _emit_turn_started_event(
        self,
        participant: Participant,
        confidence: Optional[float] = None,
    ) -> None:
        """Suppress turn-start events for ignored utterances."""
        if self._is_suppressed(participant):
            return
        super()._emit_turn_started_event(participant, confidence)

    def _emit_turn_ended_event(
        self,
        participant: Participant,
        eager_end_of_turn: bool = False,
        confidence: Optional[float] = None,
    ) -> None:
        """Suppress turn-end events for ignored utterances."""
        if self._is_suppressed(participant):
            self._clear_suppressed(participant)
            return
        super()._emit_turn_ended_event(participant, eager_end_of_turn, confidence)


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


def create_speech_to_text(
    config: AssistantConfig,
    should_ignore_transcript: Optional[Callable[[str], bool]] = None,
) -> EchoAwareDeepgramSTT:
    """Create the Deepgram STT service used for user voice input."""
    return EchoAwareDeepgramSTT(
        model=config.deepgram_stt_model,
        eager_turn_detection=config.deepgram_eager_turn_detection,
        should_ignore_transcript=should_ignore_transcript,
    )


def create_text_to_speech(config: AssistantConfig) -> FilteredDeepgramTTS:
    """Create the Deepgram TTS service used for verbal feedback."""
    return FilteredDeepgramTTS(model=config.deepgram_tts_model)
