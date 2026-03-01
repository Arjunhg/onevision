"""Self-echo suppression utilities for voice-driven sessions."""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher

NO_FEEDBACK_SENTINEL = "no_feedback"


def _normalize_text(text: str) -> str:
    """Normalize text for fuzzy comparison."""
    lowered = text.lower().strip()
    if not lowered:
        return ""
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


@dataclass(frozen=True)
class EchoGuardConfig:
    """Configuration for transcript echo suppression."""

    enabled: bool
    window_seconds: float
    similarity_threshold: float
    min_words: int


class TranscriptEchoGuard:
    """Detect whether incoming STT text is likely a replay of assistant speech."""

    def __init__(self, config: EchoGuardConfig) -> None:
        """Initialize an echo guard with bounded memory."""
        self._config = config
        self._history: deque[tuple[float, str]] = deque(maxlen=24)

    def remember_assistant_text(self, text: str) -> None:
        """Store recent assistant text for later transcript comparison."""
        if not self._config.enabled:
            return
        normalized = _normalize_text(text)
        if not normalized or normalized == NO_FEEDBACK_SENTINEL:
            return
        if len(normalized.split()) < self._config.min_words:
            return
        self._history.append((time.monotonic(), normalized))
        self._prune()

    def should_ignore_transcript(self, text: str) -> bool:
        """Return True if transcript likely matches recently spoken assistant text."""
        if not self._config.enabled:
            return False

        candidate = _normalize_text(text)
        if not candidate:
            return False
        if len(candidate.split()) < self._config.min_words:
            return False

        self._prune()
        for _, previous in self._history:
            if candidate == previous:
                return True

            if len(candidate) >= 20 and candidate in previous:
                return True

            if len(previous) >= 20 and previous in candidate:
                return True

            similarity = SequenceMatcher(a=candidate, b=previous).ratio()
            if similarity >= self._config.similarity_threshold:
                return True

        return False

    def _prune(self) -> None:
        """Drop history entries older than the configured window."""
        cutoff = time.monotonic() - self._config.window_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
