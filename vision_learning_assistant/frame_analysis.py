"""Gemini frame analysis orchestration."""

from __future__ import annotations

import asyncio
import logging

from vision_agents.core import Agent

from .prompts import PROACTIVE_FEEDBACK_PROMPT

LOGGER = logging.getLogger(__name__)


class ProactiveFeedbackLoop:
    """Periodically asks Gemini for coaching feedback based on recent video context."""

    def __init__(
        self,
        interval_seconds: float,
        prompt: str = PROACTIVE_FEEDBACK_PROMPT,
    ) -> None:
        """Initialize the feedback loop configuration."""
        self._interval_seconds = max(interval_seconds, 1.0)
        self._prompt = prompt.strip()

    async def run(self, agent: Agent) -> None:
        """Run a recurring frame-analysis loop until the task is cancelled."""
        LOGGER.info(
            "Starting proactive Gemini feedback loop every %.1f seconds",
            self._interval_seconds,
        )
        # Meant to be run as a background task (using asyncio.create_task) that is cancelled when the call ends, so it should run indefinitely until cancellation
        while True:
            await asyncio.sleep(self._interval_seconds)
            try:
                await agent.simple_response(self._prompt)
            except asyncio.CancelledError:
                LOGGER.debug("Proactive feedback loop cancelled")
                raise
            except Exception:
                LOGGER.exception("Proactive feedback iteration failed")
