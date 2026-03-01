"""Gemini frame analysis orchestration."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from vision_agents.core import Agent

from .prompts import PROACTIVE_FEEDBACK_PROMPT

LOGGER = logging.getLogger(__name__)

# If the LLM response matches this, it had nothing to say.
_NO_FEEDBACK_MARKERS = {"no_feedback", "no feedback", ""}


class ProactiveFeedbackLoop:
    """Periodically asks Gemini/Nvidia for coaching feedback based on recent video context.

    Key safeguards against runaway speech:
    - A busy lock prevents overlapping requests
    - NO_FEEDBACK responses are silently swallowed
    - Back-off doubles the interval after consecutive NO_FEEDBACK responses
      (capped at 4× the base interval) so the agent stays quiet when idle
    """

    def __init__(
        self,
        interval_seconds: float,
        prompt: str | Callable[[], str] = PROACTIVE_FEEDBACK_PROMPT,
    ) -> None:
        """Initialize the feedback loop configuration."""
        self._base_interval = max(interval_seconds, 5.0)
        self._current_interval = self._base_interval
        self._consecutive_silent = 0
        self._busy = False

        if callable(prompt):
            self._prompt_supplier = prompt
        else:
            normalized = prompt.strip()
            self._prompt_supplier = lambda: normalized

    async def run(self, agent: Agent) -> None:
        """Run a recurring frame-analysis loop until the task is cancelled."""
        LOGGER.info(
            "Starting proactive feedback loop every %.1f s (back-off enabled)",
            self._base_interval,
        )
        while True:
            await asyncio.sleep(self._current_interval)

            # Skip if a previous response is still being spoken
            if self._busy:
                LOGGER.debug("Proactive loop skipped — previous response still in flight")
                continue

            prompt = self._prompt_supplier().strip()
            if not prompt:
                continue

            self._busy = True
            try:
                resp = await agent.simple_response(prompt)

                # Check if the LLM said "NO_FEEDBACK" (i.e. nothing useful)
                resp_text = ""
                if resp is not None:
                    resp_text = getattr(resp, "text", "") or ""
                resp_clean = resp_text.strip().lower().replace("_", " ")

                if resp_clean in _NO_FEEDBACK_MARKERS:
                    self._consecutive_silent += 1
                    # Exponential back-off: 1× → 2× → 4× base interval
                    multiplier = min(2 ** self._consecutive_silent, 4)
                    self._current_interval = self._base_interval * multiplier
                    LOGGER.debug(
                        "NO_FEEDBACK (%d consecutive) — next check in %.0f s",
                        self._consecutive_silent,
                        self._current_interval,
                    )
                else:
                    # Real feedback was given → reset to base interval
                    self._consecutive_silent = 0
                    self._current_interval = self._base_interval

            except asyncio.CancelledError:
                LOGGER.debug("Proactive feedback loop cancelled")
                raise
            except Exception:
                LOGGER.exception("Proactive feedback iteration failed")
            finally:
                self._busy = False
