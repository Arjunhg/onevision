"""Vision Agents pipeline wiring for the learning assistant."""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import Any

from vision_agents.core import Agent, AgentLauncher, Runner, User
from vision_agents.plugins import gemini, getstream

from .config import AssistantConfig
from .frame_analysis import ProactiveFeedbackLoop
from .prompts import (
    CAMERA_GREETING,
    PROACTIVE_FEEDBACK_PROMPT,
    SCREEN_SHARE_GREETING,
    SCREEN_SHARE_PROACTIVE_PROMPT,
    SCREEN_SHARE_SYSTEM_INSTRUCTIONS,
    SYSTEM_INSTRUCTIONS,
)
from .screen_share import ScreenShareProcessor
from .voice_io import create_speech_to_text, create_text_to_speech
from .yolo_inference import create_pose_processor

LOGGER = logging.getLogger(__name__)


class VisionLearningPipeline:
    """Builds and runs the multimodal Vision Learning Assistant pipeline.

    Supports two modes controlled by ``config.assistant_mode``:
    - **camera** — YOLO pose estimation → Gemini analysis → Deepgram TTS
    - **screen_share** — Screen content capture → Gemini analysis → Deepgram TTS
    """

    def __init__(self, config: AssistantConfig) -> None:
        """Initialize the pipeline with runtime configuration."""
        self.config = config

        # Choose the proactive prompt based on mode
        prompt = (
            SCREEN_SHARE_PROACTIVE_PROMPT
            if config.is_screen_share_mode
            else PROACTIVE_FEEDBACK_PROMPT
        )
        self._feedback_loop = ProactiveFeedbackLoop(
            interval_seconds=config.feedback_interval_seconds,
            prompt=prompt,
        )

    # ------------------------------------------------------------------
    # Processor factory helpers
    # ------------------------------------------------------------------

    def _build_processors(self) -> list[Any]:
        """Return the processor list appropriate for the current mode."""
        if self.config.is_screen_share_mode:
            LOGGER.info("Mode: screen_share — using ScreenShareProcessor")
            return [
                ScreenShareProcessor(
                    fps=self.config.screen_share_fps,
                    change_threshold=self.config.screen_share_change_threshold,
                ),
            ]

        LOGGER.info("Mode: camera — using YOLO pose processor")
        return [create_pose_processor(self.config)]

    def _get_system_instructions(self) -> str:
        """Return the system prompt for the current mode."""
        if self.config.is_screen_share_mode:
            return SCREEN_SHARE_SYSTEM_INSTRUCTIONS.strip()
        return SYSTEM_INSTRUCTIONS.strip()

    def _get_greeting(self) -> str:
        """Return the greeting message for the current mode."""
        if self.config.is_screen_share_mode:
            return SCREEN_SHARE_GREETING
        return CAMERA_GREETING

    # ------------------------------------------------------------------
    # Agent lifecycle
    # ------------------------------------------------------------------

    async def create_agent(self, **_: Any) -> Agent:
        """Create an Agent instance with mode-appropriate processors and prompts."""
        llm = gemini.VLM(
            model=self.config.gemini_model,
            fps=self.config.gemini_video_fps,
            frame_buffer_seconds=self.config.gemini_frame_buffer_seconds,
        )
        processors = self._build_processors()

        return Agent(
            edge=getstream.Edge(),
            llm=llm,
            agent_user=User(
                id=self.config.agent_user_id,
                name=self.config.agent_user_name,
            ),
            instructions=self._get_system_instructions(),
            stt=create_speech_to_text(self.config),
            tts=create_text_to_speech(self.config),
            processors=processors,
            streaming_tts=True,
        )

    async def join_call(
        self,
        agent: Agent,
        call_type: str,
        call_id: str,
        **_: Any,
    ) -> None:
        """Join a call and keep the agent alive until the session ends."""
        LOGGER.info(
            "Joining call %s/%s (mode=%s)",
            call_type,
            call_id,
            self.config.assistant_mode,
        )
        call = await agent.create_call(call_type, call_id)
        async with agent.join(call):
            feedback_task: asyncio.Task[None] | None = None

            try:
                await agent.simple_response(self._get_greeting())

                if self.config.enable_proactive_feedback:
                    feedback_task = asyncio.create_task(
                        self._feedback_loop.run(agent),
                        name="proactive-feedback-loop",
                    )

                await agent.finish()
            finally:
                await self._cancel_task(feedback_task)

    def create_launcher(self) -> AgentLauncher:
        """Create an AgentLauncher for Runner integration."""
        return AgentLauncher(
            create_agent=self.create_agent,
            join_call=self.join_call,
        )

    def create_runner(self) -> Runner:
        """Create the Vision Agents Runner."""
        return Runner(launcher=self.create_launcher())

    @staticmethod
    async def _cancel_task(task: asyncio.Task[None] | None) -> None:
        """Cancel and await an optional asyncio task."""
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
