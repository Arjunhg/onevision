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
from .prompts import SYSTEM_INSTRUCTIONS
from .voice_io import create_speech_to_text, create_text_to_speech
from .yolo_inference import create_pose_processor

LOGGER = logging.getLogger(__name__)


class VisionLearningPipeline:
    """Builds and runs the multimodal Vision Learning Assistant pipeline."""

    def __init__(self, config: AssistantConfig) -> None:
        """Initialize the pipeline with runtime configuration."""
        self.config = config
        self._feedback_loop = ProactiveFeedbackLoop(
            interval_seconds=config.feedback_interval_seconds,
        )

    async def create_agent(self, **_: Any) -> Agent:
        """Create an Agent instance with YOLO, Gemini VLM, and Deepgram voice services."""
        llm = gemini.VLM(
            model=self.config.gemini_model,
            fps=self.config.gemini_video_fps,
            frame_buffer_seconds=self.config.gemini_frame_buffer_seconds,
        )
        processors = [create_pose_processor(self.config)]

        return Agent(
            edge=getstream.Edge(),
            llm=llm,
            agent_user=User(
                id=self.config.agent_user_id,
                name=self.config.agent_user_name,
            ),
            instructions=SYSTEM_INSTRUCTIONS.strip(),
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
        LOGGER.info("Joining call %s/%s", call_type, call_id)
        call = await agent.create_call(call_type, call_id)
        async with agent.join(call):
            feedback_task: asyncio.Task[None] | None = None

            try:

                await agent.simple_response(
                    "Hello! I'm your Vision Learning Assistant. "
                    "I'll watch what you're doing and give you real-time guidance. "
                    "Let's get started!"
                )
                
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
