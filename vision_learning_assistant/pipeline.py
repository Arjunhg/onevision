"""Vision Agents pipeline wiring for the learning assistant."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import suppress
from typing import Any

from vision_agents.core import Agent, AgentLauncher, Runner, User
from vision_agents.core.edge.events import TrackAddedEvent, TrackRemovedEvent
from vision_agents.core.edge.types import TrackType
from vision_agents.core.llm.events import LLMResponseCompletedEvent
from vision_agents.plugins import gemini, openrouter, getstream, nvidia, openai as openai_plugin

from .config import (
    AssistantConfig,
    MODE_AUTO,
    MODE_CAMERA,
    MODE_SCREEN_SHARE,
)
from .echo_guard import EchoGuardConfig, TranscriptEchoGuard
from .frame_analysis import ProactiveFeedbackLoop
from .prompts import (
    AUTO_GREETING,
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
    """Build and run the multimodal Vision Learning Assistant pipeline."""

    def __init__(self, config: AssistantConfig) -> None:
        """Initialize the pipeline with runtime configuration."""
        self.config = config
        self._active_mode = self._initial_runtime_mode()
        self._mode_lock = asyncio.Lock()
        self._echo_guard = TranscriptEchoGuard(
            EchoGuardConfig(
                enabled=config.echo_guard_enabled,
                window_seconds=config.echo_guard_window_seconds,
                similarity_threshold=config.echo_guard_similarity_threshold,
                min_words=config.echo_guard_min_words,
            )
        )
        self._feedback_loop = ProactiveFeedbackLoop(
            interval_seconds=config.feedback_interval_seconds,
            prompt=self._get_active_proactive_prompt,
        )

    def _initial_runtime_mode(self) -> str:
        """Determine the mode used at startup before track events arrive."""
        if self.config.assistant_mode == MODE_SCREEN_SHARE:
            return MODE_SCREEN_SHARE
        return MODE_CAMERA

    def _get_active_proactive_prompt(self) -> str:
        """Return proactive prompt matching the current runtime mode."""
        if self._active_mode == MODE_SCREEN_SHARE:
            return SCREEN_SHARE_PROACTIVE_PROMPT
        return PROACTIVE_FEEDBACK_PROMPT

    def _get_system_instructions(self, mode: str) -> str:
        """Return system instructions for a specific runtime mode."""
        if mode == MODE_SCREEN_SHARE:
            return SCREEN_SHARE_SYSTEM_INSTRUCTIONS.strip()
        return SYSTEM_INSTRUCTIONS.strip()

    def _get_initial_greeting(self) -> str:
        """Return greeting text for the current pipeline mode."""
        if self.config.assistant_mode == MODE_AUTO:
            return AUTO_GREETING
        if self._active_mode == MODE_SCREEN_SHARE:
            return SCREEN_SHARE_GREETING
        return CAMERA_GREETING

    def _build_processors(self) -> list[Any]:
        """Build processors for the configured mode.

        In AUTO mode we avoid publisher processors so the SDK can forward the
        highest-priority raw track directly (screen share over camera).
        """
        if self.config.assistant_mode == MODE_SCREEN_SHARE:
            LOGGER.info("Mode=screen_share -> ScreenShareProcessor")
            return [
                ScreenShareProcessor(
                    fps=self.config.screen_share_fps,
                    change_threshold=self.config.screen_share_change_threshold,
                )
            ]

        if self.config.assistant_mode == MODE_CAMERA:
            LOGGER.info("Mode=camera -> YOLOPoseProcessor")
            return [create_pose_processor(self.config)]

        LOGGER.info("Mode=auto -> track-priority routing without fixed processors")
        return []

    async def create_agent(self, **_: Any) -> Agent:
        """Create an Agent instance with configured LLM and I/O plugins."""
        if self.config.llm_provider == "nvidia":
            LOGGER.info("LLM provider=nvidia model=%s", self.config.nvidia_model)
            llm = nvidia.VLM(
                model=self.config.nvidia_model,
                fps=self.config.nvidia_video_fps,
                frame_buffer_seconds=self.config.nvidia_frame_buffer_seconds,
            )
        elif self.config.llm_provider == "openrouter":
            LOGGER.info("LLM provider=openrouter (VLM) model=%s", self.config.openrouter_model)
            llm = openai_plugin.ChatCompletionsVLM(
                model=self.config.openrouter_model,
                api_key=os.environ.get("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1",
                fps=self.config.gemini_video_fps,
                frame_buffer_seconds=self.config.gemini_frame_buffer_seconds,
            )
        else:
            LOGGER.info("LLM provider=gemini (VLM) model=%s", self.config.gemini_model)
            llm = gemini.VLM(
                model=self.config.gemini_model,
                fps=self.config.gemini_video_fps,
                frame_buffer_seconds=self.config.gemini_frame_buffer_seconds,
            )

        agent = Agent(
            edge=getstream.Edge(),
            llm=llm,
            agent_user=User(
                id=self.config.agent_user_id,
                name=self.config.agent_user_name,
            ),
            instructions=self._get_system_instructions(self._active_mode),
            stt=create_speech_to_text(
                self.config,
                should_ignore_transcript=self._echo_guard.should_ignore_transcript,
            ),
            tts=create_text_to_speech(self.config),
            processors=self._build_processors(),
            streaming_tts=True,
        )
        self._setup_echo_guard(agent)
        return agent

    def _setup_echo_guard(self, agent: Agent) -> None:
        """Record recent assistant text so STT can suppress self-echo."""
        if not self.config.echo_guard_enabled:
            LOGGER.info("Echo guard disabled")
            return

        @agent.llm.events.subscribe
        async def _remember_assistant_output(event: LLMResponseCompletedEvent):
            self._echo_guard.remember_assistant_text(event.text)

    async def _switch_runtime_mode(
        self,
        agent: Agent,
        new_mode: str,
        reason: str,
    ) -> None:
        """Switch runtime mode and update LLM instructions in-place."""
        async with self._mode_lock:
            if new_mode == self._active_mode:
                return

            self._active_mode = new_mode
            new_instructions = self._get_system_instructions(new_mode)
            agent.llm.set_instructions(new_instructions)
            LOGGER.info("Runtime mode switched to %s (%s)", new_mode, reason)

    async def _sync_mode_from_active_tracks(self, agent: Agent) -> None:
        """Align runtime mode with currently active tracks.

        This covers the race where SCREEN_SHARE is published before our
        auto-mode listener starts handling events.
        """
        tracks = getattr(agent, "_active_video_tracks", {})
        if not tracks:
            return

        has_screen_share = False
        for info in tracks.values():
            track_type = getattr(info, "type", None)
            if track_type == TrackType.SCREEN_SHARE:
                has_screen_share = True
                break
            if isinstance(track_type, int) and track_type == int(TrackType.SCREEN_SHARE):
                has_screen_share = True
                break

        if has_screen_share:
            await self._switch_runtime_mode(
                agent,
                MODE_SCREEN_SHARE,
                reason="active tracks contain screen-share",
            )
        else:
            await self._switch_runtime_mode(
                agent,
                MODE_CAMERA,
                reason="active tracks contain only camera",
            )

    def _setup_auto_mode_track_switching(self, agent: Agent) -> None:
        """Attach track listeners that switch between camera and screen-share modes."""
        LOGGER.info("Registering auto-mode track switch listeners")

        @agent.subscribe
        async def _on_track_change(event: TrackAddedEvent | TrackRemovedEvent):
            if event.track_type not in (TrackType.VIDEO, TrackType.SCREEN_SHARE):
                return

            track_name = (
                event.track_type.name if event.track_type is not None else "UNKNOWN"
            )
            event_name = "added" if isinstance(event, TrackAddedEvent) else "removed"
            LOGGER.info("Track %s: id=%s type=%s", event_name, event.track_id, track_name)

            if isinstance(event, TrackAddedEvent) and event.track_type == TrackType.SCREEN_SHARE:
                await self._switch_runtime_mode(
                    agent,
                    MODE_SCREEN_SHARE,
                    reason="screen-share track added",
                )
                return

            if isinstance(event, TrackRemovedEvent) and event.track_type == TrackType.SCREEN_SHARE:
                await self._switch_runtime_mode(
                    agent,
                    MODE_CAMERA,
                    reason="screen-share track removed",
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
            "Joining call %s/%s (configured mode=%s)",
            call_type,
            call_id,
            self.config.assistant_mode,
        )

        # Register before join so we do not miss early track events.
        if self.config.is_auto_mode:
            self._setup_auto_mode_track_switching(agent)

        await agent.create_user()
        call = await agent.create_call(call_type, call_id)

        async with agent.join(call):
            feedback_task: asyncio.Task[None] | None = None

            try:
                if self.config.is_auto_mode:
                    await self._sync_mode_from_active_tracks(agent)

                await agent.simple_response(self._get_initial_greeting())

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
