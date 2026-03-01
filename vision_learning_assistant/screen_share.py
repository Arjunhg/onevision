"""Screen Share Analysis processor for the Vision Learning Assistant.

Captures screen share frames from the video track, analyzes screen content
(IDE errors, diagrams, UI layouts, etc.) via the Gemini VLM, and emits
custom events that the agent pipeline can react to.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import aiortc
import av
from PIL import Image

from vision_agents.core.events import BaseEvent
from vision_agents.core.processors import VideoProcessor
from vision_agents.core.utils.video_forwarder import VideoForwarder

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom events emitted by the screen-share processor
# ---------------------------------------------------------------------------

@dataclass
class ScreenContentEvent(BaseEvent):
    """Fired when a new screen frame is captured and ready for analysis."""

    type: str = field(default="plugin.screen_share.content", init=False) # Means this attribute will exits, but it cannot be passed into the constructor, it will always be set to "plugin.screen_share.content"
    frame_number: int = 0
    width: int = 0
    height: int = 0
    captured_at: float = field(default_factory=time.time) # Call time.time() every time a new object is created
    # base64-encoded JPEG thumbnail for downstream consumers
    thumbnail_b64: str = ""


@dataclass
class ScreenChangeDetectedEvent(BaseEvent):
    """Fired when significant visual change is detected between frames."""

    type: str = field(default="plugin.screen_share.change_detected", init=False)
    change_ratio: float = 0.0
    frame_number: int = 0


# ---------------------------------------------------------------------------
# Screen Share Video Processor
# ---------------------------------------------------------------------------

class ScreenShareProcessor(VideoProcessor):
    """Captures and analyzes screen share video frames.

    Unlike the YOLO pose processor used for camera input, this processor
    is optimised for screen content: it runs at a lower FPS, detects
    significant visual changes between frames, and provides frame data
    that Gemini VLM can interpret for coding assistance, circuit design
    guidance, etc.
    """

    name: str = "screen_share_processor"

    def __init__(
        self,
        fps: float = 2.0,
        change_threshold: float = 0.05,
        thumbnail_max_size: tuple[int, int] = (1280, 720),
    ) -> None:
        """Initialise the screen-share processor.

        Args:
            fps: How many frames per second to sample from the screen share.
                 Lower values save bandwidth; 1–3 is usually enough for
                 screen content that doesn't change every millisecond.
            change_threshold: Fraction (0–1) of pixels that must differ
                              between consecutive frames to trigger a
                              ``ScreenChangeDetectedEvent``.
            thumbnail_max_size: Max (width, height) for the JPEG thumbnail
                                encoded in ``ScreenContentEvent``.
        """
        self._fps = fps
        self._change_threshold = change_threshold
        self._thumbnail_max_size = thumbnail_max_size

        self._forwarder: Optional[VideoForwarder] = None
        self._events: Optional[object] = None  # agent.events
        self._frame_count: int = 0
        self._prev_frame_bytes: Optional[bytes] = None
        self._last_significant_frame: Optional[av.VideoFrame] = None

        LOGGER.info(
            "ScreenShareProcessor created — fps=%.1f change_threshold=%.2f",
            self._fps,
            self._change_threshold,
        )

    # ------------------------------------------------------------------
    # SDK lifecycle hooks
    # ------------------------------------------------------------------

    def attach_agent(self, agent: object) -> None:
        """Register custom events on the agent's event bus."""
        self._events = agent.events  # type: ignore[attr-defined]
        self._events.register(ScreenContentEvent)  # type: ignore[union-attr]
        self._events.register(ScreenChangeDetectedEvent)  # type: ignore[union-attr]
        LOGGER.info("ScreenShareProcessor attached to agent event bus")

    async def process_video(
        self,
        track: aiortc.VideoStreamTrack,
        participant_id: Optional[str],
        shared_forwarder: Optional[VideoForwarder] = None,
    ) -> None:
        """Begin receiving frames from the participant's screen share track."""
        if self._forwarder:
            await self._forwarder.remove_frame_handler(self._handle_frame)

        self._forwarder = shared_forwarder
        self._forwarder.add_frame_handler(
            self._handle_frame,
            fps=self._fps,
            name="screen_share_handler",
        )
        LOGGER.info(
            "ScreenShareProcessor now receiving frames from participant=%s at %.1f fps",
            participant_id,
            self._fps,
        )

    async def stop_processing(self) -> None:
        """Stop receiving frames (called when the track is removed)."""
        if self._forwarder:
            await self._forwarder.remove_frame_handler(self._handle_frame)
            self._forwarder = None
        LOGGER.info("ScreenShareProcessor stopped")

    async def close(self) -> None:
        """Clean up resources when the agent shuts down."""
        await self.stop_processing()

    # ------------------------------------------------------------------
    # Frame handling
    # ------------------------------------------------------------------

    async def _handle_frame(self, frame: av.VideoFrame) -> None:
        """Process a single screen share frame."""
        self._frame_count += 1

        # Convert to PIL for analysis
        img = frame.to_image()

        # Detect significant change
        raw_bytes = self._image_to_raw_bytes(img)
        change_detected = self._detect_change(raw_bytes)
        self._prev_frame_bytes = raw_bytes

        if change_detected or self._frame_count == 1:
            self._last_significant_frame = frame

            # Emit screen change event
            if self._events and change_detected and self._frame_count > 1:
                change_ratio = self._compute_change_ratio(raw_bytes)
                self._events.send(  # type: ignore[union-attr]
                    ScreenChangeDetectedEvent(
                        change_ratio=change_ratio,
                        frame_number=self._frame_count,
                    )
                )

            # Build lightweight thumbnail for downstream
            thumbnail_b64 = self._make_thumbnail_b64(img)

            if self._events:
                self._events.send(  # type: ignore[union-attr]
                    ScreenContentEvent(
                        frame_number=self._frame_count,
                        width=frame.width,
                        height=frame.height,
                        thumbnail_b64=thumbnail_b64,
                    )
                )

            LOGGER.debug(
                "Screen frame #%d (%dx%d) — change_detected=%s",
                self._frame_count,
                frame.width,
                frame.height,
                change_detected,
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _image_to_raw_bytes(img: Image.Image) -> bytes:
        """Convert PIL Image to raw bytes for cheap pixel comparison."""
        small = img.resize((160, 90))  # tiny thumbnail for diff
        return small.tobytes()

    def _detect_change(self, current_bytes: bytes) -> bool:
        """Return True if the frame differs significantly from the previous one."""
        if self._prev_frame_bytes is None:
            return True  # first frame is always "changed"
        if len(current_bytes) != len(self._prev_frame_bytes):
            return True

        diff_count = sum(
            1 for a, b in zip(current_bytes, self._prev_frame_bytes) if abs(a - b) > 30
        )
        ratio = diff_count / max(len(current_bytes), 1) # What percentage of the image changed?
        return ratio > self._change_threshold

    def _compute_change_ratio(self, current_bytes: bytes) -> float:
        """Compute the fraction of significantly-changed pixels."""
        if self._prev_frame_bytes is None:
            return 1.0
        diff_count = sum(
            1 for a, b in zip(current_bytes, self._prev_frame_bytes) if abs(a - b) > 30
        )
        return diff_count / max(len(current_bytes), 1)

    def _make_thumbnail_b64(self, img: Image.Image) -> str:
        """Create a base64-encoded JPEG thumbnail for event payloads."""
        img.thumbnail(self._thumbnail_max_size)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    @property
    def frame_count(self) -> int:
        """Total frames processed so far."""
        return self._frame_count

    @property
    def last_significant_frame(self) -> Optional[av.VideoFrame]:
        """The most recently captured frame that showed significant change."""
        return self._last_significant_frame
