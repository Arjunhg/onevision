# Vision Learning Assistant

AI-powered multimodal tutor for the WeMakeDevs Vision Agents Hackathon.

## What It Does

- Watches live video from a call participant.
- Runs YOLO pose detection on incoming video frames.
- Uses Gemini VLM to reason over recent frames.
- Provides spoken guidance using Deepgram TTS.
- Accepts user voice questions through Deepgram STT.

## Architecture

- `main.py`: Entry point and CLI (`run` and `serve` modes).
- `vision_learning_assistant/config.py`: Environment-driven runtime config.
- `vision_learning_assistant/yolo_inference.py`: YOLO pose processor wiring.
- `vision_learning_assistant/frame_analysis.py`: Proactive Gemini feedback loop.
- `vision_learning_assistant/voice_io.py`: Deepgram STT/TTS wiring.
- `vision_learning_assistant/pipeline.py`: Vision Agents `Agent`, `AgentLauncher`, `Runner` orchestration.

## Environment

Secrets are loaded from `.env` using `python-dotenv`.

Required provider keys are expected in `.env`:

- `DEEPGRAM_API_KEY`
- `GOOGLE_API_KEY` or `GEMINI_API_KEY`
- Stream/GetStream credentials used by the SDK

Optional tuning variables:

- `VISION_LOG_LEVEL` (default: `INFO`)
- `VISION_NO_DEMO` (`true`/`false`)
- `VISION_GEMINI_MODEL` (default: `gemini-3-flash-preview`)
- `VISION_GEMINI_VIDEO_FPS` (default: `1`)
- `VISION_GEMINI_FRAME_BUFFER_SECONDS` (default: `10`)
- `VISION_DEEPGRAM_STT_MODEL` (default: `flux-general-en`)
- `VISION_DEEPGRAM_TTS_MODEL` (default: `aura-2-thalia-en`)
- `VISION_DEEPGRAM_EAGER_TURN_DETECTION` (default: `true`)
- `VISION_YOLO_MODEL_PATH` (auto-fallback to local `.pt` files)
- `VISION_YOLO_CONFIDENCE` (default: `0.45`)
- `VISION_YOLO_IMAGE_SIZE` (default: `512`)
- `VISION_YOLO_DEVICE` (default: `cpu`)
- `VISION_YOLO_FPS` (default: `12`)
- `VISION_YOLO_MAX_WORKERS` (default: `4`)
- `VISION_ENABLE_PROACTIVE_FEEDBACK` (default: `true`)
- `VISION_FEEDBACK_INTERVAL_SECONDS` (default: `8.0`)

## Run

```bash
uv run python main.py
```

Explicit run mode:

```bash
uv run python main.py run --call-type default --call-id demo-room-1
```

If `--call-id` is omitted, Vision Agents auto-generates a unique call ID.

Serve mode:

```bash
uv run python main.py serve --host 127.0.0.1 --port 8000
```
