# Vision Learning Assistant

AI-powered multimodal tutor for the WeMakeDevs Vision Agents Hackathon.

## What It Does

**Phase 1 — Camera coaching:**
- Watches live video from a call participant via camera.
- Runs YOLO pose detection on incoming video frames.
- Uses Gemini VLM to reason over recent frames.
- Provides spoken guidance using Deepgram TTS.
- Accepts user voice questions through Deepgram STT.

**Phase 2 — Screen Share Analysis Mode:**
- User shares their screen (IDE, terminal, circuit tool, CAD, Figma) instead of camera.
- `ScreenShareProcessor` captures frames at configurable FPS and detects significant visual changes between frames.
- Gemini Vision analyzes screen content — IDE errors, schematics, UI layouts — and verbally guides the user in real time.
- Emits `ScreenContentEvent` and `ScreenChangeDetectedEvent` on the SDK event bus for downstream subscribers.
- Mode is selected via `--mode camera` or `--mode screen_share` CLI flag, or `VISION_ASSISTANT_MODE` env var.

---

## Architecture

- `main.py` — Entry point and CLI (`run` / `serve` subcommands, `--mode` flag).
- `vision_learning_assistant/config.py` — Environment-driven runtime config with mode resolution.
- `vision_learning_assistant/pipeline.py` — Vision Agents `Agent`, `AgentLauncher`, `Runner` orchestration; selects processors and prompts based on mode.
- `vision_learning_assistant/screen_share.py` — `ScreenShareProcessor`: frame capture, visual change detection, custom event emission *(Phase 2)*.
- `vision_learning_assistant/yolo_inference.py` — YOLO pose processor wiring *(camera mode)*.
- `vision_learning_assistant/frame_analysis.py` — Proactive Gemini feedback loop.
- `vision_learning_assistant/voice_io.py` — Deepgram STT/TTS wiring.
- `vision_learning_assistant/prompts.py` — Mode-specific system instructions and proactive prompts.

---

## Environment

Secrets are loaded from `.env` using `python-dotenv`.

Required provider keys:

- `DEEPGRAM_API_KEY`
- `GOOGLE_API_KEY` or `GEMINI_API_KEY`
- Stream/GetStream credentials used by the SDK

Optional tuning variables:

| Variable | Default | Description |
|---|---|---|
| `VISION_ASSISTANT_MODE` | `camera` | `camera` or `screen_share` |
| `VISION_LOG_LEVEL` | `INFO` | Python log level |
| `VISION_NO_DEMO` | `false` | Disable demo mode |
| `VISION_GEMINI_MODEL` | `gemini-3-flash-preview` | Gemini model ID |
| `VISION_GEMINI_VIDEO_FPS` | `1` | Frames/sec sent to Gemini |
| `VISION_GEMINI_FRAME_BUFFER_SECONDS` | `10` | Frame buffer window |
| `VISION_DEEPGRAM_STT_MODEL` | `flux-general-en` | Deepgram STT model |
| `VISION_DEEPGRAM_TTS_MODEL` | `aura-2-thalia-en` | Deepgram TTS voice |
| `VISION_DEEPGRAM_EAGER_TURN_DETECTION` | `true` | Faster turn detection |
| `VISION_YOLO_MODEL_PATH` | auto | Path to `.pt` model file |
| `VISION_YOLO_CONFIDENCE` | `0.45` | YOLO confidence threshold |
| `VISION_YOLO_IMAGE_SIZE` | `512` | YOLO inference image size |
| `VISION_YOLO_DEVICE` | `cpu` | `cpu` or `cuda` |
| `VISION_YOLO_FPS` | `12` | YOLO frames/sec |
| `VISION_YOLO_MAX_WORKERS` | `4` | YOLO worker threads |
| `VISION_ENABLE_PROACTIVE_FEEDBACK` | `true` | Enable periodic Gemini feedback |
| `VISION_FEEDBACK_INTERVAL_SECONDS` | `8.0` | Feedback loop interval |
| `VISION_SCREEN_SHARE_FPS` | `2.0` | Screen share capture FPS |
| `VISION_SCREEN_SHARE_CHANGE_THRESHOLD` | `0.05` | Min pixel diff ratio to trigger change event |

---

## Run

### Camera mode (default — Phase 1)

```bash
uv run python main.py run --mode camera
```

### Screen Share Analysis mode (Phase 2)

```bash
uv run python main.py run --mode screen_share
```

### With explicit call ID

```bash
uv run python main.py run --mode screen_share --call-type default --call-id my-room-1
```

If `--call-id` is omitted, Vision Agents auto-generates a unique call ID.

### Serve mode (webhook receiver for production)

```bash
uv run python main.py serve --host 127.0.0.1 --port 8000
```

Expose with ngrok for GetStream webhook integration:

```bash
ngrok http 8000
# Register the ngrok URL on the GetStream dashboard
```
