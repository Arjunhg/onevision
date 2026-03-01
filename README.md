# OneVision — Real-Time Multimodal Learning Assistant

> **WeMakeDevs Vision Agents Hackathon Entry**
>
> An AI tutor that watches your camera or screen share in real time, listens to your voice,
> and speaks back actionable guidance — creating an active feedback loop for hands-on learning.

---

## Table of Contents

- [What It Does](#what-it-does)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Project](#running-the-project)
- [How It Works (Detailed Flow)](#how-it-works-detailed-flow)
- [LLM Provider Guide](#llm-provider-guide)
- [Troubleshooting & Known Issues](#troubleshooting--known-issues)
- [Environment Variable Reference](#environment-variable-reference)
- [Tech Stack](#tech-stack)

---

## What It Does

### Phase 1 — Camera Coaching

- Watches live video from a call participant via camera.
- Runs **YOLO pose estimation** on incoming video frames to detect body posture and hand positions.
- Sends buffered frames to a **Vision Language Model** (VLM) to reason about what the user is doing.
- Provides **spoken guidance** using Deepgram TTS.
- Accepts **voice questions** through Deepgram STT.

### Phase 2 — Screen Share Analysis

- User shares their screen (IDE, terminal, circuit tool, CAD, Figma) instead of camera.
- `ScreenShareProcessor` captures frames at configurable FPS and detects significant visual changes.
- The VLM analyzes screen content — IDE errors, schematics, UI layouts — and verbally guides the user.
- Emits `ScreenContentEvent` and `ScreenChangeDetectedEvent` on the SDK event bus.
- In **auto** mode, runtime mode switches automatically when a screen-share track is published or removed.

### Phase 3 — React Frontend + Echo Suppression

- Browser-based UI built with **React + Stream Video SDK** so users join sessions without CLI setup.
- `token_server.py` signs Stream JWTs and manages the agent subprocess lifecycle.
- **Echo guard** prevents the agent's own TTS from re-entering the STT pipeline (self-feedback loop).
- **Proactive feedback loop** with exponential back-off — the agent stays quiet when nothing is happening.
- Prompts are tuned to prevent runaway narration: agent only speaks when asked or when it spots a real error.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Browser (React)                       │
│  LobbyScreen → join → CallScreen + Controls              │
│  Stream Video SDK ←→ GetStream Cloud                     │
└────────────────────┬─────────────────────────────────────┘
                     │  POST /start-agent
                     ▼
          ┌─────────────────────┐
          │   token_server.py   │  Port 8001
          │  JWT signing +      │  GET  /token
          │  agent subprocess   │  POST /start-agent
          │  management         │  POST /stop-agent
          └────────┬────────────┘
                   │  spawns main.py run --call-id <id> --mode auto
                   ▼
          ┌─────────────────────┐
          │     main.py         │  CLI entry point
          │  loads .env         │  run / serve subcommands
          │  builds pipeline    │
          └────────┬────────────┘
                   ▼
   ┌───────────────────────────────────────────────┐
   │         VisionLearningPipeline                │
   │                                               │
   │  ┌─────────┐  ┌──────────┐  ┌─────────────┐   │
   │  │  YOLO   │  │ Screen   │  │ Proactive   │   │
   │  │  Pose   │  │ Share    │  │ Feedback    │   │
   │  │Processor│  │Processor │  │ Loop        │   │
   │  └────┬────┘  └────┬─────┘  └──────┬──────┘   │
   │       └─────┬──────┘               │          │
   │             ▼                      │          │
   │  ┌──────────────────┐              │          │
   │  │  VLM (VideoLLM)  │◄─────────────┘          │
   │  │  Gemini / OpenRouter / NVIDIA              │
   │  │  (receives video frames + text)            │
   │  └───────┬──────────┘                         │
   │          ▼                                    │
   │  ┌──────────────┐    ┌──────────────────┐     │
   │  │ Deepgram STT │    │  Deepgram TTS    │     │
   │  │ (user voice) │    │ (agent speaks)   │     │
   │  │ + Echo Guard │    │ + NO_FEEDBACK    │     │
   │  │ suppression  │    │   filtering      │     │
   │  └──────────────┘    └──────────────────┘     │
   └───────────────────────────────────────────────┘
```

**Key architectural decisions:**

1. **VLM, not LLM** — The pipeline uses `VideoLLM` classes (not text-only `LLM`) so that actual video frames are buffered, encoded as base64 JPEG, and sent with every request. A text-only LLM will hallucinate screen content.
2. **Echo guard** — Agent TTS audio gets picked up by STT, creating a self-feedback loop. The `TranscriptEchoGuard` compares incoming transcripts against recently spoken text using fuzzy matching (`SequenceMatcher`) and suppresses echoes.
3. **Proactive back-off** — The feedback loop doubles its interval after consecutive `NO_FEEDBACK` responses (capped at 4×) to avoid unnecessary API calls when the screen is idle.
4. **Track-priority routing** — When both camera and screen-share are active, the SDK gives screen-share higher priority (`priority=1` vs `0`), ensuring frames from the shared screen reach the VLM.

---

## Project Structure

```
project/
├── main.py                              # CLI entry point (run / serve)
├── token_server.py                      # JWT signing + agent process manager (port 8001)
├── pyproject.toml                       # Dependencies (managed with uv)
├── uv.lock                              # Lockfile
├── .env                                 # API keys (never commit this)
├── .gitignore
├── .python-version                      # Python 3.11
├── yolov8n-pose.pt                      # YOLO pose model (lightweight)
├── yolo26n-pose.pt                      # YOLO pose model (heavier)
│
├── vision_learning_assistant/           # Core Python package
│   ├── __init__.py                      # Public exports
│   ├── config.py                        # Environment-driven runtime config
│   ├── pipeline.py                      # Agent + VLM + processors orchestration
│   ├── prompts.py                       # System instructions & proactive prompts
│   ├── frame_analysis.py               # Proactive feedback loop with back-off
│   ├── echo_guard.py                   # STT echo suppression (fuzzy matching)
│   ├── voice_io.py                     # EchoAwareDeepgramSTT + FilteredDeepgramTTS
│   ├── screen_share.py                 # ScreenShareProcessor + custom events
│   └── yolo_inference.py               # YOLO pose processor wiring
│
└── frontend/                            # React + Vite + TypeScript
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts                   # Dev proxy /api → localhost:8001
    └── src/
        ├── main.tsx                     # React entry
        ├── App.tsx                      # State machine: lobby → joining → in-call
        ├── stream.ts                    # Stream client factory
        └── components/
            ├── LobbyScreen.tsx          # Name input, Start Session button
            ├── CallScreen.tsx           # Video tiles, session timer, mode badge
            └── Controls.tsx             # Camera, mic, screen share, leave
```

---

## Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| **Python** | 3.11+ | [python.org](https://www.python.org/downloads/) |
| **uv** | latest | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or `pip install uv` |
| **Node.js** | 18+ | [nodejs.org](https://nodejs.org/) |
| **npm** | 9+ | Bundled with Node.js |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Arjunhg/onevision.git
cd onevision/project
```

### 2. Install Python dependencies

```bash
uv sync
```

This reads `pyproject.toml` and `uv.lock`, creates `.venv/`, and installs all packages including:
- `vision-agents[deepgram,gemini,getstream,nvidia,openrouter,ultralytics]`
- `python-dotenv`, `pyjwt`

> **Important:** Never use `pip install` directly. Always use `uv add <package>` to add new dependencies.

### 3. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

### 4. Set up environment variables

Create a `.env` file in the project root:

```dotenv
# === Required API Keys ===
DEEPGRAM_API_KEY=your_deepgram_api_key_here
STREAM_API_KEY=your_stream_api_key_here
STREAM_API_SECRET=your_stream_api_secret_here

# === LLM Provider (choose one: "gemini", "openrouter", or "nvidia". And based on provider choosen add the required model api key) ===
VISION_LLM_PROVIDER=openrouter

# === OpenRouter (RECOMMENDED — see "LLM Provider Guide" below) ===
OPENROUTER_API_KEY=your_openrouter_api_key_here
VISION_OPENROUTER_MODEL=anthropic/claude-3.5-sonnet

# === Gemini (alternative) ===
# GEMINI_API_KEY=your_gemini_api_key_here
# VISION_GEMINI_MODEL=gemini-2.0-flash

# === NVIDIA (alternative) ===
# NVIDIA_API_KEY=your_nvidia_api_key_here
# VISION_NVIDIA_MODEL=meta/llama-3.2-90b-vision-instruct
```

> **⚠️ Critical:** Make sure each key is on its own line in `.env`. A missing newline between
> lines will corrupt the key values and cause `401 Unauthorized` errors. See
> [Troubleshooting](#troubleshooting--known-issues) for details.

**Where to get keys:**

| Key | Sign up |
|-----|---------|
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) |
| `DEEPGRAM_API_KEY` | [Deepgram Console](https://console.deepgram.com/) |
| `STREAM_API_KEY` + `STREAM_API_SECRET` | [GetStream Dashboard](https://dashboard.getstream.io/) |
| `OPENROUTER_API_KEY` | [OpenRouter](https://openrouter.ai/keys) |
| `NVIDIA_API_KEY` | [NVIDIA Build](https://build.nvidia.com/) |

---

## Configuration

### Choosing an LLM Provider

Set `VISION_LLM_PROVIDER` in `.env`:

| Provider | Value | VLM Class Used | Notes |
|----------|-------|---------------|-------|
| **OpenRouter** | `openrouter` | `openai.ChatCompletionsVLM` | **⭐ Recommended.** Supports many vision models via OpenAI-compatible API. Video frames sent as base64 images. |
| **Gemini** | `gemini` | `gemini.VLM` | Direct Google API. Free tier has rate limits (e.g., `gemini-2.0-flash` = 1500 req/day). |
| **NVIDIA** | `nvidia` | `nvidia.VLM` | NVIDIA NIM. Use vision-capable models like `meta/llama-3.2-90b-vision-instruct`. |

> **⭐ Why we recommend OpenRouter with Claude 3.5 Sonnet for vision:**
>
> - Claude 3.5 Sonnet has excellent vision understanding and produces concise, natural spoken responses.
> - It correctly identifies screen content (IDE errors, code, diagrams) without hallucinating.
> - OpenRouter provides a single API key that works with 200+ models — easy to switch if needed.
> - The `ChatCompletionsVLM` class properly buffers video frames and sends them as base64 JPEG with each request.
>
> **⚠️ Critical: Use a VLM, not a text-only LLM.** The SDK's `openrouter.LLM` class is text-only — it
> cannot see video frames. The pipeline intentionally uses `openai.ChatCompletionsVLM` with OpenRouter's
> base URL to get proper video frame support. If you use a text-only LLM class, the agent will
> hallucinate screen content because it never receives any frames.

---

## Running the Project

### Option A: Frontend + Token Server (Recommended for User if application is deployed or need your own custom stream interface)

This is the full experience with a browser UI. Requires **two** terminals:

**Terminal 1 — Token Server (JWT signing + agent manager):**

```bash
uv run python token_server.py
```

This starts on `http://127.0.0.1:8001` and handles:
- `GET /token?user_id=<name>` — signs a Stream Video JWT
- `POST /start-agent` — spawns the AI agent for a call
- `POST /stop-agent` — kills the running agent
- `GET /health` — status check

**Terminal 2 — Frontend Dev Server:**

```bash
cd frontend
npm run dev
```

Opens at `http://localhost:5173`. The Vite dev server proxies `/api/*` to the token server.

**Usage:**
1. Open `http://localhost:5173` in your browser.
2. Enter your name and click **Start Session**.
3. Allow camera and microphone access.
4. Talk to the AI agent — it sees your camera and responds verbally.
5. Click **Share Screen** to switch to screen share mode — the agent automatically switches to analyzing your screen.
6. Click **Stop Sharing** to return to camera mode.
7. Click **Leave** to end the session.

### Option B: Direct CLI (No Frontend) (Recommended for Developers)

For testing without the browser UI:

```bash
# Direct command
uv run python main.py run # Uses gemini by default (Will be good if a capable model is used, else switch to openrouter)

VISION_LLM_PROVIDER="router_name" uv run python main.py run # Recommended provider=openrouter with model `sonnet-3.5` (VISION_LLM_PROVIDER overrides default gemini with your provided router)

# Auto mode (recommended — auto-detects camera vs screen share)
uv run python main.py run --mode auto

# Camera-only mode
uv run python main.py run --mode camera

# Screen share only mode
uv run python main.py run --mode screen_share

# With a specific call ID
uv run python main.py run --mode auto --call-id my-room-1
```

### Option C: Webhook Server (Production)

```bash
uv run python main.py serve --host 127.0.0.1 --port 8000
```

Expose with ngrok for GetStream webhook integration:

```bash
ngrok http 8000
# Register the ngrok URL on the GetStream dashboard
```

---

## How It Works (Detailed Flow)

### Session Lifecycle

```
1. User opens browser → LobbyScreen
2. Enters name, clicks "Start Session"
3. Frontend requests JWT: GET /api/token?user_id=<name>
4. Frontend creates StreamVideoClient and joins call
5. Frontend sends: POST /api/start-agent { call_id, call_type }
6. token_server.py spawns: main.py run --call-id <id> --mode auto --no-demo
7. main.py loads .env, builds AssistantConfig, creates VisionLearningPipeline
8. Pipeline creates Agent with VLM + STT + TTS + processors
9. Agent joins the same Stream call → receives video/audio tracks
10. Agent speaks initial greeting via TTS
11. Proactive feedback loop starts (checks every 45s, backs off if idle)
```

### Frame Processing Pipeline

```
Video Track (camera or screen share)
    │
    ├─→ VideoLLM.watch_video_track()     # SDK auto-wires this for VideoLLM classes
    │   └─→ Frame buffer (fps × buffer_seconds frames)
    │       └─→ base64 JPEG encoding
    │           └─→ Sent with every LLM request as image_url content
    │
    ├─→ YOLO PoseProcessor (camera mode only)
    │   └─→ Pose keypoint extraction
    │       └─→ Overlaid on forwarded video frames
    │
    └─→ ScreenShareProcessor (screen_share mode only)
        └─→ Periodic captures + visual change detection
            └─→ ScreenContentEvent / ScreenChangeDetectedEvent
```

### Echo Suppression Flow

```
Agent speaks "Check line 23 for the null error"
    │
    ├─→ Deepgram TTS → audio output
    │
    ├─→ echo_guard.remember_assistant_text("Check line 23 for the null error")
    │
    └─→ Microphone picks up TTS audio
        └─→ Deepgram STT transcribes → "check line 23 for the null air"
            └─→ EchoAwareDeepgramSTT.should_ignore_transcript()
                └─→ SequenceMatcher similarity = 0.87 > threshold 0.55
                    └─→ SUPPRESSED (not forwarded to LLM)
```

### Auto Mode Track Switching

```
User clicks "Share Screen"
    │
    ├─→ Stream publishes SCREEN_SHARE track
    │       └─→ TrackAddedEvent(track_type=SCREEN_SHARE)
    │           └─→ pipeline._switch_runtime_mode("screen_share")
    │               └─→ LLM instructions updated to screen share prompts
    │
    └─→ SDK routes SCREEN_SHARE track to VLM (priority=1 > camera priority=0)

User clicks "Stop Sharing"
    │
    └─→ TrackRemovedEvent(track_type=SCREEN_SHARE)
        └─→ pipeline._switch_runtime_mode("camera")
            └─→ LLM instructions updated to camera prompts
```

---

## LLM Provider Guide

### OpenRouter (Recommended)

```dotenv
VISION_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=sk-or-v1-xxxxx
VISION_OPENROUTER_MODEL=anthropic/claude-3.5-sonnet
```

**Recommended vision models on OpenRouter:**

| Model | ID | Cost | Quality |
|-------|----|------|---------|
| **Claude 3.5 Sonnet** | `anthropic/claude-3.5-sonnet` | ~$3/M input | Best balance of quality + speed |
| Claude Sonnet 4 | `anthropic/claude-sonnet-4` | ~$3/M input | Latest, slightly more capable |
| GPT-4o | `openai/gpt-4o` | ~$2.50/M input | Good vision, fast |
| Gemini 2.5 Flash | `google/gemini-2.5-flash` | ~$0.15/M input | Cheapest, good for testing |

### Gemini (Direct)

```dotenv
VISION_LLM_PROVIDER=gemini
GEMINI_API_KEY=xxxxx
VISION_GEMINI_MODEL=gemini-2.0-flash
```

Free tier limits are low. `gemini-2.0-flash` or `gemini-3.0` are recommended but may exhaust quickly.

### NVIDIA

```dotenv
VISION_LLM_PROVIDER=nvidia
NVIDIA_API_KEY=xxxxx
VISION_NVIDIA_MODEL=meta/llama-3.2-90b-vision-instruct
```

> **Warning:** Not all NVIDIA models support vision. For example, `cosmos-reason2-8b` is text-only
> despite its name. Always use models explicitly ending in `-vision-instruct`.
> Despite all this keep the option of using Nvidia models as last resort.

---

## Troubleshooting & Known Issues

### Agent says random things unrelated to the screen

**Cause:** You're using a text-only LLM class (`openrouter.LLM`) instead of a VLM (`ChatCompletionsVLM`).
Text-only LLMs never receive video frames — the SDK only wires frames to `VideoLLM` instances.

**Fix:** Make sure `VISION_LLM_PROVIDER=openrouter` is set in `.env`. The pipeline uses
`openai.ChatCompletionsVLM` (a proper VideoLLM) with OpenRouter's base URL. Never use `openrouter.LLM`
directly — it extends `OpenAILLM`, not `VideoLLM`, so video tracks are not connected to it.

### Agent never stops speaking / echo feedback loop

**Cause:** The agent's TTS audio gets picked up by STT, creating a self-reinforcing loop. The
STT garbles the TTS output slightly ("npm" → "n p m"), so simple exact-match suppression fails.

**Already mitigated by these tuned defaults:**
- Echo guard similarity threshold = `0.55` (lowered from 0.85 to catch garbled echoes)
- Minimum words for echo check = `2` (catches short echoes too)
- Echo history window = `30s`
- Eager turn detection = `disabled` (prevents mid-sentence interrupts)
- Proactive feedback interval = `45s` with exponential back-off
- Prompts instruct the agent to stay silent unless asked or a real error is spotted

### Gemini 429 Rate Limit

**Cause:** Free-tier Gemini models have low daily limits (e.g., `gemini-3-flash-preview` = 20 req/day).

**Fix:** switch to OpenRouter (`VISION_LLM_PROVIDER=openrouter`) or pay.

### NVIDIA 404 Error on model

**Cause:** Some NVIDIA models are text-only despite their names (e.g., `cosmos-reason2-8b`).

**Fix:** Use a confirmed vision model: `meta/llama-3.2-11b-vision-instruct` or `meta/llama-3.2-90b-vision-instruct`.

### VP8/H264 decode warnings in logs

```
aiortc.codecs.vpx | Vp8Decoder() failed to decode, skipping package
```

These are harmless — occasional corrupted video packets over WebRTC. The pipeline continues with the next frame.

### Agent doesn't join the call

**Cause:** The token server spawns `main.py` but the call ID must match the one the user joined.

**Fix:** Check that the frontend sends the same `call_id` via `POST /start-agent` as the one used in `call.join()`.

---

## Environment Variable Reference

### Required Keys

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Google Gemini API key (required for SDK init even if using another provider) |
| `DEEPGRAM_API_KEY` | Deepgram STT/TTS API key |
| `STREAM_API_KEY` | GetStream Video API key |
| `STREAM_API_SECRET` | GetStream Video API secret |

### LLM Provider

| Variable | Default | Description |
|----------|---------|-------------|
| `VISION_LLM_PROVIDER` | `gemini` | `gemini`, `openrouter`, or `nvidia` |
| `OPENROUTER_API_KEY` | — | Required when provider is `openrouter` |
| `VISION_OPENROUTER_MODEL` | `anthropic/claude-3.7-sonnet` | OpenRouter model ID (must support vision) |
| `VISION_GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model ID |
| `NVIDIA_API_KEY` | — | Required when provider is `nvidia` |
| `VISION_NVIDIA_MODEL` | `meta/llama-3.2-11b-vision-instruct` | NVIDIA model ID (must support vision) |

### Assistant Behavior

| Variable | Default | Description |
|----------|---------|-------------|
| `VISION_ASSISTANT_MODE` | `auto` | `camera`, `screen_share`, or `auto` |
| `VISION_LOG_LEVEL` | `INFO` | Python log level |
| `VISION_NO_DEMO` | `false` | Disable demo mode |
| `VISION_ENABLE_PROACTIVE_FEEDBACK` | `true` | Enable periodic VLM feedback loop |
| `VISION_FEEDBACK_INTERVAL_SECONDS` | `45.0` | Base interval between proactive checks |

### Video Processing

| Variable | Default | Description |
|----------|---------|-------------|
| `VISION_GEMINI_VIDEO_FPS` | `1` | Frames/sec sent to VLM |
| `VISION_GEMINI_FRAME_BUFFER_SECONDS` | `10` | Seconds of frames buffered for VLM context |
| `VISION_NVIDIA_VIDEO_FPS` | `1` | NVIDIA VLM frames/sec |
| `VISION_NVIDIA_FRAME_BUFFER_SECONDS` | `1` | NVIDIA frame buffer (keep low to avoid confusion) |
| `VISION_SCREEN_SHARE_FPS` | `2.0` | Screen share capture rate |
| `VISION_SCREEN_SHARE_CHANGE_THRESHOLD` | `0.05` | Min pixel diff ratio to trigger change event |

### YOLO (Camera Mode)

| Variable | Default | Description |
|----------|---------|-------------|
| `VISION_YOLO_MODEL_PATH` | auto-detected | Path to `.pt` model file |
| `VISION_YOLO_CONFIDENCE` | `0.45` | Detection confidence threshold |
| `VISION_YOLO_IMAGE_SIZE` | `512` | Inference image size |
| `VISION_YOLO_DEVICE` | `cpu` | `cpu` or `cuda` |
| `VISION_YOLO_FPS` | `12` | Processing frame rate |
| `VISION_YOLO_MAX_WORKERS` | `4` | Worker threads |

### Voice I/O

| Variable | Default | Description |
|----------|---------|-------------|
| `VISION_DEEPGRAM_STT_MODEL` | `flux-general-en` | Deepgram STT model |
| `VISION_DEEPGRAM_TTS_MODEL` | `aura-2-thalia-en` | Deepgram TTS voice |
| `VISION_DEEPGRAM_EAGER_TURN_DETECTION` | `false` | **Disabled** to prevent mid-sentence interrupts |

### Echo Suppression

| Variable | Default | Description |
|----------|---------|-------------|
| `VISION_ECHO_GUARD_ENABLED` | `true` | Enable agent TTS echo suppression |
| `VISION_ECHO_GUARD_WINDOW_SECONDS` | `30.0` | History window for echo matching |
| `VISION_ECHO_GUARD_SIMILARITY_THRESHOLD` | `0.55` | Fuzzy-match threshold (lowered because STT garbles TTS output) |
| `VISION_ECHO_GUARD_MIN_WORDS` | `2` | Min transcript length for echo checks |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **Agent Framework** | [Vision Agents SDK](https://github.com/GetStream/Vision-Agents) by GetStream |
| **VLM (recommended)** | Claude 3.5 Sonnet via [OpenRouter](https://openrouter.ai/) |
| **VLM (alternatives)** | Gemini 2.0 Flash, NVIDIA Llama 3.2 Vision |
| **Pose Estimation** | YOLOv8 Nano Pose (`yolov8n-pose.pt`) |
| **Speech-to-Text** | Deepgram Flux General English |
| **Text-to-Speech** | Deepgram Aura 2 Thalia |
| **Video/Audio Transport** | GetStream Video + WebRTC (aiortc) |
| **Frontend** | React 18 + TypeScript + Vite 5 |
| **Frontend SDK** | @stream-io/video-react-sdk 1.6.0 |
| **Python** | 3.11, managed with `uv` |
| **Package Management** | `uv` (Python), `npm` (frontend) |

---

Built with [Vision Agents](https://visionagents.ai/).
