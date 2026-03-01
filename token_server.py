"""Standalone token server for the Vision Learning Assistant frontend.

Run with:
    uv run python token_server.py

Listens on http://127.0.0.1:8001 and serves:
  GET /token?user_id=<id>  → {"token": "...", "api_key": "..."}
  GET /health              → {"status": "ok"}

This is intentionally a tiny stdlib-only server — no extra runtime deps.
The frontend fetches a short-lived Stream Video JWT from here so the
API secret never leaves the server.
"""
import json
import logging
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

import jwt
from dotenv import load_dotenv

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

# Required environment variables: use os.environ(will raise KeyError if missing)
STREAM_API_KEY: str = os.environ["STREAM_API_KEY"]
STREAM_API_SECRET: str = os.environ["STREAM_API_SECRET"]
TOKEN_TTL_SECONDS: int = 3600  # 1 hour
# Optional and defaults: use os.getenv with defaults. Doesn't crash if missing, just uses defaults.
PORT: int = int(os.getenv("TOKEN_SERVER_PORT", "8001"))
# Absolute path to the project root (same dir as this file)
_PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))

# Module level constant. Not something other modules should import.
_CORS_HEADERS: dict[str, str] = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
}

# Tracks the currently running agent subprocess (one at a time).
_agent_process: Optional[subprocess.Popen[bytes]] = None


def _generate_token(user_id: str) -> str:
    """Generate a Stream Video JWT for the given user ID.

    The payload mirrors what the official stream-video-python SDK produces:
    iss, sub, user_id, iat, exp.  The React client validates all of these.
    """
    now = int(time.time()) # Seconds in float since epoch.
    payload: dict[str, object] = {
        "user_id": user_id,
        "iss": "stream-video-python",
        "sub": f"user/{user_id}",
        "iat": now - 5,  # Small clock-skew buffer
        "exp": now + TOKEN_TTL_SECONDS,
    }
    return jwt.encode(payload, STREAM_API_SECRET, algorithm="HS256")


class _TokenHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the token server."""

    def log_message(self, fmt: str, *args: object) -> None:  # noqa: D102
        LOGGER.info(fmt, *args)

    def _send_json(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in _CORS_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:  # noqa: N802
        """Handle pre-flight CORS requests."""
        self.send_response(204)
        for key, value in _CORS_HEADERS.items():
            self.send_header(key, value)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        """Handle POST /start-agent and POST /stop-agent."""
        global _agent_process
        parsed = urlparse(self.path)

        # Read JSON body (optional — won't crash if empty)
        content_length = int(self.headers.get("Content-Length", 0))
        body: dict = {}
        if content_length > 0:
            try:
                body = json.loads(self.rfile.read(content_length))
            except json.JSONDecodeError:
                pass

        if parsed.path == "/start-agent":
            call_id: str = body.get("call_id", "vision-session-1")
            call_type: str = body.get("call_type", "default")

            # Kill previous agent if still running
            if _agent_process is not None and _agent_process.poll() is None:
                LOGGER.info("Stopping previous agent process (pid=%d)", _agent_process.pid)
                _agent_process.terminate()
                _agent_process.wait(timeout=5)

            LOGGER.info("Spawning agent for call %s/%s", call_type, call_id)
            _agent_process = subprocess.Popen(
                [
                    sys.executable,
                    os.path.join(_PROJECT_ROOT, "main.py"),
                    "run",
                    "--call-type", call_type,
                    "--call-id", call_id,
                    "--mode", "auto",
                    "--no-demo",
                ],
                cwd=_PROJECT_ROOT,
            )
            self._send_json(200, {"status": "started", "pid": _agent_process.pid, "call_id": call_id})

        elif parsed.path == "/stop-agent":
            if _agent_process is not None and _agent_process.poll() is None:
                LOGGER.info("Stopping agent process (pid=%d)", _agent_process.pid)
                _agent_process.terminate()
                try:
                    _agent_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _agent_process.kill()
                self._send_json(200, {"status": "stopped"})
            else:
                self._send_json(200, {"status": "not_running"})
            _agent_process = None

        else:
            self._send_json(404, {"error": "Not found"})

    def do_GET(self) -> None:  # noqa: N802
        """Handle GET /token and GET /health."""
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/token":
            user_id_list = params.get("user_id", [])
            if not user_id_list or not user_id_list[0].strip():
                self._send_json(400, {"error": "user_id query parameter is required"})
                return
            user_id = user_id_list[0].strip()
            token = _generate_token(user_id)
            LOGGER.info("Token issued for user_id=%s", user_id)
            self._send_json(200, {"token": token, "api_key": STREAM_API_KEY})

        elif parsed.path == "/health":
            self._send_json(200, {"status": "ok", "service": "vision-token-server"})

        else:
            self._send_json(404, {"error": "Not found"})


def main() -> None:
    """Start the token server."""
    server = HTTPServer(("127.0.0.1", PORT), _TokenHandler)
    LOGGER.info("Token server ready → http://127.0.0.1:%d", PORT)
    LOGGER.info("  GET  /token?user_id=<name>  → Stream JWT")
    LOGGER.info("  GET  /health                → status check")
    LOGGER.info("  POST /start-agent           → spawn main.py for a call")
    LOGGER.info("  POST /stop-agent            → kill running agent")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Shutting down token server")
        server.server_close()


if __name__ == "__main__":
    main()
