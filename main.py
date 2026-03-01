from __future__ import annotations

import argparse
import logging
import uuid
from typing import Optional

from dotenv import load_dotenv

from vision_learning_assistant import AssistantConfig, VisionLearningPipeline
from vision_learning_assistant.config import MODE_AUTO, MODE_CAMERA, MODE_SCREEN_SHARE, VALID_MODES

LOGGER = logging.getLogger(__name__)
DEFAULT_CALL_TYPE = "default"


def configure_logging(log_level: str) -> None:
    """Configure application logging."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _add_mode_argument(parser: argparse.ArgumentParser) -> None:
    """Add the --mode flag shared by both run and serve subcommands."""
    parser.add_argument(
        "--mode",
        choices=sorted(VALID_MODES),
        default=None,
        help=(
            f"Assistant mode: '{MODE_CAMERA}' for physical-task coaching, "
            f"'{MODE_SCREEN_SHARE}' for screen share analysis, "
            f"'{MODE_AUTO}' to auto-detect from track type (default). "
            "Defaults to VISION_ASSISTANT_MODE env var or 'auto'."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    NOTE: No config object needed here. All defaults that previously came
    from config (log_level, no_demo) are set to None and resolved AFTER
    the single AssistantConfig.from_env() call in main().
    """
    parser = argparse.ArgumentParser(description="Vision Learning Assistant")
    subparsers = parser.add_subparsers(dest="command")

    # --- run subcommand ---
    run_parser = subparsers.add_parser("run", help="Run a single agent session")
    _add_mode_argument(run_parser)
    run_parser.add_argument("--call-type", default=DEFAULT_CALL_TYPE)
    run_parser.add_argument("--call-id", default=None, help="Auto-generated if omitted.")
    # None here — resolved as: CLI value > config.log_level > "INFO"
    run_parser.add_argument("--log-level", default=None)
    run_parser.add_argument("--debug", action="store_true", default=False)
    # None here — resolved as: CLI flag > config.demo_mode
    run_parser.add_argument("--no-demo", action="store_true", default=False)
    run_parser.add_argument("--video-track-override", default=None)

    # --- serve subcommand ---
    serve_parser = subparsers.add_parser("serve", help="Run as HTTP webhook service")
    _add_mode_argument(serve_parser)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    # None here — resolved as: CLI value > config.log_level > "INFO"
    serve_parser.add_argument("--agents-log-level", default=None)
    serve_parser.add_argument("--http-log-level", default="INFO")
    serve_parser.add_argument("--debug", action="store_true", default=False)

    return parser


def run_command(
    pipeline: VisionLearningPipeline,
    call_type: str,
    call_id: Optional[str],
    debug: bool,
    no_demo: bool,
    video_track_override: Optional[str],
) -> None:
    """Execute a single agent session."""
    resolved_call_id = call_id or str(uuid.uuid4())
    LOGGER.info("Starting run: call_type=%s call_id=%s", call_type, resolved_call_id)
    runner = pipeline.create_runner()
    runner.run(
        call_type=call_type,
        call_id=resolved_call_id,
        debug=debug,
        no_demo=no_demo,
        video_track_override=video_track_override,
    )


def serve_command(
    pipeline: VisionLearningPipeline,
    host: str,
    port: int,
    http_log_level: str,
    debug: bool,
) -> None:
    """Start the HTTP webhook server."""
    LOGGER.info("Launching assistant in serve mode on %s:%s", host, port)
    runner = pipeline.create_runner()
    runner.serve(host=host, port=port, http_log_level=http_log_level, debug=debug)


def main() -> None:
    """Application entrypoint — single config build, no double initialisation."""
    load_dotenv()

    parser = build_parser()
    args = parser.parse_args()

    # ── 1. Single config build ──────────────────────────────────────────────
    # CLI --mode wins over VISION_ASSISTANT_MODE env var (handled inside from_env)
    mode_override: Optional[str] = getattr(args, "mode", None)
    config = AssistantConfig.from_env(mode_override=mode_override)

    # ── 2. Resolve log level: CLI flag > config from .env > hardcoded default ─
    # config.log_level already read AGENTS_LOG_LEVEL / LOG_LEVEL from .env
    if args.command == "run":
        log_level = args.log_level or config.log_level or "INFO"
        # --debug flag upgrades to DEBUG regardless of log_level
        resolved_level = "DEBUG" if args.debug else log_level
        configure_logging(resolved_level)

    elif args.command == "serve":
        agents_log_level = args.agents_log_level or config.log_level or "INFO"
        configure_logging(agents_log_level)

    else:
        # No subcommand — just show help, no logging setup needed
        parser.print_help()
        return

    # ── 3. Build pipeline with fully resolved config ───────────────────────
    LOGGER.info("Mode: %s | Log level: %s", config.assistant_mode, config.log_level)
    pipeline = VisionLearningPipeline(config)

    # ── 4. Dispatch to subcommand ──────────────────────────────────────────
    if args.command == "run":
        run_command(
            pipeline=pipeline,
            call_type=args.call_type,
            call_id=args.call_id,
            debug=args.debug,
            no_demo=args.no_demo,
            video_track_override=args.video_track_override,
        )
    elif args.command == "serve":
        serve_command(
            pipeline=pipeline,
            host=args.host,
            port=args.port,
            http_log_level=args.http_log_level,
            debug=args.debug,
        )


if __name__ == "__main__":
    main()