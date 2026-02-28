from __future__ import annotations

import argparse
import logging
from typing import Optional

from dotenv import load_dotenv

from vision_learning_assistant import AssistantConfig, VisionLearningPipeline

LOGGER = logging.getLogger(__name__)
DEFAULT_CALL_TYPE = "default"


def configure_logging(log_level: str) -> None:
    """Configure application logging."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def build_parser(config: AssistantConfig) -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    # uv run main.py --help => Vision Learning Assistant
    parser = argparse.ArgumentParser(
        description="Vision Learning Assistant",
    )

    # After parsing the command, args.command will be either "run" or "serve"
    subparsers = parser.add_subparsers(dest="command")

    # uv run main.py run
    run_parser = subparsers.add_parser("run", help="Run a single agent session")
    # uv run main.py run --call-type video
    run_parser.add_argument("--call-type", default=DEFAULT_CALL_TYPE)
    run_parser.add_argument(
        "--call-id",
        default=None,
        help="Call ID (auto-generated if omitted).",
    )
    # uv run main.py run --log-level debug (default is from config)
    run_parser.add_argument("--log-level", default=config.log_level)
    run_parser.add_argument("--debug", action="store_true")
    run_parser.add_argument("--no-demo", action="store_true", default=config.no_demo)
    run_parser.add_argument("--video-track-override", default=None)

    # like uvicorn main:main, fastapi run, flask run, etc.
    serve_parser = subparsers.add_parser("serve", help="Run as HTTP service")
    # uv run main.py serve --host 0.0.0.0
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--agents-log-level", default=config.log_level)
    serve_parser.add_argument("--http-log-level", default="INFO")
    serve_parser.add_argument("--debug", action="store_true")

    return parser


def run_command(
    pipeline: VisionLearningPipeline,
    call_type: str,
    call_id: Optional[str],
    log_level: str,
    debug: bool,
    no_demo: bool,
    video_track_override: Optional[str],
) -> None:
    """Execute one agent session in console mode."""
    LOGGER.info("Launching assistant in run mode")
    runner = pipeline.create_runner()
    runner.run(
        call_type=call_type,
        call_id=call_id,
        debug=debug,
        log_level=log_level,
        no_demo=no_demo,
        video_track_override=video_track_override,
    )


def serve_command(
    pipeline: VisionLearningPipeline,
    host: str,
    port: int,
    agents_log_level: str,
    http_log_level: str,
    debug: bool,
) -> None:
    """Execute assistant in HTTP serve mode."""
    LOGGER.info("Launching assistant in serve mode")
    runner = pipeline.create_runner()
    runner.serve(
        host=host,
        port=port,
        agents_log_level=agents_log_level,
        http_log_level=http_log_level,
        debug=debug,
    )


def main() -> None:
    """Application entrypoint."""
    load_dotenv()
    config = AssistantConfig.from_env()
    parser = build_parser(config)
    args = parser.parse_args()

    if args.command == "serve":
        configure_logging(args.agents_log_level)
    elif args.command == "run":
        # --debug controls SDK runtime behavior only and does not change Python logging level. Use --log-level DEBUG for verbose logs.
        level = "DEBUG" if args.debug else args.log_level
        configure_logging(level)
    else:
        configure_logging(config.log_level)

    pipeline = VisionLearningPipeline(config)

    if args.command == "serve":
        serve_command(
            pipeline=pipeline,
            host=args.host,
            port=args.port,
            agents_log_level=args.agents_log_level,
            http_log_level=args.http_log_level,
            debug=args.debug,
        )
        return

    if args.command == "run":
        run_command(
            pipeline=pipeline,
            call_type=args.call_type,
            call_id=args.call_id,
            log_level=args.log_level,
            debug=args.debug,
            no_demo=args.no_demo,
            video_track_override=args.video_track_override,
        )
        return

    run_command(
        pipeline=pipeline,
        call_type=DEFAULT_CALL_TYPE,
        call_id=None,
        log_level=config.log_level,
        debug=False,
        no_demo=config.no_demo,
        video_track_override=None,
    )


if __name__ == "__main__":
    main()
