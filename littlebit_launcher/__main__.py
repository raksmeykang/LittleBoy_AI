"""Command line entry point: python -m littlebit_launcher <command>."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser

from . import APP_NAME, __version__
from .config import load_settings, save_settings, system_info


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="littleboy-ai",
        description=f"{APP_NAME} — one backend, any launcher, any client.",
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    sub = parser.add_subparsers(dest="command")
    parser.set_defaults(command="serve")

    serve = sub.add_parser("serve", help="Start the backend + web UI (default)")
    serve.add_argument("--host", default=None, help="Bind address (default: settings or 127.0.0.1)")
    serve.add_argument("--port", type=int, default=None, help="Port (default: settings or 8765)")
    serve.add_argument("--open", action="store_true", help="Open the web UI in your browser")
    serve.add_argument("--reload", action="store_true", help="Auto-reload (development only)")
    serve.add_argument("--no-browser", action="store_true", help="Never open a browser")

    sub.add_parser("check", help="Show system info and engine availability")

    config = sub.add_parser("config", help="Show or change settings")
    config.add_argument("--set", action="append", metavar="KEY=VALUE", default=[])
    config.add_argument("--json", action="store_true", help="Print settings as JSON")

    open_cmd = sub.add_parser("open", help="Open the running web UI in a browser")
    open_cmd.add_argument("--port", type=int, default=None)
    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn  # noqa: F401
        from .app import app  # noqa: F401
    except ImportError as exc:
        print(
            f"Missing dependency: {exc}.\nInstall the backend with:\n"
            "  python -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    settings = load_settings()
    host = args.host or settings.host
    port = args.port or settings.port
    should_open = args.open and not args.no_browser
    if should_open:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}/")).start()

    print(f"Starting {APP_NAME} at http://{host}:{port}/  (API docs: /docs)")
    import uvicorn

    uvicorn.run(
        "littlebit_launcher.app:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level="info",
    )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from . import comfyui as comfy
    from .engines import availability
    from .strata_control import notes as strata_notes, status as strata_status

    settings = load_settings()
    print(json.dumps({
        "system": system_info(),
        "settings": settings.to_dict(),
        "engines": availability(settings),
        "strata": strata_status(settings),
        "strata_notes": strata_notes(settings),
        "comfyui": comfy.status(settings),
    }, indent=2))
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    settings = load_settings()
    for assignment in args.set:
        if "=" not in assignment:
            print(f"Ignoring invalid setting: {assignment}", file=sys.stderr)
            continue
        key, value = assignment.split("=", 1)
        if not hasattr(settings, key):
            print(f"Unknown setting: {key}", file=sys.stderr)
            continue
        current = getattr(settings, key)
        if isinstance(current, bool):
            value = str(value).lower() in {"1", "true", "yes", "on"}
        elif isinstance(current, int):
            value = int(value)
        elif isinstance(current, float):
            value = float(value)
        setattr(settings, key, value)
    save_settings(settings)
    if args.json:
        print(json.dumps(settings.to_dict(), indent=2))
    else:
        for key, value in settings.to_dict().items():
            print(f"{key} = {value}")
    return 0


def cmd_open(args: argparse.Namespace) -> int:
    settings = load_settings()
    port = args.port or settings.port
    url = f"http://127.0.0.1:{port}/"
    print(f"Opening {url}")
    webbrowser.open(url)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers = {
        "serve": cmd_serve,
        "check": cmd_check,
        "config": cmd_config,
        "open": cmd_open,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
