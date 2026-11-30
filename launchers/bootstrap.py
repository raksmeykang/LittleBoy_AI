"""Shared bootstrap used by every platform launcher.

Creates/uses .venv next to the project root, installs the backend requirements,
and prints the interpreter path on stdout so shell launchers can exec it.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default=os.environ.get("LITTLEBIT_ENGINE", "auto"))
    parser.add_argument("--no-install", action="store_true")
    args = parser.parse_args()

    venv = ROOT / ".venv"
    python = venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"
    if not python.exists():
        print(f"Creating virtual environment at {venv}", file=sys.stderr, flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, stdout=sys.stderr)
        if not python.exists():  # pragma: no cover
            print("Could not create a virtual environment.", file=sys.stderr)
            return 1

    if not args.no_install:
        print("Installing backend requirements…", file=sys.stderr, flush=True)
        subprocess.run(
            [str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
            check=True,
            stdout=sys.stderr,
        )
        extra = {
            "llama_cpp": "requirements-llama.txt",
            "mlx": "requirements-mlx.txt",
        }.get(args.engine)
        if extra:
            print(f"Installing optional engine: {args.engine}", file=sys.stderr, flush=True)
            subprocess.run(
                [str(python), "-m", "pip", "install", "-r", str(ROOT / extra)],
                check=False,
                stdout=sys.stderr,
            )

    # Sole stdout line consumed by launcher scripts.
    print(str(python))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
