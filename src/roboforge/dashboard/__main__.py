"""Entry point: .venv/bin/python -m roboforge.dashboard [--host H] [--port P]"""
from __future__ import annotations

import argparse

import uvicorn

from roboforge.dashboard.app import app


def main() -> None:
    ap = argparse.ArgumentParser(description="RoboTraceForge observation dashboard (read-only)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
