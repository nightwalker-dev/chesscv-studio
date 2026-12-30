"""Entrypoint for `python -m chesscv` and `chesscv` script."""

from __future__ import annotations

import argparse
import os
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ChessCV (FastAPI + WebSocket + Claymorphism UI)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--source", default=None, help="Initial camera source (index, video path, or 'mock')")
    parser.add_argument("--stockfish", default=None, help="Explicit path to Stockfish binary")
    args = parser.parse_args()

    if args.source is not None:
        os.environ["CHESSCV_CAMERA_SOURCE"] = str(args.source)
    if args.stockfish is not None:
        os.environ["STOCKFISH_PATH"] = str(args.stockfish)

    uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
