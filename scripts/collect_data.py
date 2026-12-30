#!/usr/bin/env python3
"""Collect labeled 64-square crops from your physical chessboard for optional CNN training."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Union

import chess
import cv2

from backend.board_vision import BoardVision
from backend.recognition import PIECE_CLASSES, SYMBOL_TO_CLASS


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture labeled 64-square crops from your board")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--calibration", default="data/calibrations.json", help="Calibrations JSON path")
    parser.add_argument("--camera-key", default=None, help="Camera key inside calibrations JSON")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="Current physical board FEN")
    parser.add_argument("--out", default="datasets/my_board", help="Output dataset directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    for cls_name in PIECE_CLASSES:
        (out_dir / cls_name).mkdir(parents=True, exist_ok=True)

    vision = BoardVision(args.calibration)
    key = args.camera_key or str(args.source)
    if not vision.activate_camera(key):
        raise SystemExit(f"No calibration found for camera '{key}' in {args.calibration}. Calibrate via the web UI first.")

    src: Union[int, str] = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera source: {src}")

    board = chess.Board(args.fen)
    saved = 0
    print("Keys: SPACE = save 64 labeled square crops | q = quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            warped = vision.warp_board(frame)
            overlay = vision.draw_overlay(warped)
            cv2.putText(overlay, f"Batches: {saved} | SPACE=save | q=quit", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("ChessCV collect_data", overlay)
            k = cv2.waitKey(20) & 0xFF
            if k == ord("q"):
                break
            if k == 32:
                squares = vision.split_squares(warped, inner_margin=0.06)
                stamp = int(time.time() * 1000)
                for sq_name, crop in squares.items():
                    piece = board.piece_at(chess.parse_square(sq_name))
                    cls_name = SYMBOL_TO_CLASS[piece.symbol()] if piece else "empty"
                    cv2.imwrite(str(out_dir / cls_name / f"{stamp}_{sq_name}.jpg"), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                saved += 1
                print(f"Saved batch #{saved} (64 crops) to {out_dir}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
