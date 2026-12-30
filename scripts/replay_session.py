#!/usr/bin/env python3
"""Replay a recorded real-camera session and report correct, retake, and wrong-accepted counts.

Directory layout created by ChessCV's 'Save Regression Frame' button (or manual capture):
  datasets/recorded/<session_id>/
    calibration.json   # {"corners": [[x,y], [x,y], [x,y], [x,y]]}
    000_start.jpg + 000_start.json   # {"fen": "...", "move": null}
    001_e2e4.jpg  + 001_e2e4.json    # {"fen": "...", "move": "e2e4"}
    ...

Usage:
  .venv/bin/python scripts/replay_session.py datasets/recorded/<session_id>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import chess
import cv2
import numpy as np

from backend.chessvision import BoardGeometry, VisionConfig, VisionSession


def replay_directory(session_dir: Path, config: VisionConfig | None = None) -> Dict[str, Any]:
    """Replay all sorted (jpg, json) samples in `session_dir` and return metrics."""
    meta_files = sorted(p for p in session_dir.glob("*.json") if p.name != "calibration.json")
    if len(meta_files) < 2:
        raise ValueError(f"Need at least 2 recorded frames (bootstrap + 1 move) in {session_dir}")

    cal_path = session_dir / "calibration.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        corners = np.asarray(cal["corners"], dtype=np.float32)
    else:
        first_meta = json.loads(meta_files[0].read_text(encoding="utf-8"))
        if not first_meta.get("corners"):
            raise ValueError(f"Missing calibration.json or corners in {meta_files[0]}")
        corners = np.asarray(first_meta["corners"], dtype=np.float32)

    geom = BoardGeometry(corners)
    session = VisionSession(geom, config=config)

    # Frame 0: bootstrap
    m0 = json.loads(meta_files[0].read_text(encoding="utf-8"))
    img0 = cv2.imread(str(meta_files[0].with_suffix(".jpg")))
    if img0 is None:
        raise FileNotFoundError(f"Missing image for {meta_files[0]}")
    board = chess.Board(m0["fen"]) if m0.get("fen") else chess.Board()
    session.bootstrap(img0, board)

    correct = 0
    retake = 0
    wrong_accepted = 0
    details: List[Dict[str, Any]] = []

    for mf in meta_files[1:]:
        meta = json.loads(mf.read_text(encoding="utf-8"))
        img = cv2.imread(str(mf.with_suffix(".jpg")))
        if img is None:
            continue
        expected_uci = meta.get("move") or meta.get("last_move")
        if not expected_uci:
            continue
        expected_mv = chess.Move.from_uci(expected_uci)
        if expected_mv not in board.legal_moves:
            # Skip non-sequential frames or sync to recorded FEN if provided
            details.append({"file": mf.name, "expected": expected_uci, "outcome": "skipped_illegal_in_sequence"})
            continue

        res = session.infer(img, board)
        # Match promotion base squares since vision cannot distinguish Q/R/B/N promotion piece type
        matches = (
            res.status == "move"
            and res.move is not None
            and (
                res.move == expected_mv
                or (
                    res.needs_promotion
                    and res.move.from_square == expected_mv.from_square
                    and res.move.to_square == expected_mv.to_square
                )
            )
        )
        if matches:
            correct += 1
            outcome = "correct"
        elif res.status == "move":
            wrong_accepted += 1
            outcome = "wrong_accepted"
        else:
            retake += 1
            outcome = "retake"

        details.append({
            "file": mf.name,
            "expected": expected_uci,
            "detected": res.move.uci() if res.move else None,
            "status": res.status,
            "margin": round(float(res.margin), 2),
            "outcome": outcome,
        })

        # Advance ground-truth board and adapt session using the true move
        board.push(expected_mv)
        session.confirm(img, board)

    total = correct + retake + wrong_accepted
    return {
        "session": str(session_dir),
        "total_moves": total,
        "correct": correct,
        "retake": retake,
        "wrong_accepted": wrong_accepted,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay recorded real chessboard frames and report accuracy.")
    parser.add_argument("session_dir", type=Path, help="Path to recorded session directory")
    parser.add_argument("--json", action="store_true", help="Output raw JSON summary")
    args = parser.parse_args()

    summary = replay_directory(args.session_dir)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Session:        {summary['session']}")
        print(f"Total moves:    {summary['total_moves']}")
        print(f"Correct:        {summary['correct']}")
        print(f"Retake:         {summary['retake']}")
        print(f"Wrong-accepted: {summary['wrong_accepted']}")
        print(f"Accuracy:       {summary['accuracy']:.1%}")
        failures = [d for d in summary["details"] if d["outcome"] != "correct"]
        if failures:
            print("\nNon-correct frames:")
            for f in failures:
                print(f"  {f['file']}: expected={f['expected']} detected={f.get('detected')} status={f.get('status')} margin={f.get('margin')} ({f['outcome']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
