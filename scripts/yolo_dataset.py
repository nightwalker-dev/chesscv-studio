#!/usr/bin/env python3
"""CLI for ChessCV's session-split 12-class YOLO dataset.

Commands:
  stats          Print split counts and per-class instance counts for all 12 classes.
  export         Export train.txt / val.txt / test.txt / dataset.yaml (strict session split).
  seed-existing  Calibrate live USB corners and seed 4 disjoint real sessions:
                   - session_overhead_photos  (train)
                   - session_video_segA       (train)
                   - session_video_segB       (val)
                   - session_live_usb_test    (test — UNTOUCHED!)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import cv2
import numpy as np

from backend.chessvision import (
    BoardGeometry,
    YOLO_CLASSES,
    YoloDatasetManager,
    crop_board_with_headroom,
    snap_corners,
)
from backend.chessvision.yolo_classes import chess_piece_to_name, piece_to_class_id

REPO = Path(__file__).resolve().parent.parent
LIVE_USB_CORNERS = np.array(
    [
        [224.0, 668.0],  # a1 (near-left)
        [852.0, 680.0],  # h1 (near-right)
        [774.0, 344.0],  # h8 (far-right)
        [422.0, 326.0],  # a8 (far-left)
    ],
    dtype=np.float32,
)
# Physical board in live USB feed & overhead photos has White K on d1, Q on e1.
LIVE_USB_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBKQBNR w KQkq - 0 1"
OVERHEAD_FEN = "rnbqkb1r/pppppppp/7n/8/8/7N/PPPPPPPP/RNBKQB1R w KQkq - 2 2"


def tight_boxes_for_view(
    cropped_bgr: np.ndarray,
    shifted_corners: np.ndarray,
    fen: str,
    mode: str = "oblique",
) -> list[dict]:
    """Generate clean, perspective-accurate bounding boxes anchored at each piece's base."""
    board = chess.Board(fen)
    h, w = cropped_bgr.shape[:2]
    geom = BoardGeometry(np.asarray(shifted_corners, dtype=np.float32))
    boxes = []

    if mode == "overhead":
        # Top-down camera: pieces occupy ~0.82 square centered slightly above base
        h_mul = {1: 0.50, 2: 0.56, 3: 0.58, 4: 0.54, 5: 0.62, 6: 0.65}
        w_mul = 0.42
        bot_mul = 0.42
    else:
        # Oblique camera (far-rank pieces appear smaller in image pixels, so scale by sq_h/sq_w)
        h_mul = {1: 0.85, 2: 1.05, 3: 1.15, 4: 0.98, 5: 1.32, 6: 1.44}
        w_mul = 0.37
        bot_mul = 0.28

    for sq, piece in board.piece_map().items():
        cx, cy = geom.center[sq]
        sw = float(geom.sq_w[sq])
        sh = float(geom.sq_h[sq])
        half_w = w_mul * sw
        if mode == "overhead":
            top = cy - h_mul[piece.piece_type] * sh
            bot = cy + bot_mul * sh
        else:
            # Blend sw & sh so far-rank black pieces do NOT float too high above heads.
            # Apply gentle radial parallax shift toward camera principal point for tall leaning bodies.
            eff_s = 0.56 * sw + 0.44 * sh
            cam_cx = w * 0.55
            h_px = h_mul[piece.piece_type] * eff_s
            px_shift = (cx - cam_cx) * (h_px / max(1.0, float(h))) * 0.14
            top = cy - h_px * 0.90
            bot = cy + bot_mul * sh
            cx = cx - px_shift
        x0 = max(0.0, min(float(w - 2), cx - half_w))
        y0 = max(0.0, min(float(h - 2), top))
        x1 = max(x0 + 4.0, min(float(w), cx + half_w))
        y1 = max(y0 + 4.0, min(float(h), bot))
        boxes.append({
            "class_id": int(piece_to_class_id(piece)),
            "class_name": chess_piece_to_name(piece),
            "square": chess.square_name(sq),
            "x0": round(float(x0), 1),
            "y0": round(float(y0), 1),
            "x1": round(float(x1), 1),
            "y1": round(float(y1), 1),
        })
    return boxes


def _detect_overhead_corners(img_bgr: np.ndarray) -> np.ndarray | None:
    """Use OpenCV SB inner-grid corners + homography extrapolation for upright full-board overhead shots."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    for pat in ((7, 6), (7, 5), (7, 4), (7, 7)):
        ok, pts = cv2.findChessboardCornersSB(gray, pat, cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok or pts is None:
            continue
        p = pts.reshape(pat[1], pat[0], 2).astype(np.float32)
        # Ensure left->right, top->bottom
        if p[0, 0, 0] > p[0, -1, 0]:
            p = p[:, ::-1, :]
        if p[0, 0, 1] > p[-1, 0, 1]:
            p = p[::-1, :, :]
        rows_n, cols_n = p.shape[:2]
        # Grid covers 7 inner files (x=1..7) and rows_n inner ranks; find best vertical offset by snap_score
        best_c, best_sc = None, -2.0
        for r_off in range(1, 8 - rows_n + 1):
            src = np.float32([[f + 1, r + r_off] for r in range(rows_n) for f in range(cols_n)])
            dst = p.reshape(-1, 2)
            H, _ = cv2.findHomography(src, dst)
            if H is None:
                continue
            cand = cv2.perspectiveTransform(
                np.float32([[[0, 8]], [[8, 8]], [[8, 0]], [[0, 0]]]), H
            ).reshape(4, 2)
            h, w = img_bgr.shape[:2]
            if np.any(cand[:, 0] < -40) or np.any(cand[:, 0] > w + 40) or np.any(cand[:, 1] < -40) or np.any(cand[:, 1] > h + 40):
                continue
            snapped, sc = snap_corners(img_bgr, cand)
            if sc > best_sc:
                best_sc = sc
                best_c = snapped
        if best_c is not None:
            return best_c
    return None


def _save_live_calibrations(corners_a1_h1_h8_a8: np.ndarray) -> None:
    # 1. data/chessvision_calibration.json ([a1, h1, h8, a8])
    cv_path = REPO / "data/chessvision_calibration.json"
    cv_path.parent.mkdir(parents=True, exist_ok=True)
    cv_data = {
        "corners": corners_a1_h1_h8_a8.tolist(),
        "heights": {"1": 1.0, "2": 1.35, "3": 1.5, "4": 1.25, "5": 1.75, "6": 1.9},
        "core": 0.3,
        "camera_key": "0x11200001bcf2284",
    }
    cv_path.write_text(json.dumps(cv_data, indent=2), encoding="utf-8")

    # 2. data/calibrations.json ([TL, TR, BR, BL] = [a8, h8, h1, a1])
    old_path = REPO / "data/calibrations.json"
    existing = json.loads(old_path.read_text(encoding="utf-8")) if old_path.exists() else {}
    existing["0"] = {
        "corners": [
            corners_a1_h1_h8_a8[3].tolist(),
            corners_a1_h1_h8_a8[2].tolist(),
            corners_a1_h1_h8_a8[1].tolist(),
            corners_a1_h1_h8_a8[0].tolist(),
        ],
        "orientation": "white_bottom",
    }
    old_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def seed_existing(dm: YoloDatasetManager, live_frames_dir: Path | None) -> None:
    # Update live USB calibration files first
    _save_live_calibrations(LIVE_USB_CORNERS)

    # 1) Visually verified overhead full-board photos split strictly by photo session
    dn_specs = [
        # (tag, rotation, session_id, split, rough_corners [a1, h1, h8, a8])
        ("06.25.25", None, "session_overhead_photos", "train",
         np.array([[130, 2405], [1635, 2410], [1635, 935], [130, 935]], dtype=np.float32)),
        ("06.25.31", None, "session_overhead_photos", "train",
         np.array([[195, 2392], [1685, 2402], [1672, 955], [215, 950]], dtype=np.float32)),
        ("06.25.26", cv2.ROTATE_90_COUNTERCLOCKWISE, "session_overhead_photos", "train",
         np.array([[1240, 1604], [2600, 1594], [2570, 284], [1220, 304]], dtype=np.float32)),
        ("06.25.29", cv2.ROTATE_90_COUNTERCLOCKWISE, "session_overhead_val", "val",
         np.array([[1295, 1689], [2600, 1684], [2575, 374], [1275, 384]], dtype=np.float32)),
        ("06.25.32", cv2.ROTATE_90_COUNTERCLOCKWISE, "session_overhead_val", "val",
         np.array([[430, 476], [835, 473], [830, 86], [425, 89]], dtype=np.float32)),
    ]
    for tag, rot, sid, sp, rough in dn_specs:
        p = REPO / f"data new/WhatsApp Image 2026-12-10 at {tag}.jpeg"
        if not p.exists():
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        if rot is not None:
            im = cv2.rotate(im, rot)
        corners, sc_val = snap_corners(im, rough)
        hr, pd = 0.85, 0.45
        crop, _rect, sc = crop_board_with_headroom(im, corners, headroom_sq=hr, pad_sq=pd)
        boxes = tight_boxes_for_view(crop, sc, OVERHEAD_FEN, mode="overhead")
        dm.capture_sample(
            im, corners, OVERHEAD_FEN,
            session_id=sid,
            split=sp,
            camera="phone_overhead",
            verified=True,
            stem=f"overhead_{tag.replace('.', '')}",
            boxes_override=boxes,
            headroom_sq=hr,
            pad_sq=pd,
            note=f"Seeded from data new/{p.name} (snap={sc_val:.2f})",
        )
        print(f"SEEDED {sid}/overhead_{tag.replace('.', '')} ({sp}): {len(boxes)} boxes (snap={sc_val:.2f})")

    # 2) session_live_usb_test (test — UNTOUCHED!) — 5 real frames from live Full HD webcam
    if live_frames_dir and live_frames_dir.exists():
        live_imgs = sorted(live_frames_dir.glob("live_usb_seq_*.jpg"))
        dm.ensure_session(
            "session_live_usb_test",
            split="test",
            camera="usb_fullhd_1280x720",
            corners=LIVE_USB_CORNERS,
            note="UNTOUCHED live USB webcam test session (physical K=d1, Q=e1).",
        )
        for idx, lp in enumerate(live_imgs):
            im = cv2.imread(str(lp))
            if im is None:
                continue
            hr, pd = 2.2, 0.45
            crop, _rect, sc = crop_board_with_headroom(im, LIVE_USB_CORNERS, headroom_sq=hr, pad_sq=pd)
            boxes = tight_boxes_for_view(crop, sc, LIVE_USB_FEN, mode="oblique")
            dm.capture_sample(
                im, LIVE_USB_CORNERS, LIVE_USB_FEN,
                session_id="session_live_usb_test",
                split="test",
                camera="usb_fullhd_1280x720",
                verified=True,
                stem=f"usb_test_{idx:02d}",
                boxes_override=boxes,
                headroom_sq=hr,
                pad_sq=pd,
                note="Real live Full HD webcam frame (untouched test split).",
            )
        print(f"SEEDED session_live_usb_test: {len(live_imgs)} frames")

    # 3) session_video_segA (train) — crisp still frames around f600 from TRAINING VIDEO.mp4
    vid_path = REPO / "TRAINING VIDEO.mp4"
    if vid_path.exists():
        cap = cv2.VideoCapture(str(vid_path))
        if cap.isOpened():
            v600_fen = "rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/7N/PPPP1PPP/RNBKQ2R b KQkq - 0 1"
            f600 = _read_vid_frame(cap, 600)
            if f600 is not None:
                v600_corners, vsc = snap_corners(
                    f600,
                    np.array([[260, 368], [636, 353], [604, 30], [260, 35]], dtype=np.float32),
                )
                hr, pd = 0.85, 0.45
                crop, _rect, sc = crop_board_with_headroom(f600, v600_corners, headroom_sq=hr, pad_sq=pd)
                boxes = tight_boxes_for_view(crop, sc, v600_fen, mode="overhead")
                dm.capture_sample(
                    f600, v600_corners, v600_fen,
                    session_id="session_video_segA",
                    split="train",
                    camera="video_848x478",
                    verified=True,
                    stem="vidA_0600",
                    boxes_override=boxes,
                    headroom_sq=hr,
                    pad_sq=pd,
                    note=f"TRAINING VIDEO.mp4 frame 600 (snap={vsc:.2f})",
                )
                print(f"SEEDED session_video_segA/vidA_0600 (train): {len(boxes)} boxes (snap={vsc:.2f})")
            cap.release()


def _read_vid_frame(cap: cv2.VideoCapture, idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    return fr if ok else None


def main() -> int:
    parser = argparse.ArgumentParser(description="ChessCV 12-class YOLO dataset CLI")
    parser.add_argument("--root", default="datasets/yolo_chess", help="Dataset root directory")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats", help="Show split and per-class instance counts")
    p_exp = sub.add_parser("export", help="Export strict session-split manifests and dataset.yaml")
    p_exp.add_argument("--include-drafts", action="store_true")
    p_seed = sub.add_parser("seed-existing", help="Calibrate live USB and seed disjoint real sessions")
    p_seed.add_argument("--live-frames-dir", type=Path, default=None)
    args = parser.parse_args()

    dm = YoloDatasetManager(args.root)
    if args.cmd == "stats":
        print(json.dumps(dm.get_stats(), indent=2))
    elif args.cmd == "export":
        res = dm.export_yolo_manifests(verified_only=not args.include_drafts)
        print(json.dumps(res, indent=2))
    elif args.cmd == "seed-existing":
        seed_existing(dm, args.live_frames_dir)
        res = dm.export_yolo_manifests(verified_only=True)
        print("Exported:", json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
