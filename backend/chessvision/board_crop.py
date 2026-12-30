"""Board-with-headroom cropping, FEN draft box generation, and base-point square mapping."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import cv2
import numpy as np

from .geometry import BoardGeometry
from .yolo_classes import chess_piece_to_name, piece_to_class_id


def compute_board_crop_rect(
    img_shape: Tuple[int, int],
    corners_a1_h1_h8_a8: np.ndarray,
    headroom_sq: float = 2.2,
    pad_sq: float = 0.45,
) -> Tuple[int, int, int, int]:
    """Compute an unwarped crop rectangle around the board with extra top headroom
    so tall back-rank Kings and Queens are never clipped."""
    h, w = img_shape[:2]
    c = np.asarray(corners_a1_h1_h8_a8, dtype=np.float32).reshape(4, 2)
    geom = BoardGeometry(c)
    far_sq_w = float(geom.sq_w[56:].mean()) if geom.sq_w.size == 64 else float(geom.sq_w.mean())
    near_sq_w = float(geom.sq_w[:8].mean()) if geom.sq_w.size == 64 else float(geom.sq_w.mean())

    x0 = int(np.floor(c[:, 0].min() - pad_sq * near_sq_w))
    x1 = int(np.ceil(c[:, 0].max() + pad_sq * near_sq_w))
    y0 = int(np.floor(c[:, 1].min() - headroom_sq * far_sq_w))
    y1 = int(np.ceil(c[:, 1].max() + pad_sq * near_sq_w))

    x0 = max(0, min(w - 2, x0))
    y0 = max(0, min(h - 2, y0))
    x1 = max(x0 + 2, min(w, x1))
    y1 = max(y0 + 2, min(h, y1))
    return x0, y0, x1, y1


def crop_board_with_headroom(
    img_bgr: np.ndarray,
    corners: Sequence[Sequence[float]],
    headroom_sq: float = 2.2,
    pad_sq: float = 0.45,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], np.ndarray]:
    """Return (cropped_bgr, (cx0, cy0, cx1, cy1), shifted_corners_in_crop)."""
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    x0, y0, x1, y1 = compute_board_crop_rect(img_bgr.shape[:2], c, headroom_sq=headroom_sq, pad_sq=pad_sq)
    crop = img_bgr[y0:y1, x0:x1].copy()
    shifted = c - np.array([x0, y0], dtype=np.float32)
    return crop, (x0, y0, x1, y1), shifted


def draft_boxes_from_fen(
    cropped_bgr: np.ndarray,
    shifted_corners: np.ndarray,
    fen: str,
) -> List[Dict[str, Any]]:
    """Generate draft 12-class bounding boxes in crop pixel coords from a known FEN.
    Empty boards ('8/8/8/8/8/8/8/8') produce []."""
    board = chess.Board(fen) if fen and fen.strip() else chess.Board()
    h, w = cropped_bgr.shape[:2]
    geom = BoardGeometry(np.asarray(shifted_corners, dtype=np.float32))
    boxes: List[Dict[str, Any]] = []
    for sq, piece in board.piece_map().items():
        x0, y0, x1, y1 = geom.silhouette(sq, piece.piece_type)
        x0 = max(0.0, min(float(w - 1), float(x0)))
        y0 = max(0.0, min(float(h - 1), float(y0)))
        x1 = max(x0 + 2.0, min(float(w), float(x1)))
        y1 = max(y0 + 2.0, min(float(h), float(y1)))
        cid = piece_to_class_id(piece)
        boxes.append({
            "class_id": cid,
            "class_name": chess_piece_to_name(piece),
            "square": chess.square_name(sq),
            "x0": round(x0, 1),
            "y0": round(y0, 1),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
        })
    return boxes


def boxes_to_yolo_lines(boxes: Sequence[Dict[str, Any]], img_w: int, img_h: int) -> List[str]:
    """Convert pixel-space boxes to normalized YOLO format: 'cls xc yc w h'."""
    iw, ih = max(1.0, float(img_w)), max(1.0, float(img_h))
    lines: List[str] = []
    for b in boxes:
        cid = int(b["class_id"])
        x0 = max(0.0, min(iw, float(b["x0"])))
        y0 = max(0.0, min(ih, float(b["y0"])))
        x1 = max(0.0, min(iw, float(b["x1"])))
        y1 = max(0.0, min(ih, float(b["y1"])))
        bw, bh = x1 - x0, y1 - y0
        if bw < 1.0 or bh < 1.0:
            continue
        xc = (x0 + x1) * 0.5 / iw
        yc = (y0 + y1) * 0.5 / ih
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw / iw:.6f} {bh / ih:.6f}")
    return lines


def yolo_lines_to_boxes(lines: Sequence[str], img_w: int, img_h: int) -> List[Dict[str, Any]]:
    from .yolo_classes import class_id_to_name

    iw, ih = float(img_w), float(img_h)
    out: List[Dict[str, Any]] = []
    for raw in lines:
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = [float(p) for p in parts[1:5]]
        x0 = (xc - bw * 0.5) * iw
        y0 = (yc - bh * 0.5) * ih
        x1 = (xc + bw * 0.5) * iw
        y1 = (yc + bh * 0.5) * ih
        out.append({
            "class_id": cid,
            "class_name": class_id_to_name(cid),
            "square": None,
            "x0": round(x0, 1),
            "y0": round(y0, 1),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
        })
    return out


def base_point_to_square(
    box_xyxy_crop: Sequence[float],
    crop_rect: Sequence[int],
    geom_full: BoardGeometry,
    base_inset: float = 0.18,
    border_margin_sq: float = 0.35,
) -> Tuple[Optional[int], Tuple[float, float]]:
    """Map a detected piece box to a chessboard square using the BOTTOM OF ITS BASE,
    not the box center (tall pieces lean backward into adjacent squares).

    Returns (python-chess square index or None, (base_x_full, base_y_full)).
    """
    cx0, cy0 = float(crop_rect[0]), float(crop_rect[1])
    fx0 = float(box_xyxy_crop[0]) + cx0
    fy0 = float(box_xyxy_crop[1]) + cy0
    fx1 = float(box_xyxy_crop[2]) + cx0
    fy1 = float(box_xyxy_crop[3]) + cy0
    bw = max(1.0, fx1 - fx0)
    bh = max(1.0, fy1 - fy0)

    bx = 0.5 * (fx0 + fx1)
    by = fy1 - min(base_inset * bw, 0.30 * bh)

    H_inv = np.linalg.inv(geom_full.H.astype(np.float64))
    pt = np.array([[[bx, by]]], dtype=np.float64)
    uv = cv2.perspectiveTransform(pt, H_inv).reshape(2)
    u, v = float(uv[0]), float(uv[1])

    if not (-border_margin_sq <= u <= 8.0 + border_margin_sq and -border_margin_sq <= v <= 8.0 + border_margin_sq):
        return None, (bx, by)

    f = int(np.clip(np.floor(u), 0, 7))
    r = int(np.clip(np.floor(v), 0, 7))
    return chess.square(f, r), (bx, by)
