"""Python port of chesscv/web/snap.js: refine 4 rough corner clicks (a1, h1, h8, a8)
by maximising checkerboard contrast near the user's clicks, plus automatic corner ordering
and White-near / White-far orientation detection.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import chess
import cv2
import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .features import square_features
from .geometry import BoardGeometry

# Precomputed board-plane sample coordinates (256 points: 4 interior corners per square)
_SRC_QUAD = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
_SAMPLE_PTS = np.array(
    [
        [f + u, r + w]
        for r in range(8)
        for f in range(8)
        for u in (0.12, 0.88)
        for w in (0.12, 0.88)
    ],
    dtype=np.float32,
).reshape(-1, 1, 2)
_SAMPLE_SIGNS = np.array(
    [
        1.0 if ((f + r) % 2) else -1.0
        for r in range(8)
        for f in range(8)
        for _ in range(4)
    ],
    dtype=np.float32,
)
# Middle-4-ranks checkerboard points (ranks 2..5 are empty at game start, immune to 3D piece occlusion)
_MID_PTS = np.array(
    [
        [f + u, r + w]
        for r in range(2, 6)
        for f in range(8)
        for u in (0.14, 0.86)
        for w in (0.14, 0.86)
    ],
    dtype=np.float32,
).reshape(-1, 1, 2)
_MID_SIGNS = np.array(
    [
        1.0 if ((f + r) % 2) else -1.0
        for r in range(2, 6)
        for f in range(8)
        for _ in range(4)
    ],
    dtype=np.float32,
)


def _to_luma(img_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR frame to float32 luma matching snap.js weights (0.30 R + 0.59 G + 0.11 B)."""
    if img_bgr.ndim == 2:
        return img_bgr.astype(np.float32)
    return (
        0.11 * img_bgr[:, :, 0].astype(np.float32)
        + 0.59 * img_bgr[:, :, 1].astype(np.float32)
        + 0.30 * img_bgr[:, :, 2].astype(np.float32)
    )


def _quad_signed_area(pts: np.ndarray) -> float:
    """Shoelace signed area in image coords (y down). For [BL, BR, TR, TL], area < 0."""
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def order_corners_bl_br_tr_tl(corners: Sequence[Sequence[float]]) -> np.ndarray:
    """Order any 4 corner clicks into a non-self-intersecting quad [BL, BR, TR, TL]
    in image coordinates (BL = bottom-left, BR = bottom-right, TR = top-right, TL = top-left)."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # Cyclic order around centroid; in y-down image coords, increasing angle is clockwise:
    # ~(+3pi/4)=BL, ~(+pi/4)=BR, ~(-pi/4)=TR, ~(-3pi/4)=TL -> reverse gives [BL, BR, TR, TL]
    cyc = pts[np.argsort(angles)[::-1]]
    # Pick the two bottom-most points (largest y) to anchor BL and BR reliably even under tilt
    bot2_idx = np.argsort(cyc[:, 1])[-2:]
    bl_cand = bot2_idx[0] if cyc[bot2_idx[0], 0] < cyc[bot2_idx[1], 0] else bot2_idx[1]
    ordered = np.roll(cyc, -int(bl_cand), axis=0)
    # Verify second point is BR (not TL): if ordered[1] is above ordered[3], reverse direction
    if ordered[1, 1] < ordered[3, 1]:
        ordered = np.array([ordered[0], ordered[3], ordered[2], ordered[1]], dtype=np.float32)
    return ordered.astype(np.float32)


def ensure_consistent_quad_winding(corners: Sequence[Sequence[float]]) -> np.ndarray:
    """Ensure 4 corners have valid [a1, h1, h8, a8] winding (un-mirrors accidental BR->BL->TL->TR clicks)
    while preserving 180-degree [TR, TL, BL, BR] White-far calibrations."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    # Both [BL, BR, TR, TL] (White near) and [TR, TL, BL, BR] (White far) have negative signed area in y-down coords!
    # A horizontally mirrored click order [BR, BL, TL, TR] has POSITIVE signed area, or self-intersects.
    area = _quad_signed_area(pts)
    if area < -100.0:
        return pts
    return order_corners_bl_br_tr_tl(pts)


def snap_score(luma: np.ndarray, corners: np.ndarray, middle_only: bool = False) -> float:
    """Checkerboard contrast score in [-1, 1] for 4 corners [a1, h1, h8, a8]."""
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    H = cv2.getPerspectiveTransform(_SRC_QUAD, c)
    pts_src = _MID_PTS if middle_only else _SAMPLE_PTS
    signs_src = _MID_SIGNS if middle_only else _SAMPLE_SIGNS
    proj = cv2.perspectiveTransform(pts_src, H).reshape(-1, 2)
    xs = proj[:, 0].astype(np.int32)
    ys = proj[:, 1].astype(np.int32)
    h, w = luma.shape[:2]
    valid = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
    if not np.any(valid):
        return -1.0
    v = luma[ys[valid], xs[valid]]
    s = signs_src[valid]
    mid = float(v.mean())
    denom = float(len(signs_src))
    return float(np.sum(s * np.tanh((v - mid) / 25.0)) / denom)


def snap_corners(
    img_bgr: np.ndarray,
    corners: Sequence[Sequence[float]],
    config: VisionConfig | None = None,
    max_shift_override: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Coordinate-descent refinement of 4 rough corner clicks [a1, h1, h8, a8].

    Returns (refined_corners_4x2, checker_score).
    """
    cfg = config or DEFAULT_CONFIG
    luma = _to_luma(img_bgr)
    orig = ensure_consistent_quad_winding(corners)
    c = orig.copy()
    best = snap_score(luma, c)
    max_shift = float(max_shift_override if max_shift_override is not None else cfg.snap_max_shift_px)

    for step in cfg.snap_steps:
        for _ in range(cfg.snap_max_passes):
            moved = False
            for i in range(4):
                for k in range(2):
                    for delta in (step, -step):
                        old = float(c[i, k])
                        cand = old + delta
                        if abs(cand - float(orig[i, k])) > max_shift:
                            continue
                        c[i, k] = cand
                        sc = snap_score(luma, c)
                        if sc > best + 1e-4:
                            best = sc
                            moved = True
                        else:
                            c[i, k] = old
            if not moved:
                break
    return c, float(best)


def detect_white_side_orientation(
    img_bgr: np.ndarray,
    corners_bl_first: np.ndarray,
    board: Optional[chess.Board] = None,
) -> Tuple[np.ndarray, str]:
    """Given snapped [BL, BR, TR, TL] corners (where BL and TR are dark corner squares),
    determine whether White pieces (ranks 1-2) are on the NEAR side [BL, BR, TR, TL]
    or on the FAR side [TR, TL, BL, BR] by comparing LAB upper-luminance against `board`."""
    b = board if board is not None else chess.Board()
    # Count expected White (+1) vs Black (-1) balance on ranks 0..1 vs ranks 6..7
    rank01_balance = 0
    rank67_balance = 0
    for sq, p in b.piece_map().items():
        sgn = 1 if p.color == chess.WHITE else -1
        rk = chess.square_rank(sq)
        if rk <= 1:
            rank01_balance += sgn
        elif rk >= 6:
            rank67_balance += sgn

    c_bl = np.asarray(corners_bl_first, dtype=np.float32).reshape(4, 2)
    # Only auto-flip when ranks 1-2 have net White pieces and ranks 7-8 have net Black pieces
    if rank01_balance >= 4 and rank67_balance <= -4:
        geom = BoardGeometry(c_bl)
        X = square_features(img_bgr, geom)
        l_near = float(np.mean(X[0:16, 3]))
        l_far = float(np.mean(X[48:64, 3]))
        if l_far > l_near + 10.0:
            c_far = np.array([c_bl[2], c_bl[3], c_bl[0], c_bl[1]], dtype=np.float32)
            return c_far, "white_far"
    return c_bl, "white_near"


def normalize_and_snap_corners(
    img_bgr: np.ndarray,
    corners: Sequence[Sequence[float]],
    board: Optional[chess.Board] = None,
    config: VisionConfig | None = None,
) -> Tuple[np.ndarray, float, str]:
    """Accept 4 corner clicks in ANY order (even outer wooden frame clicks), snap to the inner 8x8
    checkerboard, and orient [a1, h1, h8, a8] to match where White & Black pieces sit on the board."""
    cfg = config or DEFAULT_CONFIG
    luma = _to_luma(img_bgr)
    base_bl = order_corners_bl_br_tr_tl(corners)

    # Test slight inward border shrinks in case user clicked the outer wooden frame instead of inner 8x8 lines
    best_c = base_bl
    best_sc = -2.0
    for shrink in (0.0, 0.32, 0.56):
        H = cv2.getPerspectiveTransform(_SRC_QUAD, base_bl)
        sub_src = np.float32([
            [shrink, shrink],
            [8.0 - shrink, shrink],
            [8.0 - shrink, 8.0 - shrink],
            [shrink, 8.0 - shrink],
        ]).reshape(-1, 1, 2)
        cand = cv2.perspectiveTransform(sub_src, H).reshape(4, 2)
        ref_c, _ = snap_corners(img_bgr, cand, config=cfg, max_shift_override=max(26.0, cfg.snap_max_shift_px))
        # Combine full-board and empty-middle-ranks checkerboard contrast
        comb = 0.55 * snap_score(luma, ref_c, middle_only=False) + 0.45 * snap_score(luma, ref_c, middle_only=True)
        if comb > best_sc:
            best_sc = comb
            best_c = ref_c

    oriented_c, orient = detect_white_side_orientation(img_bgr, best_c, board=board)
    final_sc = snap_score(luma, oriented_c, middle_only=False)
    return oriented_c, float(final_sc), orient
