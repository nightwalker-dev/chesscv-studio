"""Stage 2: find the chessboard in a raw camera frame from any angle (no manual clicking needed).

Strategy (first valid candidate wins, every candidate is verified by checkerboard periodicity):
  1. OpenCV's saddle-based ``findChessboardCornersSB`` on the inner 7x7 corner lattice, then on
     partially visible sub-lattices (pieces hide corners) with every board-offset hypothesis fitted
     by homography and ranked by how well the warped result alternates light/dark.
  2. Contour fallback: the largest convex 4-gon that looks like a checkerboard.
ArUco markers (IDs 0-3 at the corners) are supported as a deterministic alternative.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_PATTERN = (np.indices((8, 8)).sum(axis=0) % 2 * 2 - 1).astype(np.float32)
_RING = np.zeros((24, 24), dtype=bool)
_RING[:] = True
_RING[6:18, 6:18] = False  # keep only the tile border; piece bases sit in the centre


def order_corners(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Order 4 points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    return np.stack([pts[int(np.argmin(s))], pts[int(np.argmin(diff))], pts[int(np.argmax(s))], pts[int(np.argmax(diff))]]).astype(np.float32)


def detect_aruco_corners(frame: np.ndarray, corner_ids: Tuple[int, int, int, int] = (0, 1, 2, 3)) -> Optional[np.ndarray]:
    """Detect 4 ArUco markers (DICT_4X4_50, IDs TL/TR/BR/BL)."""
    aruco = getattr(cv2, "aruco", None)
    if aruco is None:
        return None
    try:
        det = aruco.ArucoDetector(aruco.getPredefinedDictionary(aruco.DICT_4X4_50), aruco.DetectorParameters())
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners_list, ids, _ = det.detectMarkers(gray)
        if ids is None:
            return None
        found: Dict[int, np.ndarray] = {int(i): c.reshape(4, 2).mean(axis=0) for c, i in zip(corners_list, ids.flatten()) if int(i) in corner_ids}
        if len(found) != 4:
            return None
        return np.stack([found[cid] for cid in corner_ids]).astype(np.float32)
    except Exception as exc:
        logger.debug("ArUco unavailable: %s", exc)
        return None


def checker_score(gray: np.ndarray, quad: np.ndarray, size: int = 192) -> float:
    """0..1: how strongly the warped quad alternates light/dark like a real 8x8 board.

    Uses the tile border ring of each cell (piece bases occupy the centre), so a board full of
    pieces still scores high while a table / wall / wrong-offset quad scores low.
    """
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    warped = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(quad.astype(np.float32), dst), (size, size)).astype(np.float32)
    cell = size // 8
    ring = cv2.resize(_RING.astype(np.uint8), (cell, cell), interpolation=cv2.INTER_NEAREST).astype(bool)
    means = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            means[r, c] = warped[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell][ring].mean()
    d = means - means.mean()
    corr = abs(float((d * _PATTERN).sum())) / (float(np.abs(d).sum()) + 1e-6)
    contrast = min(1.0, float(means.max() - means.min()) / 60.0)
    return corr * (0.6 + 0.4 * contrast)


def _quad_ok(quad: np.ndarray, w: int, h: int) -> bool:
    if not np.all(np.isfinite(quad)):
        return False
    q = order_corners(quad)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2).astype(np.float32)):
        return False
    area = cv2.contourArea(q)
    if area < 0.04 * w * h or area > 1.2 * w * h:
        return False
    edges = [float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4)]
    if min(edges) < 0.04 * min(w, h) or max(edges) / max(min(edges), 1e-3) > 7.0:
        return False
    mx, my = 0.04 * w, 0.04 * h
    return bool(np.all(q[:, 0] > -mx) and np.all(q[:, 0] < w + mx) and np.all(q[:, 1] > -my) and np.all(q[:, 1] < h + my))


def _outside_penalty(quad: np.ndarray, w: int, h: int) -> float:
    over = max(0.0, float(-quad[:, 0].min()), float(-quad[:, 1].min()), float(quad[:, 0].max() - w), float(quad[:, 1].max() - h))
    return min(0.5, over / (0.2 * min(w, h)))


_SIZES: List[Tuple[int, int]] = [(7, 7), (7, 6), (6, 7), (6, 6), (7, 5), (5, 7), (6, 5), (5, 6), (5, 5), (7, 4), (4, 7), (6, 4), (4, 6), (5, 4), (4, 5), (4, 4)]
_OUTER = np.array([[[0.0, 0.0]], [[8.0, 0.0]], [[8.0, 8.0]], [[0.0, 8.0]]], dtype=np.float32)


def _fit_sublattice(pts: np.ndarray, cols: int, rows: int, gray: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """Try every placement of a cols x rows inner-corner patch inside the 7x7 lattice."""
    h, w = gray.shape[:2]
    best: Optional[Tuple[np.ndarray, float]] = None
    orderings = [pts] if (cols == rows == 7) else [pts, pts[::-1]]
    for P in orderings:
        for dc in range(0, 7 - cols + 1):
            for dr in range(0, 7 - rows + 1):
                obj = np.array([[dc + 1 + i, dr + 1 + j] for j in range(rows) for i in range(cols)], dtype=np.float32)
                H, _ = cv2.findHomography(obj, P.astype(np.float32), 0)
                if H is None:
                    continue
                quad = cv2.perspectiveTransform(_OUTER, H).reshape(4, 2)
                if not _quad_ok(quad, w, h):
                    continue
                score = checker_score(gray, order_corners(quad)) - _outside_penalty(quad, w, h)
                if best is None or score > best[1]:
                    best = (order_corners(quad), score)
    return best


def _detect_sb(gray_full: np.ndarray, budget_sec: float = 2.5) -> Optional[Tuple[np.ndarray, float, str]]:
    import time

    h0, w0 = gray_full.shape[:2]
    scale = min(1.0, 720.0 / max(w0, h0))
    small = cv2.resize(gray_full, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray_full
    variants = [small, cv2.createCLAHE(2.5, (8, 8)).apply(small)]
    t0 = time.perf_counter()
    best: Optional[Tuple[np.ndarray, float, str]] = None
    for cols, rows in _SIZES:
        for img in variants:
            if time.perf_counter() - t0 > budget_sec:
                return best
            try:
                found, pts = cv2.findChessboardCornersSB(img, (cols, rows), cv2.CALIB_CB_NORMALIZE_IMAGE)
            except cv2.error:
                continue
            if not found or pts is None or len(pts) != cols * rows:
                continue
            pts = pts.reshape(-1, 2).astype(np.float32)
            fit = _fit_sublattice(pts, cols, rows, small)
            if fit is None:
                continue
            quad, score = fit
            tag = "sb_full" if (cols, rows) == (7, 7) else f"sb_{cols}x{rows}"
            if best is None or score > best[1]:
                best = (quad / scale, score, tag)
            if score >= 0.62:
                return best
    return best


def _detect_contour(gray: np.ndarray) -> Optional[Tuple[np.ndarray, float, str]]:
    h, w = gray.shape[:2]
    scale = min(1.0, 640.0 / max(w, h))
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
    blur = cv2.GaussianBlur(cv2.createCLAHE(2.0, (8, 8)).apply(small), (5, 5), 0)
    best: Optional[Tuple[np.ndarray, float, str]] = None
    for lo, hi in ((40, 110), (25, 80), (60, 160)):
        edges = cv2.dilate(cv2.Canny(blur, lo, hi), np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.03 * peri, True)
            if len(approx) != 4:
                continue
            quad = order_corners(approx.reshape(4, 2).astype(np.float32) / scale)
            if not _quad_ok(quad, w, h):
                continue
            score = checker_score(gray, quad) - _outside_penalty(quad, w, h)
            if best is None or score > best[1]:
                best = (quad, score, "contour")
    return best


def detect_board_corners(frame: np.ndarray, min_score: float = 0.34) -> Optional[Dict[str, object]]:
    """Locate the 8x8 board. Returns ``{corners, score, method}`` or ``None`` when no board is found."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    for finder in (_detect_sb, _detect_contour):
        res = finder(gray)
        if res is not None and res[1] >= min_score:
            quad, score, method = res
            return {"corners": order_corners(quad), "score": round(float(score), 3), "method": method}
    return None
