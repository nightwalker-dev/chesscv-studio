"""Automatic zero-click 8x8 chessboard detection, continuous drift healing, and true physical color-side separation.

Combines:
1. Right-handed signed-parity inner sub-lattice search (`findChessboardCornersSB` + classic `findChessboardCorners`
   with `cornerSubPix`) across visible middle squares even when 32 pieces occlude ranks 1-2 and 7-8.
2. Outer-frame non-checkerboard boundary penalty (eliminates +/-1 and +/-2 rank offset errors).
3. Grid-free piece-base containment bonus (when YOLO piece detections are available in raw camera coords).
4. Sub-pixel checkerboard contrast refinement (`snap_corners`) and true physical White (cream) vs Black (brown)
   side identification (`Cream = White`, `Brown = Black`).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import cv2
import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .features import square_features
from .geometry import BoardGeometry
from .snap import _to_luma, order_corners_bl_br_tr_tl, snap_corners, snap_score

_OUTER_SRC = np.float32([[[0.0, 0.0]], [[8.0, 0.0]], [[8.0, 8.0]], [[0.0, 8.0]]])
_FULL_10_SRC = np.float32([[[-1.0, -1.0]], [[9.0, -1.0]], [[9.0, 9.0]], [[-1.0, 9.0]]])
_DST_256 = np.float32([[0.0, 0.0], [256.0, 0.0], [256.0, 256.0], [0.0, 256.0]])
_DST_320 = np.float32([[0.0, 0.0], [320.0, 0.0], [320.0, 320.0], [0.0, 320.0]])
_TILE_RING = np.ones((32, 32), dtype=bool)
_TILE_RING[8:24, 8:24] = False

_SUBLATTICE_SIZES: Tuple[Tuple[int, int], ...] = (
    (7, 7),
    (7, 5),
    (7, 4),
    (7, 3),
    (6, 4),
    (6, 3),
    (5, 4),
    (5, 3),
    (4, 4),
    (4, 3),
    (3, 3),
)


def _score_candidate_homography(
    gray0: np.ndarray,
    H: np.ndarray,
    quad: np.ndarray,
    gw: int,
    gh: int,
    raw_base_points: Optional[np.ndarray] = None,
    luma0: Optional[np.ndarray] = None,
) -> float:
    """Signed checkerboard parity score across all 8 ranks AND all 8 files, minus 4-side outer-border
    checkerboard penalty, plus internal edge sharpness (`snap_score`) and grid-free YOLO piece-base containment."""
    q10 = cv2.perspectiveTransform(_FULL_10_SRC, H).reshape(4, 2)
    w10 = cv2.warpPerspective(gray0, cv2.getPerspectiveTransform(q10, _DST_320), (320, 320)).astype(np.float32)

    tiles = w10.reshape(10, 32, 10, 32).transpose(0, 2, 1, 3)[:, :, _TILE_RING]
    means = tiles.mean(axis=2)
    inner = means[1:9, 1:9]

    rr, ff = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    parity = np.where(((ff + rr) % 2) == 1, 1.0, -1.0).astype(np.float32)

    rd = inner - inner.mean(axis=1, keepdims=True)
    rank_corrs = (rd * parity).sum(axis=1) / (np.abs(rd).sum(axis=1) + 12.0)

    fd = inner - inner.mean(axis=0, keepdims=True)
    file_corrs = (fd * parity).sum(axis=0) / (np.abs(fd).sum(axis=0) + 12.0)

    # All 4 outer border strips (r=-1, r=8, f=-1, f=8) must NOT match continuing checkerboard parity
    out_pen = 0.0
    for strip, par_1d in (
        (means[0, 1:9], np.where(((np.arange(8) - 1) % 2) == 1, 1.0, -1.0)),
        (means[9, 1:9], np.where(((np.arange(8) + 8) % 2) == 1, 1.0, -1.0)),
        (means[1:9, 0], np.where(((-1 + np.arange(8)) % 2) == 1, 1.0, -1.0)),
        (means[1:9, 9], np.where(((8 + np.arange(8)) % 2) == 1, 1.0, -1.0)),
    ):
        sd = strip - strip.mean()
        out_pen += max(0.0, float((sd * par_1d).sum()) / (float(np.abs(sd).sum()) + 12.0))

    mid_r = float(np.mean(rank_corrs[2:6]))
    end_r = float(0.25 * (rank_corrs[0] + rank_corrs[1] + rank_corrs[6] + rank_corrs[7]))
    mid_f = float(np.mean(file_corrs[1:7]))
    end_f = float(0.5 * (file_corrs[0] + file_corrs[7]))
    min_edge = float(min(rank_corrs[0], rank_corrs[7], file_corrs[0], file_corrs[7]))

    total = (
        0.25 * mid_r
        + 0.19 * end_r
        + 0.22 * mid_f
        + 0.18 * end_f
        + 0.16 * min_edge
        - 0.28 * out_pen
        + 0.015 * float(np.sqrt(gw * gh))
    )
    if luma0 is not None:
        total += 0.35 * float(snap_score(luma0, quad))

    # Grid-free piece-base containment bonus: detected piece bases should fall inside [0..8] x [0..8]
    if raw_base_points is not None and len(raw_base_points) >= 4:
        try:
            H_inv = np.linalg.inv(H.astype(np.float64))
            uv = cv2.perspectiveTransform(raw_base_points.reshape(-1, 1, 2).astype(np.float64), H_inv).reshape(-1, 2)
            inside = (uv[:, 0] >= -0.10) & (uv[:, 0] <= 8.10) & (uv[:, 1] >= -0.10) & (uv[:, 1] <= 8.10)
            total += 0.36 * float(np.mean(inside))
        except np.linalg.LinAlgError:
            pass

    return total


def _detect_from_piece_base_hull(
    img_bgr: np.ndarray,
    gray0: np.ndarray,
    luma0: np.ndarray,
    base_pts: np.ndarray,
    cfg: VisionConfig,
) -> Optional[Tuple[float, np.ndarray, str]]:
    """Fast (~60 ms) mid-game & populated-board 8x8 solver from grid-free YOLO piece base points.
    Outer piece bases lie on square centers [0.5..7.5] (or 1.5/6.5 if a corner rook moved), so a
    projective expansion followed by sub-pixel `snap_corners` locks all 64 squares even when scattered
    mid-game pieces block inner `findChessboardCorners` lattices."""
    if base_pts is None or len(base_pts) < 8:
        return None
    hull = cv2.convexHull(base_pts.astype(np.float32)).reshape(-1, 2)
    nh = len(hull)
    if nh < 4:
        return None
    best_area = -1.0
    base_q: Optional[np.ndarray] = None
    for i in range(nh):
        for j in range(i + 1, nh):
            for k in range(j + 1, nh):
                for m in range(k + 1, nh):
                    q = hull[[i, j, k, m]]
                    area = abs(float(cv2.contourArea(q)))
                    if area > best_area:
                        best_area = area
                        base_q = q
    if base_q is None or best_area < 4000.0:
        return None
    base_q = order_corners_bl_br_tr_tl(base_q)

    # Reconstruct missing empty corners (e.g. moved corner rook) by intersecting the 4 outer support lines of the piece-base cloud
    def _fit_support_line(p_a: np.ndarray, p_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        v = p_b - p_a
        L = float(np.linalg.norm(v)) + 1e-6
        n = np.array([-v[1] / L, v[0] / L], dtype=np.float32)
        inliers = base_pts[np.abs((base_pts - p_a) @ n) <= 22.0]
        if len(inliers) >= 3:
            vx, vy, x0, y0 = cv2.fitLine(inliers.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
            return np.array([x0, y0], dtype=np.float32), np.array([vx, vy], dtype=np.float32)
        return p_a, v / L

    def _intersect(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> np.ndarray:
        A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], dtype=np.float64)
        if abs(np.linalg.det(A)) < 1e-6:
            return 0.5 * (p1 + p2)
        t = float(np.linalg.solve(A, (p2 - p1).astype(np.float64))[0])
        return (p1 + t * d1).astype(np.float32)

    s_bot = _fit_support_line(base_q[0], base_q[1])
    s_rgt = _fit_support_line(base_q[1], base_q[2])
    s_top = _fit_support_line(base_q[2], base_q[3])
    s_lft = _fit_support_line(base_q[3], base_q[0])
    env_q = np.array(
        [
            _intersect(*s_lft, *s_bot),
            _intersect(*s_bot, *s_rgt),
            _intersect(*s_rgt, *s_top),
            _intersect(*s_top, *s_lft),
        ],
        dtype=np.float32,
    )

    best: Optional[Tuple[float, np.ndarray, str]] = None
    # Priority 1: 4-side support-line envelope at [0.5..7.5] x [0.5..7.5] (immune to a single moved corner piece)
    if cv2.isContourConvex(env_q.reshape(-1, 1, 2)):
        H_env = cv2.getPerspectiveTransform(
            np.float32([[0.5, 0.5], [7.5, 0.5], [7.5, 7.5], [0.5, 7.5]]), env_q
        )
        cand_env = cv2.perspectiveTransform(_OUTER_SRC, H_env).reshape(4, 2)
        if cv2.isContourConvex(cand_env.reshape(-1, 1, 2)):
            ref_env, sn_env = snap_corners(img_bgr, cand_env, config=cfg, max_shift_override=28.0)
            if sn_env >= 0.58:
                Hr_env = cv2.getPerspectiveTransform(_OUTER_SRC.reshape(4, 2), ref_env)
                sc_env = _score_candidate_homography(gray0, Hr_env, ref_env, 7, 7, base_pts, luma0=luma0)
                return (sc_env, ref_env, "piece_support_lines_8x8")

    # Priority 2: Fallback grid over symmetric rank/file offsets when an entire outer rank/file is empty
    for u_lo in (0.5, 1.5):
        for u_hi in (7.5, 6.5):
            for v_lo in (0.5, 1.5):
                for v_hi in (7.5, 6.5):
                    src_bases = np.float32([[u_lo, v_lo], [u_hi, v_lo], [u_hi, v_hi], [u_lo, v_hi]])
                    H_b = cv2.getPerspectiveTransform(src_bases, base_q)
                    cand_q = cv2.perspectiveTransform(_OUTER_SRC, H_b).reshape(4, 2)
                    if not cv2.isContourConvex(cand_q.reshape(-1, 1, 2)):
                        continue
                    ref_q, sn = snap_corners(img_bgr, cand_q, config=cfg, max_shift_override=28.0)
                    if sn < 0.42:
                        continue
                    Hr = cv2.getPerspectiveTransform(_OUTER_SRC.reshape(4, 2), ref_q)
                    sc = _score_candidate_homography(gray0, Hr, ref_q, 7, 7, base_pts, luma0=luma0)
                    tag = f"piece_hull_{u_lo:.1f}_{u_hi:.1f}_{v_lo:.1f}_{v_hi:.1f}"
                    if best is None or sc > best[0]:
                        best = (sc, ref_q, tag)
    return best


def detect_physical_team_sides(
    img_bgr: np.ndarray,
    corners_bl_first: np.ndarray,
    board: Optional[chess.Board] = None,
) -> Dict[str, Any]:
    """Identify which physical piece color (Cream=White vs Brown=Black) sits on the near vs far side.

    Returns:
      - `corners`: [a1, h1, h8, a8] strictly aligned to true White (a1..h1) and true Black (a8..h8)
      - `white_side`: 'near' or 'far'
      - `near_color`: 'white' or 'black'
      - `far_color`: 'black' or 'white'
      - `luma_near`: float
      - `luma_far`: float
    """
    b = board if board is not None else chess.Board()
    c_bl = order_corners_bl_br_tr_tl(corners_bl_first)
    geom_bl = BoardGeometry(c_bl)
    X = square_features(img_bgr, geom_bl)

    # Measure top-8 brightest/most-occupied squares on near 2 ranks vs far 2 ranks
    l_near = float(np.mean(X[0:16, 3]))
    l_far = float(np.mean(X[48:64, 3]))

    # Check expected color balance of `b` on ranks 0..1 vs 6..7
    r01_bal = sum((1 if p.color == chess.WHITE else -1) for sq, p in b.piece_map().items() if chess.square_rank(sq) <= 1)
    r67_bal = sum((1 if p.color == chess.WHITE else -1) for sq, p in b.piece_map().items() if chess.square_rank(sq) >= 6)

    if r01_bal >= 4 and r67_bal <= -4 and (l_far > l_near + 8.0):
        c_true = np.array([c_bl[2], c_bl[3], c_bl[0], c_bl[1]], dtype=np.float32)
        return {
            "corners": c_true,
            "white_side": "far",
            "near_color": "black",
            "far_color": "white",
            "luma_near": round(l_near, 1),
            "luma_far": round(l_far, 1),
        }
    return {
        "corners": c_bl,
        "white_side": "near",
        "near_color": "white",
        "far_color": "black",
        "luma_near": round(l_near, 1),
        "luma_far": round(l_far, 1),
    }


def auto_detect_board_geometry(
    img_bgr: np.ndarray,
    board: Optional[chess.Board] = None,
    raw_base_points: Optional[Sequence[Sequence[float]]] = None,
    config: Optional[VisionConfig] = None,
    budget_sec: float = 2.2,
) -> Optional[Dict[str, Any]]:
    """Zero-click automatic 8x8 chessboard detection from any oblique or overhead camera angle."""
    cfg = config or DEFAULT_CONFIG
    gray0 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    luma0 = _to_luma(img_bgr)
    h0, w0 = gray0.shape[:2]
    base_pts_arr = (
        np.asarray(raw_base_points, dtype=np.float32).reshape(-1, 2)
        if raw_base_points is not None and len(raw_base_points) > 0
        else None
    )

    t0 = time.perf_counter()
    best: Optional[Tuple[float, np.ndarray, str]] = None

    # Fast Path A (~60 ms): Projective piece-base hull -> sub-pixel snap_corners (works mid-game even when scattered pieces block inner lattices)
    if base_pts_arr is not None and len(base_pts_arr) >= 8:
        best = _detect_from_piece_base_hull(img_bgr, gray0, luma0, base_pts_arr, cfg)
        if best is not None and best[0] >= 1.12:
            raw_score, refined_bl, method = best
            snap_sc = snap_score(luma0, refined_bl)
            side_info = detect_physical_team_sides(img_bgr, refined_bl, board=board)
            return {
                "ok": True,
                "corners": side_info["corners"],
                "corners_bl_first": refined_bl,
                "score": round(float(raw_score), 4),
                "snap_score": round(float(snap_sc), 4),
                "method": method,
                **side_info,
            }

    max_dim = float(max(h0, w0))
    s_fast = min(1.0, 860.0 / max_dim)
    s_med = min(1.0, 1280.0 / max_dim)
    scales = (s_fast, s_med) if abs(s_med - s_fast) > 0.08 else (s_fast, s_fast * 0.72)

    for scale in scales:
        if time.perf_counter() - t0 > budget_sec:
            break
        g_sc = (
            gray0
            if abs(scale - 1.0) < 1e-3
            else cv2.resize(gray0, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
        )
        clahe_sc = cv2.createCLAHE(2.2, (8, 8)).apply(g_sc)
        for cols, rows in _SUBLATTICE_SIZES:
            if time.perf_counter() - t0 > budget_sec:
                break
            if best is not None and best[0] > 0.88 and cols * rows < 16:
                break
            patterns = ((cols, rows), (rows, cols)) if cols != rows else ((cols, rows),)
            for variant in (g_sc, clahe_sc):
                for c_n, r_n in patterns:
                    for fn in ("sb", "classic"):
                        if time.perf_counter() - t0 > budget_sec:
                            break
                        try:
                            if fn == "sb":
                                ok, pts = cv2.findChessboardCornersSB(
                                    variant,
                                    (c_n, r_n),
                                    cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE,
                                )
                            else:
                                ok, pts = cv2.findChessboardCorners(
                                    variant,
                                    (c_n, r_n),
                                    cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
                                )
                                if ok and pts is not None:
                                    pts = cv2.cornerSubPix(
                                        variant,
                                        pts,
                                        (5, 5),
                                        (-1, -1),
                                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.01),
                                    )
                        except cv2.error:
                            continue
                        if not ok or pts is None or len(pts) != c_n * r_n:
                            continue

                        P0 = (pts.reshape(r_n, c_n, 2).astype(np.float32)) / scale
                        v_x = P0[0, -1] - P0[0, 0]
                        v_y = P0[-1, 0] - P0[0, 0]
                        cross = float(v_x[0] * v_y[1] - v_x[1] * v_y[0])
                        base_G = P0 if cross < 0.0 else P0[::-1, :]

                        for k in range(4):
                            G = np.rot90(base_G, k)
                            gh, gw = G.shape[:2]
                            vx = G[0, -1] - G[0, 0]
                            vy = G[-1, 0] - G[0, 0]
                            # Horizontal axis points right; rank axis points up in image
                            if vx[0] <= 0.65 * abs(vx[1]) or vy[1] >= -8.0:
                                continue
                            for dc in range(0, 7 - gw + 1):
                                for dr in range(0, 7 - gh + 1):
                                    obj = np.array(
                                        [[dc + 1 + ix, dr + 1 + iy] for iy in range(gh) for ix in range(gw)],
                                        dtype=np.float32,
                                    )
                                    H, _ = cv2.findHomography(obj, G.reshape(-1, 2), 0)
                                    if H is None:
                                        continue
                                    quad = cv2.perspectiveTransform(_OUTER_SRC, H).reshape(4, 2)
                                    if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
                                        continue
                                    if np.any(quad[:, 0] < -0.15 * w0) or np.any(quad[:, 0] > 1.15 * w0):
                                        continue
                                    if np.any(quad[:, 1] < -0.15 * h0) or np.any(quad[:, 1] > 1.15 * h0):
                                        continue
                                    sc = _score_candidate_homography(gray0, H, quad, gw, gh, base_pts_arr, luma0=luma0)
                                    if best is None or sc > best[0]:
                                        best = (sc, quad, f"{fn}_{gw}x{gh}_dc{dc}_dr{dr}")

    if best is None or best[0] < 0.32:
        return None

    raw_score, quad_bl, method = best
    refined_bl, snap_sc = snap_corners(img_bgr, quad_bl, config=cfg, max_shift_override=16.0)
    side_info = detect_physical_team_sides(img_bgr, refined_bl, board=board)
    return {
        "ok": True,
        "corners": side_info["corners"],
        "corners_bl_first": refined_bl,
        "score": round(float(raw_score), 4),
        "snap_score": round(float(snap_sc), 4),
        "method": method,
        **side_info,
    }


def heal_geometry_drift(
    img_bgr: np.ndarray,
    geom: BoardGeometry,
    baseline_snap_score: Optional[float] = None,
    config: Optional[VisionConfig] = None,
) -> Tuple[BoardGeometry, bool, float]:
    """Check if the camera or board shifted slightly and self-heal corners via sub-pixel snap.

    Returns (updated_or_original_geom, did_heal, current_snap_score).
    """
    cfg = config or DEFAULT_CONFIG
    luma = _to_luma(img_bgr)
    cur_sc = snap_score(luma, geom.corners)
    need_snap = (cur_sc < 0.38) or (baseline_snap_score is not None and cur_sc < baseline_snap_score - 0.12)
    if not need_snap:
        return geom, False, float(cur_sc)

    refined, new_sc = snap_corners(img_bgr, geom.corners, config=cfg, max_shift_override=26.0)
    shift_px = float(np.linalg.norm(refined - geom.corners, axis=1).mean())
    if new_sc > cur_sc + 0.06 and 1.5 <= shift_px <= 32.0:
        return BoardGeometry(refined, heights=dict(geom.heights), core=geom.core), True, float(new_sc)
    return geom, False, float(cur_sc)
