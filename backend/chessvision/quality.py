"""Setup quality checks: near/far blur, clipped-pixel glare, hidden squares, and board drift."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import chess
import cv2
import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .geometry import BoardGeometry
from .inference import piece_dict


@dataclass
class QualityReport:
    ok: bool
    blur_near: float
    blur_far: float
    glare_fraction: float
    visible_squares: int
    hidden_squares: int
    drift_px: Optional[float] = None
    board_moved: bool = False
    suggest_aruco: bool = False
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _poly_mask(shape: tuple[int, int], poly: np.ndarray) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 255)
    return m


def _laplacian_var_in_poly(gray: np.ndarray, poly: np.ndarray) -> float:
    h, w = gray.shape[:2]
    x0 = max(0, int(np.floor(poly[:, 0].min())))
    y0 = max(0, int(np.floor(poly[:, 1].min())))
    x1 = min(w, int(np.ceil(poly[:, 0].max())))
    y1 = min(h, int(np.ceil(poly[:, 1].max())))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    crop = gray[y0:y1, x0:x1]
    mask = _poly_mask(crop.shape[:2], poly - np.array([x0, y0], dtype=np.float32)) > 0
    lap = cv2.Laplacian(crop, cv2.CV_64F)
    vals = lap[mask]
    return float(vals.var()) if vals.size > 16 else 0.0


def estimate_board_drift(
    ref_bgr: np.ndarray,
    cur_bgr: np.ndarray,
    geom: BoardGeometry,
) -> tuple[Optional[float], bool]:
    """Estimate camera/board shift in pixels using border ORB+RANSAC (fallback: ECC).

    Returns (drift_px or None, suggest_aruco).
    """
    h, w = ref_bgr.shape[:2]
    ref_g = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    cur_g = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)

    # Border ring mask: outside the playing grid (expands by ~1.2 squares) minus the inner playing grid
    outer_pts = geom.project([[-1.2, -1.2], [9.2, -1.2], [9.2, 9.2], [-1.2, 9.2]])
    inner_pts = geom.corners
    outer_m = _poly_mask((h, w), outer_pts)
    inner_m = _poly_mask((h, w), inner_pts)
    border_mask = cv2.subtract(outer_m, inner_m)

    orb = cv2.ORB_create(nfeatures=400)
    kp1, des1 = orb.detectAndCompute(ref_g, border_mask)
    kp2, des2 = orb.detectAndCompute(cur_g, border_mask)

    if des1 is not None and des2 is not None and len(kp1) >= 10 and len(kp2) >= 10:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:60]
        if len(matches) >= 8:
            src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            H_drift, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            if H_drift is not None and inliers is not None and int(inliers.sum()) >= 6:
                warped_corners = cv2.perspectiveTransform(geom.corners.reshape(-1, 1, 2), H_drift).reshape(-1, 2)
                drift = float(np.linalg.norm(warped_corners - geom.corners, axis=1).mean())
                return drift, False

    # Border lacked ORB keypoints -> try lightweight ECC translation on downscaled grayscale
    try:
        scale = 0.5
        r_s = cv2.resize(ref_g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        c_s = cv2.resize(cur_g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        m_s = cv2.resize(border_mask, (r_s.shape[1], r_s.shape[0]), interpolation=cv2.INTER_NEAREST)
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-3)
        cv2.findTransformECC(r_s, c_s, warp, cv2.MOTION_TRANSLATION, crit, inputMask=m_s)
        dx = float(warp[0, 2]) / scale
        dy = float(warp[1, 2]) / scale
        drift = float(np.hypot(dx, dy))
        return drift, True  # suggest ArUco since border lacks rich ORB texture
    except cv2.error:
        return None, True


def check_setup_quality(
    frame_bgr: np.ndarray,
    geom: BoardGeometry,
    board: chess.Board,
    ref_frame_bgr: Optional[np.ndarray] = None,
    config: VisionConfig | None = None,
) -> QualityReport:
    """Assess blur (near & far), glare (clipped pixels), hidden squares, and board movement."""
    cfg = config or DEFAULT_CONFIG
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    near_poly = geom.project([[0, 0], [8, 0], [8, 2.5], [0, 2.5]])
    far_poly = geom.project([[0, 5.5], [8, 5.5], [8, 8], [0, 8]])
    blur_near = _laplacian_var_in_poly(gray, near_poly)
    blur_far = _laplacian_var_in_poly(gray, far_poly)

    board_mask = _poly_mask((h, w), geom.corners) > 0
    board_px = frame_bgr[board_mask]
    if board_px.size > 0:
        clipped = np.any(board_px >= cfg.glare_pixel_value, axis=-1)
        glare_frac = float(clipped.mean())
    else:
        glare_frac = 0.0

    vis = geom.visibility(piece_dict(board))
    visible_squares = int((vis > cfg.visibility_seen_thr).sum())
    hidden_squares = 64 - visible_squares

    drift_px: Optional[float] = None
    board_moved = False
    suggest_aruco = False
    if ref_frame_bgr is not None and ref_frame_bgr.shape == frame_bgr.shape:
        drift_px, suggest_aruco = estimate_board_drift(ref_frame_bgr, frame_bgr, geom)
        if drift_px is not None and drift_px > cfg.board_drift_max_px:
            board_moved = True

    warnings: List[str] = []
    if blur_near < cfg.blur_laplacian_min:
        warnings.append(f"Near edge is blurry (sharpness {blur_near:.0f} < {cfg.blur_laplacian_min:.0f}) — focus camera or hold steady.")
    if blur_far < cfg.blur_laplacian_min:
        warnings.append(f"Far edge is blurry (sharpness {blur_far:.0f} < {cfg.blur_laplacian_min:.0f}) — raise camera or improve focus.")
    if glare_frac > cfg.glare_max_fraction:
        warnings.append(f"Glare detected ({glare_frac:.1%} clipped pixels) — soften overhead lighting or adjust camera angle.")
    if visible_squares < cfg.min_visible_squares:
        warnings.append(f"{hidden_squares} squares are hidden behind taller pieces — raise the camera and tilt it down.")
    if board_moved and drift_px is not None:
        warnings.append(f"Board or camera moved by ~{drift_px:.1f}px — re-align board or re-calibrate corners.")
    if suggest_aruco and board_moved:
        warnings.append("Board border lacks detail for automatic drift lock — consider placing 4 ArUco markers at the corners.")

    return QualityReport(
        ok=len(warnings) == 0,
        blur_near=round(blur_near, 1),
        blur_far=round(blur_far, 1),
        glare_fraction=round(glare_frac, 4),
        visible_squares=visible_squares,
        hidden_squares=hidden_squares,
        drift_px=round(drift_px, 2) if drift_px is not None else None,
        board_moved=board_moved,
        suggest_aruco=suggest_aruco,
        warnings=warnings,
    )
