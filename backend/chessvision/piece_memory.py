"""Persistent Per-Piece Size/Shape Biometric Memory & Adaptive Empty-Square Color Distinction.

Provides two coupled, continuously self-improving memory systems that layer non-destructively
on top of `SquareModel`, `BodyTracker`, and `YoloPieceDetector`:

1. `PieceBiometricMemory`:
   - Extracts a 16-D perspective-normalized size, shape & chromatic signature for each piece in
     the original unwarped image:
       * Relative size: `rel_height = box_h / local_sq_w`, `rel_width = box_w / local_sq_w`,
         `aspect_ratio = box_h / box_w`
       * Shape silhouette profile: 8 horizontal foreground-width slices from crown apex (`z=1.0`)
         to base (`z=0.0`) computed against local background chromaticity/gradient
       * Crown asymmetry (`left_Right_asym`, high for carved Knights/horses vs symmetric turned pieces)
         & top-flare ratio (`crown_w / neck_w`, high for Rook/Queen vs Bishop/Pawn)
       * Illumination-normalized LAB body median (`L/gain, a, b`)
   - Remembers both **individual physical pieces** by `PieceRegistry` ID (`wK1`, `bN1`, `wP4`, ...)
     as they move around the board AND **12-class shape prototypes** (`white_pawn .. black_king`),
     persisting learned prototypes to `data/piece_shape_memory.json`.

2. `EmptySquareColorMemory`:
   - Learns individual per-square empty wood/ebony baselines `(64, 7)` as squares start empty or
     become vacated during play, plus spatial bilinear interpolation across same-parity empty
     squares to cancel uneven left-to-right desk shadows/glare.
   - Measures flat-tile consistency (inner core vs outer tile-ring color delta + interior edge
     flatness) so empty blocks are reliably separated from cream-on-light and brown-on-dark pieces.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import cv2
import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .features import D, square_features
from .geometry import BoardGeometry
from .model import BLACK, EMPTY, WHITE, is_dark
from .piece_tracker import PieceRegistry
from .yolo_classes import (
    CLASS_TO_ID,
    NUM_CLASSES,
    SHORT_LABEL,
    YOLO_CLASSES,
    chess_piece_to_name,
    class_id_to_name,
    piece_to_class_id,
)

SHAPE_DIM = 16
# Prior relative heights (h / local_sq_width) by chess.PieceType (1=PAWN..6=KING)
_PRIOR_REL_HEIGHT = {
    chess.PAWN: 1.04,
    chess.ROOK: 1.24,
    chess.KNIGHT: 1.40,
    chess.BISHOP: 1.54,
    chess.QUEEN: 1.76,
    chess.KING: 1.92,
}


def _local_square_width_px(geom: BoardGeometry, sq: int) -> float:
    q = geom.quad[sq]  # (4, 2)
    w_bot = float(np.linalg.norm(q[1] - q[0]))
    w_top = float(np.linalg.norm(q[2] - q[3]))
    return max(10.0, 0.5 * (w_bot + w_top))


def extract_piece_size_shape_signature(
    img_bgr: np.ndarray,
    geom: BoardGeometry,
    sq: int,
    piece_type: int,
    box_override: Optional[List[float]] = None,
    gain: float = 1.0,
) -> Optional[np.ndarray]:
    """Extract a 16-D perspective-normalized size + 8-band silhouette width + asymmetry + LAB vector.

    Indices:
      0: rel_height  (piece_h / local_sq_width)
      1: rel_width   (piece_w / local_sq_width)
      2: aspect      (piece_h / piece_w)
      3..10: 8-band normalized foreground width profile (top crown -> bottom base, in [0, 1])
      11: crown_flare (band[1] / max(band[3], 0.15) — distinguishes Rook/Queen crown from tapered Bishop/Pawn)
      12: lr_asymmetry (mean |left_extent - right_extent| — distinguishes carved Knight/horse head!)
      13..15: gain-normalized piece core LAB (L / (100*gain), (a-128)/50, (b-128)/50)
    """
    h_img, w_img = img_bgr.shape[:2]
    if box_override is not None and len(box_override) == 4:
        x0, y0, x1, y1 = [float(v) for v in box_override]
    else:
        sx0, sy0, sx1, sy1 = geom.silhouette(sq, piece_type)
        x0, y0, x1, y1 = float(sx0), float(sy0), float(sx1), float(sy1)

    ix0 = max(0, int(np.floor(x0)))
    iy0 = max(0, int(np.floor(y0)))
    ix1 = min(w_img, int(np.ceil(x1)))
    iy1 = min(h_img, int(np.ceil(y1)))
    pw = ix1 - ix0
    ph = iy1 - iy0
    if pw < 6 or ph < 10:
        return None

    sq_w = _local_square_width_px(geom, sq)
    rel_h = float(np.clip((y1 - y0) / sq_w, 0.45, 3.20))
    rel_w = float(np.clip((x1 - x0) / sq_w, 0.25, 1.80))
    aspect = float(np.clip((y1 - y0) / max(6.0, x1 - x0), 0.60, 3.60))

    crop = img_bgr[iy0:iy1, ix0:ix1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Estimate background border colour from leftmost & rightmost 12% columns of the upper 70%
    edge_w = max(1, int(round(0.12 * pw)))
    top_h = max(2, int(round(0.75 * ph)))
    bg_pixels = np.concatenate(
        [lab[:top_h, :edge_w, :].reshape(-1, 3), lab[:top_h, pw - edge_w :, :].reshape(-1, 3)],
        axis=0,
    )
    bg_med = np.median(bg_pixels, axis=0)

    # Foreground probability mask combining LAB distance from background + horizontal Sobel edge envelope
    color_dist = np.linalg.norm(lab - bg_med.reshape(1, 1, 3), axis=2)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    thr_c = max(12.0, float(np.percentile(color_dist, 42)))
    fg = ((color_dist >= thr_c) | (gx >= max(18.0, float(np.percentile(gx, 72))))).astype(np.float32)

    bands = np.zeros(8, dtype=np.float32)
    asym_vals: List[float] = []
    mid_x = 0.5 * pw
    for b_idx in range(8):
        r0 = int(round(b_idx * ph / 8.0))
        r1 = max(r0 + 1, int(round((b_idx + 1) * ph / 8.0)))
        strip = fg[r0:r1, :]
        col_act = strip.mean(axis=0) > 0.35
        xs = np.where(col_act)[0]
        if xs.size >= 2:
            span = float(xs[-1] - xs[0] + 1) / float(pw)
            bands[b_idx] = float(np.clip(span, 0.05, 1.0))
            left_ext = max(0.0, mid_x - float(xs[0])) / max(1.0, mid_x)
            right_ext = max(0.0, float(xs[-1]) - mid_x) / max(1.0, mid_x)
            if b_idx <= 5:  # Upper body / head asymmetry (horse snout vs lathe-turned pieces)
                asym_vals.append(abs(left_ext - right_ext))
        else:
            bands[b_idx] = 0.35

    crown_flare = float(np.clip(bands[1] / max(0.18, float(bands[3])), 0.35, 2.50))
    lr_asym = float(np.clip(np.mean(asym_vals) if asym_vals else 0.0, 0.0, 1.0))

    # Central trunk LAB (inner 44% width, middle 55% height) avoids background bleed
    cx0 = max(0, int(round(0.28 * pw)))
    cx1 = min(pw, max(cx0 + 1, int(round(0.72 * pw))))
    cy0 = max(0, int(round(0.22 * ph)))
    cy1 = min(ph, max(cy0 + 1, int(round(0.82 * ph))))
    core_lab = np.median(lab[cy0:cy1, cx0:cx1, :].reshape(-1, 3), axis=0)
    g = max(0.4, float(gain))

    sig = np.zeros(SHAPE_DIM, dtype=np.float32)
    sig[0] = rel_h
    sig[1] = rel_w
    sig[2] = aspect
    sig[3:11] = bands
    sig[11] = crown_flare
    sig[12] = lr_asym
    sig[13] = float(core_lab[0]) / (100.0 * g)
    sig[14] = (float(core_lab[1]) - 128.0) / 50.0
    sig[15] = (float(core_lab[2]) - 128.0) / 50.0
    return sig


def extract_tile_flatness_features(img_bgr: np.ndarray, geom: BoardGeometry) -> np.ndarray:
    """Compute per-square `(64, 2)` physical emptiness cues in the unwarped image:
      col 0: `ring_core_delta` — LAB colour difference between inner core and outer square ring
             (near 0 on a flat empty square; elevated when a 3D piece base/shadow sits inside the tile)
      col 1: `interior_grad` — interior gradient std (low on flat empty wood/ebony; high on carved piece bases)
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    h, w = lab.shape[:2]
    out = np.zeros((64, 2), dtype=np.float32)
    for s in range(64):
        outer_q = geom.quad[s]
        # Shrink slightly (88%) to stay off adjacent square grid lines
        center = outer_q.mean(axis=0, keepdims=True)
        ring_poly = center + 0.84 * (outer_q - center)
        core_poly = center + 0.44 * (outer_q - center)

        x0 = max(0, int(np.floor(ring_poly[:, 0].min())) - 1)
        x1 = min(w, int(np.ceil(ring_poly[:, 0].max())) + 2)
        y0 = max(0, int(np.floor(ring_poly[:, 1].min())) - 1)
        y1 = min(h, int(np.ceil(ring_poly[:, 1].max())) + 2)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue

        m_outer = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        m_core = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(m_outer, [np.round(ring_poly - [x0, y0]).astype(np.int32)], 1)
        cv2.fillPoly(m_core, [np.round(core_poly - [x0, y0]).astype(np.int32)], 1)
        m_ring = (m_outer > 0) & (m_core == 0)
        m_in = m_core > 0
        if int(m_ring.sum()) < 4 or int(m_in.sum()) < 4:
            continue

        lab_patch = lab[y0:y1, x0:x1]
        med_core = np.median(lab_patch[m_in], axis=0)
        med_ring = np.median(lab_patch[m_ring], axis=0)
        out[s, 0] = float(np.linalg.norm(med_core - med_ring))
        out[s, 1] = float(np.percentile(gmag[y0:y1, x0:x1][m_in], 75))
    return out


class PieceShapeAndEmptyMemory:
    """Self-improving memory of each piece's size/shape/distinction AND each square's empty color baseline."""

    def __init__(
        self,
        store_path: Optional[str | Path] = "data/piece_shape_memory.json",
        config: Optional[VisionConfig] = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.store_path = Path(store_path) if store_path else None

        # 12-class prototype bank: mean & variance over SHAPE_DIM=16
        self.class_mu = np.zeros((NUM_CLASSES, SHAPE_DIM), dtype=np.float64)
        self.class_var = np.ones((NUM_CLASSES, SHAPE_DIM), dtype=np.float64) * 0.18
        self.class_counts = np.zeros(NUM_CLASSES, dtype=np.int32)
        self._init_geometric_priors()

        # Per-individual-piece memory keyed by PieceRegistry ID (e.g. "bN1", "wK1", "wP5")
        self.piece_profiles: Dict[str, Dict[str, Any]] = {}

        # Per-square empty-block memory: individual empty LAB(7) + flatness(2) for all 64 squares
        self.empty_lab = np.zeros((64, D), dtype=np.float64)
        self.empty_flat = np.zeros((64, 2), dtype=np.float64)
        self.empty_counts = np.zeros(64, dtype=np.int32)

        # Global empty vs occupied flatness calibration
        self.ref_empty_flat_mu = np.array([6.5, 18.0], dtype=np.float64)
        self.ref_occ_flat_mu = np.array([22.0, 52.0], dtype=np.float64)
        self.total_learning_passes: int = 0

        self._load_persistent_prototypes()

    def _init_geometric_priors(self) -> None:
        """Seed sensible relative-height & shape priors before online observations accumulate."""
        for cid, cname in enumerate(YOLO_CLASSES):
            is_w = cname.startswith("white_")
            pt_str = cname.split("_", 1)[1]
            pt_map = {
                "pawn": chess.PAWN,
                "knight": chess.KNIGHT,
                "bishop": chess.BISHOP,
                "rook": chess.ROOK,
                "queen": chess.QUEEN,
                "king": chess.KING,
            }
            pt = pt_map[pt_str]
            rh = _PRIOR_REL_HEIGHT[pt]
            self.class_mu[cid, 0] = rh
            self.class_mu[cid, 1] = 0.68 if pt == chess.PAWN else 0.78
            self.class_mu[cid, 2] = rh / self.class_mu[cid, 1]
            self.class_mu[cid, 3:11] = 0.52
            self.class_mu[cid, 11] = 1.18 if pt in (chess.ROOK, chess.QUEEN) else 0.86
            self.class_mu[cid, 12] = 0.24 if pt == chess.KNIGHT else 0.07
            self.class_mu[cid, 13] = 1.65 if is_w else 0.55
            self.class_mu[cid, 14] = 0.02 if is_w else 0.12
            self.class_mu[cid, 15] = 0.20 if is_w else 0.18

    def _load_persistent_prototypes(self) -> None:
        if self.store_path is None or not self.store_path.exists():
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            mu = np.asarray(data.get("class_mu", []), dtype=np.float64)
            var = np.asarray(data.get("class_var", []), dtype=np.float64)
            cnt = np.asarray(data.get("class_counts", []), dtype=np.int32)
            if mu.shape == (NUM_CLASSES, SHAPE_DIM) and var.shape == (NUM_CLASSES, SHAPE_DIM):
                self.class_mu = mu
                self.class_var = np.maximum(var, 0.015)
                if cnt.shape == (NUM_CLASSES,):
                    self.class_counts = cnt
                self.total_learning_passes = int(data.get("total_learning_passes", 0))
        except Exception:
            pass

    def save_persistent_prototypes(self) -> None:
        if self.store_path is None:
            return
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "class_mu": np.round(self.class_mu, 5).tolist(),
                "class_var": np.round(self.class_var, 5).tolist(),
                "class_counts": self.class_counts.tolist(),
                "total_learning_passes": int(self.total_learning_passes),
            }
            self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def snapshot(self) -> Dict[str, Any]:
        return {
            "class_mu": self.class_mu.copy(),
            "class_var": self.class_var.copy(),
            "class_counts": self.class_counts.copy(),
            "piece_profiles": copy.deepcopy(self.piece_profiles),
            "empty_lab": self.empty_lab.copy(),
            "empty_flat": self.empty_flat.copy(),
            "empty_counts": self.empty_counts.copy(),
            "ref_empty_flat_mu": self.ref_empty_flat_mu.copy(),
            "ref_occ_flat_mu": self.ref_occ_flat_mu.copy(),
            "total_learning_passes": int(self.total_learning_passes),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self.class_mu = snap["class_mu"].copy()
        self.class_var = snap["class_var"].copy()
        self.class_counts = snap["class_counts"].copy()
        self.piece_profiles = copy.deepcopy(snap["piece_profiles"])
        self.empty_lab = snap["empty_lab"].copy()
        self.empty_flat = snap["empty_flat"].copy()
        self.empty_counts = snap["empty_counts"].copy()
        self.ref_empty_flat_mu = snap["ref_empty_flat_mu"].copy()
        self.ref_occ_flat_mu = snap["ref_occ_flat_mu"].copy()
        self.total_learning_passes = int(snap.get("total_learning_passes", self.total_learning_passes))

    def reset_board_session(self) -> None:
        """Reset board-position-specific empty square cache on re-calibration while keeping learned piece prototypes."""
        self.piece_profiles.clear()
        self.empty_lab[:] = 0.0
        self.empty_flat[:] = 0.0
        self.empty_counts[:] = 0

    def learn_from_verified_board(
        self,
        img_bgr: np.ndarray,
        geom: BoardGeometry,
        board: chess.Board,
        registry: PieceRegistry,
        yolo_boxes_by_sq: Optional[Dict[int, List[float]]] = None,
        gain: float = 1.0,
        rate: float = 0.22,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Self-improvement step: update individual piece size/shape profiles, 12-class prototypes,
        and per-square empty baselines from a verified board position."""
        pdict = {s: p.piece_type for s, p in board.piece_map().items()}
        vis = geom.visibility(pdict)
        X = square_features(img_bgr, geom).astype(np.float64)
        g = max(0.4, float(gain))
        X[:, 0] /= g
        X[:, 3] /= g
        flat = extract_tile_flatness_features(img_bgr, geom).astype(np.float64)

        empty_flat_samples: List[np.ndarray] = []
        occ_flat_samples: List[np.ndarray] = []
        updated_pieces = 0
        updated_empty = 0

        for sq in range(64):
            v = float(vis[sq])
            piece = board.piece_at(sq)
            if piece is None:
                # Only learn empty baseline when square is visible (matching SquareModel w > 0.55)
                if v > self.config.visibility_seen_thr:
                    cnt = int(self.empty_counts[sq])
                    if cnt == 0:
                        self.empty_lab[sq] = X[sq]
                        self.empty_flat[sq] = flat[sq]
                    else:
                        a = min(0.35, max(0.10, rate))
                        self.empty_lab[sq] = (1.0 - a) * self.empty_lab[sq] + a * X[sq]
                        self.empty_flat[sq] = (1.0 - a) * self.empty_flat[sq] + a * flat[sq]
                    self.empty_counts[sq] = cnt + 1
                    empty_flat_samples.append(flat[sq])
                    updated_empty += 1
            else:
                if v >= 0.62:
                    occ_flat_samples.append(flat[sq])
                # Learn piece size & shape signature only on well-visible pieces so occlusion never corrupts shape memory
                if v < 0.58:
                    continue
                box_ov = yolo_boxes_by_sq.get(sq) if yolo_boxes_by_sq else None
                sig = extract_piece_size_shape_signature(
                    img_bgr, geom, sq, piece.piece_type, box_override=box_ov, gain=g
                )
                if sig is None:
                    continue
                sig64 = sig.astype(np.float64)
                cid = piece_to_class_id(piece)
                c_cnt = int(self.class_counts[cid])
                eff_r = 0.45 if c_cnt == 0 else min(0.25, max(0.06, rate))
                diff = sig64 - self.class_mu[cid]
                # Outlier gate once we have >= 4 observations
                if c_cnt >= 4 and float(np.mean((diff ** 2) / np.maximum(self.class_var[cid], 0.02))) > 9.0:
                    continue
                self.class_mu[cid] += eff_r * diff
                self.class_var[cid] = np.maximum(
                    0.015, (1.0 - eff_r) * self.class_var[cid] + eff_r * (diff * diff)
                )
                self.class_counts[cid] = c_cnt + 1

                pid = registry.get_id(sq)
                if pid:
                    prof = self.piece_profiles.get(pid)
                    if prof is None:
                        self.piece_profiles[pid] = {
                            "piece_id": pid,
                            "class_id": cid,
                            "class_name": class_id_to_name(cid),
                            "sig": sig64.copy(),
                            "obs_count": 1,
                            "last_square": chess.square_name(sq),
                        }
                    else:
                        pr = min(0.32, max(0.10, 1.0 / (prof["obs_count"] + 2.0)))
                        prof["sig"] = (1.0 - pr) * prof["sig"] + pr * sig64
                        prof["class_id"] = cid
                        prof["class_name"] = class_id_to_name(cid)
                        prof["obs_count"] = int(prof["obs_count"]) + 1
                        prof["last_square"] = chess.square_name(sq)
                    updated_pieces += 1

        if len(empty_flat_samples) >= 4:
            med_e = np.median(np.stack(empty_flat_samples, axis=0), axis=0)
            self.ref_empty_flat_mu = 0.7 * self.ref_empty_flat_mu + 0.3 * med_e
        if len(occ_flat_samples) >= 4:
            med_o = np.median(np.stack(occ_flat_samples, axis=0), axis=0)
            self.ref_occ_flat_mu = 0.7 * self.ref_occ_flat_mu + 0.3 * np.maximum(med_o, self.ref_empty_flat_mu + 4.0)

        self.total_learning_passes += 1
        if save:
            self.save_persistent_prototypes()
        return {
            "updated_pieces": updated_pieces,
            "updated_empty_squares": updated_empty,
            "known_empty_squares": int(np.sum(self.empty_counts > 0)),
            "remembered_pieces": len(self.piece_profiles),
            "total_learning_passes": self.total_learning_passes,
        }

    def expected_empty_lab_for_square(self, sq: int, fallback_mu: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Return square `sq`'s personal empty LAB baseline if known, else inverse-distance
        spatial interpolation of known-empty same-parity squares (cancelling desk lighting gradients)."""
        if self.empty_counts[sq] > 0:
            return self.empty_lab[sq]
        dark_target = is_dark(sq)
        f0, r0 = chess.square_file(sq), chess.square_rank(sq)
        num = np.zeros(D, dtype=np.float64)
        w_sum = 0.0
        for other in range(64):
            if self.empty_counts[other] <= 0 or is_dark(other) != dark_target:
                continue
            df = float(chess.square_file(other) - f0)
            dr = float(chess.square_rank(other) - r0)
            w = 1.0 / (1.0 + df * df + dr * dr)
            num += w * self.empty_lab[other]
            w_sum += w
        if w_sum > 0.05:
            return num / w_sum
        return fallback_mu

    def refine_empty_and_color_logpost(
        self,
        img_bgr: np.ndarray,
        geom: BoardGeometry,
        base_logpost: np.ndarray,
        gain: float = 1.0,
        blend: float = 0.24,
    ) -> np.ndarray:
        """Refine `(64, 3)` `{EMPTY, WHITE, BLACK}` log-posteriors using per-square spatially
        interpolated empty LAB memory and tile ring-vs-core flatness.

        Conservative bounded blend (`blend=0.24`) improves empty-block vs piece-color distinction
        under uneven lighting without destabilizing existing legal-move inference."""
        if int(np.sum(self.empty_counts > 0)) < 4:
            return base_logpost

        X = square_features(img_bgr, geom).astype(np.float64)
        g = max(0.4, float(gain))
        X[:, 0] /= g
        X[:, 3] /= g
        flat = extract_tile_flatness_features(img_bgr, geom).astype(np.float64)

        bonus = np.zeros((64, 3), dtype=np.float64)
        flat_gap = np.maximum(4.0, self.ref_occ_flat_mu - self.ref_empty_flat_mu)

        for sq in range(64):
            ref_e = self.expected_empty_lab_for_square(sq)
            if ref_e is None:
                continue
            # Colour delta from this specific square's expected empty wood/ebony baseline
            dL = 0.5 * ((X[sq, 0] - ref_e[0]) + (X[sq, 3] - ref_e[3]))
            dab = float(np.hypot(X[sq, 4] - ref_e[4], X[sq, 5] - ref_e[5]))
            tex_delta = float(X[sq, 6] - ref_e[6])

            # Tile flatness score: negative -> flat empty tile; positive -> 3D piece base present
            f_norm = 0.5 * (
                (flat[sq, 0] - self.ref_empty_flat_mu[0]) / flat_gap[0]
                + (flat[sq, 1] - self.ref_empty_flat_mu[1]) / flat_gap[1]
            )
            color_mag = abs(dL) / 14.0 + dab / 10.0 + max(0.0, tex_delta) / 10.0

            if color_mag < 0.85 and f_norm < 0.35:
                # Strong flat empty block signature -> boost EMPTY, suppress phantom piece hallucinations
                bonus[sq, EMPTY] += float(np.clip(1.35 - color_mag - 0.5 * max(0.0, f_norm), 0.0, 1.4))
            elif f_norm > 0.55 or color_mag > 1.25:
                # Occupied 3D signature -> disambiguate White (brighter cream) vs Black (darker brown) relative to local empty tile
                bonus[sq, EMPTY] -= float(np.clip(0.45 * f_norm + 0.25 * (color_mag - 1.0), 0.0, 1.1))
                if dL > 6.0 or (is_dark(sq) and X[sq, 3] > ref_e[3] + 10.0):
                    bonus[sq, WHITE] += 0.65
                elif dL < -6.0 or ((not is_dark(sq)) and X[sq, 3] < ref_e[3] - 10.0):
                    bonus[sq, BLACK] += 0.65

        combined = base_logpost + float(blend) * bonus
        combined -= combined.max(axis=1, keepdims=True)
        return combined - np.log(np.exp(combined).sum(axis=1, keepdims=True))

    def score_piece_distinction(
        self,
        img_bgr: np.ndarray,
        geom: BoardGeometry,
        sq: int,
        color_str: str,
        box_override: Optional[List[float]] = None,
        piece_id: Optional[str] = None,
        gain: float = 1.0,
    ) -> Dict[str, Any]:
        """Distinguish among the 6 piece types of `color_str` ('white' or 'black') using stored
        size + 8-band silhouette shape + crown flare + asymmetry prototypes (and individual `piece_id`
        biometric memory when available)."""
        offset = 0 if color_str == "white" else 6
        # Extract using median piece height (Bishop=3) if no YOLO box override is provided
        sig = extract_piece_size_shape_signature(
            img_bgr, geom, sq, chess.BISHOP, box_override=box_override, gain=gain
        )
        if sig is None:
            return {"ok": False, "best_class": None, "probs": {}}

        sig64 = sig.astype(np.float64)
        # Weight relative size, crown flare, and horse asymmetry slightly higher for sharper distinction
        weights = np.ones(SHAPE_DIM, dtype=np.float64)
        weights[0] = 2.2   # rel_height
        weights[2] = 1.4   # aspect
        weights[11] = 1.6  # crown_flare
        weights[12] = 1.9  # lr_asymmetry (Knight vs symmetric pieces)

        log_scores = np.zeros(6, dtype=np.float64)
        for k in range(6):
            cid = offset + k
            d2 = weights * ((sig64 - self.class_mu[cid]) ** 2) / np.maximum(self.class_var[cid], 0.02)
            log_scores[k] = -0.5 * float(np.mean(d2))

        # Bonus match if a remembered individual piece_id matches its own stored biometric signature
        id_similarity: Optional[float] = None
        if piece_id and piece_id in self.piece_profiles:
            prof = self.piece_profiles[piece_id]
            p_cid = int(prof["class_id"])
            if offset <= p_cid < offset + 6:
                d_id = float(np.mean(weights * ((sig64 - prof["sig"]) ** 2)))
                id_similarity = round(float(np.exp(-1.2 * d_id)), 3)
                log_scores[p_cid - offset] += 0.35 * float(id_similarity)

        log_scores -= float(np.max(log_scores))
        probs = np.exp(log_scores)
        probs /= float(np.sum(probs))
        best_k = int(np.argmax(probs))
        best_cid = offset + best_k
        best_name = class_id_to_name(best_cid)
        return {
            "ok": True,
            "best_class_id": best_cid,
            "best_class": best_name,
            "best_short": SHORT_LABEL[best_name],
            "confidence": round(float(probs[best_k]), 3),
            "rel_height": round(float(sig[0]), 2),
            "crown_flare": round(float(sig[11]), 2),
            "asymmetry": round(float(sig[12]), 3),
            "id_similarity": id_similarity,
            "probs": {class_id_to_name(offset + k): round(float(probs[k]), 3) for k in range(6)},
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "remembered_pieces": len(self.piece_profiles),
            "known_empty_squares": int(np.sum(self.empty_counts > 0)),
            "total_learning_passes": int(self.total_learning_passes),
            "class_observations": {
                YOLO_CLASSES[i]: int(self.class_counts[i]) for i in range(NUM_CLASSES)
            },
            "sample_profiles": [
                {
                    "piece_id": p["piece_id"],
                    "class_name": p["class_name"],
                    "obs_count": p["obs_count"],
                    "last_square": p["last_square"],
                    "rel_height": round(float(p["sig"][0]), 2),
                    "asymmetry": round(float(p["sig"][12]), 3),
                }
                for p in list(self.piece_profiles.values())[:12]
            ],
        }
