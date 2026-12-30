"""Stage 4: individual piece analysis (training-free; works from the first frame).

For every square the analyzer measures, on the padded top-down warp:
  * occupancy      - how much of the square's footprint differs from the *empty* tile reference
  * colour         - luminance of the piece's own pixels (white vs black pieces)
  * silhouette     - connected foreground component (height, width, taper, fill) -> piece-type signature
  * camera lean    - tall pieces smear away from an oblique camera; the median smear is estimated
                     from the data, so the tall-piece window follows the camera angle automatically
  * occlusion      - a square hidden behind a taller neighbour is flagged instead of guessed

The piece-type signatures are *learned from the known position* at calibration, so no pre-trained
model is required; an optional CNN can be fused on top (see recognition.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import chess
import cv2
import numpy as np

from backend.board_vision import FILES, PAD, PADDED_SIZE, RANKS, SQ, SQUARE_NAMES

SIG_SCALE = np.array([0.30, 0.16, 0.12, 0.20, 0.20, 0.15], dtype=np.float32)  # typical spread per feature
PIECE_TYPES = ("pawn", "knight", "bishop", "rook", "queen", "king")
_TYPE_OF = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}
_K3 = np.ones((3, 3), np.uint8)
_K5 = np.ones((5, 5), np.uint8)


@dataclass(frozen=True)
class SquareState:
    label: str                       # "empty" | "white" | "black"
    confidence: float
    piece_type: Optional[str] = None
    piece_type_confidence: float = 0.0
    occluded: bool = False


@dataclass
class _M:
    """Raw measurements for one square."""

    name: str
    r: int
    c: int
    lab: np.ndarray
    energy: float
    core_frac: float = 0.0
    edge_d: float = 0.0
    p: float = 0.0
    luma: Optional[float] = None
    sig: Optional[np.ndarray] = None
    comp_top: Optional[float] = None      # component extent along the lean axis (squares from near edge)
    occluded: bool = False


def _sq_origin(r: int, c: int) -> Tuple[int, int]:
    return PAD + c * SQ, PAD + r * SQ


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))


class PieceAnalyzer:
    def __init__(self) -> None:
        self._ref: Dict[str, np.ndarray] = {}
        self._par_ref: Optional[np.ndarray] = None       # (2,3) calibrated empty-tile LAB per parity
        self._luma_white: Optional[float] = None
        self._luma_black: Optional[float] = None
        self._proto: Dict[str, Tuple[np.ndarray, float]] = {}
        self._hp_med: float = 1.0
        self.lean: Optional[Tuple[float, float]] = None   # (dx, dy) in squares, smear direction of tall pieces
        self.last_debug: Dict[str, Dict[str, float]] = {}

    @property
    def is_calibrated(self) -> bool:
        return self._par_ref is not None

    # ------------------------------------------------------------------ measuring
    def _measure(self, img: np.ndarray, board: Optional[chess.Board] = None, use_cal: bool = True) -> Dict[str, _M]:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 45, 120)
        m = int(SQ * 0.12)
        meas: Dict[str, _M] = {}
        for r in range(8):
            for c in range(8):
                x0, y0 = _sq_origin(r, c)
                fl = lab[y0 + m:y0 + SQ - m, x0 + m:x0 + SQ - m]
                fe = edges[y0 + m:y0 + SQ - m, x0 + m:x0 + SQ - m]
                fgr = gray[y0 + m:y0 + SQ - m, x0 + m:x0 + SQ - m]
                name = f"{FILES[c]}{RANKS[r]}"
                mm = _M(name, r, c, np.median(fl.reshape(-1, 3), axis=0), float((fe > 0).mean() * 180.0 + fgr.std() * 0.9))
                mm.edge_d = float((fe > 0).mean())
                meas[name] = mm

        known_empty: Set[str] = set()
        known_occ: Set[str] = set()
        if board is not None:
            for name in SQUARE_NAMES:
                (known_occ if board.piece_at(chess.parse_square(name)) else known_empty).add(name)

        # parity tile references from the quietest squares (or exactly from known-empty squares)
        par_now = np.zeros((2, 3), dtype=np.float32)
        for par in (0, 1):
            group = [x for x in meas.values() if (x.r + x.c) % 2 == par]
            if known_empty:
                pool = [x for x in group if x.name in known_empty] or sorted(group, key=lambda x: x.energy)[: max(4, int(len(group) * 0.55))]
            else:
                pool = sorted(group, key=lambda x: x.energy)[: max(4, int(len(group) * 0.55))]
            par_now[par] = np.median(np.stack([x.lab for x in pool]), axis=0)

        shift = (par_now - self._par_ref) if (use_cal and self._par_ref is not None) else None

        def ref_for(mm: _M) -> np.ndarray:
            par = (mm.r + mm.c) % 2
            if use_cal and mm.name in self._ref and shift is not None:
                return self._ref[mm.name] + shift[par]
            return par_now[par]

        # reference image: per-square tile colour inside the board, per-side table colour in the padding
        ref_img = np.zeros_like(lab)
        top, bot = np.median(lab[0:8].reshape(-1, 3), axis=0), np.median(lab[-8:].reshape(-1, 3), axis=0)
        lef, rig = np.median(lab[:, 0:8].reshape(-1, 3), axis=0), np.median(lab[:, -8:].reshape(-1, 3), axis=0)
        ref_img[:PAD] = top
        ref_img[PADDED_SIZE - PAD:] = bot
        ref_img[PAD:PADDED_SIZE - PAD, :PAD] = lef
        ref_img[PAD:PADDED_SIZE - PAD, PADDED_SIZE - PAD:] = rig
        for mm in meas.values():
            x0, y0 = _sq_origin(mm.r, mm.c)
            ref_img[y0:y0 + SQ, x0:x0 + SQ] = ref_for(mm)

        d_e = np.linalg.norm(lab - ref_img, axis=2)
        quiet = [x for x in meas.values() if (x.name in known_empty if known_empty else False)] or sorted(meas.values(), key=lambda x: x.energy)[:24]
        samples = []
        for x in quiet:
            x0, y0 = _sq_origin(x.r, x.c)
            samples.append(d_e[y0 + m:y0 + SQ - m, x0 + m:x0 + SQ - m].ravel())
        p90 = float(np.percentile(np.concatenate(samples), 90)) if samples else 8.0
        thr = max(14.0, 1.35 * p90)
        fg = (d_e > thr) | ((cv2.dilate(edges, _K3) > 0) & (d_e > 0.55 * thr))
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, _K5).astype(bool)

        cm = int(SQ * 0.2)
        for mm in meas.values():
            x0, y0 = _sq_origin(mm.r, mm.c)
            core = fg[y0 + cm:y0 + SQ - cm, x0 + cm:x0 + SQ - cm]
            mm.core_frac = float(core.mean())
            mm.p = _sigmoid(14.0 * (mm.core_frac - 0.15) + 12.0 * (mm.edge_d - 0.04))
            if mm.name in known_occ:
                mm.p = max(mm.p, 0.9)
            elif mm.name in known_empty:
                mm.p = min(mm.p, 0.1)

        self._fg, self._lab = fg, lab
        self._estimate_lean(meas)
        self._signatures(meas, known_occ)
        self._occlusion(meas)
        return meas

    # ------------------------------------------------------------------ silhouettes
    def _window(self, r: int, c: int, lean: Optional[Tuple[float, float]]) -> Tuple[int, int, int, int]:
        x0, y0 = _sq_origin(r, c)
        pad = int(SQ * 0.14)
        bx0, by0, bx1, by1 = x0 - pad, y0 - pad, x0 + SQ + pad, y0 + SQ + pad
        if lean is not None:
            mag = max(1e-6, float(np.hypot(*lean)))
            ux, uy = lean[0] / mag, lean[1] / mag
            sx, sy = int(ux * SQ * 1.1), int(uy * SQ * 1.1)
            bx0, bx1 = min(bx0, x0 - pad + sx), max(bx1, x0 + SQ + pad + sx)
            by0, by1 = min(by0, y0 - pad + sy), max(by1, y0 + SQ + pad + sy)
        else:
            by0 -= int(SQ * 0.15)
        return max(0, bx0), max(0, by0), min(PADDED_SIZE, bx1), min(PADDED_SIZE, by1)

    def _component(self, r: int, c: int, win: Tuple[int, int, int, int]):
        wx0, wy0, wx1, wy1 = win
        sub = self._fg[wy0:wy1, wx0:wx1].astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        if n <= 1:
            return None
        x0, y0 = _sq_origin(r, c)
        cm = int(SQ * 0.2)
        core = labels[y0 + cm - wy0:y0 + SQ - cm - wy0, x0 + cm - wx0:x0 + SQ - cm - wx0]
        counts = np.bincount(core.ravel(), minlength=n)
        counts[0] = 0
        lab_id = int(np.argmax(counts))
        if counts[lab_id] < 0.04 * core.size:
            return None
        return labels == lab_id, stats[lab_id]

    def _estimate_lean(self, meas: Dict[str, _M]) -> None:
        offs_x, offs_y = [], []
        for mm in meas.values():
            if mm.p < 0.85:
                continue
            res = self._component(mm.r, mm.c, self._window(mm.r, mm.c, None))
            if res is None:
                continue
            mask, _ = res
            wx0, wy0, _, _ = self._window(mm.r, mm.c, None)
            ys, xs = np.nonzero(mask)
            x0, y0 = _sq_origin(mm.r, mm.c)
            offs_x.append((xs.mean() + wx0 - (x0 + SQ / 2)) / SQ)
            offs_y.append((ys.mean() + wy0 - (y0 + SQ / 2)) / SQ)
        if len(offs_x) >= 3:
            dx, dy = float(np.median(offs_x)), float(np.median(offs_y))
            self.lean = (dx, dy) if np.hypot(dx, dy) >= 0.12 else None
        else:
            self.lean = None

    def _axis(self) -> Tuple[str, int]:
        """Dominant lean axis ('v'|'h') and sign of the smear direction."""
        if self.lean is None:
            return "v", -1
        dx, dy = self.lean
        return ("h", 1 if dx > 0 else -1) if abs(dx) > abs(dy) else ("v", 1 if dy > 0 else -1)

    def _signatures(self, meas: Dict[str, _M], force: Set[str]) -> None:
        axis, sign = self._axis()
        for mm in meas.values():
            if mm.p < 0.4 and mm.name not in force:
                continue
            win = self._window(mm.r, mm.c, self.lean)
            res = self._component(mm.r, mm.c, win)
            if res is None:
                continue
            mask, st = res
            wx0, wy0, _, _ = win
            ys, xs = np.nonzero(mask)
            if len(xs) < 30:
                continue
            # Fill interior holes (e.g. bright white piece on a light square where only the dark rim triggered fg)
            filled = mask.astype(np.uint8)
            cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
            body = cv2.erode(filled, _K3).astype(bool)
            sel = body if body.sum() > 25 else filled.astype(bool)
            mm.luma = float(np.median(self._lab[wy0:wy0 + mask.shape[0], wx0:wx0 + mask.shape[1], 0][sel]))
            w_px, h_px = float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
            along = ys if axis == "v" else xs
            across_w = (np.bincount(xs - xs.min()) if axis == "v" else np.bincount(ys - ys.min()))
            # width profile along the lean axis: index 0 = far tip, last = base
            prof = np.bincount((along - along.min()) if sign < 0 else (along.max() - along), minlength=int(along.max() - along.min() + 1)).astype(np.float32)
            n = len(prof)
            third = max(1, n // 4)
            wmax = float(prof.max()) + 1e-6
            top_ratio = float(prof[:third].mean() / wmax)
            mid_ratio = float(prof[n // 2 - third // 2:n // 2 + third // 2 + 1].mean() / wmax)
            height_sq = (h_px if axis == "v" else w_px) / SQ
            width_sq = float(prof.max()) / SQ
            mm.sig = np.array([height_sq, width_sq, len(xs) / (SQ * SQ), top_ratio, mid_ratio, len(xs) / max(1.0, w_px * h_px)], dtype=np.float32)
            x0, y0 = _sq_origin(mm.r, mm.c)
            near = (y0 + SQ) if (axis == "v" and sign < 0) else (y0 if axis == "v" else (x0 + SQ if sign < 0 else x0))
            far = (wy0 + ys.min() if sign < 0 else wy0 + ys.max()) if axis == "v" else (wx0 + xs.min() if sign < 0 else wx0 + xs.max())
            mm.comp_top = abs(near - far) / SQ
            del across_w, st

    def _occlusion(self, meas: Dict[str, _M]) -> None:
        """Mark squares whose clean (un-overlapped) band shows no evidence of their own piece."""
        if self.lean is None:
            return
        axis, sign = self._axis()
        reach = max(0.0, self._hp_med - 0.85)
        if reach < 0.12:
            return
        step = (0, -sign) if axis == "v" else (-sign, 0)   # neighbour on the camera side (opposite the smear)
        cm = int(SQ * 0.15)
        for mm in meas.values():
            nr, nc = mm.r + step[1], mm.c + step[0]
            if not (0 <= nr < 8 and 0 <= nc < 8):
                continue
            nb = meas[f"{FILES[nc]}{RANKS[nr]}"]
            if nb.p < 0.7:
                continue
            x0, y0 = _sq_origin(mm.r, mm.c)
            span = int(reach * SQ)
            if axis == "v":
                ya, yb = (y0 + cm, y0 + SQ - span) if sign < 0 else (y0 + span, y0 + SQ - cm)
                band = self._fg[ya:yb, x0 + cm:x0 + SQ - cm]
            else:
                xa, xb = (x0 + cm, x0 + SQ - span) if sign < 0 else (x0 + span, x0 + SQ - cm)
                band = self._fg[y0 + cm:y0 + SQ - cm, xa:xb]
            if band.size < 0.25 * SQ * SQ * 0.3:
                mm.occluded = mm.p < 0.9
                continue
            clean = float(band.mean())
            if mm.p > 0.5 and clean < 0.10:
                mm.p, mm.occluded = 0.5 * mm.p, True   # fg only where the neighbour's body overlaps => not own piece

    # ------------------------------------------------------------------ decisions
    def _decide(self, meas: Dict[str, _M], use_cal: bool = True) -> Dict[str, SquareState]:
        occ = [m for m in meas.values() if m.p >= 0.5 and m.luma is not None]
        lumas = np.array([m.luma for m in occ], dtype=np.float32)
        thr, spread = 125.0, 40.0
        if use_cal and self._luma_white is not None and self._luma_black is not None:
            thr, spread = 0.5 * (self._luma_white + self._luma_black), max(20.0, abs(self._luma_white - self._luma_black) / 2)
        elif len(lumas) >= 4:
            otsu, _ = cv2.threshold(np.clip(lumas, 0, 255).astype(np.uint8).reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            hi, lo = float(lumas[lumas > otsu].mean()) if (lumas > otsu).any() else 0.0, float(lumas[lumas <= otsu].mean()) if (lumas <= otsu).any() else 0.0
            if hi - lo > 35:
                thr, spread = float(otsu), (hi - lo) / 2
        out: Dict[str, SquareState] = {}
        for name, mm in meas.items():
            if mm.p < 0.5:
                out[name] = SquareState("empty", round(float(np.clip(1.0 - mm.p, 0.5, 0.99)), 3))
                continue
            if mm.luma is None:
                out[name] = SquareState("white" if mm.lab[0] >= thr else "black", round(0.5 * mm.p, 3), occluded=mm.occluded)
                continue
            white = mm.luma >= thr
            cmargin = float(np.clip(abs(mm.luma - thr) / spread, 0.0, 1.0))
            label = "white" if white else "black"
            conf = mm.p * (0.62 + 0.38 * cmargin)
            if mm.occluded:
                conf = min(conf, 0.55)
            ptype, pconf = self._classify_type(mm, label)
            out[name] = SquareState(label, round(float(np.clip(conf, 0.3, 0.99)), 3), ptype, round(pconf, 3), mm.occluded)
        self.last_debug = {n: {"p": round(m.p, 3), "core": round(m.core_frac, 3), "occ": float(m.occluded)} for n, m in meas.items()}
        return out

    def _classify_type(self, mm: _M, color: str) -> Tuple[Optional[str], float]:
        if mm.sig is None or not self._proto:
            return None, 0.0
        dists, names = [], []
        for key, (proto, _) in self._proto.items():
            col, typ = key.split("_", 1)
            if col != color:
                continue
            dists.append(float(np.sum(((mm.sig - proto) / SIG_SCALE) ** 2)))
            names.append(typ)
        if not names:
            return None, 0.0
        d = np.array(dists)
        probs = np.exp(-(d - d.min()) / 2.0)
        probs /= probs.sum()
        best = int(np.argmax(probs))
        return names[best], float(probs[best]) * float(np.exp(-d[best] / 12.0))

    # ------------------------------------------------------------------ public API
    def analyze(self, img: np.ndarray) -> Dict[str, SquareState]:
        return self._decide(self._measure(img, None, True), True)

    def analyze_uncalibrated(self, img: np.ndarray) -> Dict[str, SquareState]:
        return self._decide(self._measure(img, None, False), False)

    def calibrate_from_board(self, img: np.ndarray, board: chess.Board) -> None:
        """Learn empty-tile references, piece luminance and piece-type signatures from a known position."""
        meas = self._measure(img, board, use_cal=False)
        par = np.zeros((2, 3), dtype=np.float32)
        for p in (0, 1):
            pool = [m.lab for m in meas.values() if (m.r + m.c) % 2 == p and board.piece_at(chess.parse_square(m.name)) is None]
            par[p] = np.median(np.stack(pool), axis=0) if pool else (self._par_ref[p] if self._par_ref is not None else 0.0)
        self._par_ref = par
        for m in meas.values():
            if board.piece_at(chess.parse_square(m.name)) is None:
                self._ref[m.name] = m.lab.copy()

        lum = {"white": [], "black": []}
        sigs: Dict[str, List[np.ndarray]] = {}
        heights: List[float] = []
        for m in meas.values():
            piece = board.piece_at(chess.parse_square(m.name))
            if piece is None or m.luma is None:
                continue
            col = "white" if piece.color == chess.WHITE else "black"
            lum[col].append(m.luma)
            if m.sig is not None:
                sigs.setdefault(f"{col}_{_TYPE_OF[piece.piece_type]}", []).append(m.sig)
                heights.append(float(m.sig[0]))
        if lum["white"]:
            v = float(np.median(lum["white"]))
            self._luma_white = v if self._luma_white is None else 0.5 * self._luma_white + 0.5 * v
        if lum["black"]:
            v = float(np.median(lum["black"]))
            self._luma_black = v if self._luma_black is None else 0.5 * self._luma_black + 0.5 * v
        for key, items in sigs.items():
            new = np.median(np.stack(items), axis=0)
            old = self._proto.get(key)
            self._proto[key] = (new if old is None else 0.5 * old[0] + 0.5 * new, float(len(items)))
        if heights:
            self._hp_med = float(np.median(heights))

    def score_orientation(self, img: np.ndarray, board: chess.Board) -> float:
        """Agreement (0..1) between an uncalibrated read of ``img`` and the expected ``board``."""
        states = self.analyze_uncalibrated(img)
        pts = tot = 0.0
        for name, st in states.items():
            piece = board.piece_at(chess.parse_square(name))
            exp = "empty" if piece is None else ("white" if piece.color == chess.WHITE else "black")
            tot += 1.0
            pts += 1.0 if (exp == "empty") == (st.label == "empty") else 0.0
            if exp != "empty" and st.label != "empty":
                tot += 1.0
                pts += 1.0 if st.label == exp else 0.0
        return pts / tot if tot else 0.0

    def footprint_crops(self, img: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        m = int(SQ * 0.08)
        for r in range(8):
            for c in range(8):
                x0, y0 = _sq_origin(r, c)
                out[f"{FILES[c]}{RANKS[r]}"] = img[y0 + m:y0 + SQ - m, x0 + m:x0 + SQ - m].copy()
        return out

    def info(self) -> Dict[str, object]:
        return {
            "calibrated": self.is_calibrated,
            "lean": None if self.lean is None else [round(self.lean[0], 2), round(self.lean[1], 2)],
            "piece_height_sq": round(self._hp_med, 2),
            "learned_classes": sorted(self._proto.keys()),
        }
