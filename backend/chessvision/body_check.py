"""Per-piece body check in the ORIGINAL unwarped image (for hidden/occluded squares).

Fixes the flaw in chesscv/web/index.html:
- web/index.html called remember(frame, typ, gain) after every move, overwriting ALL 64
  references so an accidentally disturbed piece was silently accepted as normal.
- BodyTracker.update_after_move() ONLY removes vacated squares and refreshes moved (or
  explicitly verified) squares, keeping untouched pieces anchored to their true reference.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import chess
import cv2
import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .geometry import BoardGeometry


def piece_body_descriptor(
    img_bgr: np.ndarray,
    geom: BoardGeometry,
    sq: int,
    piece_type: int,
    gain: float = 1.0,
) -> Optional[np.ndarray]:
    """Compute a 7-D LAB + texture descriptor over the piece's upper/lower body silhouette
    in the original unwarped image (tall pieces smear when warped)."""
    h, w = img_bgr.shape[:2]
    x0, y0, x1, y1 = geom.silhouette(sq, piece_type)
    ix0 = max(0, int(np.floor(x0)))
    iy0 = max(0, int(np.floor(y0)))
    ix1 = min(w, int(np.ceil(x1)))
    iy1 = min(h, int(np.ceil(y1)))
    if ix1 - ix0 < 4 or iy1 - iy0 < 6:
        return None
    crop = img_bgr[iy0:iy1, ix0:ix1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = max(0.4, float(gain))
    lab[:, :, 0] /= g
    mid = lab.shape[0] // 2
    up = lab[: max(1, mid), :, :].reshape(-1, 3)
    lo = lab[max(1, mid) :, :, :].reshape(-1, 3)
    desc = np.zeros(7, dtype=np.float32)
    desc[0:3] = np.median(up, axis=0)
    desc[3:6] = np.median(lo, axis=0)
    desc[6] = float(lab[:, :, 0].std())
    return desc


def descriptor_distance(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(np.linalg.norm(a - b) / np.sqrt(len(a)))


class BodyTracker:
    """Stores per-square piece body reference descriptors with selective-only refresh."""

    def __init__(self, config: VisionConfig | None = None):
        self.config = config or DEFAULT_CONFIG
        self.refs: Dict[int, np.ndarray] = {}

    def clear(self) -> None:
        self.refs.clear()

    def snapshot(self) -> Dict[int, np.ndarray]:
        return {sq: vec.copy() for sq, vec in self.refs.items()}

    def restore(self, snap: Dict[int, np.ndarray]) -> None:
        self.refs = {int(sq): vec.copy() for sq, vec in snap.items()}

    def bootstrap(self, frame_bgr: np.ndarray, geom: BoardGeometry, board: chess.Board, gain: float = 1.0) -> None:
        """Record initial body references for every piece in a verified bootstrap position."""
        self.refs.clear()
        for sq, piece in board.piece_map().items():
            d = piece_body_descriptor(frame_bgr, geom, sq, piece.piece_type, gain)
            if d is not None:
                self.refs[sq] = d

    def update_after_move(
        self,
        frame_bgr: np.ndarray,
        geom: BoardGeometry,
        board_before: chess.Board,
        move: chess.Move,
        board_after: chess.Board,
        gain: float = 1.0,
        verified_squares: Optional[Iterable[int]] = None,
    ) -> None:
        """Refresh ONLY moved (and explicitly verified) squares. Never overwrite untouched pieces."""
        vacated = {move.from_square}
        occupied = {move.to_square}

        if board_before.is_en_passant(move):
            ep_sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
            vacated.add(ep_sq)
        if board_before.is_castling(move):
            rank = chess.square_rank(move.from_square)
            kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
            rook_from = chess.square(7 if kingside else 0, rank)
            rook_to = chess.square(5 if kingside else 3, rank)
            vacated.add(rook_from)
            occupied.add(rook_to)

        for sq in vacated:
            if sq not in occupied:
                self.refs.pop(sq, None)

        to_refresh = set(occupied)
        if verified_squares is not None:
            to_refresh.update(verified_squares)

        for sq in to_refresh:
            piece = board_after.piece_at(sq)
            if piece is None:
                self.refs.pop(sq, None)
            else:
                d = piece_body_descriptor(frame_bgr, geom, sq, piece.piece_type, gain)
                if d is not None:
                    self.refs[sq] = d

    def check_square(
        self,
        frame_bgr: np.ndarray,
        geom: BoardGeometry,
        sq: int,
        piece_type: int,
        gain: float = 1.0,
    ) -> tuple[Optional[float], bool]:
        """Return (distance, matches_reference) for a piece on `sq`."""
        ref = self.refs.get(sq)
        if ref is None:
            return None, False
        cur = piece_body_descriptor(frame_bgr, geom, sq, piece_type, gain)
        dist = descriptor_distance(cur, ref)
        if dist is None:
            return None, False
        return dist, dist < self.config.body_max_dist
