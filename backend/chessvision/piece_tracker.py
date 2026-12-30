"""Persistent piece IDs that follow every piece through legal moves (including captures,
en passant, castling King+Rook, promotion, and Undo)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import chess

_TYPE_CHAR = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}


@dataclass
class PieceIdentity:
    piece_id: str
    color: bool          # chess.WHITE / chess.BLACK
    piece_type: int      # chess.PAWN..chess.KING


class PieceRegistry:
    """Tracks stable piece IDs (e.g. wK1, wQ1, wR1, wP1..wP8, bN1..bP8) by square."""

    def __init__(self, board: Optional[chess.Board] = None) -> None:
        self.by_square: Dict[int, PieceIdentity] = {}
        self.captured: List[PieceIdentity] = []
        self.reset(board or chess.Board())

    def reset(self, board: chess.Board) -> None:
        self.by_square.clear()
        self.captured.clear()
        counters: Dict[str, int] = {}
        # Deterministic ordering: white rank 1->8, file a->h, then black
        for sq in range(64):
            p = board.piece_at(sq)
            if p is None:
                continue
            prefix = ("w" if p.color == chess.WHITE else "b") + _TYPE_CHAR[p.piece_type]
            idx = counters.get(prefix, 0) + 1
            counters[prefix] = idx
            self.by_square[sq] = PieceIdentity(f"{prefix}{idx}", p.color, p.piece_type)

    def get_id(self, sq: int) -> Optional[str]:
        ident = self.by_square.get(sq)
        return ident.piece_id if ident else None

    def apply_move(self, board_before: chess.Board, move: chess.Move) -> None:
        """Update IDs for a legal move executed on `board_before`."""
        mover = self.by_square.pop(move.from_square, None)
        if mover is None:
            p = board_before.piece_at(move.from_square)
            if p is not None:
                mover = PieceIdentity(f"{'w' if p.color else 'b'}{_TYPE_CHAR[p.piece_type]}?", p.color, p.piece_type)

        # Capture (en passant or normal)
        if board_before.is_en_passant(move):
            ep_sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
            cap = self.by_square.pop(ep_sq, None)
            if cap is not None:
                self.captured.append(cap)
        else:
            cap = self.by_square.pop(move.to_square, None)
            if cap is not None:
                self.captured.append(cap)

        # Promotion keeps the pawn's ID while updating its piece_type
        if mover is not None:
            if move.promotion is not None:
                mover = PieceIdentity(mover.piece_id, mover.color, move.promotion)
            self.by_square[move.to_square] = mover

        # Castling moves the Rook ID too
        if board_before.is_castling(move):
            rank = chess.square_rank(move.from_square)
            kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
            rook_from = chess.square(7 if kingside else 0, rank)
            rook_to = chess.square(5 if kingside else 3, rank)
            rook_id = self.by_square.pop(rook_from, None)
            if rook_id is not None:
                self.by_square[rook_to] = rook_id

    def snapshot(self) -> Dict[str, object]:
        return {
            "by_square": {
                sq: PieceIdentity(v.piece_id, v.color, v.piece_type)
                for sq, v in self.by_square.items()
            },
            "captured": [PieceIdentity(v.piece_id, v.color, v.piece_type) for v in self.captured],
        }

    def restore(self, snap: Dict[str, object]) -> None:
        self.by_square = {
            int(sq): PieceIdentity(v.piece_id, v.color, v.piece_type)
            for sq, v in snap["by_square"].items()  # type: ignore[union-attr]
        }
        self.captured = [
            PieceIdentity(v.piece_id, v.color, v.piece_type)
            for v in snap["captured"]  # type: ignore[union-attr]
        ]
