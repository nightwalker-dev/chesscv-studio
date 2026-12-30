"""5-second continuous-motion / still-gated game loop helper for ChessCV."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import chess
import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .features import square_features

PIECE_NAMES = {
    chess.PAWN: "Pawn",
    chess.KNIGHT: "Knight",
    chess.BISHOP: "Bishop",
    chess.ROOK: "Rook",
    chess.QUEEN: "Queen",
    chess.KING: "King",
}


def describe_move_words(board: chess.Board, move: chess.Move) -> str:
    """Human-readable description of a move including captures, castling, and promotion."""
    san = board.san(move) if move in board.legal_moves else move.uci()
    fr = chess.square_name(move.from_square)
    to = chess.square_name(move.to_square)

    if board.is_castling(move):
        kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        rank = chess.square_rank(move.from_square)
        r_from = chess.square_name(chess.square(7 if kingside else 0, rank))
        r_to = chess.square_name(chess.square(5 if kingside else 3, rank))
        side_txt = "kingside" if kingside else "queenside"
        return f"Play {side_txt} castling ({san}): move King {fr}→{to} and Rook {r_from}→{r_to}"

    mover = board.piece_at(move.from_square)
    mover_name = PIECE_NAMES.get(mover.piece_type, "Piece") if mover else "Piece"
    promo_txt = f" and promote to {PIECE_NAMES[move.promotion]}" if move.promotion else ""

    if board.is_en_passant(move):
        return f"Play {san}: {mover_name} {fr}→{to} (en passant capture)"
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        victim_name = PIECE_NAMES.get(victim.piece_type, "piece") if victim else "piece"
        return f"Play {san}: {mover_name} takes {victim_name} ({fr}→{to}){promo_txt}"
    return f"Play {san}: {mover_name} {fr}→{to}{promo_txt}"


def is_castling_rook_first_half(board: chess.Board, move: chess.Move) -> bool:
    """True if `move` is a rook move that matches the rook's movement of a currently legal castling move."""
    mover = board.piece_at(move.from_square)
    if mover is None or mover.piece_type != chess.ROOK:
        return False
    if not board.has_castling_rights(board.turn):
        return False
    for legal in board.legal_moves:
        if not board.is_castling(legal):
            continue
        rank = chess.square_rank(legal.from_square)
        kingside = chess.square_file(legal.to_square) > chess.square_file(legal.from_square)
        rook_from = chess.square(7 if kingside else 0, rank)
        rook_to = chess.square(5 if kingside else 3, rank)
        if move.from_square == rook_from and move.to_square == rook_to:
            return True
    return False


@dataclass
class MotionSample:
    is_moving: bool
    still_sec: float
    ready_for_eval: bool
    jumped_squares: int


class FiveSecondLoop:
    """Tracks continuous frame motion, 5-second countdown, 1-second stillness requirement,
    single-flight evaluation locking, castling rook-first hold, and uncertain streak."""

    def __init__(
        self,
        interval_sec: float = 5.0,
        still_required_sec: float = 1.0,
        config: VisionConfig | None = None,
    ) -> None:
        self.config = config or DEFAULT_CONFIG
        self.interval_sec = max(1.0, float(interval_sec))
        self.still_required_sec = max(0.2, float(still_required_sec))
        self.enabled: bool = True

        self._check_lock = threading.Lock()
        self._checking: bool = False
        self._prev_feats: Optional[np.ndarray] = None
        self._is_moving: bool = False
        self._motion_seen: bool = False
        self._still_since: float = time.monotonic()
        self._next_check_at: float = time.monotonic() + self.interval_sec
        self._pending_retry: bool = False

        self.uncertain_streak: int = 0
        self.castling_hold_move: Optional[chess.Move] = None
        self.pause_reason: Optional[str] = None
        self.last_check_ts: Optional[float] = None

    def reset(self, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        self._prev_feats = None
        self._is_moving = False
        self._motion_seen = False
        self._still_since = t
        self._next_check_at = t + self.interval_sec
        self._pending_retry = False
        self.uncertain_streak = 0
        self.castling_hold_move = None
        self.pause_reason = None

    def set_interval(self, interval_sec: float, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        self.interval_sec = max(1.0, min(60.0, float(interval_sec)))
        self._next_check_at = t + self.interval_sec

    def observe_motion(self, frame_bgr: np.ndarray, geom, now: Optional[float] = None) -> MotionSample:
        """Continuously inspect frames to detect hand/piece motion and measure stillness duration."""
        t = time.monotonic() if now is None else now
        feats = square_features(frame_bgr, geom)
        jumps = 0
        if self._prev_feats is not None:
            jumps = int(np.sum(np.abs(feats[:, 3] - self._prev_feats[:, 3]) > self.config.stillness_diff_thr))
        self._prev_feats = feats

        if jumps >= 1:
            self._motion_seen = True

        if jumps > self.config.stillness_max_changed_squares:
            self._is_moving = True
            self._still_since = t
            return MotionSample(is_moving=True, still_sec=0.0, ready_for_eval=False, jumped_squares=jumps)

        if self._is_moving or jumps >= 1:
            self._is_moving = False
            self._still_since = t
        still_sec = max(0.0, t - self._still_since)
        return MotionSample(
            is_moving=False,
            still_sec=still_sec,
            ready_for_eval=still_sec >= self.still_required_sec,
            jumped_squares=jumps,
        )

    def should_run_scheduled_check(self, now: Optional[float] = None) -> bool:
        """True if the board has settled for >= still_required_sec after motion OR the 5-second
        periodic timer elapsed (or a deferred retry is waiting)."""
        if not self.enabled or self._checking:
            return False
        t = time.monotonic() if now is None else now
        still_sec = 0.0 if self._is_moving else max(0.0, t - self._still_since)
        due = t >= self._next_check_at or self._pending_retry or self._motion_seen
        if not due:
            return False
        if self._is_moving or still_sec < self.still_required_sec:
            if t >= self._next_check_at:
                self._pending_retry = True
            return False
        return True

    def try_acquire_check(self) -> bool:
        if not self._check_lock.acquire(blocking=False):
            return False
        if self._checking:
            self._check_lock.release()
            return False
        self._checking = True
        return True

    def release_check(self, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        self.last_check_ts = t
        self._pending_retry = False
        self._motion_seen = False
        self._next_check_at = t + self.interval_sec
        self._checking = False
        if self._check_lock.locked():
            self._check_lock.release()

    def schedule_next(self, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        self._pending_retry = False
        self._next_check_at = t + self.interval_sec

    def get_status(self, now: Optional[float] = None) -> Dict[str, Any]:
        t = time.monotonic() if now is None else now
        still_sec = 0.0 if self._is_moving else max(0.0, t - self._still_since)
        countdown = 0.0 if self._pending_retry else max(0.0, self._next_check_at - t)
        return {
            "enabled": self.enabled,
            "interval_sec": self.interval_sec,
            "still_required_sec": self.still_required_sec,
            "countdown_sec": round(countdown, 1),
            "is_moving": self._is_moving,
            "still_sec": round(still_sec, 2),
            "pending_retry": self._pending_retry,
            "checking": self._checking,
            "uncertain_streak": self.uncertain_streak,
            "castling_hold": self.castling_hold_move.uci() if self.castling_hold_move else None,
            "pause_reason": self.pause_reason,
        }
