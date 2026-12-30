"""Move inference: which LEGAL move best explains what the camera sees?"""
from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from .change import ChangeEvidence, f1, predicted_mask
from .config import DEFAULT_CONFIG, VisionConfig
from .model import BLACK, EMPTY, WHITE


def state_array(board: chess.Board) -> np.ndarray:
    st = np.zeros(64, np.int64)
    for s, p in board.piece_map().items():
        st[s] = WHITE if p.color else BLACK
    return st


def piece_dict(board: chess.Board) -> dict:
    return {s: p.piece_type for s, p in board.piece_map().items()}


@dataclass
class MoveResult:
    status: str                              # "move" | "none" | "uncertain" | "wrong_move"
    move: chess.Move | None = None
    margin: float = 0.0
    ranking: list = field(default_factory=list)      # [(move or None, score)], best first
    suspects: list = field(default_factory=list)     # [(sq, expected, obs, conf)]
    needs_promotion: bool = False
    expected_move: chess.Move | None = None

    def describe(self, board: chess.Board) -> str:
        if self.status == "move" and self.needs_promotion:
            return "Promotion detected: which piece did you choose?"
        if self.status == "move" and self.move is not None:
            return f"Detected {board.san(self.move)} (confidence margin {self.margin:.1f})"
        if self.status == "wrong_move":
            exp = board.san(self.expected_move) if self.expected_move and self.expected_move in board.legal_moves else (self.expected_move.uci() if self.expected_move else "the engine move")
            got = board.san(self.move) if self.move and self.move in board.legal_moves else (self.move.uci() if self.move else "a different move")
            return f"Wrong move on board: saw {got}, expected {exp}. Please play {exp}."
        if self.status == "none":
            return "No change on the board yet"
        names = ", ".join(chess.square_name(s) for s, *_ in self.suspects[:4]) or "unclear"
        return f"Not sure what happened (check: {names}). Re-take or fix the board."


class MoveInferer:
    def __init__(
        self,
        geom,
        accept_margin: float | None = None,
        clip: float | None = None,
        change_weight: float | None = None,
        no_change_fraction: float | None = None,
        config: VisionConfig | None = None,
    ):
        cfg = config or DEFAULT_CONFIG
        self.geom = geom
        self.accept_margin = cfg.accept_margin if accept_margin is None else accept_margin
        self.clip = cfg.clip if clip is None else clip
        self.change_weight = cfg.change_weight if change_weight is None else change_weight
        self.no_change_fraction = cfg.no_change_fraction if no_change_fraction is None else no_change_fraction

    def infer(
        self,
        board: chess.Board,
        logpost: np.ndarray,
        vis: np.ndarray | None = None,
        change: ChangeEvidence | None = None,
        extra_scores: dict | None = None,
    ) -> MoveResult:
        """logpost: (64,3) tempered log-posterior of {empty,white,black} per square."""
        if vis is None:
            vis = self.geom.visibility(piece_dict(board))
        lp = np.maximum(logpost, -self.clip)
        idx = np.arange(64)
        hyps = [(None, state_array(board))]
        for mv in board.legal_moves:
            if mv.promotion not in (None, chess.QUEEN):
                continue
            b2 = board.copy(stack=False)
            b2.push(mv)
            hyps.append((mv, state_array(b2)))
        scores = [float(np.sum(vis * lp[idx, st])) for _, st in hyps]
        if change is not None:
            for i, (mv, _) in enumerate(hyps):
                if mv is None:
                    scores[i] += self.change_weight if change.changed_fraction < self.no_change_fraction else 0.0
                else:
                    scores[i] += self.change_weight * f1(change.mask, predicted_mask(board, mv, self.geom, change))
        if extra_scores:
            for i, (mv, _) in enumerate(hyps):
                key = "none" if mv is None else mv.uci()
                if key in extra_scores:
                    scores[i] += float(extra_scores[key])
                elif mv is not None and mv.promotion == chess.QUEEN and mv.uci()[:4] in extra_scores:
                    scores[i] += float(extra_scores[mv.uci()[:4]])
        order = np.argsort(scores)[::-1]
        ranking = [(hyps[i][0], scores[i]) for i in order]
        margin = scores[order[0]] - scores[order[1]] if len(order) > 1 else 99.0
        best_move = ranking[0][0]
        suspects = self._suspects(board, logpost, vis)
        if best_move is None:
            return MoveResult("none", None, margin, ranking, suspects)
        status = "move" if margin >= self.accept_margin else "uncertain"
        res = MoveResult(status, best_move if status == "move" else None, margin, ranking, suspects)
        res.needs_promotion = bool(status == "move" and best_move.promotion)
        return res

    def check_expected(
        self,
        board: chess.Board,
        move: chess.Move,
        logpost: np.ndarray,
        vis: np.ndarray | None = None,
        change: ChangeEvidence | None = None,
        extra_scores: dict | None = None,
    ) -> MoveResult:
        """Did the human copy the engine's move onto the physical board correctly?"""
        res = self.infer(board, logpost, vis, change, extra_scores=extra_scores)
        res.expected_move = move
        if res.status == "move" and res.move != move:
            res.status = "wrong_move"
        return res

    @staticmethod
    def _suspects(board: chess.Board, logpost: np.ndarray, vis: np.ndarray):
        st = state_array(board)
        out = []
        for s in range(64):
            obs = int(np.argmax(logpost[s]))
            conf = float(np.exp(logpost[s, obs]))
            if obs != st[s] and vis[s] > 0.5 and conf > 0.6:
                out.append((s, int(st[s]), obs, conf))
        return sorted(out, key=lambda t: -t[3])
