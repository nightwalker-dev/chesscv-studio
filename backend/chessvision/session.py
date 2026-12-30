"""High-level API: single Python vision engine talking to the FastAPI backend."""
from __future__ import annotations

from typing import Any, Dict, List

import chess
import numpy as np

from .change import observed_change
from .config import DEFAULT_CONFIG, VisionConfig, log_decision
from .features import square_features
from .geometry import BoardGeometry
from .inference import MoveInferer, MoveResult, piece_dict, state_array
from .model import SquareModel

BRIGHTNESS_COLS = [0, 3, 6]          # L_lo, L_up, texture scale with brightness


class VisionSession:
    def __init__(
        self,
        geom: BoardGeometry,
        model: SquareModel | None = None,
        inferer: MoveInferer | None = None,
        config: VisionConfig | None = None,
    ):
        self.config = config or DEFAULT_CONFIG
        self.geom = geom
        self.model = model or SquareModel()
        self.inferer = inferer or MoveInferer(geom, config=self.config)
        self.prev_frame: np.ndarray | None = None
        self.last_gain: float = 1.0

    # -------------------------------------------------------- state snapshot
    def snapshot(self) -> Dict[str, Any]:
        return {
            "model": self.model.snapshot(),
            "prev_frame": None if self.prev_frame is None else self.prev_frame.copy(),
            "last_gain": float(self.last_gain),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self.model.restore(snap["model"])
        pf = snap.get("prev_frame")
        self.prev_frame = None if pf is None else pf.copy()
        self.last_gain = float(snap.get("last_gain", 1.0))

    # ------------------------------------------------------------------ setup
    def bootstrap(self, frame: np.ndarray, board: chess.Board | None = None) -> List:
        """Learn this board, these pieces and this lighting from a frame of a KNOWN position.
        Uses a two-pass outlier-trimmed fit so up to 6 already-displaced squares cannot corrupt
        the empty/white/black Gaussians."""
        board = board or chess.Board()
        X = square_features(frame, self.geom)
        st = state_array(board)
        vis = self.geom.visibility(piece_dict(board))
        self.model.fit(X, st, vis)

        # Pass 2: trim strong discordant outliers (e.g. if 1-2 pieces were already moved before bootstrap)
        lp0 = SquareModel.log_posterior(self.model.loglik(X), temperature=self.config.temperature)
        discordant = []
        for s in range(64):
            obs = int(np.argmax(lp0[s]))
            conf = float(np.exp(lp0[s, obs]))
            if vis[s] > 0.5 and obs != int(st[s]) and conf > 0.68:
                discordant.append((conf, s))
        if 0 < len(discordant) <= 6:
            w_trim = vis.copy()
            for _, s in discordant:
                w_trim[s] = 0.0
            # Only refit if every present class in `st` still has positive weight
            if all(w_trim[st == c].sum() > 0.5 for c in (0, 1, 2) if np.any(st == c)):
                self.model.fit(X, st, w_trim)

        self.prev_frame = frame.copy()
        self.last_gain = 1.0
        lp, _, _ = self.observe(frame, board)
        suspects = MoveInferer._suspects(board, lp, vis)
        log_decision(
            "bootstrap",
            {
                "fen": board.fen(),
                "visible_squares": int((vis > self.config.visibility_seen_thr).sum()),
                "suspect_count": len(suspects),
            },
            self.config.decision_log_path,
        )
        return suspects

    # ---------------------------------------------------------------- observe
    def observe(self, frame: np.ndarray, board: chess.Board):
        X = square_features(frame, self.geom)
        gain = self.model.estimate_gain(X, state_array(board))
        self.last_gain = gain
        X[:, BRIGHTNESS_COLS] /= gain
        return SquareModel.log_posterior(self.model.loglik(X), temperature=self.config.temperature), gain, X

    # ------------------------------------------------------------------ infer
    def infer(
        self,
        frame: np.ndarray,
        board: chess.Board,
        expected: chess.Move | None = None,
        extra_scores: Dict[str, float] | None = None,
    ) -> MoveResult:
        lp, gain, _ = self.observe(frame, board)
        vis = self.geom.visibility(piece_dict(board))
        change = observed_change(self.prev_frame, frame, self.geom) if self.prev_frame is not None else None
        if expected is not None:
            res = self.inferer.check_expected(board, expected, lp, vis, change, extra_scores=extra_scores)
        else:
            res = self.inferer.infer(board, lp, vis, change, extra_scores=extra_scores)

        top3 = [
            {"move": mv.uci() if mv is not None else None, "score": round(float(sc), 3)}
            for mv, sc in res.ranking[:3]
        ]
        log_decision(
            "infer",
            {
                "fen": board.fen(),
                "expected": expected.uci() if expected else None,
                "status": res.status,
                "move": res.move.uci() if res.move else None,
                "margin": round(float(res.margin), 3),
                "needs_promotion": res.needs_promotion,
                "gain": round(float(gain), 3),
                "changed_fraction": round(float(change.changed_fraction), 5) if change is not None else None,
                "top3": top3,
            },
            self.config.decision_log_path,
        )
        return res

    def confirm(self, frame: np.ndarray, board_after: chess.Board, rate: float | None = None):
        """Call after a move is verified (and pushed on `board_after`): adapts to lighting drift."""
        adapt = self.config.adapt_rate if rate is None else rate
        _, _, X = self.observe(frame, board_after)
        self.model.update(X, state_array(board_after), self.geom.visibility(piece_dict(board_after)), adapt)
        self.prev_frame = frame.copy()
