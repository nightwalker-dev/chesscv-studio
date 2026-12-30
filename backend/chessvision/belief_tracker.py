"""Sequential Bayesian / Hidden-Markov board belief filter + online Contextual UCB (RL) policy.

Addresses two core physical-chessboard computer-vision challenges:
1. Row-over-row 3D occlusion: when a piece is hidden behind a taller foreground piece
   (low visibility `v_s`), observation noise must NEVER erase or flicker the piece.
   Belief inertia scales with `(1 - alpha_max * v_s^2)` while `BodyTracker` unwarped
   crown similarity reinforces hidden-piece persistence.
2. Zero-hallucination temporal filtering & online adaptation: transient 1-frame detector
   hallucinations on empty squares are suppressed by temporal log-belief priors, and a
   Contextual Upper-Confidence-Bound (UCB1) bandit adapts `(accept_margin, belief_weight)`
   online across `(visibility, glare, detector_agreement)` contexts within strict legal-move
   safety bounds.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

from .geometry import BoardGeometry
from .inference import piece_dict
from .yolo_classes import NUM_CLASSES, SHORT_LABEL, YOLO_CLASSES, chess_piece_to_name, piece_to_class_id
from .yolo_detector import ConsensusSquare

EMPTY_CLS = NUM_CLASSES       # 12
TOTAL_STATES = NUM_CLASSES + 1  # 13 (0..5 white P..K, 6..11 black P..K, 12 empty)


def _log_normalize(log_p: np.ndarray) -> np.ndarray:
    m = np.max(log_p, axis=-1, keepdims=True)
    shifted = log_p - m
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True) + 1e-12)


class BayesianBoardBelief:
    """64 x 13 Hidden-Markov log-belief filter over {12 piece classes + empty}."""

    def __init__(self, alpha_max: float = 0.48) -> None:
        self.alpha_max = float(np.clip(alpha_max, 0.10, 0.85))
        self.log_belief = np.full((64, TOTAL_STATES), -math.log(TOTAL_STATES), dtype=np.float64)
        self.initialized: bool = False
        self.updates_count: int = 0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "log_belief": self.log_belief.copy(),
            "initialized": bool(self.initialized),
            "updates_count": int(self.updates_count),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self.log_belief = np.asarray(snap["log_belief"], dtype=np.float64).copy()
        self.initialized = bool(snap.get("initialized", True))
        self.updates_count = int(snap.get("updates_count", 0))

    def reset(self, board: chess.Board) -> None:
        """Anchor 64x13 belief to a known `python-chess` board position."""
        probs = np.full((64, TOTAL_STATES), 0.03 / (TOTAL_STATES - 1), dtype=np.float64)
        for sq in range(64):
            p = board.piece_at(sq)
            idx = EMPTY_CLS if p is None else piece_to_class_id(p)
            probs[sq, idx] = 0.97
        self.log_belief = _log_normalize(np.log(probs))
        self.initialized = True
        self.updates_count = 0

    def transition_after_move(
        self,
        board_before: chess.Board,
        move: chess.Move,
        board_after: chess.Board,
    ) -> None:
        """Propagate belief mass through a verified legal move (including castling, en passant, promotion)."""
        if not self.initialized:
            self.reset(board_after)
            return

        prev = self.log_belief.copy()
        fr, to = move.from_square, move.to_square

        # Vacated origin square transitions to strong empty prior
        empty_vec = np.full(TOTAL_STATES, math.log(0.04 / (TOTAL_STATES - 1)), dtype=np.float64)
        empty_vec[EMPTY_CLS] = math.log(0.96)

        if move.promotion is not None:
            mover = board_after.piece_at(to)
            promo_vec = np.full(TOTAL_STATES, math.log(0.04 / (TOTAL_STATES - 1)), dtype=np.float64)
            if mover is not None:
                promo_vec[piece_to_class_id(mover)] = math.log(0.96)
            self.log_belief[to] = _log_normalize(promo_vec)
        else:
            # Transport piece identity belief from `fr` to `to`, reinforced by post-move game state
            dest_p = board_after.piece_at(to)
            prior_vec = prev[fr].copy()
            if dest_p is not None:
                prior_vec[piece_to_class_id(dest_p)] += 1.25
            self.log_belief[to] = _log_normalize(prior_vec)

        self.log_belief[fr] = _log_normalize(empty_vec)

        if board_before.is_en_passant(move):
            ep_sq = chess.square(chess.square_file(to), chess.square_rank(fr))
            self.log_belief[ep_sq] = _log_normalize(empty_vec)

        if board_before.is_castling(move):
            rk = chess.square_rank(fr)
            kingside = chess.square_file(to) > chess.square_file(fr)
            r_fr = chess.square(7 if kingside else 0, rk)
            r_to = chess.square(5 if kingside else 3, rk)
            self.log_belief[r_to] = _log_normalize(prev[r_fr])
            self.log_belief[r_fr] = _log_normalize(empty_vec)

    def update_observation(
        self,
        board: chess.Board,
        geom: BoardGeometry,
        logpost_3: Optional[np.ndarray],
        yolo_consensus: Dict[int, ConsensusSquare],
        body_matches: Optional[Dict[int, bool]] = None,
    ) -> np.ndarray:
        """Fuse SquareModel (3-class LAB color), YOLO26s (12-class), and BodyTracker with
        visibility-squared occlusion compensation `alpha_s = alpha_max * v_s^2`."""
        if not self.initialized:
            self.reset(board)

        vis = geom.visibility(piece_dict(board))
        obs_ll = np.zeros((64, TOTAL_STATES), dtype=np.float64)

        # 1. Color/occupancy likelihood from SquareModel (0=empty, 1=white, 2=black)
        if logpost_3 is not None:
            obs_ll[:, EMPTY_CLS] += logpost_3[:, 0]
            # Split white probability across white piece types (0..5), black across (6..11),
            # keeping current game-piece type slightly favored among same-color classes
            obs_ll[:, 0:6] += (logpost_3[:, 1:2] - math.log(6.0))
            obs_ll[:, 6:12] += (logpost_3[:, 2:3] - math.log(6.0))
            for sq, p in board.piece_map().items():
                obs_ll[sq, piece_to_class_id(p)] += math.log(3.5)

        # 2. 12-class YOLO consensus likelihood
        for sq, det in yolo_consensus.items():
            cf = float(np.clip(det.confidence, 0.05, 0.99))
            obs_ll[sq, det.class_id] += 2.4 * cf
            # Same-color sibling classes get mild support; empty & opposite color are penalized
            if det.class_id < 6:
                obs_ll[sq, 0:6] += 0.55 * cf
                obs_ll[sq, 6:13] -= 1.1 * cf
            else:
                obs_ll[sq, 6:12] += 0.55 * cf
                obs_ll[sq, 0:6] -= 1.1 * cf
                obs_ll[sq, EMPTY_CLS] -= 1.1 * cf

        # 3. Unwarped upper-body continuity (`BodyTracker`) protects occluded squares behind front ranks
        if body_matches:
            for sq, matched in body_matches.items():
                gp = board.piece_at(sq)
                if matched and gp is not None:
                    obs_ll[sq, piece_to_class_id(gp)] += 1.6
                    obs_ll[sq, EMPTY_CLS] -= 1.8

        obs_ll = _log_normalize(obs_ll)

        # 4. Occlusion-compensated temporal update: hidden squares keep strong prior memory
        v_clamped = np.clip(vis.astype(np.float64), 0.08, 1.0)
        alpha = (self.alpha_max * (v_clamped ** 2)).reshape(64, 1)
        self.log_belief = _log_normalize((1.0 - alpha) * self.log_belief + alpha * obs_ll)
        self.updates_count += 1
        return np.exp(self.log_belief)

    def score_legal_moves(self, board: chess.Board, weight: float = 0.35) -> Dict[str, float]:
        """Compute log-Bayes move bonus for each legal move from the filtered 64x13 belief."""
        if not self.initialized or weight <= 0.0:
            return {}
        probs = np.exp(self.log_belief)
        p_white = probs[:, 0:6].sum(axis=1)
        p_black = probs[:, 6:12].sum(axis=1)
        p_empty = probs[:, EMPTY_CLS]

        scores: Dict[str, float] = {}
        for mv in board.legal_moves:
            mover = board.piece_at(mv.from_square)
            if mover is None:
                continue
            fr, to = mv.from_square, mv.to_square
            target_cls = piece_to_class_id(
                chess.Piece(mv.promotion or mover.piece_type, mover.color)
            )
            p_col_to = float(p_white[to] if mover.color == chess.WHITE else p_black[to])
            p_cls_to = float(probs[to, target_cls])
            p_emp_fr = float(p_empty[fr])
            # Positive evidence when origin looks vacated AND destination has mover's color/type
            raw = (p_emp_fr - 0.35) + 0.85 * (p_col_to - 0.25) + 0.55 * p_cls_to
            scores[mv.uci()] = round(float(weight * raw), 3)
        return scores

    def summarize_squares(self) -> List[Dict[str, Any]]:
        probs = np.exp(self.log_belief)
        rows: List[Dict[str, Any]] = []
        all_names = list(YOLO_CLASSES) + ["empty"]
        for sq in range(64):
            cid = int(np.argmax(probs[sq]))
            cname = all_names[cid]
            if cid == EMPTY_CLS:
                continue
            rows.append({
                "square": chess.square_name(sq),
                "class_name": cname,
                "short": SHORT_LABEL[cname],
                "belief": round(float(probs[sq, cid]), 3),
            })
        return rows


class ContextualMoveBandit:
    """Online Contextual UCB1 (reinforcement learning) decision policy for move verification.

    Context: `(vis_tier, glare_tier, agreement_tier)`
    Arms: safe `(accept_margin, belief_fusion_weight)` pairs bounded within `[3.4, 4.8]`.
    Rewards:
      +1.0 on verified move with clean post-move margin
      -0.5 on uncertain retry
      -1.0 when player immediately undoes an accepted move
    """

    ARMS: Tuple[Tuple[float, float], ...] = (
        (3.5, 0.45),
        (3.8, 0.35),
        (4.1, 0.28),
        (4.5, 0.20),
    )

    def __init__(self, store_path: str | Path = "data/rl_move_policy.json") -> None:
        self.store_path = Path(store_path)
        self.counts: Dict[str, List[int]] = {}
        self.rewards: Dict[str, List[float]] = {}
        self.total_steps: int = 0
        self._last_ctx: Optional[str] = None
        self._last_arm: int = 1
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            return
        try:
            data = json.loads(self.store_path.read_text(encoding="utf-8"))
            self.counts = {k: list(map(int, v)) for k, v in data.get("counts", {}).items()}
            self.rewards = {k: list(map(float, v)) for k, v in data.get("rewards", {}).items()}
            self.total_steps = int(data.get("total_steps", 0))
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(
                json.dumps(
                    {
                        "counts": self.counts,
                        "rewards": {k: [round(x, 3) for x in v] for k, v in self.rewards.items()},
                        "total_steps": self.total_steps,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

    @staticmethod
    def context_key(visible_squares: int, glare_fraction: float, yolo_has_detections: bool) -> str:
        vis_t = "high_vis" if visible_squares >= 50 else ("mid_vis" if visible_squares >= 38 else "low_vis")
        glare_t = "glare" if glare_fraction > 0.025 else "clean"
        det_t = "yolo" if yolo_has_detections else "lab_only"
        return f"{vis_t}:{glare_t}:{det_t}"

    def select_parameters(
        self,
        visible_squares: int = 44,
        glare_fraction: float = 0.0,
        yolo_has_detections: bool = True,
    ) -> Tuple[float, float, int]:
        """Select `(accept_margin, belief_weight, arm_idx)` via UCB1."""
        ctx = self.context_key(visible_squares, glare_fraction, yolo_has_detections)
        n_arms = len(self.ARMS)
        if ctx not in self.counts or len(self.counts[ctx]) != n_arms:
            # Warm-start prior favoring balanced arm 1 (3.8, 0.35)
            self.counts[ctx] = [1, 2, 1, 1]
            self.rewards[ctx] = [0.65, 1.50, 0.65, 0.60]

        c_arr = self.counts[ctx]
        r_arr = self.rewards[ctx]
        tot = sum(c_arr)
        best_arm = 1
        best_ucb = -1e9
        for i in range(n_arms):
            mean_r = r_arr[i] / max(1, c_arr[i])
            bonus = 0.35 * math.sqrt(math.log(max(2, tot)) / max(1, c_arr[i]))
            ucb = mean_r + bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_arm = i

        self._last_ctx = ctx
        self._last_arm = best_arm
        margin, b_weight = self.ARMS[best_arm]
        return margin, b_weight, best_arm

    def record_outcome(self, reward: float, save: bool = True) -> None:
        if self._last_ctx is None or not math.isfinite(reward):
            return
        ctx = self._last_ctx
        arm = self._last_arm
        if ctx in self.counts and 0 <= arm < len(self.ARMS):
            self.counts[ctx][arm] += 1
            self.rewards[ctx][arm] += float(np.clip(reward, -1.5, 1.5))
            self.total_steps += 1
            if save:
                self._save()

    def summary(self) -> Dict[str, Any]:
        margin, bw = self.ARMS[self._last_arm]
        return {
            "policy": "Contextual-UCB1",
            "active_context": self._last_ctx,
            "active_arm": self._last_arm,
            "accept_margin": margin,
            "belief_weight": bw,
            "online_updates": self.total_steps,
        }
