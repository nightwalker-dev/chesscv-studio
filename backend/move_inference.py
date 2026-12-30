"""Move inference by matching observed 64-square state against every legal move."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import chess

from backend.board_vision import SQUARE_NAMES
from backend.recognition import SquareState

PIECE_TYPE_NAMES: Dict[chess.PieceType, str] = {
    chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
    chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king",
}
PROMOTION_PIECES: List[chess.PieceType] = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]


@dataclass(frozen=True)
class MoveCandidate:
    move: chess.Move
    score: float
    exact_ratio: float
    affected_ok: bool


@dataclass(frozen=True)
class MoveInferenceResult:
    status: str  # ok | no_move | ambiguous | low_confidence | illegal | promotion_needed
    move: Optional[chess.Move] = None
    confidence: float = 0.0
    margin: float = 0.0
    reason: str = ""
    candidates: List[MoveCandidate] = field(default_factory=list)
    promotion_options: List[chess.PieceType] = field(default_factory=list)


def expected_label(board: chess.Board, sq_name: str) -> str:
    piece = board.piece_at(chess.parse_square(sq_name))
    if piece is None:
        return "empty"
    return "white" if piece.color == chess.WHITE else "black"


def move_affected_squares(board: chess.Board, move: chess.Move) -> Set[str]:
    affected = {chess.square_name(move.from_square), chess.square_name(move.to_square)}
    if board.is_en_passant(move):
        cap_sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        affected.add(chess.square_name(cap_sq))
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        affected.add(chess.square_name(chess.square(7 if kingside else 0, rank)))
        affected.add(chess.square_name(chess.square(5 if kingside else 3, rank)))
    return affected


def _score_match(
    board: chess.Board, observed: Dict[str, SquareState], affected: Optional[Set[str]] = None
) -> Tuple[float, float, bool]:
    total_w = 0.0
    matched_w = 0.0
    hits = 0
    total = 0
    aff_ok = True
    for sq_name in SQUARE_NAMES:
        st = observed.get(sq_name)
        if st is None:
            continue
        total += 1
        exp = expected_label(board, sq_name)
        is_aff = affected is not None and sq_name in affected
        w = max(0.15, float(st.confidence)) * (2.5 if is_aff else 1.0)
        total_w += w
        if st.label == exp:
            hits += 1
            mult = 1.0
            if st.piece_type is not None and st.piece_type_confidence >= 0.45:
                p = board.piece_at(chess.parse_square(sq_name))
                exp_pt = PIECE_TYPE_NAMES[p.piece_type] if p is not None else None
                mult = (1.0 + 0.15 * st.piece_type_confidence) if exp_pt == st.piece_type else max(0.65, 1.0 - 0.25 * st.piece_type_confidence)
            matched_w += w * mult
        elif is_aff:
            aff_ok = False
    if total == 0 or total_w <= 0.0:
        return 0.0, 0.0, False
    return min(1.0, matched_w / total_w), hits / total, aff_ok


def _explain_illegal(board: chess.Board, observed: Dict[str, SquareState]) -> str:
    dep, arr, flip = [], [], []
    for sq in SQUARE_NAMES:
        st = observed.get(sq)
        if st is None:
            continue
        exp = expected_label(board, sq)
        if st.label == exp:
            continue
        if exp != "empty" and st.label == "empty":
            dep.append(sq)
        elif exp == "empty" and st.label != "empty":
            arr.append(sq)
        else:
            flip.append(sq)

    if len(dep) == 1 and len(arr) == 1 and not flip:
        src, dst = chess.parse_square(dep[0]), chess.parse_square(arr[0])
        pseudo = chess.Move(src, dst)
        p = board.piece_at(src)
        if p is not None and p.color != board.turn:
            side = "White" if board.turn == chess.WHITE else "Black"
            return f"Piece moved from {dep[0]} to {arr[0]}, but it is {side}'s turn."
        if board.is_pseudo_legal(pseudo) and not board.is_legal(pseudo):
            return f"Piece moved from {dep[0]} to {arr[0]}, which leaves your king in check."
        return f"Piece moved from {dep[0]} to {arr[0]} — not a legal move."

    if len(dep) == 1 and len(flip) == 1 and not arr:
        src, dst = chess.parse_square(dep[0]), chess.parse_square(flip[0])
        pseudo = chess.Move(src, dst)
        p = board.piece_at(src)
        if p is not None and p.color != board.turn:
            side = "White" if board.turn == chess.WHITE else "Black"
            return f"Illegal capture {dep[0]}x{flip[0]}: it is {side}'s turn."
        if board.is_pseudo_legal(pseudo) and not board.is_legal(pseudo):
            return f"Illegal capture {dep[0]}x{flip[0]}: leaves your king in check."
        return f"Illegal capture {dep[0]}x{flip[0]}: not legal from this position."

    n = len(dep) + len(arr) + len(flip)
    return f"{n} squares differ (vacated={dep[:4]}, filled={arr[:4]}, changed={flip[:4]}) — no legal move matches."


def infer_move(
    board: chess.Board,
    observed: Dict[str, SquareState],
    min_confidence: float = 0.88,
    min_margin: float = 0.025,
    promotion_choice: Optional[chess.PieceType] = None,
) -> MoveInferenceResult:
    """Match ``observed`` against every legal move from ``board``."""
    no_score, no_ratio, _ = _score_match(board, observed)
    if no_ratio >= 0.985:
        return MoveInferenceResult("no_move", confidence=round(no_score, 4), reason="Board matches current position — waiting for your move.")

    candidates: List[MoveCandidate] = []
    for move in board.legal_moves:
        aff = move_affected_squares(board, move)
        after = board.copy(stack=False)
        after.push(move)
        sc, er, aok = _score_match(after, observed, affected=aff)
        candidates.append(MoveCandidate(move, sc, er, aok))

    if not candidates:
        return MoveInferenceResult("no_move", confidence=round(no_ratio, 4), reason="No legal moves available.")

    candidates.sort(key=lambda c: (c.score, c.exact_ratio, int(c.affected_ok)), reverse=True)
    best = candidates[0]

    if best.move.promotion is not None:
        same_dest = [c for c in candidates if c.move.from_square == best.move.from_square and c.move.to_square == best.move.to_square and c.move.promotion is not None]
        others = [c for c in candidates if not (c.move.from_square == best.move.from_square and c.move.to_square == best.move.to_square)]
        margin = best.score - (others[0].score if others else 0.0)
        if not best.affected_ok or best.exact_ratio < 0.92:
            return MoveInferenceResult("illegal", confidence=round(best.score, 4), margin=round(margin, 4), reason=_explain_illegal(board, observed), candidates=candidates[:5])
        if best.score < min_confidence:
            return MoveInferenceResult("low_confidence", confidence=round(best.score, 4), margin=round(margin, 4), reason="Low confidence on promotion — please retake snapshot.", candidates=candidates[:5])
        if margin < min_margin:
            return MoveInferenceResult("ambiguous", confidence=round(best.score, 4), margin=round(margin, 4), reason=f"Ambiguous between {best.move.uci()} and {others[0].move.uci()}.", candidates=candidates[:5])
        if promotion_choice is not None:
            for c in same_dest:
                if c.move.promotion == promotion_choice:
                    return MoveInferenceResult("ok", move=c.move, confidence=round(c.score, 4), margin=round(margin, 4), reason=f"Matched promotion {board.san(c.move)}.", candidates=candidates[:5])
        return MoveInferenceResult("promotion_needed", confidence=round(best.score, 4), margin=round(margin, 4), reason=f"Promotion on {chess.square_name(best.move.to_square)} — choose Q, R, B, or N.", candidates=candidates[:5], promotion_options=PROMOTION_PIECES.copy())

    runner = candidates[1] if len(candidates) > 1 else None
    margin = best.score - (runner.score if runner else 0.0)

    if not best.affected_ok or best.exact_ratio < 0.92:
        return MoveInferenceResult("illegal", confidence=round(best.score, 4), margin=round(margin, 4), reason=_explain_illegal(board, observed), candidates=candidates[:5])
    if best.score < min_confidence:
        return MoveInferenceResult("low_confidence", move=best.move, confidence=round(best.score, 4), margin=round(margin, 4), reason=f"Low confidence ({best.score:.0%}) for {board.san(best.move)}. Retake or confirm.", candidates=candidates[:5])
    if runner is not None and margin < min_margin:
        return MoveInferenceResult("ambiguous", move=best.move, confidence=round(best.score, 4), margin=round(margin, 4), reason=f"Tie between {board.san(best.move)} and {board.san(runner.move)}. Please confirm or retake.", candidates=candidates[:5])
    return MoveInferenceResult("ok", move=best.move, confidence=round(best.score, 4), margin=round(margin, 4), reason=f"Verified {board.san(best.move)} ({best.score:.0%}).", candidates=candidates[:5])


def verify_expected_board(
    expected_board: chess.Board,
    observed: Dict[str, SquareState],
    min_match_ratio: float = 0.94,
) -> Tuple[bool, float, List[str]]:
    mismatched: List[str] = []
    hits = total = 0
    for sq in SQUARE_NAMES:
        st = observed.get(sq)
        if st is None:
            continue
        total += 1
        if st.label == expected_label(expected_board, sq):
            hits += 1
        else:
            mismatched.append(sq)
    ratio = hits / total if total > 0 else 0.0
    return (ratio >= min_match_ratio and len(mismatched) <= 2), ratio, mismatched
