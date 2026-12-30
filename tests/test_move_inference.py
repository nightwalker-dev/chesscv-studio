"""Unit tests for legal-move matching: castling, en passant, promotion, illegal moves, ties."""

from __future__ import annotations

import chess

from backend.board_vision import SQUARE_NAMES
from backend.move_inference import expected_label, infer_move, verify_expected_board
from backend.recognition import SquareState


def _obs(board: chess.Board, conf: float = 0.96) -> dict[str, SquareState]:
    return {sq: SquareState(expected_label(board, sq), conf) for sq in SQUARE_NAMES}


def test_no_move_on_identical_board():
    b = chess.Board()
    assert infer_move(b, _obs(b)).status == "no_move"


def test_opening_move_and_capture():
    b = chess.Board()
    a = b.copy(); a.push_san("e4")
    r = infer_move(b, _obs(a))
    assert r.status == "ok" and r.move == chess.Move.from_uci("e2e4")

    b.push_san("e4"); b.push_san("d5")
    c = b.copy(); c.push_san("exd5")
    rc = infer_move(b, _obs(c))
    assert rc.status == "ok" and rc.move == chess.Move.from_uci("e4d5")


def test_castling_both_sides():
    b = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    ks = b.copy(); ks.push_uci("e1g1")
    qs = b.copy(); qs.push_uci("e1c1")
    assert infer_move(b, _obs(ks)).move == chess.Move.from_uci("e1g1")
    assert infer_move(b, _obs(qs)).move == chess.Move.from_uci("e1c1")


def test_en_passant():
    b = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2")
    a = b.copy(); a.push_uci("e5d6")
    r = infer_move(b, _obs(a))
    assert r.status == "ok" and r.move == chess.Move.from_uci("e5d6")


def test_promotion_prompt_and_choice():
    b = chess.Board("7k/P7/8/8/8/8/8/4K3 w - - 0 1")
    a = b.copy(); a.push_uci("a7a8q")
    obs = _obs(a)
    r_prompt = infer_move(b, obs)
    assert r_prompt.status == "promotion_needed"
    assert len(r_prompt.promotion_options) == 4
    r_n = infer_move(b, obs, promotion_choice=chess.KNIGHT)
    assert r_n.status == "ok" and r_n.move == chess.Move.from_uci("a7a8n")


def test_illegal_moves_explained():
    b = chess.Board()
    obs = _obs(b)
    obs["a2"] = SquareState("empty", 0.96)
    obs["a5"] = SquareState("white", 0.96)
    r = infer_move(b, obs)
    assert r.status == "illegal" and "a2" in r.reason and "a5" in r.reason

    obs2 = _obs(b)
    obs2["e7"] = SquareState("empty", 0.96)
    obs2["e5"] = SquareState("black", 0.96)
    r2 = infer_move(b, obs2)
    assert r2.status == "illegal" and "White's turn" in r2.reason

    pin = chess.Board("4r2k/8/8/8/8/8/4B3/4K3 w - - 0 1")
    obs3 = _obs(pin)
    obs3["e2"] = SquareState("empty", 0.96)
    obs3["d3"] = SquareState("white", 0.96)
    r3 = infer_move(pin, obs3)
    assert r3.status == "illegal" and "check" in r3.reason.lower()


def test_ties_and_low_confidence():
    b = chess.Board()
    obs = _obs(b, conf=0.95)
    for sq, lbl in (("e2", "empty"), ("e4", "white"), ("d2", "empty"), ("d4", "white")):
        obs[sq] = SquareState(lbl, 0.55)
    r = infer_move(b, obs, min_margin=0.05)
    assert r.status in ("ambiguous", "illegal", "low_confidence")


def test_verify_expected_board():
    b = chess.Board(); b.push_san("e4")
    ok, ratio, bad = verify_expected_board(b, _obs(b))
    assert ok and ratio == 1.0 and bad == []
    ok2, ratio2, bad2 = verify_expected_board(b, _obs(chess.Board()))
    assert ratio2 < 1.0 and set(bad2) == {"e2", "e4"}
