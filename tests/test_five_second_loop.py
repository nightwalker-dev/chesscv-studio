"""Tests for the 5-second game loop:
- same move never applied twice & single-flight lock
- wrong AI move (game not updated, correction guidance)
- hand over the board (deferred until still >= 1s)
- castling rook-first hold (wait 1 extra check)
- player promotion + AI under-promotion confirmation
- 3 uncertain reads in a row naming unclear squares
- AI plays first when player is Black
- auto-pause on camera disconnect + auto-save after every verified move
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import chess
import cv2
import numpy as np

from backend.board_vision import BoardVision
from backend.camera import CameraService
from backend.chessvision import (
    BoardGeometry,
    FiveSecondLoop,
    MoveResult,
    describe_move_words,
    normalize_and_snap_corners,
)
from backend.db import Database
from backend.game import GameManager
from backend.recognition import BoardRecognizer
from tests.test_chessvision_integration import DEFAULT_CORNERS, render_board_frame


class _ScriptedEngine:
    is_available = True

    def __init__(self, moves: list[str]):
        self._moves = list(moves)
        self.calls = 0

    def configure(self, _settings):
        pass

    def choose_move(self, board: chess.Board) -> Optional[chess.Move]:
        self.calls += 1
        while self._moves:
            mv = chess.Move.from_uci(self._moves.pop(0))
            if mv in board.legal_moves:
                return mv
        return next(iter(board.legal_moves), None)

    def analyse(self, _board: chess.Board):
        return 0.0, ""


def _make_manager(tmp_path: Path, ai_moves: list[str], color: str = "white", fen: Optional[str] = None):
    db = Database(tmp_path / "loop.db")
    bv = BoardVision(tmp_path / "bv.json")
    cam = CameraService(source="mock")
    rec = BoardRecognizer()
    eng = _ScriptedEngine(ai_moves)
    gm = GameManager(db=db, camera=cam, vision=bv, recognizer=rec, engine=eng)  # type: ignore[arg-type]
    gm.cv_cal_path = tmp_path / "cv_cal.json"
    gm.cv_set_geometry(DEFAULT_CORNERS.tolist(), save=False)
    gm.new_game(color=color)
    # Bootstrap with standard start first so all 3 classes are learned, then optionally switch FEN
    start_frame = render_board_frame(chess.Board(), DEFAULT_CORNERS)
    gm.cv_bootstrap(start_frame)
    if fen is not None:
        gm.board = chess.Board(fen)
        gm.pending_engine_move = None
        gm.pending_engine_move_unpushed = False
        gm.phase = "player_turn"
        f_fen = render_board_frame(gm.board, DEFAULT_CORNERS)
        gm.vision_session.prev_frame = f_fen.copy()
        gm.body_tracker.bootstrap(f_fen, gm.vision_session.geom, gm.board, gain=1.0)
    return gm, eng


def test_same_move_never_applied_twice_and_autosaves(tmp_path: Path):
    gm, eng = _make_manager(tmp_path, ["g8f6"], color="white")
    b1 = gm.board.copy()
    b1.push_uci("e2e4")
    f1 = render_board_frame(b1, DEFAULT_CORNERS)

    r1 = gm.cv_process_frame(f1)
    assert r1["status"] == "move"
    assert r1["move"] == "e2e4"
    assert len(gm.moves_log) == 1
    assert gm.recorded_game_id is not None  # auto-saved after verified player move
    assert eng.calls == 1
    assert gm.phase == "copy_engine_move"
    assert gm.pending_engine_move == chess.Move.from_uci("g8f6")

    # Re-evaluating the exact same frame must NOT apply e2e4 again or re-ask AI
    r_dup = gm.cv_process_frame(f1)
    assert r_dup["status"] == "none"
    assert len(gm.moves_log) == 1
    assert eng.calls == 1

    # Single-flight check lock prevents two concurrent checks
    assert gm.loop.try_acquire_check() is True
    r_busy = gm.cv_process_frame(f1)
    assert r_busy["status"] == "busy"
    gm.loop.release_check()


def test_wrong_ai_move_does_not_update_game_then_correct_move_verifies(tmp_path: Path):
    gm, _ = _make_manager(tmp_path, ["g8f6"], color="white")
    b1 = gm.board.copy()
    b1.push_uci("e2e4")
    f1 = render_board_frame(b1, DEFAULT_CORNERS)
    assert gm.cv_process_frame(f1)["status"] == "move"
    fen_before_ai = gm.board.fen()

    # Player accidentally plays b8c6 instead of AI's g8f6
    b_wrong = b1.copy()
    b_wrong.push_uci("b8c6")
    f_wrong = render_board_frame(b_wrong, DEFAULT_CORNERS)
    r_wrong = gm.cv_process_frame(f_wrong)
    assert r_wrong["status"] == "wrong_move"
    assert "g8" in r_wrong["message"] and "f6" in r_wrong["message"]
    assert gm.board.fen() == fen_before_ai  # game NOT updated
    assert gm.pending_engine_move == chess.Move.from_uci("g8f6")

    # Player fixes board and plays g8f6
    b_right = b1.copy()
    b_right.push_uci("g8f6")
    f_right = render_board_frame(b_right, DEFAULT_CORNERS)
    r_right = gm.cv_process_frame(f_right)
    assert r_right["status"] == "engine_move_verified"
    assert gm.phase == "player_turn"
    assert len(gm.moves_log) == 2
    saved = gm.db.get_game(gm.recorded_game_id)
    assert saved is not None and saved["moves_count"] == 2


def test_hand_over_board_defers_5s_check_until_settled_1s():
    geom = BoardGeometry(DEFAULT_CORNERS)
    loop = FiveSecondLoop(interval_sec=5.0, still_required_sec=1.0)
    b = chess.Board()
    still_f = render_board_frame(b, DEFAULT_CORNERS)
    hand_f = still_f.copy()
    cv2.rectangle(hand_f, (240, 180), (560, 480), (210, 165, 130), -1)

    t0 = 100.0
    loop.reset(now=t0)
    loop.observe_motion(still_f, geom, now=t0)
    assert loop.should_run_scheduled_check(now=t0 + 4.0) is False

    # At t=5.0s, hand is over the board -> deferred!
    loop.observe_motion(hand_f, geom, now=t0 + 5.0)
    assert loop.should_run_scheduled_check(now=t0 + 5.0) is False
    assert loop.get_status(now=t0 + 5.0)["pending_retry"] is True

    # Hand leaves at t=5.4s (transition frame = motion), becomes still at t=5.6s
    loop.observe_motion(still_f, geom, now=t0 + 5.4)
    loop.observe_motion(still_f, geom, now=t0 + 5.6)
    assert loop.should_run_scheduled_check(now=t0 + 6.2) is False

    # At t=6.7s (1.1s still since t=5.6s) -> ready to retry immediately!
    loop.observe_motion(still_f, geom, now=t0 + 6.7)
    assert loop.should_run_scheduled_check(now=t0 + 6.7) is True


def test_castling_rook_first_waits_one_check_then_accepts_castling(tmp_path: Path):
    fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
    gm, _ = _make_manager(tmp_path, ["a7a6"], color="white", fen=fen)

    # First check: player moved rook h1->f1 first (first half of O-O)
    b_rook = gm.board.copy()
    b_rook.push_uci("h1f1")
    f_rook = render_board_frame(b_rook, DEFAULT_CORNERS)
    r_hold = gm.cv_process_frame(f_rook)
    assert r_hold["status"] == "castling_wait"
    assert len(gm.moves_log) == 0

    # Second check: player finishes moving king e1->g1 (full O-O)
    b_castle = gm.board.copy()
    b_castle.push_uci("e1g1")
    f_castle = render_board_frame(b_castle, DEFAULT_CORNERS)
    r_castle = gm.cv_process_frame(f_castle)
    assert r_castle["status"] == "move"
    assert r_castle["move"] == "e1g1"
    assert "O-O" in gm.moves_log[0]["san"]


def test_ai_underpromotion_matches_from_to_and_asks_confirmation(tmp_path: Path):
    fen = "4k3/8/8/8/8/8/p6P/4K3 b - - 0 1"
    gm, _ = _make_manager(tmp_path, ["a2a1n"], color="white", fen=fen)
    gm.phase = "engine_thinking"
    gm._play_engine_reply_locked()
    assert gm.phase == "copy_engine_move"
    assert gm.pending_engine_move == chess.Move.from_uci("a2a1n")

    # Board shows pawn moved a2->a1 (VisionSession proposes a2a1q)
    b_after = gm.board.copy()
    b_after.push_uci("a2a1n")
    f_after = render_board_frame(b_after, DEFAULT_CORNERS)
    r_chk = gm.cv_process_frame(f_after)
    assert r_chk["status"] == "confirm_ai_promotion"
    assert r_chk["promotion_piece"] == "Knight"
    assert gm.board.fen() == fen  # not pushed until confirmed

    r_conf = gm.confirm_ai_underpromotion()
    assert r_conf["status"] == "engine_move_verified"
    assert gm.moves_log[-1]["uci"] == "a2a1n"
    assert gm.phase == "player_turn"


def test_three_uncertain_reads_name_unclear_squares(tmp_path: Path, monkeypatch):
    gm, _ = _make_manager(tmp_path, ["e7e5"], color="white")
    f0 = render_board_frame(gm.board, DEFAULT_CORNERS)

    def _fake_uncertain(*_args, **_kwargs):
        return MoveResult("uncertain", None, 1.2, [], [(chess.E2, 1, 0, 0.9), (chess.E4, 0, 1, 0.85)])

    monkeypatch.setattr(gm.vision_session, "infer", _fake_uncertain)

    r1 = gm.cv_process_frame(f0)
    r2 = gm.cv_process_frame(f0)
    r3 = gm.cv_process_frame(f0)
    assert r1["status"] == "uncertain" and r1["uncertain_streak"] == 1
    assert r2["status"] == "uncertain" and r2["uncertain_streak"] == 2
    assert r3["status"] == "uncertain" and r3["uncertain_streak"] == 3
    assert "e2" in r3["message"] and "e4" in r3["message"]


def test_ai_moves_first_when_player_black_and_camera_disconnect_pauses(tmp_path: Path):
    gm, _ = _make_manager(tmp_path, ["e2e4"], color="black")
    assert gm.phase == "copy_engine_move"
    assert gm.pending_engine_move == chess.Move.from_uci("e2e4")
    assert "e2" in gm.status_banner and "e4" in gm.status_banner

    # Camera disconnect -> auto-pause
    st = gm.handle_camera_disconnect("Camera disconnected — paused automatically.")
    assert st["loop_state"] == "paused"
    assert gm.paused is True

    # While paused, checking a frame does not mutate the game
    b1 = gm.board.copy()
    b1.push_uci("e2e4")
    r_paused = gm.cv_process_frame(render_board_frame(b1, DEFAULT_CORNERS))
    assert r_paused["status"] == "paused"

    # Resume -> now verification succeeds
    gm.resume()
    r_ok = gm.cv_process_frame(render_board_frame(b1, DEFAULT_CORNERS))
    assert r_ok["status"] == "engine_move_verified"
    assert gm.phase == "player_turn"
    assert describe_move_words(chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"), chess.Move.from_uci("e1g1")).startswith("Play kingside castling")


def test_zero_click_auto_bootstrap_and_immediate_motion_settle_trigger(tmp_path: Path):
    db = Database(tmp_path / "zb.db")
    bv = BoardVision(tmp_path / "bv.json")
    cam = CameraService(source="mock")
    rec = BoardRecognizer()
    eng = _ScriptedEngine(["e7e5"])
    gm = GameManager(db=db, camera=cam, vision=bv, recognizer=rec, engine=eng)  # type: ignore[arg-type]
    gm.cv_cal_path = tmp_path / "cv_cal.json"

    # User clicked corners in mirrored clockwise order (BR -> BL -> TL -> TR)!
    mirrored_clicks = [
        DEFAULT_CORNERS[1].tolist(),
        DEFAULT_CORNERS[0].tolist(),
        DEFAULT_CORNERS[3].tolist(),
        DEFAULT_CORNERS[2].tolist(),
    ]
    gm.cv_set_geometry(mirrored_clicks, camera_key="mock", save=False)
    gm.new_game(color="white")
    assert gm.vision_session is not None
    assert gm.vision_session.model.fitted is False  # nobody clicked "Learn Position"!

    # First frame at startpos auto-bootstraps silently without asking user to click anything
    f0 = render_board_frame(chess.Board(), DEFAULT_CORNERS)
    r0 = gm.cv_process_frame(f0)
    assert gm.vision_session.model.fitted is True
    assert r0["status"] == "none"

    # Now player moves e2e4 at t=10.2s — loop triggers at t=11.3s (1.1s after settling), NOT waiting 5s!
    t0 = 10.0
    gm.loop.reset(now=t0)
    gm.cv_observe_motion(f0, now=t0)
    b1 = chess.Board()
    b1.push_uci("e2e4")
    f1 = render_board_frame(b1, DEFAULT_CORNERS)
    gm.cv_observe_motion(f1, now=t0 + 0.2)  # piece moved (2 squares jumped)
    gm.cv_observe_motion(f1, now=t0 + 0.4)  # now still since t=10.4
    assert gm.cv_observe_motion(f1, now=t0 + 0.9)["ready"] is False
    assert gm.cv_observe_motion(f1, now=t0 + 1.5)["ready"] is True

    r1 = gm.cv_process_frame(f1)
    assert r1["status"] == "move"
    assert r1["move"] == "e2e4"


def test_auto_orient_detects_white_on_far_side():
    # Render a board where White is on the FAR side [TR, TL, BL, BR]
    far_corners = np.array([
        DEFAULT_CORNERS[2],
        DEFAULT_CORNERS[3],
        DEFAULT_CORNERS[0],
        DEFAULT_CORNERS[1],
    ], dtype=np.float32)
    frame_far = render_board_frame(chess.Board(), far_corners)

    # User clicks near-left -> near-right -> far-right -> far-left (natural screen clicks)
    user_clicks = DEFAULT_CORNERS.tolist()
    oriented, score, orient = normalize_and_snap_corners(frame_far, user_clicks, board=chess.Board())
    assert orient == "white_far"
    assert score > 0.4
    assert np.linalg.norm(oriented - far_corners, axis=1).mean() < 8.0

