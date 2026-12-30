"""End-to-end tests for vision, DB, game state machine, clocks, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import chess
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import app, camera, db, engine, manager, vision
from backend.board_vision import BoardVision, order_corners
from backend.camera import HandMotionWatcher
from backend.db import Database
from backend.game import GameManager, compute_captured_and_material
from backend.models import TimeControlConfig
from backend.recognition import BoardRecognizer


def _render_board(board: chess.Board, board_px: int = 640, margin: int = 40) -> np.ndarray:
    size = board_px + 2 * margin
    canvas = np.full((size, size, 3), (82, 82, 88), dtype=np.uint8)
    sq = board_px // 8
    for row in range(8):
        for col in range(8):
            tile = (212, 224, 236) if (row + col) % 2 == 0 else (80, 108, 138)
            x0, y0 = margin + col * sq, margin + row * sq
            cv2.rectangle(canvas, (x0, y0), (x0 + sq, y0 + sq), tile, -1)
            piece = board.piece_at(chess.square(col, 7 - row))
            if piece is not None:
                fill = (248, 248, 246) if piece.color == chess.WHITE else (22, 22, 26)
                border = (28, 28, 32) if piece.color == chess.WHITE else (220, 220, 215)
                cv2.circle(canvas, (x0 + sq // 2, y0 + sq // 2), int(sq * 0.34), fill, -1, cv2.LINE_AA)
                cv2.circle(canvas, (x0 + sq // 2, y0 + sq // 2), int(sq * 0.34), border, 2, cv2.LINE_AA)
    return canvas


class _FakeEngine:
    is_available = True

    def configure(self, _settings):
        pass

    def choose_move(self, board: chess.Board) -> Optional[chess.Move]:
        cand = chess.Move.from_uci("e7e5")
        return cand if cand in board.legal_moves else next(iter(board.legal_moves), None)

    def analyse(self, _board: chess.Board):
        return 0.25, "Nf3 Nc6"


def test_board_vision_and_hand_watcher(tmp_path: Path):
    corners = [[679, 679], [40, 679], [679, 40], [40, 40]]
    assert np.allclose(order_corners(corners), [[40, 40], [679, 40], [679, 679], [40, 679]])
    bv = BoardVision(tmp_path / "cal.json")
    bv.set_corners(corners, camera_key="mock")
    img = _render_board(chess.Board())
    warped = bv.warp_board(img)
    assert warped.shape == (640, 640, 3)
    assert len(bv.split_squares(warped)) == 64

    watcher = HandMotionWatcher(pixel_diff_threshold=20, motion_ratio_threshold=0.04, settle_frames=2)
    base = _render_board(chess.Board(), board_px=320, margin=20)
    hand = base.copy()
    cv2.rectangle(hand, (60, 60), (260, 260), (140, 180, 220), -1)
    assert watcher.update(base)[1] is False
    assert watcher.update(hand)[0] is True
    watcher.update(base)
    watcher.update(base)
    assert watcher.update(base)[1] is True


def test_db_users_stats_and_export_import(tmp_path: Path):
    d = Database(tmp_path / "test.db")
    u = d.create_user("Alice", "#4ec4a2")
    d.record_game(
        user_id=u["id"], player_color="white", engine_level=5, time_control="10+0",
        result="1-0", outcome="win", termination="checkmate", moves_count=40,
        duration_sec=180.0, pgn="1. e4 e5 *", moves=[],
    )
    stats = d.get_user_stats(u["id"])
    assert stats["games"] == 1 and stats["wins"] == 1 and stats["streak"] == 1 and stats["win_rate"] == 100.0

    exported = d.export_all()
    d2 = Database(tmp_path / "test2.db")
    imp = d2.import_all(exported)
    assert imp["games_added"] == 1


def test_full_mock_game_loop_undo_and_resign(tmp_path: Path):
    d = Database(tmp_path / "g.db")
    bv = BoardVision(tmp_path / "c.json")
    bv.set_corners([[40, 40], [679, 40], [679, 679], [40, 679]], camera_key="mock")
    from backend.camera import CameraService
    cam = CameraService(source="mock")
    rec = BoardRecognizer()
    gm = GameManager(d, cam, bv, rec, _FakeEngine())  # type: ignore[arg-type]

    b0 = chess.Board()
    cam.set_mock_frame(_render_board(b0))
    gm.new_game(color="white", time_control=TimeControlConfig(preset="rapid_10_0", minutes=10, increment=0, enabled=True))

    b1 = b0.copy(); b1.push_san("e4")
    r1 = gm.capture_and_process(force_frame=_render_board(b1))
    assert r1["status"] == "ok" and gm.phase == "copy_engine_move"
    assert gm.pending_engine_move == chess.Move.from_uci("e7e5")

    b2 = b1.copy(); b2.push_san("e5")
    r2 = gm.capture_and_process(force_frame=_render_board(b2))
    assert r2["status"] == "engine_move_verified" and gm.phase == "player_turn"

    # Undo & resign
    gm.undo()
    assert len(gm.moves_log) == 0
    gm.resign()
    assert gm.phase == "game_over" and gm.recorded_game_id is not None
    assert compute_captured_and_material(chess.Board())["material_diff"] == 0


def test_fastapi_routes_and_websocket():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200
    st = client.get("/api/state").json()
    assert "fen" in st and "clocks" in st and "camera" in st

    # Upload calibration via mock frame
    camera.set_mock_frame(_render_board(chess.Board()))
    cal = client.post("/api/camera/calibrate", json={
        "corners": [[40, 40], [679, 40], [679, 679], [40, 679]],
        "orientation": "white_bottom",
        "camera_key": "mock",
    })
    assert cal.status_code == 200 and cal.json()["ok"] is True
    assert client.get("/api/camera/warped").status_code == 200

    with client.websocket_connect("/ws") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "state" and "fen" in msg["state"]
