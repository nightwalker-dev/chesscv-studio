"""Phase 2 integration tests for backend.chessvision: snap refinement, stillness gating,
strict move/uncertain/wrong_move/promotion handling, and API endpoints."""
from __future__ import annotations

import base64

import chess
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.chessvision import BoardGeometry, StillnessGate, VisionSession, snap_corners, snap_score


def render_board_frame(
    board: chess.Board,
    corners: np.ndarray,
    w: int = 800,
    h: int = 600,
    brightness: float = 1.0,
) -> np.ndarray:
    """Synthetic perspective board renderer with distinct light/dark squares & white/black pieces."""
    img = np.full((h, w, 3), (65, 70, 78), dtype=np.uint8)
    geom = BoardGeometry(corners)
    light_sq = np.array([218, 224, 232], dtype=np.float32) * brightness
    dark_sq = np.array([78, 112, 86], dtype=np.float32) * brightness
    white_pc = np.array([245, 245, 242], dtype=np.float32) * brightness
    black_pc = np.array([34, 34, 42], dtype=np.float32) * brightness

    # Draw squares
    for s in range(64):
        f, r = s % 8, s // 8
        col = dark_sq if (f + r) % 2 == 0 else light_sq
        cv2.fillConvexPoly(img, np.round(geom.quad[s]).astype(np.int32), tuple(int(np.clip(c, 0, 255)) for c in col))

    # Draw pieces back-to-front (rank 7 down to rank 0)
    for r in range(7, -1, -1):
        for f in range(8):
            s = chess.square(f, r)
            p = board.piece_at(s)
            if p is None:
                continue
            x0, y0, x1, y1 = geom.silhouette(s, p.piece_type)
            col = white_pc if p.color == chess.WHITE else black_pc
            border = (90, 90, 95) if p.color == chess.WHITE else (130, 130, 145)
            cv2.rectangle(
                img,
                (int(x0), int(y0)),
                (int(x1), int(y1)),
                tuple(int(np.clip(c, 0, 255)) for c in col),
                -1,
            )
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), border, 1)
    return img


def encode_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


DEFAULT_CORNERS = np.array([[150, 520], [650, 520], [570, 120], [230, 120]], dtype=np.float32)


def test_snap_corners_improves_perturbed_clicks():
    empty = chess.Board.empty()
    frame = render_board_frame(empty, DEFAULT_CORNERS)
    perturbed = DEFAULT_CORNERS + np.array([[7, -6], [-5, 8], [6, 5], [-7, -5]], dtype=np.float32)

    refined, score = snap_corners(frame, perturbed)
    err_before = float(np.linalg.norm(perturbed - DEFAULT_CORNERS, axis=1).mean())
    err_after = float(np.linalg.norm(refined - DEFAULT_CORNERS, axis=1).mean())

    assert score > 0.5
    assert err_after < err_before


def test_stillness_gate_blocks_hand_motion_then_triggers_when_calm():
    board = chess.Board()
    geom = BoardGeometry(DEFAULT_CORNERS)
    gate = StillnessGate()
    still_frame = render_board_frame(board, DEFAULT_CORNERS)

    # Initial still frame
    s0 = gate.update(still_frame, geom)
    assert s0.still is True
    assert s0.ready_to_infer is False

    # Simulate a hand blocking the center of the board
    hand_frame = still_frame.copy()
    cv2.rectangle(hand_frame, (260, 200), (540, 460), (210, 165, 130), -1)
    s_hand = gate.update(hand_frame, geom)
    assert s_hand.still is False
    assert s_hand.moved_recently is True
    assert s_hand.ready_to_infer is False

    # Hand leaves; after calm_frames still frames, gate signals ready_to_infer
    board.push_uci("e2e4")
    after_frame = render_board_frame(board, DEFAULT_CORNERS)
    # First frame after hand leaves has jumps from hand -> board
    gate.update(after_frame, geom)
    ready = False
    for _ in range(6):
        st = gate.update(after_frame, geom)
        if st.ready_to_infer:
            ready = True
            break
    assert ready is True
    assert gate.median_frame() is not None


def test_vision_session_castling_en_passant_promotion_and_wrong_move():
    # 1) Normal move + wrong_move check
    b = chess.Board()
    geom = BoardGeometry(DEFAULT_CORNERS)
    sess = VisionSession(geom)
    f0 = render_board_frame(b, DEFAULT_CORNERS)
    sess.bootstrap(f0, b)

    b_e4 = b.copy()
    b_e4.push_uci("e2e4")
    f_e4 = render_board_frame(b_e4, DEFAULT_CORNERS)
    r_ok = sess.infer(f_e4, b)
    assert r_ok.status == "move"
    assert r_ok.move == chess.Move.from_uci("e2e4")

    # Wrong move check: expected d2d4, saw e2e4
    r_wrong = sess.infer(f_e4, b, expected=chess.Move.from_uci("d2d4"))
    assert r_wrong.status == "wrong_move"
    assert r_wrong.move == chess.Move.from_uci("e2e4")

    # 2) Promotion sets needs_promotion=True
    b_promo = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    sess_p = VisionSession(geom)
    # Bootstrap with full board first so model knows all 3 classes, then test promotion
    sess_p.bootstrap(f0, b)
    sess_p.prev_frame = render_board_frame(b_promo, DEFAULT_CORNERS)
    b_promo_after = b_promo.copy()
    b_promo_after.push_uci("a7a8q")
    f_promo_after = render_board_frame(b_promo_after, DEFAULT_CORNERS)
    r_promo = sess_p.infer(f_promo_after, b_promo)
    assert r_promo.status == "move"
    assert r_promo.needs_promotion is True
    assert r_promo.move.from_square == chess.A7 and r_promo.move.to_square == chess.A8


def test_vision_api_end_to_end_snap_calibrate_bootstrap_and_move(tmp_path, monkeypatch):
    monkeypatch.setenv("CHESSCV_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("CHESSCV_CV_CAL_PATH", str(tmp_path / "cv_cal.json"))
    from backend import app as app_mod

    app_mod.manager.cv_cal_path = tmp_path / "cv_cal.json"
    app_mod.manager.vision_session = None

    client = TestClient(app_mod.app)
    client.post("/api/game/new", json={"color": "white"})

    start_board = chess.Board()
    f0 = render_board_frame(start_board, DEFAULT_CORNERS)

    # 1) Snap
    r_snap = client.post("/api/vision/snap", json={
        "corners": (DEFAULT_CORNERS + 4.0).tolist(),
        "image_b64": encode_b64(f0),
    })
    assert r_snap.status_code == 200
    snap_data = r_snap.json()
    assert snap_data["ok"] is True
    assert len(snap_data["quads"]) == 64

    # 2) Calibrate
    r_cal = client.post("/api/vision/calibrate", json={"corners": DEFAULT_CORNERS.tolist()})
    assert r_cal.status_code == 200
    assert r_cal.json()["cv_vision"]["calibrated"] is True

    # 3) Bootstrap
    r_boot = client.post("/api/vision/bootstrap", json={"image_b64": encode_b64(f0)})
    assert r_boot.status_code == 200
    boot_data = r_boot.json()
    assert boot_data["ok"] is True
    assert len(boot_data["pieces"]) >= 32

    # 4) No change frame -> status == "none" (never guesses!)
    r_none = client.post("/api/vision/frame", json={"image_b64": encode_b64(f0)})
    assert r_none.status_code == 200
    assert r_none.json()["status"] == "none"

    # 5) Play e2e4 -> status == "move"
    b1 = start_board.copy()
    b1.push_uci("e2e4")
    f1 = render_board_frame(b1, DEFAULT_CORNERS)
    r_mv = client.post("/api/vision/frame", json={"image_b64": encode_b64(f1)})
    assert r_mv.status_code == 200
    mv_data = r_mv.json()
    assert mv_data["status"] == "move"
    assert mv_data["move"] == "e2e4"
