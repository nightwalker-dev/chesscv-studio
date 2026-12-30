"""Phase 3 tests: selective-refresh piece body check, vision-aware undo,
setup quality checks (blur, glare, hidden squares, drift), regression frame recording,
and replay_session.py reporting."""
from __future__ import annotations

import chess
import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.chessvision import BoardGeometry, BodyTracker, check_setup_quality
from scripts.replay_session import replay_directory
from tests.test_chessvision_integration import DEFAULT_CORNERS, encode_b64, render_board_frame


def test_selective_body_refresh_does_not_mask_disturbed_piece():
    """Ported from web/index.html with flaw fixed: moving e2e4 must NOT overwrite d1's reference."""
    b0 = chess.Board()
    geom = BoardGeometry(DEFAULT_CORNERS)
    tracker = BodyTracker()

    f0 = render_board_frame(b0, DEFAULT_CORNERS)
    tracker.bootstrap(f0, geom, b0, gain=1.0)
    assert chess.E2 in tracker.refs
    assert chess.D1 in tracker.refs

    # Play e2e4 AND simultaneously disturb the white queen on d1 (knock it over / remove it)
    b1 = b0.copy()
    mv = chess.Move.from_uci("e2e4")
    b1.push(mv)
    f1 = render_board_frame(b1, DEFAULT_CORNERS)
    x0, y0, x1, y1 = geom.silhouette(chess.D1, chess.QUEEN)
    cv2.rectangle(f1, (int(x0), int(y0)), (int(x1), int(y1)), (30, 120, 40), -1)

    tracker.update_after_move(f1, geom, b0, mv, b1, gain=1.0)

    # e2 was vacated, e4 was refreshed and matches, but untouched d1 still flags as disturbed!
    assert chess.E2 not in tracker.refs
    assert chess.E4 in tracker.refs
    d_e4, ok_e4 = tracker.check_square(f1, geom, chess.E4, chess.PAWN, gain=1.0)
    d_d1, ok_d1 = tracker.check_square(f1, geom, chess.D1, chess.QUEEN, gain=1.0)
    assert ok_e4 is True and d_e4 is not None and d_e4 < 1.0
    assert ok_d1 is False and d_d1 is not None and d_d1 > tracker.config.body_max_dist


def test_undo_restores_vision_model_prev_frame_and_body_references(tmp_path, monkeypatch):
    monkeypatch.setenv("CHESSCV_DB_PATH", str(tmp_path / "undo.db"))
    from backend import app as app_mod

    app_mod.manager.cv_cal_path = tmp_path / "cv_cal.json"
    app_mod.manager.vision_session = None
    client = TestClient(app_mod.app)
    client.post("/api/game/new", json={"color": "white"})

    b0 = chess.Board()
    f0 = render_board_frame(b0, DEFAULT_CORNERS)
    client.post("/api/vision/calibrate", json={"corners": DEFAULT_CORNERS.tolist()})
    client.post("/api/vision/bootstrap", json={"image_b64": encode_b64(f0)})

    mu_before = app_mod.manager.vision_session.model.mu.copy()
    refs_before = set(app_mod.manager.body_tracker.refs.keys())

    # Play e2e4
    b1 = b0.copy()
    b1.push_uci("e2e4")
    f1 = render_board_frame(b1, DEFAULT_CORNERS)
    r = client.post("/api/vision/frame", json={"image_b64": encode_b64(f1)})
    assert r.json()["status"] == "move"
    assert chess.E4 in app_mod.manager.body_tracker.refs
    assert chess.E2 not in app_mod.manager.body_tracker.refs

    # Undo -> must restore board, SquareModel.mu, prev_frame, and BodyTracker refs
    client.post("/api/game/undo")
    assert app_mod.manager.board.fen() == b0.fen()
    assert np.allclose(app_mod.manager.vision_session.model.mu, mu_before)
    assert set(app_mod.manager.body_tracker.refs.keys()) == refs_before
    assert chess.E2 in app_mod.manager.body_tracker.refs
    assert chess.E4 not in app_mod.manager.body_tracker.refs


def test_setup_quality_detects_blur_glare_and_board_drift():
    b = chess.Board()
    geom = BoardGeometry(DEFAULT_CORNERS)
    sharp = render_board_frame(b, DEFAULT_CORNERS)
    # Add rich textured border around the board so ORB drift detection can lock onto it
    rng = np.random.default_rng(7)
    noise = rng.integers(30, 210, size=sharp.shape, dtype=np.uint8)
    mask = np.zeros(sharp.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(DEFAULT_CORNERS).astype(np.int32), 255)
    sharp[mask == 0] = noise[mask == 0]

    q_ok = check_setup_quality(sharp, geom, b, ref_frame_bgr=sharp)
    assert q_ok.blur_near > 45.0
    assert q_ok.glare_fraction < 0.035
    assert q_ok.board_moved is False

    # 1) Blur
    blurry = cv2.GaussianBlur(sharp, (25, 25), 0)
    q_blur = check_setup_quality(blurry, geom, b)
    assert q_blur.ok is False
    assert any("blurry" in w.lower() for w in q_blur.warnings)

    # 2) Glare (clipped pixels >= 248)
    glare = sharp.copy()
    cv2.circle(glare, (400, 320), 110, (255, 255, 255), -1)
    q_glare = check_setup_quality(glare, geom, b)
    assert q_glare.ok is False
    assert q_glare.glare_fraction > 0.035
    assert any("glare" in w.lower() for w in q_glare.warnings)

    # 3) Board moved / camera shifted by 16px
    M = np.float32([[1, 0, 16], [0, 1, 10]])
    shifted = cv2.warpAffine(sharp, M, (sharp.shape[1], sharp.shape[0]))
    q_drift = check_setup_quality(shifted, geom, b, ref_frame_bgr=sharp)
    assert q_drift.board_moved is True
    assert q_drift.drift_px is not None and q_drift.drift_px > 6.0


def test_save_regression_samples_and_replay_script(tmp_path, monkeypatch):
    monkeypatch.setenv("CHESSCV_DB_PATH", str(tmp_path / "rec.db"))
    from backend import app as app_mod

    app_mod.manager.cv_cal_path = tmp_path / "cv_cal.json"
    app_mod.manager.recorded_dir = tmp_path / "recorded"
    app_mod.manager.vision_session = None

    client = TestClient(app_mod.app)
    client.post("/api/game/new", json={"color": "white"})
    client.post("/api/vision/calibrate", json={"corners": DEFAULT_CORNERS.tolist()})

    b = chess.Board()
    f0 = render_board_frame(b, DEFAULT_CORNERS)
    client.post("/api/vision/bootstrap", json={"image_b64": encode_b64(f0)})
    r0 = client.post("/api/vision/save-sample", json={"image_b64": encode_b64(f0), "session_id": "demo_game"})
    assert r0.status_code == 200 and r0.json()["sample_count"] == 1

    # Record two real-style moves: e2e4, then g8f6
    for uci in ("e2e4", "g8f6"):
        b.push_uci(uci)
        fi = render_board_frame(b, DEFAULT_CORNERS)
        app_mod.manager.board = b.copy()
        app_mod.manager.last_move = chess.Move.from_uci(uci)
        ri = client.post("/api/vision/save-sample", json={"image_b64": encode_b64(fi), "session_id": "demo_game"})
        assert ri.status_code == 200

    summary = replay_directory(tmp_path / "recorded" / "demo_game")
    assert summary["total_moves"] == 2
    assert summary["correct"] == 2
    assert summary["retake"] == 0
    assert summary["wrong_accepted"] == 0
