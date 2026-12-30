"""Unit tests for Steps 2, 4, and 5:
- board-with-headroom crop & base-bottom square mapping (never box center!)
- strict session-level train/val/test split with zero leakage
- PieceRegistry ID tracking across normal moves, captures, en passant, castling, promotion, Undo
- FiveFrameConsensus aggregation & blur/motion frame skipping
- reconciliation marking hidden pieces 'from game state' and surfacing disagreements
"""
from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np

from backend.chessvision import (
    BoardGeometry,
    ConsensusSquare,
    FiveFrameConsensus,
    PieceRegistry,
    RawDetection,
    YoloDatasetManager,
    YoloPieceDetector,
    base_point_to_square,
    compute_piece_counts,
    crop_board_with_headroom,
    draft_boxes_from_fen,
    reconcile_detections_with_game,
)
from tests.test_chessvision_integration import DEFAULT_CORNERS, render_board_frame


def test_base_point_maps_tall_piece_to_true_square_not_box_center():
    """A tall white Queen standing on d1 whose silhouette leans up into d2/d3 MUST map to d1."""
    geom = BoardGeometry(DEFAULT_CORNERS)
    dummy = np.zeros((600, 800, 3), dtype=np.uint8)
    crop, crop_rect, shifted = crop_board_with_headroom(dummy, DEFAULT_CORNERS)
    boxes = draft_boxes_from_fen(crop, shifted, "8/8/8/8/8/8/8/3Q4 w - - 0 1")
    assert len(boxes) == 1
    b = boxes[0]
    sq_idx, (bx, by) = base_point_to_square([b["x0"], b["y0"], b["x1"], b["y1"]], crop_rect, geom)
    assert sq_idx == chess.D1

    # Contrast: box center projects ABOVE d1 (into d2/d3)
    cx = 0.5 * (b["x0"] + b["x1"]) + crop_rect[0]
    cy = 0.5 * (b["y0"] + b["y1"]) + crop_rect[1]
    H_inv = np.linalg.inv(geom.H.astype(np.float64))
    uv_center = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float64), H_inv).reshape(2)
    assert uv_center[1] > 1.0  # center leaked into rank 2+!
    assert by > cy


def test_dataset_manager_strict_session_split_and_empty_board(tmp_path: Path):
    dm = YoloDatasetManager(tmp_path / "ds")
    f0 = render_board_frame(chess.Board(), DEFAULT_CORNERS)
    f_empty = render_board_frame(chess.Board.empty(), DEFAULT_CORNERS)

    m1 = dm.capture_sample(f0, DEFAULT_CORNERS, chess.STARTING_FEN, "s_train", split="train", verified=True)
    m2 = dm.capture_sample(f_empty, DEFAULT_CORNERS, "8/8/8/8/8/8/8/8", "s_val", split="val", verified=True)
    m3 = dm.capture_sample(f0, DEFAULT_CORNERS, chess.STARTING_FEN, "s_test", split="test", verified=True)
    assert len(m1["boxes"]) == 32
    assert len(m2["boxes"]) == 0
    assert len(m3["boxes"]) == 32

    exp = dm.export_yolo_manifests(verified_only=True)
    assert exp["counts"] == {"train": 1, "val": 1, "test": 1}
    assert not (set(exp["sessions"]["train"]) & set(exp["sessions"]["val"]))
    assert not (set(exp["sessions"]["train"]) & set(exp["sessions"]["test"]))
    assert not (set(exp["sessions"]["val"]) & set(exp["sessions"]["test"]))

    # Update boxes and verify count updates
    dm.update_sample_boxes("s_train", m1["stem"], m1["boxes"][:5], verified=True)
    stats = dm.get_stats()
    assert stats["class_counts"]["white_pawn"] >= 8  # from test session


def test_piece_registry_follows_moves_castling_en_passant_promotion_and_undo():
    # Castling
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    reg = PieceRegistry(b)
    king_id = reg.get_id(chess.E1)
    rook_id = reg.get_id(chess.H1)
    snap0 = reg.snapshot()

    mv = chess.Move.from_uci("e1g1")
    reg.apply_move(b, mv)
    assert reg.get_id(chess.G1) == king_id
    assert reg.get_id(chess.F1) == rook_id
    assert reg.get_id(chess.E1) is None and reg.get_id(chess.H1) is None

    # Restore (Undo)
    reg.restore(snap0)
    assert reg.get_id(chess.E1) == king_id and reg.get_id(chess.H1) == rook_id

    # En passant capture
    b_ep = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    reg_ep = PieceRegistry(b_ep)
    wp = reg_ep.get_id(chess.E5)
    bp = reg_ep.get_id(chess.D5)
    reg_ep.apply_move(b_ep, chess.Move.from_uci("e5d6"))
    assert reg_ep.get_id(chess.D6) == wp
    assert reg_ep.get_id(chess.D5) is None
    assert any(c.piece_id == bp for c in reg_ep.captured)

    # Promotion preserves pawn ID and updates piece_type
    b_pr = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    reg_pr = PieceRegistry(b_pr)
    pid_p = reg_pr.get_id(chess.A7)
    reg_pr.apply_move(b_pr, chess.Move.from_uci("a7a8q"))
    assert reg_pr.get_id(chess.A8) == pid_p
    assert reg_pr.by_square[chess.A8].piece_type == chess.QUEEN


def test_five_frame_consensus_and_blur_skip():
    cons = FiveFrameConsensus(window=5)
    # 4 frames say white_knight on g1, 1 noisy frame says white_bishop
    for i in range(4):
        cons.push([RawDetection(1, "white_knight", "white", "knight", 0.9, chess.G1, [10, 10, 40, 60], [25, 55])])
    cons.push([RawDetection(2, "white_bishop", "white", "bishop", 0.6, chess.G1, [10, 10, 40, 60], [25, 55])])
    res = cons.combine()
    assert chess.G1 in res
    assert res[chess.G1].class_name == "white_knight"
    assert res[chess.G1].votes == 4 and res[chess.G1].frames_used == 5

    # Blur & motion gating
    geom = BoardGeometry(DEFAULT_CORNERS)
    det = YoloPieceDetector(weights_path="/tmp/nonexistent_yolo.pt")
    sharp = render_board_frame(chess.Board(), DEFAULT_CORNERS)
    blurry = cv2.GaussianBlur(sharp, (29, 29), 0)
    assert det.detect_frame(sharp, geom, is_moving=True).skip_reason == "moving"
    r_blur = det.detect_frame(blurry, geom, is_moving=False)
    assert r_blur.skipped is True and "blurry" in (r_blur.skip_reason or "")


def test_reconcile_marks_hidden_from_game_state_and_reports_disagreement():
    # White Queen on d1 directly in front of White Pawn on d2 -> d2 has reduced visibility
    b = chess.Board()
    geom = BoardGeometry(DEFAULT_CORNERS)
    reg = PieceRegistry(b)

    #Detector sees d1 as white_KING (disagreement!), low-conf mismatch on a1 (fallback to game state), misses occluded d2 pawn, plus sees extra black pawn on e4
    import json

    cons = {
        chess.A1: ConsensusSquare(chess.A1, 1, "white_knight", "white", "knight", 0.30, 2, 5, [150, 420, 200, 510], [175, 505]),
        chess.D1: ConsensusSquare(chess.D1, 5, "white_king", "white", "king", 0.91, 5, 5, [300, 400, 350, 520], [325, 510]),
        chess.E4: ConsensusSquare(chess.E4, 6, "black_pawn", "black", "pawn", 0.88, 4, 5, [380, 280, 420, 350], [400, 340]),
    }
    pieces, disagreements = reconcile_detections_with_game(cons, b, geom, reg)
    # Must serialize cleanly to JSON with zero numpy scalar types
    assert json.dumps({"pieces": pieces, "disagreements": disagreements})
    by_sq = {p["square"]: p for p in pieces}

    # d1 flagged as disagreement (does NOT overwrite board!)
    assert by_sq["d1"]["source"] == "disagreement"
    assert b.piece_at(chess.D1).piece_type == chess.QUEEN
    assert any(d["square"] == "d1" and d["kind"] == "type_or_color_mismatch" for d in disagreements)
    # e4 flagged as unexpected piece
    assert any(d["square"] == "e4" and d["kind"] == "unexpected_piece" for d in disagreements)
    # Hidden rank-2 squares must be marked "from game state", never "detected"
    assert any(p["source"] == "from game state" for p in pieces)
    assert all(p["source"] != "detected" for p in pieces if p["square"] != "d1")


def test_reconcile_counts_pieces_when_yolo_misses_but_color_model_confirms_presence():
    """If YOLO misses a piece box on a visible square, SquareModel color/occupancy still confirms
    the piece is present so piece counts stay 32/32 with zero false 'missing_on_camera' alarms."""
    b = chess.Board()
    geom = BoardGeometry(DEFAULT_CORNERS)
    reg = PieceRegistry(b)

    # Synthetic log-posterior where every occupied square has 95% probability of its true color
    lp = np.full((64, 3), np.log(0.025), dtype=np.float32)
    for sq in range(64):
        p = b.piece_at(sq)
        cls = 0 if p is None else (1 if p.color == chess.WHITE else 2)
        lp[sq, cls] = np.log(0.95)

    # Empty YOLO consensus (simulates YOLO missing all boxes) -> SquareModel still confirms all 32 pieces!
    pieces, disagreements = reconcile_detections_with_game({}, b, geom, reg, logpost=lp)
    counts = compute_piece_counts(pieces, b)
    assert disagreements == []
    assert counts["expected_total"] == 32
    assert counts["confirmed_total"] == 32
    assert counts["confirmed_white"] == 16
    assert counts["confirmed_black"] == 16

    # Now make a1 genuinely empty in SquareModel (p_empty = 0.96) -> a1 IS flagged as missing_on_camera
    lp_missing = lp.copy()
    lp_missing[chess.A1] = np.log([0.96, 0.02, 0.02])
    _, disagreements2 = reconcile_detections_with_game({}, b, geom, reg, logpost=lp_missing)
    assert any(d["square"] == "a1" and d["kind"] == "missing_on_camera" for d in disagreements2)

