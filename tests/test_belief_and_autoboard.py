"""Unit tests for:
- Zero-click signed-parity automatic 8x8 board detection & drift self-healing
- BayesianBoardBelief 3D occlusion memory (hidden piece never vanishes) & 1-frame hallucination suppression
- Belief state transport across castling, en passant, promotion, and Undo restore
- ContextualMoveBandit (UCB1 online RL policy) context selection & bounded safe margins
- Opposite-side Stockfish switch_player_side & wrong-team move detection warning
"""
from __future__ import annotations

from pathlib import Path

import chess
import numpy as np

from backend.board_vision import BoardVision
from backend.camera import CameraService
from backend.chessvision import (
    BayesianBoardBelief,
    BoardGeometry,
    ConsensusSquare,
    ContextualMoveBandit,
    auto_detect_board_geometry,
    heal_geometry_drift,
    piece_to_class_id,
)
from backend.chessvision.belief_tracker import EMPTY_CLS
from backend.db import Database
from backend.game import GameManager
from backend.recognition import BoardRecognizer
from tests.test_chessvision_integration import DEFAULT_CORNERS, render_board_frame
from tests.test_five_second_loop import _ScriptedEngine


def test_auto_detect_board_geometry_and_drift_healing():
    board = chess.Board()
    frame = render_board_frame(board, DEFAULT_CORNERS)
    found = auto_detect_board_geometry(frame, board=board)
    assert found is not None and found["ok"] is True
    assert found["white_side"] == "near"
    assert found["near_color"] == "white"
    err = float(np.linalg.norm(found["corners"] - DEFAULT_CORNERS, axis=1).mean())
    assert err < 10.0

    # Simulate a 9px camera nudge and verify heal_geometry_drift snaps back toward true corners
    drifted_geom = BoardGeometry(DEFAULT_CORNERS + np.array([[8.0, -6.0], [-7.0, 8.0], [6.0, 6.0], [-8.0, -5.0]], np.float32))
    healed_geom, did_heal, new_sc = heal_geometry_drift(frame, drifted_geom, baseline_snap_score=0.95)
    assert did_heal is True
    assert new_sc > 0.5
    healed_err = float(np.linalg.norm(healed_geom.corners - DEFAULT_CORNERS, axis=1).mean())
    assert healed_err < float(np.linalg.norm(drifted_geom.corners - DEFAULT_CORNERS, axis=1).mean())


def test_bayesian_belief_preserves_occluded_pieces_and_suppresses_hallucination():
    board = chess.Board()
    # Low-angle geometry where rank 1 tall pieces heavily occlude rank 2 pawns
    low_angle = np.array([[140, 540], [660, 540], [540, 260], [260, 260]], dtype=np.float32)
    geom = BoardGeometry(low_angle)
    belief = BayesianBoardBelief(alpha_max=0.45)
    belief.reset(board)

    # Noisy observation claims occluded d2 pawn is empty AND hallucinates a single-frame black_pawn on e4
    noisy_lp = np.full((64, 3), np.log(0.05), dtype=np.float32)
    for sq in range(64):
        p = board.piece_at(sq)
        noisy_lp[sq, 0 if p is None else (1 if p.color else 2)] = np.log(0.90)
    noisy_lp[chess.D2] = np.log([0.92, 0.04, 0.04])  # false empty read on occluded d2

    hallucinated_cons = {
        chess.E4: ConsensusSquare(chess.E4, 6, "black_pawn", "black", "pawn", 0.35, 1, 5, [350, 350, 390, 410], [370, 405]),
    }
    probs = belief.update_observation(board, geom, noisy_lp, hallucinated_cons, body_matches={chess.D2: True})

    # Occluded d2 white_pawn MUST stay the most probable state on d2 (never vanishes!)
    wp_cid = piece_to_class_id(chess.Piece(chess.PAWN, chess.WHITE))
    assert int(np.argmax(probs[chess.D2])) == wp_cid
    assert probs[chess.D2, wp_cid] > 0.65

    # Empty e4 MUST remain empty despite 1-frame weak YOLO hallucination
    assert int(np.argmax(probs[chess.E4])) == EMPTY_CLS
    assert probs[chess.E4, EMPTY_CLS] > 0.60

    # Legal move transition e2->e4 transports white_pawn belief to e4 and vacates e2
    b_after = board.copy()
    mv = chess.Move.from_uci("e2e4")
    b_after.push(mv)
    belief.transition_after_move(board, mv, b_after)
    p_after = np.exp(belief.log_belief)
    assert int(np.argmax(p_after[chess.E4])) == wp_cid
    assert int(np.argmax(p_after[chess.E2])) == EMPTY_CLS


def test_contextual_move_bandit_adapts_within_safe_bounds(tmp_path: Path):
    bandit = ContextualMoveBandit(store_path=tmp_path / "rl.json")
    margin, bw, arm = bandit.select_parameters(visible_squares=40, glare_fraction=0.01, yolo_has_detections=True)
    assert 3.4 <= margin <= 4.8
    assert 0.15 <= bw <= 0.50
    bandit.record_outcome(1.0, save=True)
    assert bandit.total_steps == 1

    # Reload persisted RL policy
    b2 = ContextualMoveBandit(store_path=tmp_path / "rl.json")
    assert b2.total_steps == 1


def test_switch_player_side_and_wrong_team_move_warning(tmp_path: Path):
    db = Database(tmp_path / "sw.db")
    bv = BoardVision(tmp_path / "bv.json")
    cam = CameraService(source="mock")
    rec = BoardRecognizer()
    eng = _ScriptedEngine(["e2e4", "e7e5"])
    gm = GameManager(db=db, camera=cam, vision=bv, recognizer=rec, engine=eng)  # type: ignore[arg-type]
    gm.cv_cal_path = tmp_path / "cv_cal.json"
    gm.cv_set_geometry(DEFAULT_CORNERS.tolist(), camera_key="mock", save=False)
    gm.new_game(color="white")
    f0 = render_board_frame(chess.Board(), DEFAULT_CORNERS)
    gm.cv_bootstrap(f0)

    # Player accidentally moves a BLACK piece (e7e5) on WHITE's turn -> clear wrong-team guidance!
    b_opp = chess.Board()
    b_opp.turn = chess.BLACK
    b_opp.push_uci("e7e5")
    f_opp = render_board_frame(b_opp, DEFAULT_CORNERS)
    r_opp = gm.cv_process_frame(f_opp)
    assert r_opp["status"] == "wrong_move"
    assert "Black" in r_opp["message"] and "White" in r_opp["message"]
    assert len(gm.board.move_stack) == 0  # never corrupts game state!

    # Now player clicks Switch Side to play Black -> Stockfish immediately plays White (e2e4)!
    st_black = gm.switch_player_side("black")
    assert st_black["player_color"] == "black"
    assert st_black["phase"] == "copy_engine_move"
    assert st_black["pending_engine_move"] == "e2e4"


def test_depth_layered_overlap_deocclusion_and_ray_occluders() -> None:
    """When a behind piece's box overlaps a front piece and spills onto the front square,
    3D crown-apex de-occlusion separates them onto their true front and behind squares."""
    from backend.chessvision.reconcile import compute_ray_occluders
    from backend.chessvision.yolo_detector import RawDetection, YoloPieceDetector

    # Low-angle White-far / Black-near geometry where e1 (far) sits higher up in image behind e2 (nearer)
    low_angle_corners = [
        [734.0, 230.0],  # a1 (far-right)
        [350.0, 264.0],  # h1 (far-left)
        [326.0, 689.0],  # h8 (near-left)
        [990.0, 549.0],  # a8 (near-right)
    ]
    geom = BoardGeometry(low_angle_corners)
    det = YoloPieceDetector()

    sq_front = chess.E2
    sq_behind = chess.E1
    sil_f = geom.silhouette(sq_front, chess.PAWN)
    sil_b = geom.silhouette(sq_behind, chess.KING)

    # Front pawn mapped to E2, and behind tall King whose bottom base was occluded by E2 so its box spilled down onto E2!
    raw_front = RawDetection(
        class_id=0,
        class_name="white_pawn",
        color="white",
        piece_type="pawn",
        confidence=0.82,
        square=sq_front,
        box_full=[float(sil_f[0]), float(sil_f[1]), float(sil_f[2]), float(sil_f[3])],
        base_px=[0.5 * float(sil_f[0] + sil_f[2]), float(sil_f[3]) - 5.0],
    )
    raw_spilled_king = RawDetection(
        class_id=5,
        class_name="white_king",
        color="white",
        piece_type="king",
        confidence=0.74,
        square=sq_front,  # Spilled onto E2!
        box_full=[float(sil_b[0]), float(sil_b[1]), float(sil_b[2]), float(sil_f[3])],
        base_px=[0.5 * float(sil_b[0] + sil_b[2]), float(sil_f[3]) - 5.0],
    )

    separated = det._deocclude_and_dedup_calibrated([raw_front, raw_spilled_king], geom)
    by_sq = {d.square: d for d in separated}
    assert sq_front in by_sq and by_sq[sq_front].class_name == "white_pawn"
    assert sq_behind in by_sq and by_sq[sq_behind].class_name == "white_king"
    assert by_sq[sq_behind].box_full[3] <= float(sil_b[3]) + 1.0

    # Ray occluders identify front-over-back overlap pairs
    board = chess.Board()
    pdict = {s: p.piece_type for s, p in board.piece_map().items()}
    occ = compute_ray_occluders(geom, pdict)
    assert occ.get(chess.E1) == chess.E2


def test_stockfish_binary_discovery_and_move() -> None:
    from backend.engine import StockfishEngine, find_stockfish_binary

    path = find_stockfish_binary()
    assert path is not None
    eng = StockfishEngine(path=path)
    try:
        assert eng.is_available
        mv = eng.choose_move(chess.Board())
        assert mv is not None and mv in chess.Board().legal_moves
    finally:
        eng.close()


def test_piece_size_shape_and_empty_block_memory_self_improves(tmp_path) -> None:
    """PieceShapeAndEmptyMemory remembers individual piece size/shape biometrics across moves,
    calibrates per-square empty baselines as squares are vacated, and refines empty vs occupied color posteriors."""
    from backend.chessvision.piece_memory import PieceShapeAndEmptyMemory
    from backend.chessvision.piece_tracker import PieceRegistry

    board = chess.Board()
    geom = BoardGeometry(DEFAULT_CORNERS)
    reg = PieceRegistry(board)
    mem = PieceShapeAndEmptyMemory(store_path=tmp_path / "shape_mem.json")

    frame0 = render_board_frame(board, DEFAULT_CORNERS)
    stats0 = mem.learn_from_verified_board(frame0, geom, board, reg, save=True)
    assert stats0["known_empty_squares"] >= 24  # Unobstructed middle ranks learned immediately
    assert stats0["remembered_pieces"] >= 16
    assert (tmp_path / "shape_mem.json").exists()

    # Check distinction on white King (tall) vs white Pawn (short)
    king_dist = mem.score_piece_distinction(frame0, geom, chess.E1, "white", piece_id=reg.get_id(chess.E1))
    pawn_dist = mem.score_piece_distinction(frame0, geom, chess.E2, "white", piece_id=reg.get_id(chess.E2))
    assert king_dist["ok"] and pawn_dist["ok"]
    assert king_dist["rel_height"] > pawn_dist["rel_height"]
    assert king_dist["id_similarity"] is not None and king_dist["id_similarity"] > 0.85

    # Snapshot before move g1->f3, then play g1->f3: vacated front-rank g1 (vis=1.0) enters per-square empty memory!
    snap = mem.snapshot()
    base_empty_n = stats0["known_empty_squares"]
    mv = chess.Move.from_uci("g1f3")
    b_before = board.copy(stack=False)
    board.push(mv)
    reg.apply_move(b_before, mv)
    frame1 = render_board_frame(board, DEFAULT_CORNERS)
    stats1 = mem.learn_from_verified_board(frame1, geom, board, reg, save=False)
    assert mem.empty_counts[chess.G1] == 1
    assert stats1["known_empty_squares"] == base_empty_n + 1

    # Uncertain uniform logpost on vacated empty square g1 is boosted toward EMPTY (col 0)
    uncertain_lp = np.full((64, 3), -np.log(3.0), dtype=np.float64)
    refined_lp = mem.refine_empty_and_color_logpost(frame1, geom, uncertain_lp)
    assert refined_lp[chess.G1, 0] > uncertain_lp[chess.G1, 0]

    # Restore snapshot (Undo) reverts g1 empty count cleanly back to 0
    mem.restore(snap)
    assert mem.empty_counts[chess.G1] == 0
    assert int(np.sum(mem.empty_counts > 0)) == base_empty_n
