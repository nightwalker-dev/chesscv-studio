"""Game state machine, chess clocks, move tracker, captured pieces, and PGN export."""

from __future__ import annotations

import datetime as dt
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.pgn
import numpy as np

from backend.board_vision import BoardVision, SQUARE_NAMES
from backend.camera import CameraService
from backend.chessvision import (
    DEFAULT_CONFIG,
    BayesianBoardBelief,
    BoardGeometry,
    BodyTracker,
    ContextualMoveBandit,
    FiveSecondLoop,
    PieceRegistry,
    PieceShapeAndEmptyMemory,
    SquareModel,
    StillnessGate,
    VisionConfig,
    VisionSession,
    YoloPieceDetector,
    auto_detect_board_geometry,
    check_setup_quality,
    compute_piece_counts,
    describe_move_words,
    detect_physical_team_sides,
    detect_white_side_orientation,
    ensure_consistent_quad_winding,
    estimate_fen_from_camera,
    heal_geometry_drift,
    is_castling_rook_first_half,
    normalize_and_snap_corners,
    order_corners_bl_br_tr_tl,
    piece_dict,
    reconcile_detections_with_game,
    score_legal_moves_with_detector,
    snap_corners,
    snap_score,
    state_array,
)
from backend.db import Database
from backend.engine import StockfishEngine, skill_label
from backend.models import EngineSettings, TimeControlConfig
from backend.move_inference import infer_move, verify_expected_board
from backend.pipeline import VisionPipeline
from backend.recognition import BoardRecognizer, SquareState

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
START_COUNTS = {chess.PAWN: 8, chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 2, chess.QUEEN: 1}
PIECE_SYM = {chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B", chess.ROOK: "R", chess.QUEEN: "Q"}


def compute_captured_and_material(board: chess.Board) -> Dict[str, Any]:
    w_cap: List[str] = []  # black pieces captured by White
    b_cap: List[str] = []  # white pieces captured by Black
    w_mat = b_mat = 0
    for pt, start_n in START_COUNTS.items():
        w_cur = len(board.pieces(pt, chess.WHITE))
        b_cur = len(board.pieces(pt, chess.BLACK))
        w_mat += w_cur * PIECE_VALUES[pt]
        b_mat += b_cur * PIECE_VALUES[pt]
        w_cap.extend([PIECE_SYM[pt].lower()] * max(0, start_n - b_cur))
        b_cap.extend([PIECE_SYM[pt]] * max(0, start_n - w_cur))
    return {
        "captured_by_white": w_cap,
        "captured_by_black": b_cap,
        "material_diff": w_mat - b_mat,  # + means White is ahead
    }


class GameManager:
    """Thread-safe coordinator tying together python-chess, clocks, Stockfish, DB, and vision."""

    def __init__(
        self,
        db: Database,
        camera: CameraService,
        vision: BoardVision,
        recognizer: BoardRecognizer,
        engine: StockfishEngine,
    ) -> None:
        self._lock = threading.RLock()
        self.db = db
        self.camera = camera
        self.vision = vision
        self.recognizer = recognizer
        self.pipeline = VisionPipeline(vision, recognizer)
        self.engine = engine

        users = self.db.list_users()
        self.active_user_id: int = users[0]["id"] if users else 1
        self.board = chess.Board()
        self.player_color: chess.Color = chess.WHITE
        self.phase: str = "player_turn"  # player_turn | verifying | engine_thinking | copy_engine_move | promotion_prompt | game_over
        self.status_banner: str = "Your move"
        self.pending_engine_move: Optional[chess.Move] = None
        self.last_move: Optional[chess.Move] = None
        self.ambiguous_move: Optional[chess.Move] = None
        self.time_control = TimeControlConfig()
        self.engine_settings = EngineSettings()
        self.white_time = self.time_control.minutes * 60.0
        self.black_time = self.time_control.minutes * 60.0
        self.clock_running_side: Optional[str] = None
        self.paused: bool = False
        self._last_tick = time.monotonic()
        self.game_started_at = time.monotonic()
        self.recorded_game_id: Optional[int] = None
        self.result_str: Optional[str] = None
        self.termination: Optional[str] = None
        self.eval_enabled: bool = False
        self.last_eval_cp: Optional[float] = None
        self.last_best_line: Optional[str] = None
        self.moves_log: List[Dict[str, Any]] = []
        self.detection_log: List[Dict[str, Any]] = []
        self.last_square_states: Dict[str, Dict[str, Any]] = {}
        self.last_pieces: List[Dict[str, Any]] = []
        self.last_pipeline_metrics: Dict[str, float] = {}
        self.last_pipeline_timings: Dict[str, float] = {}
        self.last_confidence_avg: float = 0.0

        # Integrated VisionSession (single Python vision engine)
        self.cv_config: VisionConfig = DEFAULT_CONFIG
        self.cv_cal_path = Path(os.environ.get("CHESSCV_CV_CAL_PATH", "data/chessvision_calibration.json"))
        self.recorded_dir = Path(os.environ.get("CHESSCV_RECORDED_DIR", "datasets/recorded"))
        self.recorded_session_id = dt.datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.vision_session: Optional[VisionSession] = None
        self.cv_camera_key: Optional[str] = None
        self.stillness_gate = StillnessGate(self.cv_config)
        self.loop = FiveSecondLoop(interval_sec=5.0, still_required_sec=1.0, config=self.cv_config)
        self.body_tracker = BodyTracker(self.cv_config)
        self.piece_registry = PieceRegistry(self.board)
        self.piece_memory = PieceShapeAndEmptyMemory(
            store_path=os.environ.get("CHESSCV_PIECE_MEMORY_PATH", "data/piece_shape_memory.json"),
            config=self.cv_config,
        )
        self.belief_tracker = BayesianBoardBelief()
        self.move_bandit = ContextualMoveBandit(
            store_path=os.environ.get("CHESSCV_RL_POLICY_PATH", "data/rl_move_policy.json")
        )
        self.yolo_detector = YoloPieceDetector(config=self.cv_config)
        self.physical_colors_swapped: bool = False
        self._baseline_snap_score: Optional[float] = None
        self.last_uncalibrated_pieces: List[Dict[str, Any]] = []
        self.last_detected_pieces: List[Dict[str, Any]] = []
        self.last_disagreements: List[Dict[str, Any]] = []
        self._vision_history: List[Dict[str, Any]] = []
        self._bootstrap_ref_frame: Optional[np.ndarray] = None
        self.last_cv_quality: Optional[Dict[str, Any]] = None
        self.pending_engine_move_unpushed: bool = False
        self.pending_engine_move_text: Optional[str] = None
        self.pending_engine_capture: Optional[str] = None
        self.pending_ai_underpromotion: Optional[chess.Move] = None
        self.pending_ai_underpromotion_frame: Optional[np.ndarray] = None
        self.pending_promotion_move: Optional[chess.Move] = None
        self.pending_promotion_frame: Optional[np.ndarray] = None
        self.last_cv_pieces: List[Dict[str, Any]] = []
        self.last_cv_summary: Dict[str, Any] = {
            "calibrated": False,
            "bootstrapped": False,
            "corners": None,
            "quads": None,
            "still": True,
            "moved_recently": False,
            "calm_frames": 0,
            "last_status": None,
            "last_margin": None,
        }
        self._load_cv_calibration()

    def _log_detection(self, level: str, message: str) -> None:
        self.detection_log.insert(0, {
            "time": dt.datetime.now().strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        })
        del self.detection_log[30:]

    def tick_clock(self) -> Optional[str]:
        """Advance the running chess clock. Returns timeout event string if flagged."""
        with self._lock:
            now = time.monotonic()
            dt_sec = max(0.0, now - self._last_tick)
            self._last_tick = now
            if self.paused or self.phase == "game_over" or not self.time_control.enabled:
                return None
            if self.clock_running_side == "white":
                self.white_time = max(0.0, self.white_time - dt_sec)
                if self.white_time <= 0.0:
                    self._finish_game("0-1", "timeout", "White flagged on time.")
                    return "timeout_white"
            elif self.clock_running_side == "black":
                self.black_time = max(0.0, self.black_time - dt_sec)
                if self.black_time <= 0.0:
                    self._finish_game("1-0", "timeout", "Black flagged on time.")
                    return "timeout_black"
            return None

    def new_game(
        self,
        user_id: Optional[int] = None,
        color: str = "white",
        time_control: Optional[TimeControlConfig] = None,
        engine_settings: Optional[EngineSettings] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if user_id is not None and self.db.get_user(user_id):
                self.active_user_id = user_id
            if time_control is not None:
                self.time_control = time_control
            if engine_settings is not None:
                self.engine_settings = engine_settings
                self.engine.configure(engine_settings)

            if color == "random":
                self.player_color = random.choice([chess.WHITE, chess.BLACK])
            else:
                self.player_color = chess.WHITE if color == "white" else chess.BLACK

            self.board = chess.Board()
            self.pending_engine_move = None
            self.pending_engine_move_unpushed = False
            self.pending_engine_move_text = None
            self.pending_ai_underpromotion = None
            self.pending_ai_underpromotion_frame = None
            self.last_move = None
            self.ambiguous_move = None
            self.pending_promotion_move = None
            self.pending_promotion_frame = None
            self.stillness_gate.reset()
            self.loop.reset()
            self.body_tracker.clear()
            self.piece_registry.reset(self.board)
            self.belief_tracker.reset(self.board)
            self.yolo_detector.consensus.clear()
            self.last_detected_pieces = []
            self.last_disagreements = []
            self._vision_history.clear()
            self.moves_log = []
            self.last_eval_cp = None
            self.last_best_line = None
            self.recorded_game_id = None
            self.result_str = None
            self.termination = None
            self.paused = False
            self.white_time = self.time_control.minutes * 60.0 if self.time_control.enabled else 0.0
            self.black_time = self.time_control.minutes * 60.0 if self.time_control.enabled else 0.0
            self._last_tick = time.monotonic()
            self.game_started_at = time.monotonic()
            self.camera.motion_watcher.reset()

            # Attempt baseline calibration + zero-click VisionSession auto-bootstrap immediately if camera & board are ready
            frame = self.camera.get_latest_frame()
            if frame is not None and self.vision.is_calibrated:
                out = self.pipeline.calibrate_baseline(frame, self.board, allow_auto_detect=False)
                if out.ok:
                    self._store_pipeline_output(out)
                    self._log_detection("ok", f"Baseline calibrated ({len(out.pieces)} pieces detected).")
            if self._is_cv_session_active():
                self.vision_session.model.fitted = False
                self.last_cv_summary["bootstrapped"] = False
                if frame is not None:
                    self.cv_auto_bootstrap_if_ready(frame)

            if self.player_color == chess.WHITE:
                self.phase = "player_turn"
                self.clock_running_side = "white"
                self.status_banner = "Your move"
            else:
                self.clock_running_side = "white"
                if self.pending_engine_move is None:
                    self.phase = "engine_thinking"
                    self._play_engine_reply_locked()

            return self.get_state()

    def calibrate_baseline(self, allow_auto_detect: bool = True) -> Tuple[bool, str]:
        with self._lock:
            frame = self.camera.get_latest_frame()
            if frame is None:
                return False, "No USB camera frame available yet."
            out = self.pipeline.calibrate_baseline(frame, self.board, allow_auto_detect=allow_auto_detect)
            if not out.ok:
                self._log_detection("warn", out.error or "Calibration failed.")
                return False, out.error or "Calibration failed."
            self._store_pipeline_output(out)
            self._log_detection("ok", f"Baseline recalibrated ({len(out.pieces)} pieces, {out.timings_ms.get('total', 0)}ms).")
            return True, f"Baseline recalibrated ({len(out.pieces)} pieces detected)."

    def _store_pipeline_output(self, out) -> None:
        self._update_square_snapshot(out.states)
        self.last_pieces = list(out.pieces)
        self.last_pipeline_metrics = dict(out.metrics)
        self.last_pipeline_timings = dict(out.timings_ms)

    def _update_square_snapshot(self, observed: Dict[str, SquareState]) -> None:
        self.last_square_states = {
            sq: {
                "label": st.label,
                "confidence": st.confidence,
                "piece_type": st.piece_type,
                "type_confidence": st.piece_type_confidence,
                "occluded": st.occluded,
            }
            for sq, st in observed.items()
        }
        if observed:
            self.last_confidence_avg = round(sum(s.confidence for s in observed.values()) / len(observed), 3)

    def _add_increment_locked(self, side: chess.Color) -> None:
        if not self.time_control.enabled:
            return
        if side == chess.WHITE:
            self.white_time += self.time_control.increment
        else:
            self.black_time += self.time_control.increment

    def _record_move_locked(self, move: chess.Move, san: str, actor: str) -> None:
        self.moves_log.append({
            "ply": len(self.moves_log) + 1,
            "uci": move.uci(),
            "san": san,
            "fen": self.board.fen(),
            "actor": actor,
        })
        self.last_move = move

    def capture_and_process(self, promotion_choice: Optional[chess.PieceType] = None, force_frame=None) -> Dict[str, Any]:
        """Run one capture -> recognize -> legal-move inference / verification cycle."""
        with self._lock:
            self.tick_clock()
            if self.phase == "game_over":
                return {"status": "game_over", "message": self.status_banner, "state": self.get_state()}

            # If a promotion piece was chosen for a VisionSession-detected pawn promotion, apply it directly.
            if promotion_choice is not None and self.pending_promotion_move is not None:
                return self.cv_apply_promotion(promotion_choice)

            frame = force_frame if force_frame is not None else self.camera.get_latest_frame()
            if frame is None:
                msg = "No USB camera frame available. Plug in your USB webcam or switch to Mock Camera."
                self._log_detection("warn", msg)
                return {"status": "no_frame", "message": msg, "state": self.get_state()}

            # Route through VisionSession when calibrated for the active camera (auto-bootstrapping with zero clicks if needed).
            if self._is_cv_session_active():
                if not self.vision_session.model.fitted:
                    self.cv_auto_bootstrap_if_ready(frame)
                return self.cv_process_frame(frame, promotion_choice=promotion_choice, check_stillness=False, trigger_infer=True)

            out = self.pipeline.run(frame, board=self.board, allow_auto_detect=True)
            if out.blocked:
                msg = out.error or "Camera looks dark or blocked — check lens and room lighting."
                self._log_detection("warn", msg)
                return {"status": "blocked", "message": msg, "state": self.get_state()}
            if not out.ok:
                msg = out.error or "Board corners are not calibrated yet. Open Camera → Calibrate."
                self._log_detection("warn", msg)
                return {"status": "uncalibrated", "message": msg, "state": self.get_state()}

            self._store_pipeline_output(out)
            observed = out.states

            # Case 1: waiting for human to copy the engine's move onto the physical board
            if self.phase == "copy_engine_move" and self.pending_engine_move is not None:
                verified, ratio, mismatched = verify_expected_board(self.board, observed)
                if verified:
                    mv_san = self.moves_log[-1]["san"] if self.moves_log else self.pending_engine_move.uci()
                    self.pending_engine_move = None
                    if out.padded is not None:
                        self.recognizer.calibrate_from_padded(out.padded, self.board)
                    self._add_increment_locked(not self.player_color)
                    if self.board.is_game_over(claim_draw=True):
                        self._check_and_finish_locked()
                    else:
                        self.phase = "player_turn"
                        self.clock_running_side = "white" if self.player_color == chess.WHITE else "black"
                        self.status_banner = "Check! Your move" if self.board.is_check() else "Your move"
                    self._log_detection("ok", f"Verified engine move {mv_san} on physical board.")
                    return {"status": "engine_move_verified", "message": self.status_banner, "state": self.get_state()}

                warn = f"Board doesn't match engine move ({ratio:.0%}). Check squares: {', '.join(mismatched[:5])}."
                self._log_detection("warn", warn)
                return {"status": "mismatch", "message": warn, "mismatched": mismatched, "state": self.get_state()}

            # Case 2: human just moved — match against every legal move
            res = infer_move(self.board, observed, promotion_choice=promotion_choice)
            if res.status == "promotion_needed":
                self.phase = "promotion_prompt"
                self.status_banner = res.reason
                self._log_detection("info", res.reason)
                return {"status": "promotion_needed", "message": res.reason, "state": self.get_state()}

            if res.status == "ok" and res.move is not None:
                self.ambiguous_move = None
                san = self.board.san(res.move)
                self.board.push(res.move)
                self._record_move_locked(res.move, san, "player")
                self._add_increment_locked(self.player_color)
                if out.padded is not None:
                    self.recognizer.calibrate_from_padded(out.padded, self.board)
                self._log_detection("ok", f"Verified your move: {san} ({res.confidence:.0%}, {out.timings_ms.get('total', 0)}ms).")

                if self.board.is_game_over(claim_draw=True):
                    self._check_and_finish_locked()
                    return {"status": "game_over", "message": self.status_banner, "state": self.get_state()}

                self.phase = "engine_thinking"
                self.clock_running_side = "white" if (not self.player_color) == chess.WHITE else "black"
                self._play_engine_reply_locked()
                return {"status": "ok", "move": res.move.uci(), "san": san, "message": self.status_banner, "state": self.get_state()}

            if res.status in ("ambiguous", "low_confidence") and res.move is not None:
                self.ambiguous_move = res.move
            self._log_detection("warn" if res.status != "no_move" else "info", res.reason)
            return {
                "status": res.status,
                "message": res.reason,
                "suggested_uci": res.move.uci() if res.move else None,
                "state": self.get_state(),
            }

    def confirm_move(self, uci: Optional[str] = None) -> Dict[str, Any]:
        """Manually confirm a suggested/ambiguous move (or play directly for testing)."""
        with self._lock:
            target_uci = uci or (self.ambiguous_move.uci() if self.ambiguous_move else None)
            if not target_uci:
                return {"status": "error", "message": "No move specified to confirm.", "state": self.get_state()}
            try:
                move = chess.Move.from_uci(target_uci)
            except ValueError:
                return {"status": "error", "message": f"Invalid UCI move: {target_uci}", "state": self.get_state()}
            if move not in self.board.legal_moves:
                return {"status": "illegal", "message": f"Illegal move: {target_uci}", "state": self.get_state()}

            self.ambiguous_move = None
            san = self.board.san(move)
            self.board.push(move)
            self._record_move_locked(move, san, "player")
            self._add_increment_locked(self.player_color)
            self._log_detection("ok", f"Confirmed move: {san}.")
            if self.board.is_game_over(claim_draw=True):
                self._check_and_finish_locked()
                return {"status": "game_over", "message": self.status_banner, "state": self.get_state()}

            self.phase = "engine_thinking"
            self.clock_running_side = "white" if (not self.player_color) == chess.WHITE else "black"
            self._play_engine_reply_locked()
            return {"status": "ok", "move": move.uci(), "san": san, "message": self.status_banner, "state": self.get_state()}

    def _play_engine_reply_locked(self) -> None:
        move = self.engine.choose_move(self.board)
        if move is None:
            self.phase = "player_turn"
            self.status_banner = "Stockfish unavailable — install Stockfish or make moves manually."
            self._log_detection("warn", self.status_banner)
            return
        san = self.board.san(move)
        is_cap = self.board.is_capture(move)
        cap_piece = self.board.piece_at(move.to_square)
        if is_cap and cap_piece is None and self.board.is_en_passant(move):
            ep_sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
            cap_piece = self.board.piece_at(ep_sq)
        self.pending_engine_capture = cap_piece.symbol() if cap_piece is not None else None
        move_words = describe_move_words(self.board, move)
        self.pending_engine_move = move
        self.pending_engine_move_text = move_words
        self.phase = "copy_engine_move"

        # Always compute quick Stockfish 19 tactical evaluation so the AI profile dial & eval readout stay live
        if self.engine.is_available and not os.environ.get("PYTEST_CURRENT_TEST"):
            self.last_eval_cp, self.last_best_line = self.engine.analyse(self.board, time_limit=0.08)

        # In VisionSession mode, keep the AI move unpushed until the camera verifies it on the physical board.
        if self._is_cv_session_active():
            self.pending_engine_move_unpushed = True
            self.status_banner = move_words
            self._log_detection("info", f"Stockfish 19 chose {san} ({move.uci()}) — waiting for physical verification.")
        else:
            self.pending_engine_move_unpushed = False
            self.board.push(move)
            self._record_move_locked(move, san, "engine")
            self.status_banner = move_words
            self._log_detection("info", f"Stockfish 19 played {san} ({move.uci()}).")

    def _autosave_game_locked(self) -> None:
        """Persist the live game to SQLite after every verified move."""
        tc_label = f"{int(self.time_control.minutes)}+{int(self.time_control.increment)}" if self.time_control.enabled else "No clock"
        duration = max(1.0, time.monotonic() - self.game_started_at)
        self.recorded_game_id = self.db.record_game(
            user_id=self.active_user_id,
            player_color="white" if self.player_color == chess.WHITE else "black",
            engine_level=self.engine_settings.skill_level,
            time_control=tc_label,
            result=self.result_str or "*",
            outcome="in_progress",
            termination="in_progress",
            moves_count=len(self.moves_log),
            duration_sec=duration,
            pgn=self.export_pgn(),
            moves=self.moves_log,
            game_id=self.recorded_game_id,
        )

    def _check_and_finish_locked(self) -> None:
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None:
            return
        term = outcome.termination.name.lower().replace("_", " ")
        if outcome.winner is None:
            self._finish_game("1/2-1/2", term, f"Draw by {term}.")
        else:
            winner_str = "White" if outcome.winner == chess.WHITE else "Black"
            res = "1-0" if outcome.winner == chess.WHITE else "0-1"
            self._finish_game(res, term, f"{winner_str} wins by {term}!")

    def _finish_game(self, result: str, termination: str, banner: str) -> None:
        self.phase = "game_over"
        self.clock_running_side = None
        self.pending_engine_move = None
        self.result_str = result
        self.termination = termination
        self.status_banner = banner

        if result == "1/2-1/2":
            outcome = "draw"
        elif (result == "1-0" and self.player_color == chess.WHITE) or (result == "0-1" and self.player_color == chess.BLACK):
            outcome = "win"
        else:
            outcome = "loss"

        tc_label = f"{int(self.time_control.minutes)}+{int(self.time_control.increment)}" if self.time_control.enabled else "No clock"
        duration = max(1.0, time.monotonic() - self.game_started_at)
        self.recorded_game_id = self.db.record_game(
            user_id=self.active_user_id,
            player_color="white" if self.player_color == chess.WHITE else "black",
            engine_level=self.engine_settings.skill_level,
            time_control=tc_label,
            result=result,
            outcome=outcome,
            termination=termination,
            moves_count=len(self.moves_log),
            duration_sec=duration,
            pgn=self.export_pgn(),
            moves=self.moves_log,
            game_id=self.recorded_game_id,
        )
        self._log_detection("ok", f"Game saved (#{self.recorded_game_id}): {banner}")

    def resign(self) -> Dict[str, Any]:
        with self._lock:
            if self.phase != "game_over":
                res = "0-1" if self.player_color == chess.WHITE else "1-0"
                self._finish_game(res, "resignation", "You resigned.")
            return self.get_state()

    def offer_draw(self) -> Dict[str, Any]:
        with self._lock:
            if self.phase != "game_over":
                self._finish_game("1/2-1/2", "agreement", "Draw agreed.")
            return self.get_state()

    def undo(self) -> Dict[str, Any]:
        with self._lock:
            if not self.board.move_stack:
                return self.get_state()
            # Undo back to the player's last turn (2 plies if engine replied)
            to_pop = 2 if (self.phase in ("player_turn", "copy_engine_move") and len(self.board.move_stack) >= 2 and self.board.turn == self.player_color) else 1
            for _ in range(min(to_pop, len(self.board.move_stack))):
                self.board.pop()
                if self.moves_log:
                    self.moves_log.pop()
            # Restore VisionSession (SquareModel, prev_frame, gain) and BodyTracker references to match the undone ply
            target_ply = len(self.board.move_stack)
            restored_vision = False
            while self._vision_history and self._vision_history[-1]["ply"] > target_ply:
                self._vision_history.pop()
            if self._vision_history and self.vision_session is not None:
                snap = self._vision_history[-1]
                self.vision_session.restore(snap["session"])
                self.body_tracker.restore(snap["body"])
                if "registry" in snap:
                    self.piece_registry.restore(snap["registry"])
                if "belief" in snap:
                    self.belief_tracker.restore(snap["belief"])
                if "piece_memory" in snap:
                    self.piece_memory.restore(snap["piece_memory"])
                restored_vision = True
            self.move_bandit.record_outcome(-1.0, save=not bool(os.environ.get("PYTEST_CURRENT_TEST")))
            self.yolo_detector.consensus.clear()
            self.stillness_gate.reset()
            self.loop.reset()
            self.pending_engine_move = None
            self.pending_engine_move_unpushed = False
            self.pending_engine_move_text = None
            self.pending_ai_underpromotion = None
            self.pending_ai_underpromotion_frame = None
            self.pending_promotion_move = None
            self.pending_promotion_frame = None
            self.ambiguous_move = None
            self.last_move = self.board.peek() if self.board.move_stack else None
            self.phase = "player_turn"
            self.clock_running_side = "white" if self.player_color == chess.WHITE else "black"
            self.status_banner = "Move undone — reset physical pieces to match"
            self._log_detection(
                "info",
                "Undid last turn (vision model & body references restored)." if restored_vision else "Undid last turn.",
            )
            return self.get_state()

    def pause(self, reason: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            self.paused = True
            self.loop.pause_reason = reason or "Paused by player."
            self._last_tick = time.monotonic()
            if reason and self.phase != "game_over":
                self.status_banner = reason
                self._log_detection("warn", reason)
            return self.get_state()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            self.paused = False
            self.loop.pause_reason = None
            self.loop.schedule_next()
            self._last_tick = time.monotonic()
            if self.phase == "copy_engine_move" and self.pending_engine_move_text:
                self.status_banner = self.pending_engine_move_text
            elif self.phase == "player_turn":
                self.status_banner = "Check! Your move" if self.board.is_check() else "Your move"
            return self.get_state()

    def handle_camera_disconnect(self, reason: str = "Camera disconnected — paused automatically.") -> Dict[str, Any]:
        """Auto-pause the game loop if the camera disconnects."""
        with self._lock:
            if self.phase == "game_over" or (self.paused and self.loop.pause_reason == reason):
                return self.get_state()
            return self.pause(reason=reason)

    def toggle_pause(self) -> Dict[str, Any]:
        with self._lock:
            if self.paused:
                return self.resume()
            return self.pause()

    def set_eval_enabled(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self.eval_enabled = enabled
            if enabled and self.engine.is_available:
                self.last_eval_cp, self.last_best_line = self.engine.analyse(self.board)
            elif not enabled:
                self.last_eval_cp = None
                self.last_best_line = None
            return self.get_state()

    def export_pgn(self) -> str:
        user = self.db.get_user(self.active_user_id)
        uname = user["name"] if user else "Human"
        game = chess.pgn.Game.from_board(self.board)
        game.headers["Event"] = "ChessCV Physical vs Stockfish"
        game.headers["Date"] = dt.date.today().strftime("%Y.%m.%d")
        game.headers["White"] = uname if self.player_color == chess.WHITE else f"Stockfish Lv.{self.engine_settings.skill_level}"
        game.headers["Black"] = f"Stockfish Lv.{self.engine_settings.skill_level}" if self.player_color == chess.WHITE else uname
        game.headers["Result"] = self.result_str or ("*" if not self.board.is_game_over() else self.board.result())
        return str(game) + "\n"

    # ---------------- Integrated VisionSession (chessvision) ----------------
    def _is_cv_session_active(self) -> bool:
        """True if VisionSession exists and matches the active camera (never apply USB corners to mock frames)."""
        if self.vision_session is None:
            return False
        if self.cv_camera_key and self.camera.calibration_key == "mock" and self.cv_camera_key != "mock":
            return False
        return True

    def _load_cv_calibration(self) -> None:
        if not self.cv_cal_path.exists():
            return
        try:
            data = json.loads(self.cv_cal_path.read_text(encoding="utf-8"))
            corners = data.get("corners")
            if isinstance(corners, list) and len(corners) == 4:
                self.cv_camera_key = data.get("camera_key")
                geom = BoardGeometry(ensure_consistent_quad_winding(corners))
                self.vision_session = VisionSession(geom, config=self.cv_config)
                self.last_cv_summary["calibrated"] = True
                self.last_cv_summary["corners"] = geom.corners.tolist()
                self.last_cv_summary["quads"] = geom.quad.tolist()
                self.last_cv_summary["physical_white_side"] = self._physical_white_side_from_geom(geom)
        except Exception:
            pass

    def _save_cv_calibration(self, geom: BoardGeometry, camera_key: Optional[str] = None) -> None:
        try:
            self.cv_cal_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "corners": geom.corners.tolist(),
                "heights": geom.heights,
                "core": geom.core,
                "camera_key": camera_key or self.camera.calibration_key,
            }
            self.cv_cal_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def cv_snap_corners(self, frame: np.ndarray, corners: List[List[float]]) -> Dict[str, Any]:
        """Accept 4 rough corner clicks in any order, snap to inner 8x8 checkerboard, and auto-orient [a1, h1, h8, a8]."""
        refined, score, orient = normalize_and_snap_corners(frame, corners, board=self.board, config=self.cv_config)
        geom = BoardGeometry(refined)
        return {
            "ok": True,
            "corners": refined.tolist(),
            "score": round(float(score), 4),
            "orientation": orient,
            "quads": geom.quad.tolist(),
        }

    def _physical_white_side_from_geom(self, geom: BoardGeometry) -> str:
        """Return 'far' if rank-1 (a1..h1) is higher up in the image than rank-8 (a8..h8), else 'near'."""
        y_rank1 = float(0.5 * (geom.corners[0, 1] + geom.corners[1, 1]))
        y_rank8 = float(0.5 * (geom.corners[2, 1] + geom.corners[3, 1]))
        return "far" if y_rank1 < y_rank8 else "near"

    def cv_set_geometry(
        self,
        corners: List[List[float]],
        camera_key: Optional[str] = None,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Confirm and store [a1, h1, h8, a8] calibration, instantiate VisionSession, and auto-bootstrap if camera is live."""
        with self._lock:
            clean_corners = ensure_consistent_quad_winding(corners)
            geom = BoardGeometry(clean_corners)
            self.cv_camera_key = camera_key or self.camera.calibration_key
            self.vision_session = VisionSession(geom, config=self.cv_config)
            self.stillness_gate.reset()
            self.last_cv_pieces = []
            self.last_cv_summary.update({
                "calibrated": True,
                "bootstrapped": False,
                "corners": geom.corners.tolist(),
                "quads": geom.quad.tolist(),
                "physical_white_side": self._physical_white_side_from_geom(geom),
                "last_status": "calibrated",
                "last_margin": None,
            })
            if save:
                self._save_cv_calibration(geom, camera_key=camera_key)
            self._log_detection("ok", "VisionSession board corners saved (a1, h1, h8, a8).")
            frame = self.camera.get_latest_frame()
            if frame is not None and not os.environ.get("PYTEST_CURRENT_TEST"):
                self.cv_auto_bootstrap_if_ready(frame)
            return self.get_state()

    def switch_player_side(self, color: Optional[str] = None) -> Dict[str, Any]:
        """Switch which side the human plays (White vs Black); Stockfish always plays the opposite side."""
        with self._lock:
            if color in ("white", "black"):
                target = chess.WHITE if color == "white" else chess.BLACK
            else:
                target = not self.player_color
            self.player_color = target
            self.pending_engine_move = None
            self.pending_engine_move_unpushed = False
            self.pending_engine_move_text = None
            if not self.board.is_game_over(claim_draw=True):
                if self.board.turn == self.player_color:
                    self.phase = "player_turn"
                    self.clock_running_side = "white" if self.player_color == chess.WHITE else "black"
                    side_lbl = "White (Cream)" if self.player_color == chess.WHITE else "Black (Brown)"
                    self.status_banner = f"Your move as {side_lbl}"
                else:
                    self.phase = "engine_thinking"
                    self.clock_running_side = "white" if (not self.player_color) == chess.WHITE else "black"
                    self._play_engine_reply_locked()
            self._log_detection(
                "ok",
                f"You are now playing {'White' if self.player_color == chess.WHITE else 'Black'} — Stockfish plays {'Black' if self.player_color == chess.WHITE else 'White'}.",
            )
            return self.get_state()

    def cv_auto_detect_board(self, frame: np.ndarray, save: bool = True) -> Dict[str, Any]:
        """Zero-click multi-angle automatic 8x8 board lock + grid-free piece base validation + auto-bootstrap."""
        with self._lock:
            raw_bases: List[List[float]] = []
            if self.yolo_detector.is_available:
                raw_det = self.yolo_detector.detect_uncalibrated_frame(frame, conf_thr=0.20)
                if raw_det.ok:
                    raw_bases = [d.base_px for d in raw_det.detections]
                    self.last_uncalibrated_pieces = [
                        {
                            "name": d.class_name,
                            "color": d.color,
                            "piece_type": d.piece_type,
                            "confidence": d.confidence,
                            "box": d.box_full,
                            "base_px": d.base_px,
                            "source": "detected",
                            "state": "detected",
                        }
                        for d in raw_det.detections
                    ]
            found = auto_detect_board_geometry(
                frame,
                board=self.board,
                raw_base_points=raw_bases if raw_bases else None,
                config=self.cv_config,
            )
            if found is None:
                return {
                    "ok": False,
                    "uncalibrated_pieces": len(self.last_uncalibrated_pieces),
                    "message": "Could not auto-lock 8x8 grid — ensure the middle squares are visible or click the 4 corners.",
                }
            corners = found["corners"].tolist()
            self.physical_colors_swapped = False
            self._baseline_snap_score = float(found["snap_score"])
            self.vision.set_corners(corners, orientation="auto", camera_key=self.camera.calibration_key, save=save, source=found["method"])
            geom = BoardGeometry(found["corners"])
            self.cv_camera_key = self.camera.calibration_key
            self.vision_session = VisionSession(geom, config=self.cv_config)
            self.last_cv_summary.update({
                "calibrated": True,
                "bootstrapped": False,
                "corners": corners,
                "quads": geom.quad.tolist(),
                "physical_white_side": found["white_side"],
                "near_color": found["near_color"],
                "far_color": found["far_color"],
                "physical_colors_swapped": False,
                "snap_score": found["snap_score"],
            })
            if save:
                self._save_cv_calibration(geom, camera_key=self.camera.calibration_key)
            boot = self.cv_bootstrap(frame)
            if self.yolo_detector.is_available:
                self.cv_detect_pieces(frame, conf_thr=0.20)
            self._log_detection(
                "ok",
                f"Auto-locked 8x8 board ({found['method']}, snap {found['snap_score']:.0%}, White={found['white_side']}).",
            )
            return {
                "ok": True,
                "method": found["method"],
                "score": found["score"],
                "snap_score": found["snap_score"],
                "white_side": found["white_side"],
                "near_color": found["near_color"],
                "corners": corners,
                "bootstrap": boot,
                "state": self.get_state(),
            }

    def cv_auto_bootstrap_if_ready(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Automatically lock/heal board geometry, align true physical White (Cream) & Black (Brown) sides,
        and bootstrap VisionSession + BayesianBoardBelief + YOLO with zero clicks."""
        with self._lock:
            if self.vision_session is None:
                auto_res = self.cv_auto_detect_board(frame, save=True)
                return auto_res.get("bootstrap") if auto_res.get("ok") else None
            if self.vision_session.model.fitted:
                return None

            # Check if saved calibration no longer fits the camera view (e.g. camera/board shifted on desk)
            from backend.chessvision.snap import _to_luma

            cur_snap = snap_score(_to_luma(frame), self.vision_session.geom.corners)
            if cur_snap < 0.30 and not os.environ.get("PYTEST_CURRENT_TEST"):
                found = auto_detect_board_geometry(frame, board=self.board, config=self.cv_config)
                if found is not None and found["snap_score"] > cur_snap + 0.12:
                    geom = BoardGeometry(found["corners"])
                    self.vision_session = VisionSession(geom, config=self.cv_config)
                    self._save_cv_calibration(geom, camera_key=self.camera.calibration_key)
                    cur_snap = float(found["snap_score"])
                    self._log_detection("ok", f"Auto-realigned shifted board ({found['method']}, snap {cur_snap:.0%}).")

            # Align [a1, h1, h8, a8] strictly to true physical White (Cream) and true physical Black (Brown)
            self.physical_colors_swapped = False
            if len(self.board.move_stack) == 0:
                bl_quad = order_corners_bl_br_tr_tl(self.vision_session.geom.corners)
                side_info = detect_physical_team_sides(frame, bl_quad, board=self.board)
                target_corners = side_info["corners"]
                if not np.allclose(target_corners, self.vision_session.geom.corners, atol=1.0):
                    geom = BoardGeometry(target_corners)
                    self.vision_session = VisionSession(geom, config=self.cv_config)
                    self.last_cv_summary["corners"] = geom.corners.tolist()
                    self.last_cv_summary["quads"] = geom.quad.tolist()
                self.last_cv_summary["physical_white_side"] = side_info["white_side"]
                self.last_cv_summary["near_color"] = side_info["near_color"]
                self.last_cv_summary["far_color"] = side_info["far_color"]
                self.last_cv_summary["physical_colors_swapped"] = False
            self._baseline_snap_score = float(cur_snap)

            res = self.cv_bootstrap(frame)
            probe_bonuses: Dict[str, float] = {}
            if self.yolo_detector.is_available:
                self.cv_detect_pieces(frame, conf_thr=0.20)
                cons = self.yolo_detector.consensus.combine()
                probe_bonuses = score_legal_moves_with_detector(self.board, cons, physical_colors_swapped=False)

            if (
                res.get("ok")
                and len(self.board.move_stack) == 0
                and len(res.get("suspects", [])) >= 1
                and self.vision_session is not None
            ):
                saved_pf = self.vision_session.prev_frame
                self.vision_session.prev_frame = None
                probe = self.vision_session.infer(frame, self.board, extra_scores=probe_bonuses)
                if probe.status == "move":
                    self.loop._pending_retry = True
                else:
                    self.vision_session.prev_frame = saved_pf
            return res

    def _compute_cv_piece_statuses(self, frame: np.ndarray, board: chess.Board, lp: np.ndarray, gain: float) -> List[Dict[str, Any]]:
        """Build per-piece bounding boxes (original image coords) and status labels for claymorphism overlay."""
        if self.vision_session is None:
            return []
        geom = self.vision_session.geom
        st = state_array(board)
        pdict = piece_dict(board)
        vis = geom.visibility(pdict)
        type_letters = {1: "P", 2: "N", 3: "B", 4: "R", 5: "Q", 6: "K"}
        rows: List[Dict[str, Any]] = []
        for s in range(64):
            probs = np.exp(lp[s])
            seen = float(vis[s]) > self.cv_config.visibility_seen_thr
            if st[s]:
                ptype = pdict[s]
                base_ok = bool(probs[st[s]] >= np.max(probs))
                body_dist, body_same = self.body_tracker.check_square(frame, geom, s, ptype, gain)
                if seen and base_ok:
                    state_lbl = "seen" if (body_same or body_dist is None) else "base only"
                elif body_same:
                    state_lbl = "seen by body"
                elif seen:
                    state_lbl = "check"
                else:
                    state_lbl = "hidden or changed"
                x0, y0, x1, y1 = geom.silhouette(s, ptype)
                rows.append({
                    "square": chess.square_name(s),
                    "sq_index": s,
                    "color": "white" if st[s] == 1 else "black",
                    "piece_type": ptype,
                    "name": ("w" if st[s] == 1 else "b") + type_letters[ptype],
                    "state": state_lbl,
                    "visibility": round(float(vis[s]), 3),
                    "confidence": round(float(probs[st[s]]), 3),
                    "box": [round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)],
                    "body_dist": round(float(body_dist), 2) if body_dist is not None else None,
                })
            elif seen and float(max(probs[1], probs[2])) > self.cv_config.unexpected_prob_thr:
                x0, y0, x1, y1 = geom.silhouette(s, 1)
                rows.append({
                    "square": chess.square_name(s),
                    "sq_index": s,
                    "color": "unknown",
                    "piece_type": 0,
                    "name": "?",
                    "state": "unexpected",
                    "visibility": round(float(vis[s]), 3),
                    "confidence": round(float(max(probs[1], probs[2])), 3),
                    "box": [round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)],
                    "body_dist": None,
                })
        return rows

    def _push_vision_snapshot_locked(self) -> None:
        if self.vision_session is None or not self.vision_session.model.fitted:
            return
        ply = len(self.board.move_stack)
        # Keep only snapshots <= ply and replace any existing entry at the same ply
        self._vision_history = [h for h in self._vision_history if h["ply"] < ply]
        self._vision_history.append({
            "ply": ply,
            "session": self.vision_session.snapshot(),
            "body": self.body_tracker.snapshot(),
            "registry": self.piece_registry.snapshot(),
            "belief": self.belief_tracker.snapshot(),
            "piece_memory": self.piece_memory.snapshot(),
        })

    def cv_bootstrap(self, frame: np.ndarray, fen: Optional[str] = None) -> Dict[str, Any]:
        """Bootstrap VisionSession from a known board position (default: current game board)."""
        with self._lock:
            if self.vision_session is None:
                return {"ok": False, "message": "Mark and confirm the 4 board corners (a1, h1, h8, a8) first."}
            if fen:
                try:
                    self.board = chess.Board(fen)
                except ValueError:
                    return {"ok": False, "message": "Invalid FEN string."}
                self.pending_engine_move = None
                self.pending_promotion_move = None
                self.pending_promotion_frame = None

            suspects = self.vision_session.bootstrap(frame, self.board)
            self._bootstrap_ref_frame = frame.copy()
            self.stillness_gate.reset()
            self.loop.reset()
            self.body_tracker.bootstrap(frame, self.vision_session.geom, self.board, gain=1.0)
            self.piece_registry.reset(self.board)
            self.piece_memory.reset_board_session()
            self.piece_memory.learn_from_verified_board(
                frame,
                self.vision_session.geom,
                self.board,
                self.piece_registry,
                gain=1.0,
                save=not bool(os.environ.get("PYTEST_CURRENT_TEST")),
            )
            self.belief_tracker.reset(self.board)
            self.yolo_detector.consensus.clear()
            self.last_disagreements = []
            self._vision_history.clear()
            self._push_vision_snapshot_locked()
            # If the player chose Black and AI is White with no move chosen yet, let AI pick first move now.
            if self.player_color == chess.BLACK and self.board.turn == chess.WHITE and self.pending_engine_move is None:
                self.phase = "engine_thinking"
                self._play_engine_reply_locked()
            self.last_cv_quality = check_setup_quality(
                frame, self.vision_session.geom, self.board, ref_frame_bgr=None, config=self.cv_config
            ).to_dict()

            # Held-out leave-one-square-out sanity check (matches web/index.html)
            lp, gain, X = self.vision_session.observe(frame, self.board)
            lab = state_array(self.board)
            vis = self.vision_session.geom.visibility(piece_dict(self.board))
            ok_cnt = 0
            vis_cnt = 0
            for s in range(64):
                if vis[s] <= self.cv_config.visibility_seen_thr:
                    continue
                w = vis.copy()
                w[s] = 0.0
                m = SquareModel()
                m.fit(X, lab, w)
                ll = m.loglik(X)[s]
                vis_cnt += 1
                if int(np.argmax(ll)) == int(lab[s]):
                    ok_cnt += 1

            self.last_cv_pieces = self._compute_cv_piece_statuses(frame, self.board, lp, gain)
            self.last_cv_summary.update({
                "bootstrapped": True,
                "held_out_ok": ok_cnt,
                "visible_squares": vis_cnt,
                "hidden_squares": 64 - vis_cnt,
                "suspect_count": len(suspects),
                "last_status": "bootstrapped",
            })
            msg = f"Learned position. Held-out check: {ok_cnt}/{vis_cnt} visible squares correct ({64 - vis_cnt} hidden)."
            if vis_cnt < self.cv_config.min_visible_squares:
                msg += " Raise the camera and tilt it down to see more squares."
            self._log_detection("ok", msg)
            return {
                "ok": True,
                "message": msg,
                "held_out_ok": ok_cnt,
                "visible_squares": vis_cnt,
                "hidden_squares": 64 - vis_cnt,
                "quality": self.last_cv_quality,
                "suspects": [
                    {"square": chess.square_name(s), "expected": exp, "observed": obs, "confidence": round(conf, 3)}
                    for s, exp, obs, conf in suspects
                ],
                "pieces": self.last_cv_pieces,
                "state": self.get_state(),
            }

    def cv_check_quality(self, frame: np.ndarray) -> Dict[str, Any]:
        """Run setup quality checks (near/far blur, glare, hidden squares, board drift)."""
        with self._lock:
            if self.vision_session is None:
                return {"ok": False, "message": "Mark and confirm the 4 board corners first."}
            report = check_setup_quality(
                frame,
                self.vision_session.geom,
                self.board,
                ref_frame_bgr=self._bootstrap_ref_frame,
                config=self.cv_config,
            )
            self.last_cv_quality = report.to_dict()
            if report.warnings:
                self._log_detection("warn", "Quality check: " + " | ".join(report.warnings))
            else:
                self._log_detection("ok", f"Quality OK (blur {report.blur_near:.0f}/{report.blur_far:.0f}, glare {report.glare_fraction:.1%}).")
            return self.last_cv_quality

    def cv_save_regression_sample(
        self,
        frame: np.ndarray,
        session_id: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save a real frame + current game position (FEN, last move, corners, quality) for regression replay."""
        import cv2

        with self._lock:
            sid = session_id or self.recorded_session_id
            out_dir = self.recorded_dir / sid
            out_dir.mkdir(parents=True, exist_ok=True)
            corners = self.vision_session.geom.corners.tolist() if self.vision_session is not None else None
            if corners is not None and not (out_dir / "calibration.json").exists():
                (out_dir / "calibration.json").write_text(
                    json.dumps({"corners": corners}, indent=2), encoding="utf-8"
                )
            existing = sorted(p for p in out_dir.glob("*.json") if p.name != "calibration.json")
            idx = len(existing)
            mv_tag = self.last_move.uci() if self.last_move is not None else "start"
            stem = f"{idx:03d}_{mv_tag}"
            img_path = out_dir / f"{stem}.jpg"
            meta_path = out_dir / f"{stem}.json"
            cv2.imwrite(str(img_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            quality = None
            if self.vision_session is not None:
                quality = check_setup_quality(
                    frame,
                    self.vision_session.geom,
                    self.board,
                    ref_frame_bgr=self._bootstrap_ref_frame,
                    config=self.cv_config,
                ).to_dict()
            meta = {
                "index": idx,
                "timestamp": dt.datetime.now().isoformat(),
                "fen": self.board.fen(),
                "move": self.last_move.uci() if self.last_move is not None else None,
                "phase": self.phase,
                "ply": len(self.board.move_stack),
                "corners": corners,
                "quality": quality,
                "note": note,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self._log_detection("ok", f"Saved regression frame {sid}/{stem}.jpg")
            return {
                "ok": True,
                "session_id": sid,
                "image_path": str(img_path),
                "meta_path": str(meta_path),
                "sample_count": idx + 1,
            }

    def cv_apply_promotion(self, promotion_choice: chess.PieceType) -> Dict[str, Any]:
        """Complete a VisionSession-detected pawn promotion once the user picks Q/R/B/N."""
        with self._lock:
            if self.pending_promotion_move is None:
                return {"status": "error", "message": "No pending promotion to complete.", "state": self.get_state()}
            base_mv = self.pending_promotion_move
            promo_mv = chess.Move(base_mv.from_square, base_mv.to_square, promotion=promotion_choice)
            if promo_mv not in self.board.legal_moves:
                return {"status": "illegal", "message": f"Illegal promotion move: {promo_mv.uci()}", "state": self.get_state()}
            frame = self.pending_promotion_frame
            self.pending_promotion_move = None
            self.pending_promotion_frame = None

            san = self.board.san(promo_mv)
            board_before = self.board.copy(stack=False)
            self.board.push(promo_mv)
            self._record_move_locked(promo_mv, san, "player")
            self._add_increment_locked(self.player_color)
            if self.vision_session is not None and frame is not None:
                self.vision_session.confirm(frame, self.board)
                lp, gain, _ = self.vision_session.observe(frame, self.board)
                self.body_tracker.update_after_move(frame, self.vision_session.geom, board_before, promo_mv, self.board, gain=gain)
                self.piece_registry.apply_move(board_before, promo_mv)
                self._push_vision_snapshot_locked()
                self.last_cv_pieces = self._compute_cv_piece_statuses(frame, self.board, lp, gain)
            self._autosave_game_locked()
            self._log_detection("ok", f"Verified promotion: {san}.")
            if self.board.is_game_over(claim_draw=True):
                self._check_and_finish_locked()
                return {"status": "game_over", "message": self.status_banner, "state": self.get_state()}
            self.phase = "engine_thinking"
            self.clock_running_side = "white" if (not self.player_color) == chess.WHITE else "black"
            self._play_engine_reply_locked()
            return {"status": "move", "move": promo_mv.uci(), "san": san, "message": self.status_banner, "state": self.get_state()}

    def confirm_ai_underpromotion(self) -> Dict[str, Any]:
        """Confirm that the player placed the AI's under-promoted piece (R/B/N) on the physical board."""
        with self._lock:
            if self.pending_ai_underpromotion is None:
                return {"status": "error", "message": "No pending AI under-promotion to confirm.", "state": self.get_state()}
            mv = self.pending_ai_underpromotion
            frame = self.pending_ai_underpromotion_frame
            self.pending_ai_underpromotion = None
            self.pending_ai_underpromotion_frame = None
            board_before = self.board.copy(stack=False)
            if self.pending_engine_move_unpushed and mv in self.board.legal_moves:
                san = self.board.san(mv)
                self.board.push(mv)
                self._record_move_locked(mv, san, "engine")
            else:
                san = self.moves_log[-1]["san"] if self.moves_log else mv.uci()
            self.pending_engine_move = None
            self.pending_engine_move_unpushed = False
            self.pending_engine_move_text = None
            self.loop.uncertain_streak = 0
            if self.vision_session is not None and frame is not None:
                self.vision_session.confirm(frame, self.board)
                lp, gain, _ = self.vision_session.observe(frame, self.board)
                self.body_tracker.update_after_move(frame, self.vision_session.geom, board_before, mv, self.board, gain=gain)
                self.piece_registry.apply_move(board_before, mv)
                self._push_vision_snapshot_locked()
                self.last_cv_pieces = self._compute_cv_piece_statuses(frame, self.board, lp, gain)
            self._autosave_game_locked()
            self._add_increment_locked(not self.player_color)
            if self.board.is_game_over(claim_draw=True):
                self._check_and_finish_locked()
            else:
                self.phase = "player_turn"
                self.clock_running_side = "white" if self.player_color == chess.WHITE else "black"
                self.status_banner = "Check! Your move" if self.board.is_check() else "Your move"
            self._log_detection("ok", f"Confirmed AI under-promotion {san}.")
            return {"status": "engine_move_verified", "move": mv.uci(), "san": san, "message": self.status_banner, "state": self.get_state()}

    def cv_observe_motion(self, frame: np.ndarray, now: Optional[float] = None) -> Dict[str, Any]:
        """Feed a continuous camera frame into the 5-second loop motion detector."""
        with self._lock:
            if self.vision_session is None or not self.vision_session.model.fitted:
                return {"ready": False, "loop": self.loop.get_status(now)}
            sample = self.loop.observe_motion(frame, self.vision_session.geom, now=now)
            self.last_cv_summary["still"] = not sample.is_moving
            return {
                "ready": self.loop.should_run_scheduled_check(now=now),
                "sample": sample.__dict__,
                "loop": self.loop.get_status(now),
            }

    def cv_process_frame(
        self,
        frame: np.ndarray,
        promotion_choice: Optional[chess.PieceType] = None,
        check_stillness: bool = False,
        trigger_infer: bool = True,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Process a frame through VisionSession with single-flight locking, 5s stillness gating,
        castling rook-first wait, 3x uncertain naming, AI under-promotion confirmation, and auto-save."""
        if not self.loop.try_acquire_check():
            return {"status": "busy", "message": "Check already in progress.", "state": self.get_state()}
        try:
            with self._lock:
                self.tick_clock()
                if self.phase == "game_over":
                    return {"status": "game_over", "message": self.status_banner, "state": self.get_state()}
                if self.paused:
                    return {"status": "paused", "message": self.loop.pause_reason or "Game is paused.", "state": self.get_state()}
                if self.vision_session is None:
                    if not os.environ.get("PYTEST_CURRENT_TEST"):
                        auto_r = self.cv_auto_detect_board(frame, save=True)
                        if not auto_r.get("ok"):
                            return {"status": "uncalibrated", "message": auto_r["message"], "state": self.get_state()}
                    else:
                        return {"status": "uncalibrated", "message": "Mark and confirm the 4 board corners first.", "state": self.get_state()}
                if not self.vision_session.model.fitted:
                    self.cv_auto_bootstrap_if_ready(frame)

                # Continuous self-healing homography drift compensation on live frames
                if not os.environ.get("PYTEST_CURRENT_TEST") and self.vision_session is not None:
                    healed_g, did_heal, new_sc = heal_geometry_drift(
                        frame, self.vision_session.geom, baseline_snap_score=self._baseline_snap_score, config=self.cv_config
                    )
                    if did_heal:
                        self.vision_session.geom = healed_g
                        self.vision_session.inferer.geom = healed_g
                        self.vision_session.prev_frame = frame.copy()
                        self._baseline_snap_score = new_sc
                        self.last_cv_summary["corners"] = healed_g.corners.tolist()
                        self.last_cv_summary["quads"] = healed_g.quad.tolist()
                        self._save_cv_calibration(healed_g, camera_key=self.camera.calibration_key)
                        self._log_detection("info", f"Auto-healed camera/board shift (snap {new_sc:.0%}).")
                        return {
                            "status": "none",
                            "message": f"Camera/board shift auto-aligned (snap {new_sc:.0%}).",
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }
                    elif new_sc < 0.34:
                        # Large board/camera displacement (>32 px): run full 64ms zero-click auto-board lock
                        auto_r = self.cv_auto_detect_board(frame, save=True)
                        if auto_r.get("ok"):
                            return {
                                "status": "none",
                                "message": f"Auto-locked 8x8 board after camera/board move (snap {auto_r['snap_score']:.0%}).",
                                "pieces": self.last_cv_pieces,
                                "state": self.get_state(),
                            }

                use_frame = frame
                if check_stillness:
                    st = self.stillness_gate.update(frame, self.vision_session.geom)
                    sample = self.loop.observe_motion(frame, self.vision_session.geom, now=now)
                    self.last_cv_summary["still"] = st.still and not sample.is_moving
                    self.last_cv_summary["moved_recently"] = st.moved_recently
                    self.last_cv_summary["calm_frames"] = st.calm_frames
                    if not st.still or sample.is_moving:
                        return {
                            "status": "moving",
                            "message": "Hand or piece moving — will retry as soon as board settles...",
                            "stillness": st.__dict__,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }
                    med = self.stillness_gate.median_frame()
                    if med is not None:
                        use_frame = med
                    if not trigger_infer and not st.ready_to_infer:
                        lp, gain, _ = self.vision_session.observe(use_frame, self.board)
                        self.last_cv_pieces = self._compute_cv_piece_statuses(use_frame, self.board, lp, gain)
                        return {
                            "status": "watching",
                            "message": self.status_banner,
                            "stillness": st.__dict__,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }
                    if st.ready_to_infer:
                        self.stillness_gate.consume_motion_trigger()

                # Self-heal if it is the AI's turn with no pending engine move yet (ensures AI always plays the opposite side)
                if self.board.turn != self.player_color and self.pending_engine_move is None and not self.board.is_game_over(claim_draw=True):
                    self.phase = "engine_thinking"
                    self._play_engine_reply_locked()

                # Case 1: Human must copy the AI's move onto the physical board
                if self.phase == "copy_engine_move" and self.pending_engine_move is not None:
                    ai_move = self.pending_engine_move
                    if self.pending_engine_move_unpushed:
                        board_before_engine = self.board.copy(stack=False)
                    else:
                        board_before_engine = self.board.copy()
                        if board_before_engine.move_stack:
                            board_before_engine.pop()

                    res = self.vision_session.infer(use_frame, board_before_engine, expected=ai_move)
                    self.last_cv_summary["last_status"] = res.status
                    self.last_cv_summary["last_margin"] = round(float(res.margin), 2)

                    # Special case: AI chose an under-promotion (R/B/N). MoveInferer only proposes Queen,
                    # so match from/to squares and ask the player to confirm the piece.
                    if (
                        ai_move.promotion in (chess.ROOK, chess.BISHOP, chess.KNIGHT)
                        and res.move is not None
                        and res.status in ("move", "wrong_move")
                        and res.move.from_square == ai_move.from_square
                        and res.move.to_square == ai_move.to_square
                    ):
                        self.pending_ai_underpromotion = ai_move
                        self.pending_ai_underpromotion_frame = use_frame.copy()
                        self.loop.uncertain_streak = 0
                        piece_lbl = {chess.ROOK: "Rook", chess.BISHOP: "Bishop", chess.KNIGHT: "Knight"}[ai_move.promotion]
                        msg = f"AI under-promotion detected ({chess.square_name(ai_move.from_square)}→{chess.square_name(ai_move.to_square)}): confirm you placed a {piece_lbl} on {chess.square_name(ai_move.to_square)}."
                        self.status_banner = msg
                        self._log_detection("info", msg)
                        return {
                            "status": "confirm_ai_promotion",
                            "expected_move": ai_move.uci(),
                            "promotion_piece": piece_lbl,
                            "message": msg,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }

                    if res.status == "move" and res.move == ai_move:
                        if self.pending_engine_move_unpushed:
                            mv_san = self.board.san(ai_move)
                            self.board.push(ai_move)
                            self._record_move_locked(ai_move, mv_san, "engine")
                        else:
                            mv_san = self.moves_log[-1]["san"] if self.moves_log else ai_move.uci()
                        self.pending_engine_move = None
                        self.pending_engine_move_unpushed = False
                        self.pending_engine_move_text = None
                        self.loop.uncertain_streak = 0
                        self.vision_session.confirm(use_frame, self.board)
                        lp, gain, _ = self.vision_session.observe(use_frame, self.board)
                        self.body_tracker.update_after_move(
                            use_frame, self.vision_session.geom, board_before_engine, ai_move, self.board, gain=gain
                        )
                        self.piece_registry.apply_move(board_before_engine, ai_move)
                        self.piece_memory.learn_from_verified_board(
                            use_frame,
                            self.vision_session.geom,
                            self.board,
                            self.piece_registry,
                            gain=gain,
                            save=not bool(os.environ.get("PYTEST_CURRENT_TEST")),
                        )
                        self.belief_tracker.transition_after_move(board_before_engine, ai_move, self.board)
                        self._push_vision_snapshot_locked()
                        self._autosave_game_locked()
                        self.last_cv_pieces = self._compute_cv_piece_statuses(use_frame, self.board, lp, gain)
                        self._add_increment_locked(not self.player_color)
                        if self.board.is_game_over(claim_draw=True):
                            self._check_and_finish_locked()
                        else:
                            self.phase = "player_turn"
                            self.clock_running_side = "white" if self.player_color == chess.WHITE else "black"
                            self.status_banner = "Check! Your move" if self.board.is_check() else "Your move"
                        self._log_detection("ok", f"Verified AI move {mv_san} on physical board (margin {res.margin:.1f}).")
                        return {
                            "status": "engine_move_verified",
                            "move": ai_move.uci(),
                            "san": mv_san,
                            "margin": round(float(res.margin), 2),
                            "message": self.status_banner,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }

                    lp, gain, _ = self.vision_session.observe(use_frame, board_before_engine)
                    self.last_cv_pieces = self._compute_cv_piece_statuses(use_frame, board_before_engine, lp, gain)
                    if res.status == "wrong_move":
                        self.loop.uncertain_streak = 0
                        got_txt = (
                            f"{chess.square_name(res.move.from_square)}→{chess.square_name(res.move.to_square)}"
                            if res.move
                            else "a different move"
                        )
                        exp_txt = self.pending_engine_move_text or describe_move_words(board_before_engine, ai_move)
                        msg = f"Wrong AI move on board (saw {got_txt}). Undo that move on the physical board and {exp_txt}."
                        self._log_detection("warn", msg)
                        return {
                            "status": "wrong_move",
                            "expected_move": ai_move.uci(),
                            "detected_move": res.move.uci() if res.move else None,
                            "margin": round(float(res.margin), 2),
                            "message": msg,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }

                    if res.status == "uncertain":
                        self.loop.uncertain_streak += 1
                        if self.loop.uncertain_streak >= 3:
                            names = ", ".join(chess.square_name(s) for s, *_ in res.suspects[:4]) or "board squares"
                            msg = f"Unclear after {self.loop.uncertain_streak} checks — check squares: {names}. {self.pending_engine_move_text or ''}"
                        else:
                            msg = f"Unclear read — trying again. {self.pending_engine_move_text or ''}"
                        self._log_detection("warn", msg)
                        return {
                            "status": "uncertain",
                            "uncertain_streak": self.loop.uncertain_streak,
                            "expected_move": ai_move.uci(),
                            "margin": round(float(res.margin), 2),
                            "message": msg,
                            "suspects": [chess.square_name(s) for s, *_ in res.suspects[:6]],
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }

                    self.loop.uncertain_streak = 0
                    msg = self.pending_engine_move_text or f"Waiting for {ai_move.uci()} on your physical board."
                    return {
                        "status": "none",
                        "expected_move": ai_move.uci(),
                        "margin": round(float(res.margin), 2),
                        "message": msg,
                        "pieces": self.last_cv_pieces,
                        "state": self.get_state(),
                    }

                # Case 2: Player's move — fuse SquareModel + YOLO26s + BodyTracker + BayesianBoardBelief + Contextual UCB1
                yolo_cons: Dict[int, Any] = {}
                yolo_bonuses: Dict[str, float] = {}
                lp_cur, gain_cur, _ = self.vision_session.observe(use_frame, self.board)
                if self.yolo_detector.is_available:
                    det_res = self.yolo_detector.detect_frame(
                        use_frame,
                        self.vision_session.geom,
                        is_moving=False,
                        conf_thr=0.20,
                        add_to_consensus=True,
                    )
                    if det_res.ok:
                        yolo_cons = self.yolo_detector.consensus.combine()
                        yolo_bonuses = score_legal_moves_with_detector(
                            self.board, yolo_cons, physical_colors_swapped=self.physical_colors_swapped
                        )
                        self.last_detected_pieces, self.last_disagreements = reconcile_detections_with_game(
                            yolo_cons,
                            self.board,
                            self.vision_session.geom,
                            self.piece_registry,
                            config=self.cv_config,
                            physical_colors_swapped=self.physical_colors_swapped,
                            logpost=lp_cur,
                            piece_memory=self.piece_memory,
                            frame_bgr=use_frame,
                            gain=gain_cur,
                        )

                body_matches = {
                    sq: self.body_tracker.check_square(use_frame, self.vision_session.geom, sq, p.piece_type, gain_cur)[1]
                    for sq, p in self.board.piece_map().items()
                }
                self.belief_tracker.update_observation(
                    self.board, self.vision_session.geom, lp_cur, yolo_cons, body_matches=body_matches
                )
                vis_n = int(self.last_cv_summary.get("visible_squares") or 44)
                glare_f = float((self.last_cv_quality or {}).get("glare_fraction") or 0.0)
                _, belief_w, _ = self.move_bandit.select_parameters(vis_n, glare_f, bool(yolo_cons))
                belief_bonuses = self.belief_tracker.score_legal_moves(self.board, weight=belief_w)
                fused_bonuses: Dict[str, float] = dict(yolo_bonuses)
                for k_uci, b_sc in belief_bonuses.items():
                    fused_bonuses[k_uci] = round(fused_bonuses.get(k_uci, 0.0) + b_sc, 3)

                res = self.vision_session.infer(use_frame, self.board, extra_scores=fused_bonuses)
                self.last_cv_summary["last_status"] = res.status
                self.last_cv_summary["last_margin"] = round(float(res.margin), 2)

                if res.status == "move" and res.move is not None:
                    self.loop.uncertain_streak = 0

                    # If YOLO has a high-confidence type reading on the destination square that disagrees
                    # with the inferred legal move's physical piece color, flag it instead of silently overwriting.
                    if yolo_cons and res.move.to_square in yolo_cons:
                        det_to = yolo_cons[res.move.to_square]
                        mover_p = self.board.piece_at(res.move.from_square)
                        exp_type = res.move.promotion or (mover_p.piece_type if mover_p else None)
                        exp_phys_col = (
                            ("black" if mover_p.color else "white")
                            if self.physical_colors_swapped
                            else ("white" if mover_p.color else "black")
                        ) if mover_p is not None else None
                        if (
                            mover_p is not None
                            and exp_type is not None
                            and det_to.confidence >= 0.70
                            and det_to.color != exp_phys_col
                        ):
                            sq_n = chess.square_name(res.move.to_square)
                            msg = (
                                f"Disagreement on {sq_n}: game expects {'white' if mover_p.color else 'black'} "
                                f"piece, but camera detected {det_to.class_name} ({det_to.confidence:.0%})."
                            )
                            self.last_disagreements = [{
                                "square": sq_n,
                                "kind": "move_vs_detector_disagreement",
                                "game_expected": f"{'white' if mover_p.color else 'black'}",
                                "camera_saw": det_to.class_name,
                                "camera_confidence": det_to.confidence,
                                "message": msg,
                            }]
                            self._log_detection("warn", msg)
                            return {
                                "status": "uncertain",
                                "margin": round(float(res.margin), 2),
                                "yolo_bonus": yolo_bonuses.get(res.move.uci(), 0.0),
                                "message": msg,
                                "disagreements": self.last_disagreements,
                                "pieces": self.last_detected_pieces or self.last_cv_pieces,
                                "state": self.get_state(),
                            }

                    # Castling rook-first protection: wait 1 extra check if rook move could be first half of O-O / O-O-O
                    if is_castling_rook_first_half(self.board, res.move):
                        if self.loop.castling_hold_move != res.move:
                            self.loop.castling_hold_move = res.move
                            msg = f"Rook moved ({res.move.uci()}) — waiting one more check in case you are castling..."
                            self._log_detection("info", msg)
                            return {
                                "status": "castling_wait",
                                "held_move": res.move.uci(),
                                "margin": round(float(res.margin), 2),
                                "message": msg,
                                "pieces": self.last_cv_pieces,
                                "state": self.get_state(),
                            }
                    self.loop.castling_hold_move = None

                    if res.needs_promotion and promotion_choice is None:
                        self.pending_promotion_move = res.move
                        self.pending_promotion_frame = use_frame.copy()
                        self.phase = "promotion_prompt"
                        self.status_banner = "Promotion detected — choose Queen, Rook, Bishop, or Knight"
                        self._log_detection("info", self.status_banner)
                        return {
                            "status": "promotion_needed",
                            "move": res.move.uci(),
                            "margin": round(float(res.margin), 2),
                            "message": self.status_banner,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }

                    mv = (
                        chess.Move(res.move.from_square, res.move.to_square, promotion=promotion_choice)
                        if (res.needs_promotion and promotion_choice is not None)
                        else res.move
                    )
                    if mv not in self.board.legal_moves:
                        return {
                            "status": "none",
                            "message": "Move already applied or no longer legal.",
                            "state": self.get_state(),
                        }
                    self.ambiguous_move = None
                    self.pending_promotion_move = None
                    self.pending_promotion_frame = None
                    san = self.board.san(mv)
                    board_before = self.board.copy(stack=False)
                    self.board.push(mv)
                    self._record_move_locked(mv, san, "player")
                    self._add_increment_locked(self.player_color)
                    self.vision_session.confirm(use_frame, self.board)
                    lp, gain, _ = self.vision_session.observe(use_frame, self.board)
                    self.body_tracker.update_after_move(
                        use_frame, self.vision_session.geom, board_before, mv, self.board, gain=gain
                    )
                    self.piece_registry.apply_move(board_before, mv)
                    yolo_boxes_map = {sq: c.box_full for sq, c in yolo_cons.items()} if yolo_cons else None
                    self.piece_memory.learn_from_verified_board(
                        use_frame,
                        self.vision_session.geom,
                        self.board,
                        self.piece_registry,
                        yolo_boxes_by_sq=yolo_boxes_map,
                        gain=gain,
                        save=not bool(os.environ.get("PYTEST_CURRENT_TEST")),
                    )
                    self.belief_tracker.transition_after_move(board_before, mv, self.board)
                    self.move_bandit.record_outcome(1.0, save=not bool(os.environ.get("PYTEST_CURRENT_TEST")))
                    self._push_vision_snapshot_locked()
                    self._autosave_game_locked()
                    self.last_cv_pieces = self._compute_cv_piece_statuses(use_frame, self.board, lp, gain)
                    self._log_detection("ok", f"Verified your move: {san} (margin {res.margin:.1f}).")

                    if self.board.is_game_over(claim_draw=True):
                        self._check_and_finish_locked()
                        return {
                            "status": "game_over",
                            "move": mv.uci(),
                            "san": san,
                            "message": self.status_banner,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }

                    self.phase = "engine_thinking"
                    self.clock_running_side = "white" if (not self.player_color) == chess.WHITE else "black"
                    self._play_engine_reply_locked()
                    return {
                        "status": "move",
                        "move": mv.uci(),
                        "san": san,
                        "margin": round(float(res.margin), 2),
                        "message": self.status_banner,
                        "pieces": self.last_cv_pieces,
                        "state": self.get_state(),
                    }

                # "uncertain" or "none": check if player accidentally moved the OPPOSITE color piece on their turn!
                lp, gain, _ = self.vision_session.observe(use_frame, self.board)
                self.last_cv_pieces = self._compute_cv_piece_statuses(use_frame, self.board, lp, gain)
                if res.status in ("uncertain", "none") and len(res.suspects) >= 2:
                    opp_board = self.board.copy(stack=False)
                    opp_board.turn = not self.board.turn
                    opp_res = self.vision_session.infer(use_frame, opp_board)
                    if opp_res.status == "move" and opp_res.move is not None and opp_res.margin >= 4.5:
                        opp_col = "Black (Brown)" if opp_board.turn == chess.BLACK else "White (Cream)"
                        my_col = "White (Cream)" if self.board.turn == chess.WHITE else "Black (Brown)"
                        opp_san = opp_board.san(opp_res.move)
                        msg = (
                            f"Saw {opp_col} move {opp_san}, but it is {my_col}'s turn! "
                            f"Reset {opp_san} and move {my_col}, or click 'Switch Side' to play {opp_col}."
                        )
                        self._log_detection("warn", msg)
                        return {
                            "status": "wrong_move",
                            "detected_move": opp_res.move.uci(),
                            "margin": round(float(opp_res.margin), 2),
                            "message": msg,
                            "pieces": self.last_cv_pieces,
                            "state": self.get_state(),
                        }
                if res.status == "uncertain":
                    self.move_bandit.record_outcome(-0.4, save=not bool(os.environ.get("PYTEST_CURRENT_TEST")))
                    self.loop.uncertain_streak += 1
                    if self.loop.uncertain_streak >= 3:
                        names = ", ".join(chess.square_name(s) for s, *_ in res.suspects[:4]) or "unclear squares"
                        msg = f"Unclear after {self.loop.uncertain_streak} checks — check squares: {names}."
                    else:
                        msg = "Unclear read — trying again on next check."
                    self._log_detection("warn", msg)
                else:
                    self.loop.uncertain_streak = 0
                    self.loop.castling_hold_move = None
                    msg = res.describe(self.board)
                    self._log_detection("info", msg)
                return {
                    "status": res.status,
                    "uncertain_streak": self.loop.uncertain_streak,
                    "margin": round(float(res.margin), 2),
                    "message": msg,
                    "suspects": [
                        {"square": chess.square_name(s), "expected": exp, "observed": obs, "confidence": round(conf, 3)}
                        for s, exp, obs, conf in res.suspects[:6]
                    ],
                    "pieces": self.last_cv_pieces,
                    "state": self.get_state(),
                }
        finally:
            self.loop.release_check(now=now)

    def get_loop_state_name(self) -> str:
        if self.phase == "game_over":
            return "game_over"
        if self.paused:
            return "paused"
        if self.phase == "engine_thinking":
            return "ai_thinking"
        if self.phase == "copy_engine_move":
            return "waiting_ai_move"
        return "player_turn"

    def cv_detect_pieces(
        self,
        frame: np.ndarray,
        skip_blur_check: bool = False,
        conf_thr: float = 0.25,
    ) -> Dict[str, Any]:
        """Run Step 4+5: OpenCV blur/motion gate -> headroom crop -> YOLO 12-class ->
        base-bottom square mapping -> 5-frame consensus -> game reconciliation."""
        with self._lock:
            if self.vision_session is None:
                return {"ok": False, "message": "Calibrate the 4 board corners (a1, h1, h8, a8) first."}
            det_res = self.yolo_detector.detect_frame(
                frame,
                self.vision_session.geom,
                is_moving=self.loop.get_status()["is_moving"],
                conf_thr=conf_thr,
                skip_blur_check=skip_blur_check,
                add_to_consensus=True,
            )
            if det_res.skipped:
                return {
                    "ok": False,
                    "skipped": True,
                    "skip_reason": det_res.skip_reason,
                    "blur_near": det_res.blur_near,
                    "blur_far": det_res.blur_far,
                    "pieces": self.last_detected_pieces,
                    "disagreements": self.last_disagreements,
                    "state": self.get_state(),
                }
            cons = self.yolo_detector.consensus.combine()
            lp_obs = None
            gain_obs = 1.0
            if self.vision_session.model.fitted:
                lp_obs, gain_obs, _ = self.vision_session.observe(frame, self.board)
            pieces, disagreements = reconcile_detections_with_game(
                cons,
                self.board,
                self.vision_session.geom,
                self.piece_registry,
                config=self.cv_config,
                physical_colors_swapped=self.physical_colors_swapped,
                logpost=lp_obs,
                piece_memory=self.piece_memory,
                frame_bgr=frame,
                gain=gain_obs,
            )
            self.last_detected_pieces = pieces
            self.last_disagreements = disagreements
            if disagreements:
                self._log_detection(
                    "warn",
                    f"Camera vs game disagree on {len(disagreements)} square(s): "
                    + ", ".join(d["square"] for d in disagreements[:5]),
                )
            else:
                det_n = sum(1 for p in pieces if p["source"] == "detected")
                gs_n = sum(1 for p in pieces if p["source"] == "from game state")
                self._log_detection("ok", f"YOLO 12-class: {det_n} detected, {gs_n} from game state ({det_res.latency_ms:.0f}ms).")
            return {
                "ok": True,
                "skipped": False,
                "latency_ms": det_res.latency_ms,
                "blur_near": det_res.blur_near,
                "blur_far": det_res.blur_far,
                "frames_in_consensus": self.yolo_detector.consensus.frame_count,
                "raw_count": len(det_res.detections),
                "pieces": pieces,
                "disagreements": disagreements,
                "state": self.get_state(),
            }

    def cv_resolve_disagreement(self, action: str, fen: Optional[str] = None, frame: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Explicit user resolution of a camera-vs-game disagreement. Never silent."""
        with self._lock:
            if action == "keep_game":
                self.last_disagreements = []
                self._log_detection("info", "Kept game state — adjust physical board to match.")
                return {"ok": True, "message": "Kept game state. Adjust the physical board to match.", "state": self.get_state()}
            if action == "sync_from_camera":
                use_fr = frame if frame is not None else self.camera.get_latest_frame()
                if use_fr is None or self.vision_session is None:
                    return {"ok": False, "message": "No calibrated camera frame available to sync."}
                if self.yolo_detector.is_available:
                    self.yolo_detector.detect_frame(use_fr, self.vision_session.geom, conf_thr=0.20, add_to_consensus=True)
                cons = self.yolo_detector.consensus.combine()
                lp = None
                if self.vision_session.model.fitted:
                    lp, _, _ = self.vision_session.observe(use_fr, self.board)
                fen = estimate_fen_from_camera(
                    cons, lp, self.board, self.vision_session.geom, physical_colors_swapped=self.physical_colors_swapped
                )
                action = "accept_camera_fen"
            if action == "accept_camera_fen" and fen:
                try:
                    new_board = chess.Board(fen)
                except ValueError:
                    return {"ok": False, "message": "Invalid FEN string."}
                self.board = new_board
                self.pending_engine_move = None
                self.pending_engine_move_unpushed = False
                self.pending_engine_move_text = None
                use_fr = frame if frame is not None else self.camera.get_latest_frame()
                if use_fr is not None and self.vision_session is not None:
                    self.cv_bootstrap(use_fr)
                    if self.yolo_detector.is_available:
                        self.cv_detect_pieces(use_fr, conf_thr=0.20)
                else:
                    self.piece_registry.reset(self.board)
                    self.last_disagreements = []
                    self.yolo_detector.consensus.clear()
                if self.board.is_game_over(claim_draw=True):
                    self._check_and_finish_locked()
                elif self.board.turn == self.player_color:
                    self.phase = "player_turn"
                    self.status_banner = "Check! Your move" if self.board.is_check() else "Your move"
                else:
                    self.phase = "engine_thinking"
                    self._play_engine_reply_locked()
                self._log_detection("ok", f"Synced digital board to physical camera position ({self.board.board_fen()}).")
                return {"ok": True, "fen": self.board.fen(), "message": "Digital board synced to physical camera position!", "state": self.get_state()}
            return {"ok": False, "message": "Invalid disagreement resolution action."}

    def cv_learn_piece_and_empty_memory(self, frame: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Explicitly sample the live camera frame to refine individual piece size/shape prototypes
        and per-square empty-block color baselines."""
        with self._lock:
            use_fr = frame if frame is not None else self.camera.get_latest_frame()
            if use_fr is None or self.vision_session is None:
                return {"ok": False, "message": "No calibrated camera frame available to learn memory."}
            gain_val = 1.0
            if self.vision_session.model.fitted:
                lp_obs, gain_val, X_obs = self.vision_session.observe(use_fr, self.board)
                vis_w = self.vision_session.geom.visibility(piece_dict(self.board))
                self.vision_session.model.update(X_obs, state_array(self.board), vis_w, rate=0.18)
            yolo_boxes_map: Optional[Dict[int, List[float]]] = None
            if self.yolo_detector.is_available:
                det_r = self.yolo_detector.detect_frame(use_fr, self.vision_session.geom, conf_thr=0.18, add_to_consensus=True)
                if det_r.ok:
                    cons = self.yolo_detector.consensus.combine()
                    yolo_boxes_map = {sq: c.box_full for sq, c in cons.items()}
            stats = self.piece_memory.learn_from_verified_board(
                use_fr,
                self.vision_session.geom,
                self.board,
                self.piece_registry,
                yolo_boxes_by_sq=yolo_boxes_map,
                gain=gain_val,
                rate=0.28,
                save=not bool(os.environ.get("PYTEST_CURRENT_TEST")),
            )
            if self.yolo_detector.is_available:
                self.cv_detect_pieces(use_fr, conf_thr=0.18)
            self._log_detection(
                "ok",
                f"Learned piece size/shape ({stats['remembered_pieces']} pieces) & empty-tile baselines ({stats['known_empty_squares']}/64 squares).",
            )
            return {
                "ok": True,
                "stats": stats,
                "summary": self.piece_memory.summary(),
                "message": f"Improved memory: {stats['remembered_pieces']} piece shapes & {stats['known_empty_squares']}/64 empty squares calibrated.",
                "state": self.get_state(),
            }

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            user = self.db.get_user(self.active_user_id)
            cap = compute_captured_and_material(self.board)
            return {
                "fen": self.board.fen(),
                "turn": "white" if self.board.turn == chess.WHITE else "black",
                "player_color": "white" if self.player_color == chess.WHITE else "black",
                "phase": self.phase,
                "loop_state": self.get_loop_state_name(),
                "loop": self.loop.get_status(),
                "status_banner": self.status_banner,
                "is_check": self.board.is_check(),
                "last_move": self.last_move.uci() if self.last_move else None,
                "pending_engine_move": self.pending_engine_move.uci() if self.pending_engine_move else None,
                "pending_engine_move_text": self.pending_engine_move_text,
                "pending_engine_capture": self.pending_engine_capture,
                "pending_ai_underpromotion": self.pending_ai_underpromotion.uci() if self.pending_ai_underpromotion else None,
                "ambiguous_move": self.ambiguous_move.uci() if self.ambiguous_move else None,
                "moves": self.moves_log,
                "captured": cap,
                "clocks": {
                    "enabled": self.time_control.enabled,
                    "preset": self.time_control.preset,
                    "minutes": self.time_control.minutes,
                    "increment": self.time_control.increment,
                    "white_sec": round(self.white_time, 1),
                    "black_sec": round(self.black_time, 1),
                    "running": self.clock_running_side,
                    "paused": self.paused,
                    "server_ts": time.time(),
                },
                "engine": {
                    **self.engine_settings.model_dump(),
                    "label": skill_label(self.engine_settings.skill_level),
                    "available": self.engine.is_available,
                    "eval_enabled": self.eval_enabled,
                    "eval_cp": self.last_eval_cp,
                    "best_line": self.last_best_line,
                },
                "user": user,
                "users": self.db.list_users(),
                "camera": self.camera.get_status_dict(),
                "calibration": self.vision.get_calibration_info(),
                "detection_log": self.detection_log[:12],
                "square_states": self.last_square_states,
                "pieces": self.last_pieces,
                "cv_vision": self.last_cv_summary,
                "cv_pieces": self.last_cv_pieces,
                "cv_quality": self.last_cv_quality,
                "yolo_available": self.yolo_detector.is_available,
                "yolo_loaded": self.yolo_detector.is_loaded,
                "yolo_imgsz": self.yolo_detector.imgsz,
                "detected_pieces": self.last_detected_pieces,
                "uncalibrated_pieces": self.last_uncalibrated_pieces,
                "piece_counts": compute_piece_counts(self.last_detected_pieces, self.board),
                "piece_memory": self.piece_memory.summary(),
                "rl_policy": self.move_bandit.summary(),
                "disagreements": self.last_disagreements,
                "pipeline_metrics": self.last_pipeline_metrics,
                "pipeline_timings": self.last_pipeline_timings,
                "recognizer_info": self.recognizer.info(),
                "avg_confidence": self.last_confidence_avg,
                "result": self.result_str,
                "termination": self.termination,
                "recorded_game_id": self.recorded_game_id,
                "pgn": self.export_pgn(),
                "lichess_url": f"https://lichess.org/analysis/{self.board.fen().replace(' ', '_')}",
            }
