"""backend.chessvision: lighting-robust, occlusion-aware physical chessboard move verification."""
from .auto_board import auto_detect_board_geometry, detect_physical_team_sides, heal_geometry_drift
from .belief_tracker import BayesianBoardBelief, ContextualMoveBandit
from .board_crop import (
    base_point_to_square,
    boxes_to_yolo_lines,
    compute_board_crop_rect,
    crop_board_with_headroom,
    draft_boxes_from_fen,
    yolo_lines_to_boxes,
)
from .body_check import BodyTracker, descriptor_distance, piece_body_descriptor
from .config import DEFAULT_CONFIG, VisionConfig, log_decision
from .dataset_manager import YoloDatasetManager
from .game_loop import FiveSecondLoop, MotionSample, describe_move_words, is_castling_rook_first_half
from .geometry import BoardGeometry, DEFAULT_HEIGHTS
from .inference import MoveInferer, MoveResult, piece_dict, state_array
from .model import BLACK, EMPTY, WHITE, SquareModel, is_dark
from .piece_memory import (
    PieceShapeAndEmptyMemory,
    extract_piece_size_shape_signature,
    extract_tile_flatness_features,
)
from .piece_tracker import PieceIdentity, PieceRegistry
from .quality import QualityReport, check_setup_quality, estimate_board_drift
from .reconcile import compute_piece_counts, estimate_fen_from_camera, reconcile_detections_with_game, score_legal_moves_with_detector
from .session import VisionSession
from .snap import (
    detect_white_side_orientation,
    ensure_consistent_quad_winding,
    normalize_and_snap_corners,
    order_corners_bl_br_tr_tl,
    snap_corners,
    snap_score,
)
from .stillness import StillnessGate, StillnessStatus
from .yolo_detector import ConsensusSquare, FiveFrameConsensus, FrameDetectionResult, RawDetection, YoloPieceDetector
from .yolo_classes import (
    CLASS_TO_ID,
    NUM_CLASSES,
    SHORT_LABEL,
    YOLO_CLASSES,
    chess_piece_to_name,
    class_id_to_chess_piece,
    class_id_to_name,
    class_id_to_piece,
    piece_to_class_id,
)

__all__ = [
    "auto_detect_board_geometry",
    "detect_physical_team_sides",
    "heal_geometry_drift",
    "BayesianBoardBelief",
    "ContextualMoveBandit",
    "BoardGeometry",
    "DEFAULT_HEIGHTS",
    "SquareModel",
    "MoveInferer",
    "MoveResult",
    "VisionSession",
    "VisionConfig",
    "DEFAULT_CONFIG",
    "log_decision",
    "snap_corners",
    "snap_score",
    "StillnessGate",
    "StillnessStatus",
    "FiveSecondLoop",
    "MotionSample",
    "describe_move_words",
    "is_castling_rook_first_half",
    "BodyTracker",
    "piece_body_descriptor",
    "descriptor_distance",
    "QualityReport",
    "check_setup_quality",
    "estimate_board_drift",
    "YoloDatasetManager",
    "YOLO_CLASSES",
    "NUM_CLASSES",
    "CLASS_TO_ID",
    "SHORT_LABEL",
    "piece_to_class_id",
    "class_id_to_name",
    "class_id_to_piece",
    "class_id_to_chess_piece",
    "chess_piece_to_name",
    "compute_board_crop_rect",
    "crop_board_with_headroom",
    "draft_boxes_from_fen",
    "boxes_to_yolo_lines",
    "yolo_lines_to_boxes",
    "base_point_to_square",
    "PieceIdentity",
    "PieceRegistry",
    "RawDetection",
    "ConsensusSquare",
    "FrameDetectionResult",
    "FiveFrameConsensus",
    "YoloPieceDetector",
    "reconcile_detections_with_game",
    "score_legal_moves_with_detector",
    "state_array",
    "piece_dict",
    "EMPTY",
    "WHITE",
    "BLACK",
    "is_dark",
]
