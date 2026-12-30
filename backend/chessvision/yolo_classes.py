"""Canonical 12-class chess piece schema for YOLO object detection."""
from __future__ import annotations

from typing import Dict, Tuple

import chess

YOLO_CLASSES: Tuple[str, ...] = (
    "white_pawn",
    "white_knight",
    "white_bishop",
    "white_rook",
    "white_queen",
    "white_king",
    "black_pawn",
    "black_knight",
    "black_bishop",
    "black_rook",
    "black_queen",
    "black_king",
)

NUM_CLASSES = len(YOLO_CLASSES)

CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(YOLO_CLASSES)}

_PT_TO_NAME = {
    chess.PAWN: "pawn",
    chess.KNIGHT: "knight",
    chess.BISHOP: "bishop",
    chess.ROOK: "rook",
    chess.QUEEN: "queen",
    chess.KING: "king",
}
_NAME_TO_PT = {v: k for k, v in _PT_TO_NAME.items()}

SHORT_LABEL: Dict[str, str] = {
    "white_pawn": "wP",
    "white_knight": "wN",
    "white_bishop": "wB",
    "white_rook": "wR",
    "white_queen": "wQ",
    "white_king": "wK",
    "black_pawn": "bP",
    "black_knight": "bN",
    "black_bishop": "bB",
    "black_rook": "bR",
    "black_queen": "bQ",
    "black_king": "bK",
}


def piece_to_class_id(piece: chess.Piece) -> int:
    offset = 0 if piece.color == chess.WHITE else 6
    return offset + (piece.piece_type - 1)


def class_id_to_name(class_id: int) -> str:
    return YOLO_CLASSES[int(class_id)]


def class_id_to_piece(class_id: int) -> Tuple[str, str]:
    """Return ('white'|'black', 'pawn'|'knight'|'bishop'|'rook'|'queen'|'king')."""
    name = YOLO_CLASSES[int(class_id)]
    color, ptype = name.split("_", 1)
    return color, ptype


def class_id_to_chess_piece(class_id: int) -> chess.Piece:
    color_str, ptype_str = class_id_to_piece(class_id)
    color = chess.WHITE if color_str == "white" else chess.BLACK
    return chess.Piece(_NAME_TO_PT[ptype_str], color)


def chess_piece_to_name(piece: chess.Piece) -> str:
    color_str = "white" if piece.color == chess.WHITE else "black"
    return f"{color_str}_{_PT_TO_NAME[piece.piece_type]}"
