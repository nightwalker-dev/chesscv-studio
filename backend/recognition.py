"""Unified recognition combining training-free PieceAnalyzer + optional PyTorch CNN."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import chess
import cv2
import numpy as np

from backend.board_vision import PADDED_SIZE, SQUARE_NAMES
from backend.pieces import PieceAnalyzer, SquareState

logger = logging.getLogger(__name__)

PIECE_CLASSES: Tuple[str, ...] = (
    "empty",
    "white_pawn", "white_knight", "white_bishop", "white_rook", "white_queen", "white_king",
    "black_pawn", "black_knight", "black_bishop", "black_rook", "black_queen", "black_king",
)

SYMBOL_TO_CLASS: Dict[str, str] = {
    "P": "white_pawn", "N": "white_knight", "B": "white_bishop",
    "R": "white_rook", "Q": "white_queen", "K": "white_king",
    "p": "black_pawn", "n": "black_knight", "b": "black_bishop",
    "r": "black_rook", "q": "black_queen", "k": "black_king",
}


class OptionalPieceClassifier:
    """Optional PyTorch CNN piece-type classifier (BSD-3-Clause; no Ultralytics/AGPL)."""

    def __init__(self, weights_path: Optional[Path] = None, input_size: int = 64) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self.input_size = input_size
        self._model = None
        self._device = None
        if self.weights_path is not None and self.weights_path.exists():
            self._try_load(self.weights_path)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _try_load(self, path: Path) -> None:
        try:
            import torch
            import torch.nn as nn

            model = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                nn.Linear(128 * 4, 128), nn.ReLU(inplace=True), nn.Linear(128, len(PIECE_CLASSES)),
            )
            device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
            ckpt = torch.load(path, map_location=device, weights_only=True)
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            self._model = model
            self._device = device
        except Exception as exc:
            logger.info("Optional CNN skipped (%s).", exc)
            self._model = None

    def predict(self, squares: Dict[str, np.ndarray]) -> Dict[str, Tuple[str, float]]:
        if self._model is None or not squares:
            return {}
        try:
            import torch

            names = [n for n in SQUARE_NAMES if n in squares]
            arr = np.stack(
                [cv2.cvtColor(cv2.resize(squares[n], (self.input_size, self.input_size)), cv2.COLOR_BGR2RGB) for n in names],
                axis=0,
            )
            tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float().to(self._device) / 255.0
            with torch.inference_mode():
                confs, idxs = torch.max(torch.softmax(self._model(tensor), dim=1), dim=1)
            return {n: (PIECE_CLASSES[i], float(c)) for n, i, c in zip(names, idxs.cpu().tolist(), confs.cpu().tolist())}
        except Exception as exc:
            logger.warning("Piece CNN inference failed: %s", exc)
            return {}


class BoardRecognizer:
    """Fuses per-piece silhouette/colour analysis (PieceAnalyzer) with an optional PyTorch CNN."""

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        self.analyzer = PieceAnalyzer()
        self.occ_color = self.analyzer  # backwards-compatible alias
        self.piece_clf = OptionalPieceClassifier(weights_path=weights_path)

    @property
    def is_calibrated(self) -> bool:
        return self.analyzer.is_calibrated

    def calibrate_from_padded(self, padded: np.ndarray, board: chess.Board) -> None:
        self.analyzer.calibrate_from_board(padded, board)

    def calibrate_from_board(self, padded_or_squares, board: chess.Board) -> None:
        if isinstance(padded_or_squares, np.ndarray) and padded_or_squares.shape[:2] == (PADDED_SIZE, PADDED_SIZE):
            self.analyzer.calibrate_from_board(padded_or_squares, board)

    def recognize_padded(self, padded: np.ndarray) -> Dict[str, SquareState]:
        base = self.analyzer.analyze(padded)
        if not self.piece_clf.is_loaded:
            return base
        crops = self.analyzer.footprint_crops(padded)
        ml = self.piece_clf.predict(crops)
        fused: Dict[str, SquareState] = {}
        for sq_name, state in base.items():
            pred = ml.get(sq_name)
            if pred is None:
                fused[sq_name] = state
                continue
            cls_name, cls_conf = pred
            if cls_name == "empty":
                if state.label == "empty" or (cls_conf >= 0.86 and not state.occluded):
                    fused[sq_name] = SquareState("empty", round(max(state.confidence, cls_conf), 3), occluded=state.occluded)
                else:
                    fused[sq_name] = state
            else:
                ml_color, ml_type = cls_name.split("_", 1)
                if state.label == ml_color or cls_conf >= 0.82:
                    # Fuse CNN piece type with silhouette piece type
                    pt = ml_type if cls_conf >= state.piece_type_confidence else (state.piece_type or ml_type)
                    pt_conf = max(cls_conf, state.piece_type_confidence)
                    fused[sq_name] = SquareState(
                        ml_color,
                        round(float(np.clip(0.55 * state.confidence + 0.45 * cls_conf, 0.0, 1.0)), 3),
                        piece_type=pt,
                        piece_type_confidence=round(pt_conf, 3),
                        occluded=state.occluded,
                    )
                else:
                    fused[sq_name] = state
        return fused

    def info(self) -> Dict[str, object]:
        return {
            **self.analyzer.info(),
            "cnn_loaded": self.piece_clf.is_loaded,
        }
