"""End-to-end Python vision pipeline: enhance -> detect/warp -> orient -> recognize -> annotate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import chess
import cv2
import numpy as np

from backend.board_vision import BoardVision, FILES, K_ORIENTATION, PAD, RANKS, SQ, WARPED_SIZE, rotate_k
from backend.enhance import EnhanceResult, enhance_frame
from backend.pieces import SquareState
from backend.recognition import BoardRecognizer

PIECE_SHORT = {"pawn": "P", "knight": "N", "bishop": "B", "rook": "R", "queen": "Q", "king": "K"}


@dataclass
class PipelineOutput:
    ok: bool
    blocked: bool = False
    error: Optional[str] = None
    enhanced: Optional[np.ndarray] = None
    padded: Optional[np.ndarray] = None
    warped: Optional[np.ndarray] = None
    states: Dict[str, SquareState] = field(default_factory=dict)
    pieces: List[Dict[str, object]] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    auto_detected: bool = False


class VisionPipeline:
    """Clean, reusable Python pipeline:
       1. Enhance raw USB camera frame (white-balance, adaptive gamma, CLAHE, glare roll-off, denoise, unsharp)
       2. Ensure 4-corner board lock (saved / ArUco / auto saddle-lattice + contour)
       3. Warp padded top-down canvas & auto-resolve 4-way orientation against known board
       4. Run per-piece individual detection (PieceAnalyzer + optional PyTorch CNN)
       5. Produce structured per-piece list + annotated overlay
    """

    def __init__(self, vision: BoardVision, recognizer: BoardRecognizer) -> None:
        self.vision = vision
        self.recognizer = recognizer
        self.last_output: Optional[PipelineOutput] = None

    def resolve_orientation(self, enhanced: np.ndarray, board: chess.Board) -> str:
        """Pick the 90-degree rotation (0/90/180/270) whose pieces best match ``board``."""
        if self.vision.orientation != "auto":
            return K_ORIENTATION[self.vision.rotation_k]
        raw_padded = self.vision.warp_padded_raw(enhanced)
        best_k, best_score = 0, -1.0
        for k in range(4):
            cand = rotate_k(raw_padded, k)
            score = self.recognizer.analyzer.score_orientation(cand, board)
            if score > best_score:
                best_k, best_score = k, score
        self.vision.rotation_k = best_k
        self.vision.orientation_resolved = True
        return K_ORIENTATION[best_k]

    def calibrate_baseline(self, frame: np.ndarray, board: chess.Board, allow_auto_detect: bool = True) -> PipelineOutput:
        t0 = time.perf_counter()
        enh: EnhanceResult = enhance_frame(frame)
        if enh.blocked:
            return PipelineOutput(ok=False, blocked=True, error="Camera looks dark or blocked.", metrics=enh.metrics)

        auto_det = False
        if not self.vision.is_calibrated and allow_auto_detect:
            found = self.vision.auto_detect(enh.image)
            if found is None:
                return PipelineOutput(ok=False, error="Chessboard not detected — use Camera → Calibrate.", enhanced=enh.image, metrics=enh.metrics)
            auto_det = True

        if not self.vision.is_calibrated:
            return PipelineOutput(ok=False, error="Board corners not calibrated yet.", enhanced=enh.image, metrics=enh.metrics)

        if self.vision.orientation == "auto" and not self.vision.orientation_resolved:
            self.resolve_orientation(enh.image, board)

        padded = self.vision.warp_padded(enh.image)
        self.recognizer.calibrate_from_padded(padded, board)
        out = self.run(frame, board=board, allow_auto_detect=False, pre_enhanced=enh)
        out.auto_detected = auto_det
        out.timings_ms["total"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return out

    def run(
        self,
        frame: np.ndarray,
        board: Optional[chess.Board] = None,
        allow_auto_detect: bool = True,
        pre_enhanced: Optional[EnhanceResult] = None,
    ) -> PipelineOutput:
        t0 = time.perf_counter()
        enh = pre_enhanced if pre_enhanced is not None else enhance_frame(frame)
        t_enh = time.perf_counter()
        if enh.blocked:
            out = PipelineOutput(ok=False, blocked=True, error="Camera looks dark or blocked — check lens & lighting.", metrics=enh.metrics)
            self.last_output = out
            return out

        auto_det = False
        if not self.vision.is_calibrated and allow_auto_detect:
            found = self.vision.auto_detect(enh.image)
            if found is None:
                out = PipelineOutput(ok=False, error="Board not found automatically — click 4 corners in Calibrate.", enhanced=enh.image, metrics=enh.metrics)
                self.last_output = out
                return out
            auto_det = True

        if not self.vision.is_calibrated:
            out = PipelineOutput(ok=False, error="Board corners not calibrated yet.", enhanced=enh.image, metrics=enh.metrics)
            self.last_output = out
            return out

        if board is not None and self.vision.orientation == "auto" and not self.vision.orientation_resolved:
            self.resolve_orientation(enh.image, board)

        padded = self.vision.warp_padded(enh.image)
        warped = padded[PAD:PAD + WARPED_SIZE, PAD:PAD + WARPED_SIZE].copy()
        t_warp = time.perf_counter()

        if board is not None and not self.recognizer.is_calibrated:
            self.recognizer.calibrate_from_padded(padded, board)

        states = self.recognizer.recognize_padded(padded)
        t_rec = time.perf_counter()

        pieces: List[Dict[str, object]] = []
        for sq_name, st in states.items():
            if st.label == "empty":
                continue
            pieces.append({
                "square": sq_name,
                "color": st.label,
                "piece_type": st.piece_type or "piece",
                "confidence": st.confidence,
                "type_confidence": st.piece_type_confidence,
                "occluded": st.occluded,
            })

        out = PipelineOutput(
            ok=True,
            enhanced=enh.image,
            padded=padded,
            warped=warped,
            states=states,
            pieces=pieces,
            metrics=enh.metrics,
            auto_detected=auto_det,
            timings_ms={
                "enhance": round((t_enh - t0) * 1000.0, 1),
                "warp": round((t_warp - t_enh) * 1000.0, 1),
                "recognize": round((t_rec - t_warp) * 1000.0, 1),
                "total": round((t_rec - t0) * 1000.0, 1),
            },
        )
        self.last_output = out
        return out

    def draw_rich_overlay(self, out: PipelineOutput, highlight_move: Optional[chess.Move] = None) -> Optional[np.ndarray]:
        """Render 8x8 warped overlay with per-piece colour ring, piece-type badge, confidence & lean arrow."""
        if out.warped is None:
            return None
        canvas = out.warped.copy()
        h, w = canvas.shape[:2]
        sh, sw = h / 8.0, w / 8.0

        for i in range(9):
            cv2.line(canvas, (int(i * sw), 0), (int(i * sw), h), (130, 215, 175), 1)
            cv2.line(canvas, (0, int(i * sh)), (w, int(i * sh)), (130, 215, 175), 1)

        if highlight_move is not None:
            for sq, col in ((highlight_move.from_square, (80, 200, 255)), (highlight_move.to_square, (95, 235, 150))):
                c, r = chess.square_file(sq), 7 - chess.square_rank(sq)
                cv2.rectangle(canvas, (int(c * sw) + 2, int(r * sh) + 2), (int((c + 1) * sw) - 2, int((r + 1) * sh) - 2), col, 3)

        for row in range(8):
            for col in range(8):
                name = f"{FILES[col]}{RANKS[row]}"
                x0, y0 = int(col * sw), int(row * sh)
                cv2.putText(canvas, name, (x0 + 4, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (245, 245, 245), 1, cv2.LINE_AA)
                st = out.states.get(name)
                if st is None:
                    continue
                if st.label != "empty":
                    cx, cy = int((col + 0.5) * sw), int((row + 0.54) * sh)
                    fill = (248, 244, 236) if st.label == "white" else (40, 36, 54)
                    ring = (70, 220, 150) if not st.occluded else (65, 185, 250)
                    txt_col = (30, 28, 42) if st.label == "white" else (245, 242, 252)
                    cv2.circle(canvas, (cx, cy), 14, fill, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (cx, cy), 14, ring, 2, cv2.LINE_AA)
                    badge = PIECE_SHORT.get(st.piece_type or "", "W" if st.label == "white" else "B")
                    cv2.putText(canvas, badge, (cx - 5, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 2, cv2.LINE_AA)
                conf_col = (120, 235, 165) if st.confidence >= 0.8 else ((80, 195, 250) if st.confidence >= 0.6 else (110, 110, 245))
                cv2.putText(canvas, f"{int(st.confidence * 100)}%", (x0 + 4, y0 + int(sh) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.30, conf_col, 1, cv2.LINE_AA)
        return canvas
