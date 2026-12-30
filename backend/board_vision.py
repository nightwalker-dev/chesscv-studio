"""Board geometry: homography, padded top-down warp, 4-way orientation, 64-square slicing, overlays."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import chess
import cv2
import numpy as np

from backend.board_detect import detect_aruco_corners, detect_board_corners, order_corners  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

WARPED_SIZE = 640
SQ = WARPED_SIZE // 8
PAD_SQ = 0.8                      # margin (in squares) kept around the board so tall pieces aren't clipped
PAD = int(round(SQ * PAD_SQ))     # 64 px
PADDED_SIZE = WARPED_SIZE + 2 * PAD
FILES = "abcdefgh"
RANKS = "87654321"
SQUARE_NAMES: List[str] = [f"{f}{r}" for r in RANKS for f in FILES]  # a8..h8 .. a1..h1

# k = number of 90-degree clockwise turns that bring "white's side" of the raw warp to the bottom.
ORIENTATION_K = {"white_bottom": 0, "white_right": 1, "white_top": 2, "white_left": 3}
K_ORIENTATION = {v: k for k, v in ORIENTATION_K.items()}
_ROT = {0: None, 1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate_k(img: np.ndarray, k: int) -> np.ndarray:
    code = _ROT[k % 4]
    return img if code is None else cv2.rotate(img, code)


class BoardVision:
    """Per-camera corner calibration plus warping / slicing helpers."""

    def __init__(self, calibration_store: Union[str, Path] = "data/calibrations.json") -> None:
        self.calibration_store = Path(calibration_store)
        self.corners: Optional[np.ndarray] = None
        self.orientation: str = "auto"          # auto | white_bottom | white_right | white_top | white_left
        self.rotation_k: int = 0                # resolved rotation actually applied
        self.orientation_resolved: bool = False
        self.corner_source: str = "none"        # manual | aruco | auto | saved
        self.camera_key: str = "default"
        self._homography: Optional[np.ndarray] = None
        self._all: Dict[str, dict] = {}
        self._load_store()

    # ----------------------------------------------------------------- persistence
    @property
    def is_calibrated(self) -> bool:
        return self.corners is not None and self._homography is not None

    def _load_store(self) -> None:
        if self.calibration_store.exists():
            try:
                self._all = json.loads(self.calibration_store.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed reading calibration store: %s", exc)
                self._all = {}

    def _save_store(self) -> None:
        self.calibration_store.parent.mkdir(parents=True, exist_ok=True)
        self.calibration_store.write_text(json.dumps(self._all, indent=2), encoding="utf-8")

    def activate_camera(self, camera_key: str) -> bool:
        self.camera_key = camera_key
        entry = self._all.get(camera_key)
        if entry and "corners" in entry:
            self.set_corners(entry["corners"], entry.get("orientation", "auto"), save=False, source="saved")
            return True
        self.corners = None
        self._homography = None
        self.corner_source = "none"
        return False

    def set_corners(
        self,
        corners: Sequence[Sequence[float]],
        orientation: str = "auto",
        camera_key: Optional[str] = None,
        save: bool = True,
        source: str = "manual",
    ) -> np.ndarray:
        if orientation != "auto" and orientation not in ORIENTATION_K:
            raise ValueError(f"Unsupported orientation: {orientation!r}")
        if camera_key:
            self.camera_key = camera_key
        self.orientation = orientation
        if orientation != "auto":
            self.rotation_k = ORIENTATION_K[orientation]
            self.orientation_resolved = True
        else:
            self.orientation_resolved = False
        self.corners = order_corners(corners)
        self.corner_source = source
        dst = np.array([[PAD, PAD], [PAD + WARPED_SIZE, PAD], [PAD + WARPED_SIZE, PAD + WARPED_SIZE], [PAD, PAD + WARPED_SIZE]], dtype=np.float32)
        self._homography = cv2.getPerspectiveTransform(self.corners, dst)
        if save:
            self._all[self.camera_key] = {"corners": self.corners.tolist(), "orientation": self.orientation}
            self._save_store()
        return self.corners.copy()

    def clear_corners(self) -> None:
        self.corners = None
        self._homography = None
        self.corner_source = "none"

    def auto_detect(self, frame: np.ndarray) -> Optional[dict]:
        """Find the board automatically (ArUco first, then saddle-lattice / contour search)."""
        aruco = detect_aruco_corners(frame)
        if aruco is not None:
            self.set_corners(aruco, self.orientation, save=False, source="aruco")
            return {"method": "aruco", "score": 1.0, "corners": self.corners.tolist()}
        found = detect_board_corners(frame)
        if found is None:
            return None
        self.set_corners(found["corners"], self.orientation, save=False, source="auto")
        return {"method": found["method"], "score": found["score"], "corners": self.corners.tolist()}

    def get_calibration_info(self) -> dict:
        return {
            "calibrated": self.is_calibrated,
            "camera_key": self.camera_key,
            "orientation": self.orientation,
            "resolved_orientation": K_ORIENTATION[self.rotation_k] if self.orientation_resolved else None,
            "corner_source": self.corner_source,
            "corners": self.corners.tolist() if self.corners is not None else None,
        }

    # ----------------------------------------------------------------- warping
    def warp_padded_raw(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_calibrated or self._homography is None:
            raise RuntimeError("Board is not calibrated yet.")
        return cv2.warpPerspective(frame, self._homography, (PADDED_SIZE, PADDED_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def warp_padded(self, frame: np.ndarray) -> np.ndarray:
        """Top-down board plus ``PAD`` px of surroundings, rotated so White is at the bottom."""
        return rotate_k(self.warp_padded_raw(frame), self.rotation_k)

    def warp_board(self, frame: np.ndarray) -> np.ndarray:
        """Exactly the 640x640 board area (no padding)."""
        return self.warp_padded(frame)[PAD:PAD + WARPED_SIZE, PAD:PAD + WARPED_SIZE].copy()

    def split_squares(self, warped: np.ndarray, inner_margin: float = 0.08) -> Dict[str, np.ndarray]:
        h, w = warped.shape[:2]
        sh, sw = h / 8.0, w / 8.0
        crops: Dict[str, np.ndarray] = {}
        for row in range(8):
            for col in range(8):
                y0 = max(0, int(round((row + inner_margin) * sh)))
                y1 = min(h, max(y0 + 1, int(round((row + 1.0 - inner_margin) * sh))))
                x0 = max(0, int(round((col + inner_margin) * sw)))
                x1 = min(w, max(x0 + 1, int(round((col + 1.0 - inner_margin) * sw))))
                crops[f"{FILES[col]}{RANKS[row]}"] = warped[y0:y1, x0:x1].copy()
        return crops

    # ----------------------------------------------------------------- drawing
    def draw_overlay(
        self,
        warped: np.ndarray,
        labels: Optional[Dict[str, Tuple[str, float]]] = None,
        highlight_move: Optional[chess.Move] = None,
    ) -> np.ndarray:
        canvas = warped.copy()
        h, w = canvas.shape[:2]
        sh, sw = h / 8.0, w / 8.0
        for i in range(9):
            cv2.line(canvas, (int(i * sw), 0), (int(i * sw), h), (120, 215, 165), 1)
            cv2.line(canvas, (0, int(i * sh)), (w, int(i * sh)), (120, 215, 165), 1)
        if highlight_move is not None:
            for sq, col in ((highlight_move.from_square, (80, 200, 255)), (highlight_move.to_square, (90, 230, 140))):
                c, r = chess.square_file(sq), 7 - chess.square_rank(sq)
                cv2.rectangle(canvas, (int(c * sw), int(r * sh)), (int((c + 1) * sw), int((r + 1) * sh)), col, 3)
        for row in range(8):
            for col in range(8):
                name = f"{FILES[col]}{RANKS[row]}"
                cv2.putText(canvas, name, (int(col * sw) + 4, int(row * sh) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
                if labels and name in labels:
                    lbl, conf = labels[name]
                    if lbl != "empty":
                        dot = (245, 245, 245) if lbl == "white" else (36, 36, 40)
                        cx, cy = int((col + 0.5) * sw), int((row + 0.56) * sh)
                        cv2.circle(canvas, (cx, cy), 9, dot, -1, cv2.LINE_AA)
                        cv2.circle(canvas, (cx, cy), 9, (120, 215, 165), 1, cv2.LINE_AA)
                    cv2.putText(canvas, f"{int(conf * 100)}%", (int(col * sw) + 4, int((row + 1) * sh) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (230, 240, 235), 1, cv2.LINE_AA)
        return canvas

    def draw_quad(self, frame: np.ndarray) -> np.ndarray:
        """Outline the detected board on the camera frame."""
        canvas = frame.copy()
        if self.corners is not None:
            pts = self.corners.astype(np.int32)
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], True, (110, 230, 160), 3, cv2.LINE_AA)
            for i, (x, y) in enumerate(pts):
                cv2.circle(canvas, (int(x), int(y)), 8, (80, 190, 255), -1, cv2.LINE_AA)
                cv2.putText(canvas, str(i + 1), (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 190, 255), 2, cv2.LINE_AA)
        return canvas
