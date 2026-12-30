"""Stillness gating: only read/infer frames when the board is still (no hand moving)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .features import square_features


@dataclass
class StillnessStatus:
    still: bool
    moved_recently: bool
    calm_frames: int
    jumped_squares: int
    ready_to_infer: bool


class StillnessGate:
    """Monitors per-square upper-L jumps across consecutive frames to detect hand motion
    and buffer still frames for median denoising."""

    def __init__(self, config: VisionConfig | None = None):
        self.config = config or DEFAULT_CONFIG
        self._feat_hist: Deque[np.ndarray] = deque(maxlen=max(3, self.config.median_frame_count))
        self._frame_hist: Deque[np.ndarray] = deque(maxlen=max(3, self.config.median_frame_count))
        self._moved_recently: bool = False
        self._calm: int = 0

    def reset(self) -> None:
        self._feat_hist.clear()
        self._frame_hist.clear()
        self._moved_recently = False
        self._calm = 0

    def update(self, frame_bgr: np.ndarray, geom) -> StillnessStatus:
        feats = square_features(frame_bgr, geom)
        jumps = 0
        if self._feat_hist:
            prev = self._feat_hist[-1]
            jumps = int(np.sum(np.abs(feats[:, 3] - prev[:, 3]) > self.config.stillness_diff_thr))

        if jumps > self.config.stillness_max_changed_squares:
            self._feat_hist.clear()
            self._frame_hist.clear()
            self._feat_hist.append(feats)
            self._frame_hist.append(frame_bgr)
            self._moved_recently = True
            self._calm = 0
            return StillnessStatus(
                still=False,
                moved_recently=True,
                calm_frames=0,
                jumped_squares=jumps,
                ready_to_infer=False,
            )

        self._feat_hist.append(feats)
        self._frame_hist.append(frame_bgr)
        self._calm += 1
        ready = self._moved_recently and self._calm >= self.config.stillness_calm_frames
        return StillnessStatus(
            still=True,
            moved_recently=self._moved_recently,
            calm_frames=self._calm,
            jumped_squares=jumps,
            ready_to_infer=ready,
        )

    def consume_motion_trigger(self) -> None:
        self._moved_recently = False

    def median_frame(self) -> Optional[np.ndarray]:
        """Return pixel-wise median of buffered still frames (reduces sensor noise)."""
        if not self._frame_hist:
            return None
        if len(self._frame_hist) == 1:
            return self._frame_hist[-1].copy()
        stack = np.stack(list(self._frame_hist), axis=0)
        return np.median(stack, axis=0).astype(np.uint8)
