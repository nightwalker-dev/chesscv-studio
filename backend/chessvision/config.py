"""Centralized thresholds and structured decision logging for backend.chessvision."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("chesscv.vision")


@dataclass
class VisionConfig:
    """Single source of truth for all vision thresholds. Tune on recorded real frames."""

    # MoveInferer thresholds
    accept_margin: float = 4.0
    clip: float = 6.0
    change_weight: float = 8.0
    no_change_fraction: float = 0.002
    temperature: float = 3.0
    adapt_rate: float = 0.15

    # Corner snapping (ported from web/snap.js)
    snap_max_shift_px: float = 20.0
    snap_steps: tuple[int, ...] = (8, 4, 2, 1)
    snap_max_passes: int = 8

    # Stillness / hand motion gating
    stillness_diff_thr: float = 14.0
    stillness_max_changed_squares: int = 1
    stillness_calm_frames: int = 5
    median_frame_count: int = 5

    # Per-piece body check (Phase 3)
    body_max_dist: float = 12.0
    visibility_seen_thr: float = 0.55
    unexpected_prob_thr: float = 0.80

    # Setup quality checks (Phase 3)
    blur_laplacian_min: float = 45.0
    glare_pixel_value: int = 248
    glare_max_fraction: float = 0.035
    min_visible_squares: int = 52
    board_drift_max_px: float = 6.0

    # Decision logging
    decision_log_path: str = "data/vision_decisions.jsonl"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_CONFIG = VisionConfig()


def log_decision(event: str, payload: Dict[str, Any], log_path: str | Path | None = None) -> None:
    """Append a structured JSONL record of each vision decision and its scores."""
    record = {"event": event, **payload}
    logger.info("vision_decision %s", json.dumps(record, default=str))
    target = Path(log_path) if log_path is not None else Path(DEFAULT_CONFIG.decision_log_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass
