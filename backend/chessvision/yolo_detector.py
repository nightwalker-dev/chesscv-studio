"""OpenCV-wrapped Ultralytics YOLO 12-class piece detector with blur/motion gating,
board-with-headroom crop, base-bottom square mapping, and 5-frame consensus."""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import chess
import cv2
import numpy as np

from .board_crop import base_point_to_square, crop_board_with_headroom
from .config import DEFAULT_CONFIG, VisionConfig
from .geometry import BoardGeometry
from .yolo_classes import (
    NUM_CLASSES,
    YOLO_CLASSES,
    class_id_to_chess_piece,
    class_id_to_name,
    class_id_to_piece,
)

logger = logging.getLogger(__name__)


@dataclass
class RawDetection:
    class_id: int
    class_name: str
    color: str
    piece_type: str
    confidence: float
    square: Optional[int]
    box_full: List[float]        # [x0, y0, x1, y1] in full-image coords
    base_px: List[float]         # [bx, by] bottom-of-base contact point


@dataclass
class ConsensusSquare:
    square: int
    class_id: int
    class_name: str
    color: str
    piece_type: str
    confidence: float
    votes: int
    frames_used: int
    box_full: List[float]
    base_px: List[float]


@dataclass
class FrameDetectionResult:
    ok: bool
    skipped: bool = False
    skip_reason: Optional[str] = None
    blur_near: float = 0.0
    blur_far: float = 0.0
    latency_ms: float = 0.0
    detections: List[RawDetection] = field(default_factory=list)


def _laplacian_var_poly(gray: np.ndarray, poly: np.ndarray) -> float:
    h, w = gray.shape[:2]
    x0 = max(0, int(np.floor(poly[:, 0].min())))
    y0 = max(0, int(np.floor(poly[:, 1].min())))
    x1 = min(w, int(np.ceil(poly[:, 0].max())))
    y1 = min(h, int(np.ceil(poly[:, 1].max())))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    crop = gray[y0:y1, x0:x1]
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(poly - np.array([x0, y0], dtype=np.float32)).astype(np.int32), 255)
    vals = cv2.Laplacian(crop, cv2.CV_64F)[mask > 0]
    return float(vals.var()) if vals.size > 16 else 0.0


class FiveFrameConsensus:
    """Combines detections from up to 5 sharp, still frames."""

    def __init__(self, window: int = 5) -> None:
        self.window = max(1, int(window))
        self._history: Deque[List[RawDetection]] = deque(maxlen=self.window)

    def clear(self) -> None:
        self._history.clear()

    def push(self, detections: List[RawDetection]) -> None:
        self._history.append(list(detections))

    @property
    def frame_count(self) -> int:
        return len(self._history)

    def combine(self) -> Dict[int, ConsensusSquare]:
        if not self._history:
            return {}
        n_frames = len(self._history)
        min_votes = max(1, (n_frames + 1) // 2)  # 3 of 5 when full, 1 of 1 on single frame

        per_sq: Dict[int, List[RawDetection]] = {}
        for dets in self._history:
            # Keep strongest detection per square inside each single frame
            best_in_frame: Dict[int, RawDetection] = {}
            for d in dets:
                if d.square is None:
                    continue
                prev = best_in_frame.get(d.square)
                if prev is None or d.confidence > prev.confidence:
                    best_in_frame[d.square] = d
            for sq, d in best_in_frame.items():
                per_sq.setdefault(sq, []).append(d)

        out: Dict[int, ConsensusSquare] = {}
        for sq, items in per_sq.items():
            if len(items) < min_votes:
                continue
            # Confidence-weighted class voting across the buffered frames
            cls_scores = np.zeros(NUM_CLASSES, dtype=np.float64)
            cls_votes = np.zeros(NUM_CLASSES, dtype=np.int32)
            for it in items:
                cls_scores[it.class_id] += it.confidence
                cls_votes[it.class_id] += 1
            best_cid = int(np.argmax(cls_scores))
            winners = [it for it in items if it.class_id == best_cid]
            mean_conf = float(np.mean([it.confidence for it in winners]))
            med_box = np.median(np.array([it.box_full for it in winners], dtype=np.float32), axis=0).tolist()
            med_base = np.median(np.array([it.base_px for it in winners], dtype=np.float32), axis=0).tolist()
            color, ptype = class_id_to_piece(best_cid)
            out[sq] = ConsensusSquare(
                square=sq,
                class_id=best_cid,
                class_name=class_id_to_name(best_cid),
                color=color,
                piece_type=ptype,
                confidence=round(mean_conf, 3),
                votes=int(cls_votes[best_cid]),
                frames_used=n_frames,
                box_full=[round(float(v), 1) for v in med_box],
                base_px=[round(float(v), 1) for v in med_base],
            )
        return out


class YoloPieceDetector:
    """Lazy-loading wrapper around Ultralytics YOLO26s (AGPL-3.0)."""

    def __init__(
        self,
        weights_path: str | Path = "models/yolo_pieces_best.pt",
        meta_path: str | Path = "models/yolo_pieces_meta.json",
        config: VisionConfig | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.meta_path = Path(meta_path)
        self.config = config or DEFAULT_CONFIG
        self.consensus = FiveFrameConsensus(window=self.config.median_frame_count)
        self._model = None
        self.imgsz: int = 960
        self._load_meta()

    def _load_meta(self) -> None:
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.imgsz = int(meta.get("imgsz", 960))
            except Exception:
                pass

    @property
    def is_available(self) -> bool:
        return self.weights_path.exists()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if not self.weights_path.exists():
            return False
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights_path))
            self._load_meta()
            logger.info("Loaded YOLO piece detector from %s (imgsz=%d)", self.weights_path, self.imgsz)
            return True
        except Exception as exc:
            logger.warning("Failed to load YOLO detector (%s): %s", self.weights_path, exc)
            return False

    def _deocclude_and_dedup_calibrated(
        self,
        raw_dets: List[RawDetection],
        geom: BoardGeometry,
    ) -> List[RawDetection]:
        """Separate front-vs-back overlapping piece boxes without losing behind pieces to 2D IoU NMS.

        - Multiple class hypotheses on the SAME physical piece (same square & similar crown/base height)
          collapse to the highest-confidence hypothesis.
        - When a behind piece's base is hidden by a front piece (or its box extends downward into the
          front square), so two boxes collide on `sq_front` with distinct crown heights (`y0_upper`
          significantly higher in image than `y0_lower`), we test the neighboring up-ray square
          `sq_behind` using 3D `geom.silhouette(sq_behind, pt)` and re-assign the upper box to
          `sq_behind` with its occluded lower boundary trimmed to `sq_behind`'s 3D base!
        """
        if not raw_dets:
            return []

        # Precompute ground square centers in full-frame pixels for up-ray neighbor lookup
        centers = np.mean(geom.quad, axis=1)  # (64, 2)

        by_sq: Dict[int, List[RawDetection]] = {}
        unmapped: List[RawDetection] = []
        for d in raw_dets:
            if d.square is None:
                unmapped.append(d)
            else:
                by_sq.setdefault(d.square, []).append(d)

        # First pass: pick primary winner per already-occupied square, keeping secondary upper-crown candidates
        winners: Dict[int, RawDetection] = {}
        spillovers: List[Tuple[int, RawDetection, RawDetection]] = []  # (sq_front, front_det, upper_det)

        for sq, group in by_sq.items():
            group_sorted = sorted(group, key=lambda x: x.confidence, reverse=True)
            best = group_sorted[0]
            # Check if there is a distinct front/back pair colliding on `sq` (one clearly lower base, one clearly higher apex)
            for cand in group_sorted[1:]:
                h_best = max(8.0, best.box_full[3] - best.box_full[1])
                h_cand = max(8.0, cand.box_full[3] - cand.box_full[1])
                dy0 = abs(best.box_full[1] - cand.box_full[1])
                # Same physical piece (multi-class duplicate): discard lower-confidence duplicate
                if dy0 < 0.22 * max(h_best, h_cand):
                    continue
                # Distinct vertical crown apexes! Lower y0 (smaller pixel y) is the taller/behind piece
                if cand.box_full[1] < best.box_full[1] - 0.18 * h_best:
                    spillovers.append((sq, best, cand))
                elif best.box_full[1] < cand.box_full[1] - 0.18 * h_cand and cand.confidence >= 0.22:
                    # `best` is actually the tall behind crown whose box spilled down onto `cand`'s front square!
                    spillovers.append((sq, cand, best))
                    best = cand
                    break
            winners[sq] = best

        # Second pass: re-assign upper spillover crowns to their true up-ray behind square (`sq_behind`)
        for sq_front, _front_d, upper_d in spillovers:
            f_file, f_rank = chess.square_file(sq_front), chess.square_rank(sq_front)
            cx_front, cy_front = float(centers[sq_front, 0]), float(centers[sq_front, 1])
            pt_int = class_id_to_chess_piece(upper_d.class_id).piece_type
            ux0, uy0, ux1, uy1 = upper_d.box_full
            ucx = 0.5 * (ux0 + ux1)

            best_nbr: Optional[Tuple[float, int, Tuple[float, float, float, float]]] = None
            for df in (-1, 0, 1):
                for dr in (-1, 0, 1):
                    if df == 0 and dr == 0:
                        continue
                    nf, nr = f_file + df, f_rank + dr
                    if not (0 <= nf < 8 and 0 <= nr < 8):
                        continue
                    s_nbr = chess.square(nf, nr)
                    if s_nbr in winners and winners[s_nbr].confidence >= upper_d.confidence:
                        continue
                    nx, ny = float(centers[s_nbr, 0]), float(centers[s_nbr, 1])
                    # Behind square must be higher up in image (smaller y) along roughly the same camera column
                    if ny >= cy_front - 4.0:
                        continue
                    sil = geom.silhouette(s_nbr, pt_int)
                    sil_w = max(8.0, float(sil[2] - sil[0]))
                    sil_h = max(8.0, float(sil[3] - sil[1]))
                    sil_cx = 0.5 * float(sil[0] + sil[2])
                    if abs(ucx - sil_cx) > 0.72 * sil_w:
                        continue
                    apex_err = abs(uy0 - float(sil[1])) / sil_h
                    if apex_err <= 0.52:
                        score = float(upper_d.confidence) - 0.35 * apex_err - 0.20 * (abs(ucx - sil_cx) / sil_w)
                        if best_nbr is None or score > best_nbr[0]:
                            best_nbr = (score, s_nbr, sil)

            if best_nbr is not None:
                _, s_behind, sil_b = best_nbr
                trimmed_y1 = min(float(uy1), float(sil_b[3]))
                if trimmed_y1 <= float(uy0) + 10.0:
                    trimmed_y1 = float(sil_b[3])
                bx_new = 0.5 * (float(ux0) + float(ux1))
                by_new = trimmed_y1 - 0.12 * max(8.0, trimmed_y1 - float(uy0))
                winners[s_behind] = RawDetection(
                    class_id=upper_d.class_id,
                    class_name=upper_d.class_name,
                    color=upper_d.color,
                    piece_type=upper_d.piece_type,
                    confidence=upper_d.confidence,
                    square=s_behind,
                    box_full=[round(float(ux0), 1), round(float(uy0), 1), round(float(ux1), 1), round(trimmed_y1, 1)],
                    base_px=[round(bx_new, 1), round(by_new, 1)],
                )

        return list(winners.values())

    @staticmethod
    def _dedup_uncalibrated_by_base_and_apex(raw_dets: List[RawDetection]) -> List[RawDetection]:
        """In uncalibrated space, suppress multi-class duplicates on the SAME piece (same base & same apex)
        while preserving front/back overlapping pieces whose bases or crown heights differ."""
        kept: List[RawDetection] = []
        for cand in sorted(raw_dets, key=lambda d: d.confidence, reverse=True):
            cw = max(8.0, cand.box_full[2] - cand.box_full[0])
            ch = max(8.0, cand.box_full[3] - cand.box_full[1])
            duplicate = False
            for k in kept:
                kw = max(8.0, k.box_full[2] - k.box_full[0])
                kh = max(8.0, k.box_full[3] - k.box_full[1])
                avg_w = 0.5 * (cw + kw)
                avg_h = 0.5 * (ch + kh)
                base_dist = float(np.hypot(cand.base_px[0] - k.base_px[0], cand.base_px[1] - k.base_px[1]))
                apex_dy = abs(cand.box_full[1] - k.box_full[1])
                if base_dist < 0.36 * avg_w and apex_dy < 0.26 * avg_h:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        geom: BoardGeometry,
        is_moving: bool = False,
        conf_thr: float = 0.25,
        headroom_sq: float = 2.2,
        pad_sq: float = 0.45,
        skip_blur_check: bool = False,
        add_to_consensus: bool = True,
    ) -> FrameDetectionResult:
        """Gate blurred/moving frames, crop with headroom, run YOLO with permissive overlap IoU,
        and separate overlapping front/back pieces via base + 3D crown-apex de-occlusion."""
        if is_moving:
            return FrameDetectionResult(ok=False, skipped=True, skip_reason="moving")

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        near_poly = geom.project([[0, 0], [8, 0], [8, 2.5], [0, 2.5]])
        far_poly = geom.project([[0, 5.5], [8, 5.5], [8, 8], [0, 8]])
        blur_near = _laplacian_var_poly(gray, near_poly)
        blur_far = _laplacian_var_poly(gray, far_poly)

        if not skip_blur_check and (
            blur_near < self.config.blur_laplacian_min or blur_far < self.config.blur_laplacian_min
        ):
            return FrameDetectionResult(
                ok=False,
                skipped=True,
                skip_reason=f"blurry (near={blur_near:.0f}, far={blur_far:.0f})",
                blur_near=round(blur_near, 1),
                blur_far=round(blur_far, 1),
            )

        if not self.ensure_loaded():
            return FrameDetectionResult(
                ok=False,
                skipped=True,
                skip_reason="yolo_weights_missing",
                blur_near=round(blur_near, 1),
                blur_far=round(blur_far, 1),
            )

        t0 = time.perf_counter()
        cropped, crop_rect, _shifted = crop_board_with_headroom(
            frame_bgr, geom.corners, headroom_sq=headroom_sq, pad_sq=pad_sq
        )
        # Keep high IoU ceiling (0.78, agnostic_nms=False) so overlapping front/back rank pieces are never suppressed before 3D de-occlusion
        preds = self._model.predict(
            cropped, imgsz=self.imgsz, conf=conf_thr, iou=0.78, agnostic_nms=False, verbose=False
        )
        raw_dets: List[RawDetection] = []
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            boxes_xyxy = preds[0].boxes.xyxy.cpu().numpy()
            confs = preds[0].boxes.conf.cpu().numpy()
            clss = preds[0].boxes.cls.cpu().numpy().astype(int)
            cx0, cy0 = float(crop_rect[0]), float(crop_rect[1])
            for box, cf, cid in zip(boxes_xyxy, confs, clss):
                if not (0 <= cid < len(YOLO_CLASSES)):
                    continue
                sq, (bx, by) = base_point_to_square(box, crop_rect, geom)
                color, ptype = class_id_to_piece(cid)
                raw_dets.append(
                    RawDetection(
                        class_id=int(cid),
                        class_name=class_id_to_name(cid),
                        color=color,
                        piece_type=ptype,
                        confidence=round(float(cf), 3),
                        square=sq,
                        box_full=[
                            round(float(box[0]) + cx0, 1),
                            round(float(box[1]) + cy0, 1),
                            round(float(box[2]) + cx0, 1),
                            round(float(box[3]) + cy0, 1),
                        ],
                        base_px=[round(float(bx), 1), round(float(by), 1)],
                    )
                )
        dets = self._deocclude_and_dedup_calibrated(raw_dets, geom)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if add_to_consensus:
            self.consensus.push(dets)
        return FrameDetectionResult(
            ok=True,
            blur_near=round(blur_near, 1),
            blur_far=round(blur_far, 1),
            latency_ms=round(latency_ms, 1),
            detections=dets,
        )

    def detect_uncalibrated_frame(
        self,
        frame_bgr: np.ndarray,
        conf_thr: float = 0.16,
    ) -> FrameDetectionResult:
        """Grid-free piece detection directly in raw camera space (no homography or 4-corner grid required).
        Uses a fast two-stage board-cluster ROI zoom when >=6 pieces are visible and base+apex deduplication
        so overlapping front/back pieces are both preserved."""
        if not self.ensure_loaded():
            return FrameDetectionResult(ok=False, skipped=True, skip_reason="yolo_weights_missing")

        t0 = time.perf_counter()
        h_img, w_img = frame_bgr.shape[:2]
        preds = self._model.predict(
            frame_bgr, imgsz=self.imgsz, conf=conf_thr, iou=0.76, agnostic_nms=False, verbose=False
        )
        cx0, cy0 = 0, 0
        if preds and preds[0].boxes is not None and len(preds[0].boxes) >= 6:
            b0 = preds[0].boxes.xyxy.cpu().numpy()
            rx0 = max(0, int(np.min(b0[:, 0]) - 0.10 * w_img))
            ry0 = max(0, int(np.min(b0[:, 1]) - 0.10 * h_img))
            rx1 = min(w_img, int(np.max(b0[:, 2]) + 0.10 * w_img))
            ry1 = min(h_img, int(np.max(b0[:, 3]) + 0.10 * h_img))
            if (rx1 - rx0) < 0.88 * w_img or (ry1 - ry0) < 0.88 * h_img:
                zoom = frame_bgr[ry0:ry1, rx0:rx1]
                preds_z = self._model.predict(
                    zoom, imgsz=self.imgsz, conf=conf_thr, iou=0.76, agnostic_nms=False, verbose=False
                )
                if preds_z and preds_z[0].boxes is not None and len(preds_z[0].boxes) >= len(b0):
                    preds = preds_z
                    cx0, cy0 = rx0, ry0

        raw_dets: List[RawDetection] = []
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            boxes_xyxy = preds[0].boxes.xyxy.cpu().numpy()
            confs = preds[0].boxes.conf.cpu().numpy()
            clss = preds[0].boxes.cls.cpu().numpy().astype(int)
            for box, cf, cid in zip(boxes_xyxy, confs, clss):
                if not (0 <= cid < len(YOLO_CLASSES)):
                    continue
                x0, y0, x1, y1 = (
                    float(box[0]) + cx0,
                    float(box[1]) + cy0,
                    float(box[2]) + cx0,
                    float(box[3]) + cy0,
                )
                bx = 0.5 * (x0 + x1)
                by = y1 - 0.12 * (y1 - y0)
                color, ptype = class_id_to_piece(int(cid))
                raw_dets.append(
                    RawDetection(
                        class_id=int(cid),
                        class_name=class_id_to_name(int(cid)),
                        color=color,
                        piece_type=ptype,
                        confidence=round(float(cf), 3),
                        square=None,
                        box_full=[round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
                        base_px=[round(bx, 1), round(by, 1)],
                    )
                )
        dets = self._dedup_uncalibrated_by_base_and_apex(raw_dets)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FrameDetectionResult(ok=True, latency_ms=round(latency_ms, 1), detections=dets)
