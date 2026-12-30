#!/usr/bin/env python3
"""Step 6: Honest evaluation of trained YOLO26s detector on the UNTOUCHED test session.

Outputs:
  - 13x13 confusion matrix (12 piece classes + empty)
  - per-class precision, recall, F1, support
  - visible-square and all-64-square accuracy
  - mean & median latency (ms/frame)
  - strict 95% P/R target check (passes ONLY if every class has precision>=0.95 & recall>=0.95)
  - visual confusion matrix PNG + failure crops PNG saved to --out-dir
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import cv2
import numpy as np

from backend.chessvision import (
    BoardGeometry,
    YOLO_CLASSES,
    YoloPieceDetector,
    base_point_to_square,
    piece_dict,
)
from backend.chessvision.yolo_classes import SHORT_LABEL, piece_to_class_id

REPO = Path(__file__).resolve().parent.parent
LABELS_13 = list(YOLO_CLASSES) + ["empty"]
SHORT_13 = [SHORT_LABEL[c] for c in YOLO_CLASSES] + ["--"]
EMPTY_IDX = 12


def _draw_confusion_matrix(cm: np.ndarray, out_path: Path, title: str) -> None:
    cell = 44
    margin_l, margin_t, margin_r, margin_b = 64, 72, 24, 54
    n = 13
    w = margin_l + n * cell + margin_r
    h = margin_t + n * cell + margin_b
    canvas = np.full((h, w, 3), (24, 20, 38), dtype=np.uint8)
    cv2.putText(canvas, title, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 242, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Rows = Ground Truth  |  Cols = Predicted (base-bottom square mapping)", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (186, 178, 215), 1, cv2.LINE_AA)

    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm = cm / row_sums
    for r in range(n):
        cv2.putText(canvas, SHORT_13[r], (18, margin_t + r * cell + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 230, 250), 1, cv2.LINE_AA)
        for c in range(n):
            x0 = margin_l + c * cell
            y0 = margin_t + r * cell
            val = float(norm[r, c])
            if r == c:
                col = (int(34 + 35 * val), int(42 + 165 * val), int(55 + 75 * val))
            else:
                col = (int(36 + 20 * val), int(34 + 30 * val), int(54 + 190 * val))
            cv2.rectangle(canvas, (x0 + 1, y0 + 1), (x0 + cell - 2, y0 + cell - 2), col, -1)
            cnt = int(cm[r, c])
            if cnt > 0:
                txt_col = (255, 255, 255) if (val > 0.35 or r == c) else (195, 190, 215)
                cv2.putText(canvas, str(cnt), (x0 + (10 if cnt >= 10 else 16), y0 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 1, cv2.LINE_AA)
    for c in range(n):
        cv2.putText(canvas, SHORT_13[c], (margin_l + c * cell + 11, margin_t + n * cell + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 230, 250), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def _draw_failure_overlay(img_bgr: np.ndarray, geom: BoardGeometry, failures: List[dict], out_path: Path, header: str) -> None:
    vis = img_bgr.copy()
    for s in range(64):
        cv2.polylines(vis, [np.round(geom.quad[s]).astype(np.int32)], True, (70, 90, 90), 1, cv2.LINE_AA)
    for f in failures[:24]:
        sq = f["sq_idx"]
        cx, cy = geom.center[sq]
        col = (60, 75, 240) if f["visible"] else (180, 150, 90)
        cv2.polylines(vis, [np.round(geom.quad[sq]).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        tag = f"{f['square']}:{f['gt']}->{f['pred']}"
        cv2.putText(vis, tag, (max(4, int(cx) - 36), max(16, int(cy))), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, tag, (max(4, int(cx) - 36), max(16, int(cy))), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (24, 20, 38), -1)
    cv2.putText(vis, header, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 242, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), vis)


def evaluate(
    dataset_root: Path,
    weights_path: Path,
    meta_path: Path,
    out_dir: Path,
    conf_thr: float = 0.25,
) -> Dict:
    # Verify strict zero-overlap session split
    train_lines = (dataset_root / "train.txt").read_text(encoding="utf-8").splitlines() if (dataset_root / "train.txt").exists() else []
    val_lines = (dataset_root / "val.txt").read_text(encoding="utf-8").splitlines() if (dataset_root / "val.txt").exists() else []
    test_lines = [l.strip() for l in (dataset_root / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not test_lines:
        raise RuntimeError("test.txt is empty — record an untouched test session first.")
    assert not (set(train_lines) & set(test_lines)), "Leakage between train and test!"
    assert not (set(val_lines) & set(test_lines)), "Leakage between val and test!"

    det = YoloPieceDetector(weights_path=weights_path, meta_path=meta_path)
    if not det.ensure_loaded():
        raise RuntimeError(f"Could not load YOLO weights from {weights_path}")

    cm = np.zeros((13, 13), dtype=np.int64)
    latencies: List[float] = []
    vis_ok = vis_tot = all_ok = all_tot = 0
    first_failure_saved = False
    sample_failures: List[dict] = []

    for img_path_str in test_lines:
        img_p = Path(img_path_str)
        sdir = img_p.parent.parent
        stem = img_p.stem
        meta = json.loads((sdir / "meta" / f"{stem}.json").read_text(encoding="utf-8"))
        raw_p = sdir / "raw" / f"{stem}.jpg"
        frame = cv2.imread(str(raw_p if raw_p.exists() else img_p))
        geom = BoardGeometry(np.asarray(meta["full_corners"], dtype=np.float32))
        board = chess.Board(meta["fen"])
        vis = geom.visibility(piece_dict(board))

        res = det.detect_frame(frame, geom, is_moving=False, conf_thr=conf_thr, add_to_consensus=False)
        if res.ok:
            latencies.append(res.latency_ms)

        # Keep strongest prediction per square
        pred_by_sq: Dict[int, tuple[int, float]] = {}
        for d in res.detections:
            if d.square is None:
                continue
            prev = pred_by_sq.get(d.square)
            if prev is None or d.confidence > prev[1]:
                pred_by_sq[d.square] = (d.class_id, d.confidence)

        frame_failures: List[dict] = []
        for s in range(64):
            gp = board.piece_at(s)
            gt_i = EMPTY_IDX if gp is None else piece_to_class_id(gp)
            pred_i = pred_by_sq[s][0] if s in pred_by_sq else EMPTY_IDX
            cm[gt_i, pred_i] += 1
            all_tot += 1
            is_ok = gt_i == pred_i
            if is_ok:
                all_ok += 1
            is_vis = float(vis[s]) > 0.55
            if is_vis:
                vis_tot += 1
                if is_ok:
                    vis_ok += 1
            if not is_ok:
                frame_failures.append({
                    "sq_idx": s,
                    "square": chess.square_name(s),
                    "gt": SHORT_13[gt_i],
                    "pred": SHORT_13[pred_i],
                    "visible": is_vis,
                })

        if not first_failure_saved:
            first_failure_saved = True
            sample_failures = frame_failures
            _draw_failure_overlay(
                frame, geom, frame_failures,
                out_dir / "eval_test_failures.png",
                f"Untouched USB Test ({stem}) — {len(frame_failures)} sq mismatches | RED=visible, TAN=occluded",
            )

    _draw_confusion_matrix(
        cm,
        out_dir / "eval_confusion_matrix.png",
        f"Untouched USB Test Confusion Matrix ({len(test_lines)} frames, imgsz={det.imgsz})",
    )

    per_class = {}
    passes_95 = True
    for i, cname in enumerate(YOLO_CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if sup == 0 or prec < 0.95 or rec < 0.95:
            passes_95 = False
        per_class[cname] = {
            "support": sup,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    report = {
        "weights": str(weights_path),
        "imgsz": det.imgsz,
        "test_frames": len(test_lines),
        "conf_thr": conf_thr,
        "square_accuracy_all64": round(all_ok / max(1, all_tot), 4),
        "square_accuracy_visible": round(vis_ok / max(1, vis_tot), 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
        "median_latency_ms": round(float(np.median(latencies)), 1) if latencies else 0.0,
        "passes_95_target": passes_95,
        "per_class": per_class,
        "confusion_matrix_labels": LABELS_13,
        "confusion_matrix": cm.tolist(),
        "sample_frame_failures": sample_failures[:20],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=REPO / "datasets/yolo_chess")
    parser.add_argument("--weights", type=Path, default=REPO / "models/yolo_pieces_best.pt")
    parser.add_argument("--meta", type=Path, default=REPO / "models/yolo_pieces_meta.json")
    parser.add_argument("--out-dir", type=Path, default=REPO / "runs/eval")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = evaluate(args.root, args.weights, args.meta, args.out_dir, conf_thr=args.conf)
    (args.out_dir / "eval_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
