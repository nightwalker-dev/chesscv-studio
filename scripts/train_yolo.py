#!/usr/bin/env python3
"""Fine-tune pretrained Ultralytics YOLO26s on board-with-headroom crops (12 chess classes).

License notice:
  Ultralytics YOLO is licensed under AGPL-3.0 (free for personal, academic, research,
  or AGPL-3.0 open-source use; commercial closed-source distribution requires an
  Ultralytics Enterprise License).

Chess-safe augmentations enforced:
  - flipud=0.0     (never vertically flip the board)
  - degrees=3.0    (no large rotations)
  - hsv_h=0.005, hsv_s=0.15, hsv_v=0.15 (never shift color enough to flip white/black)
  - mixup=0.0, copy_paste=0.0

Usage:
  .venv/bin/python scripts/train_yolo.py --data datasets/yolo_chess/dataset.yaml --imgsz 960 --epochs 45 --device mps
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

REPO = Path(__file__).resolve().parent.parent


def train_model(
    data_yaml: Path,
    base_model: str,
    imgsz: int,
    epochs: int,
    batch: int,
    device: str,
    name: str,
    out_path: Path,
    meta_path: Path,
    use_p2: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if use_p2:
        # Ultralytics bundled YOLO26 P2 stride-4 small-object head initialized from pretrained weights
        model = YOLO("yolo26s-p2.yaml").load(base_model)
    else:
        model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml.resolve()),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        project=str((REPO / "runs/chesscv").resolve()),
        name=name,
        exist_ok=True,
        # Chess-safe augmentations
        flipud=0.0,
        fliplr=0.5,
        degrees=3.0,
        hsv_h=0.005,
        hsv_s=0.15,
        hsv_v=0.15,
        mixup=0.0,
        copy_paste=0.0,
        mosaic=0.2,
        close_mosaic=min(10, max(1, epochs // 4)),
        workers=2,
        verbose=False,
        plots=False,
    )
    elapsed_sec = round(time.perf_counter() - t0, 1)

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    metrics_dict = getattr(results, "results_dict", {}) or {}
    map50 = float(metrics_dict.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(metrics_dict.get("metrics/mAP50-95(B)", 0.0))
    precision = float(metrics_dict.get("metrics/precision(B)", 0.0))
    recall = float(metrics_dict.get("metrics/recall(B)", 0.0))

    summary = {
        "name": name,
        "base_model": base_model,
        "p2_head": use_p2,
        "license": "AGPL-3.0 (Ultralytics YOLO)",
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "device": device,
        "elapsed_sec": elapsed_sec,
        "best_pt": str(best_pt),
        "val_mAP50": round(map50, 4),
        "val_mAP50_95": round(map50_95, 4),
        "val_precision": round(precision, 4),
        "val_recall": round(recall, 4),
        "augmentations": {
            "flipud": 0.0,
            "fliplr": 0.5,
            "degrees": 3.0,
            "hsv_h": 0.005,
            "hsv_s": 0.15,
            "hsv_v": 0.15,
            "mixup": 0.0,
            "copy_paste": 0.0,
        },
    }

    if out_path is not None and best_pt.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, out_path)
        meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO26s on 12-class chess piece dataset")
    parser.add_argument("--data", type=Path, default=REPO / "datasets/yolo_chess/dataset.yaml")
    parser.add_argument("--model", default=str(REPO / "models/pretrained/yolo26s.pt"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--name", default=None)
    parser.add_argument("--p2", action="store_true", help="Enable stride-4 P2 small-object head")
    parser.add_argument("--out", type=Path, default=REPO / "models/yolo_pieces_best.pt")
    parser.add_argument("--meta", type=Path, default=REPO / "models/yolo_pieces_meta.json")
    args = parser.parse_args()

    run_name = args.name or f"yolo26s_{'p2_' if args.p2 else ''}img{args.imgsz}"
    summary = train_model(
        data_yaml=args.data,
        base_model=args.model,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        name=run_name,
        out_path=args.out,
        meta_path=args.meta,
        use_p2=args.p2,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
