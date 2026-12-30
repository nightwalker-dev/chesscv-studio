"""Session-split 12-class YOLO dataset manager for ChessCV.

Enforces strict recording-session splitting (train / val / test NEVER share a session
or image) so evaluation on the untouched test session measures real generalization.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import cv2
import numpy as np

from .board_crop import boxes_to_yolo_lines, crop_board_with_headroom, draft_boxes_from_fen
from .yolo_classes import YOLO_CLASSES, class_id_to_name

VALID_SPLITS = ("train", "val", "test")


class YoloDatasetManager:
    def __init__(self, root: str | Path = "datasets/yolo_chess") -> None:
        self.root = Path(root)
        self.sessions_dir = self.root / "sessions"

    def _session_dir(self, session_id: str) -> Path:
        safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in session_id.strip())
        if not safe:
            safe = "default_session"
        return self.sessions_dir / safe

    def ensure_session(
        self,
        session_id: str,
        split: str = "train",
        camera: str = "usb",
        corners: Optional[Sequence[Sequence[float]]] = None,
        note: str = "",
    ) -> Path:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        sdir = self._session_dir(session_id)
        for sub in ("images", "raw", "labels", "meta"):
            (sdir / sub).mkdir(parents=True, exist_ok=True)
        meta_path = sdir / "session.json"
        if meta_path.exists():
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            if corners is not None:
                info["corners"] = [[float(p[0]), float(p[1])] for p in corners]
        else:
            info = {
                "session_id": sdir.name,
                "split": split,
                "camera": camera,
                "created_at": dt.datetime.now().isoformat(timespec="seconds"),
                "corners": [[float(p[0]), float(p[1])] for p in corners] if corners is not None else None,
                "note": note,
            }
        meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return sdir

    def set_session_split(self, session_id: str, split: str) -> Dict[str, Any]:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        sdir = self._session_dir(session_id)
        meta_path = sdir / "session.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        info = json.loads(meta_path.read_text(encoding="utf-8"))
        info["split"] = split
        meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        return info

    def capture_sample(
        self,
        frame_bgr: np.ndarray,
        corners: Sequence[Sequence[float]],
        fen: str,
        session_id: str,
        split: str = "train",
        camera: str = "usb",
        has_hand: bool = False,
        lighting: str = "normal",
        verified: bool = False,
        note: str = "",
        stem: Optional[str] = None,
        boxes_override: Optional[List[Dict[str, Any]]] = None,
        headroom_sq: float = 2.2,
        pad_sq: float = 0.45,
    ) -> Dict[str, Any]:
        # Validate FEN (empty board '8/8/8/8/8/8/8/8' is allowed)
        clean_fen = fen.strip() if fen and fen.strip() else chess.STARTING_FEN
        if len(clean_fen.split()) == 1:
            clean_fen = f"{clean_fen} w - - 0 1"
        chess.Board(clean_fen)  # raises ValueError if invalid

        sdir = self.ensure_session(session_id, split=split, camera=camera, corners=corners)
        existing = sorted((sdir / "meta").glob("*.json"))
        if stem is None:
            tag = "hand" if has_hand else ("empty" if clean_fen.startswith("8/8/8/8/8/8/8/8") else "pos")
            stem = f"{len(existing):04d}_{tag}_{dt.datetime.now().strftime('%H%M%S%f')[:9]}"

        cropped, crop_rect, shifted_corners = crop_board_with_headroom(
            frame_bgr, corners, headroom_sq=headroom_sq, pad_sq=pad_sq
        )
        ch, cw = cropped.shape[:2]
        boxes = (
            list(boxes_override)
            if boxes_override is not None
            else draft_boxes_from_fen(cropped, shifted_corners, clean_fen)
        )
        # Ensure class_name matches class_id
        for b in boxes:
            b["class_id"] = int(b["class_id"])
            b["class_name"] = class_id_to_name(b["class_id"])

        raw_path = sdir / "raw" / f"{stem}.jpg"
        img_path = sdir / "images" / f"{stem}.jpg"
        lbl_path = sdir / "labels" / f"{stem}.txt"
        meta_path = sdir / "meta" / f"{stem}.json"

        cv2.imwrite(str(raw_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(img_path), cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        yolo_lines = boxes_to_yolo_lines(boxes, cw, ch)
        lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        meta = {
            "session_id": sdir.name,
            "stem": stem,
            "fen": clean_fen,
            "camera": camera,
            "has_hand": bool(has_hand),
            "lighting": lighting,
            "verified": bool(verified),
            "note": note,
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "raw_shape": [int(frame_bgr.shape[0]), int(frame_bgr.shape[1])],
            "crop_shape": [int(ch), int(cw)],
            "crop_rect": list(crop_rect),
            "full_corners": [[float(p[0]), float(p[1])] for p in corners],
            "crop_corners": shifted_corners.tolist(),
            "boxes": boxes,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def get_sample(self, session_id: str, stem: str) -> Dict[str, Any]:
        sdir = self._session_dir(session_id)
        meta_path = sdir / "meta" / f"{stem}.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Sample not found: {session_id}/{stem}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        sess_info = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
        meta["split"] = sess_info.get("split", "train")
        return meta

    def get_image_path(self, session_id: str, stem: str, raw: bool = False) -> Path:
        sdir = self._session_dir(session_id)
        p = sdir / ("raw" if raw else "images") / f"{stem}.jpg"
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {session_id}/{stem}")
        return p

    def update_sample_boxes(
        self,
        session_id: str,
        stem: str,
        boxes: Sequence[Dict[str, Any]],
        verified: bool = True,
        fen: Optional[str] = None,
        has_hand: Optional[bool] = None,
    ) -> Dict[str, Any]:
        sdir = self._session_dir(session_id)
        meta_path = sdir / "meta" / f"{stem}.json"
        lbl_path = sdir / "labels" / f"{stem}.txt"
        if not meta_path.exists():
            raise FileNotFoundError(f"Sample not found: {session_id}/{stem}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ch, cw = meta["crop_shape"]

        cleaned: List[Dict[str, Any]] = []
        for b in boxes:
            cid = int(b["class_id"])
            if not (0 <= cid < len(YOLO_CLASSES)):
                raise ValueError(f"Invalid class_id: {cid}")
            x0 = max(0.0, min(float(cw), float(b["x0"])))
            y0 = max(0.0, min(float(ch), float(b["y0"])))
            x1 = max(0.0, min(float(cw), float(b["x1"])))
            y1 = max(0.0, min(float(ch), float(b["y1"])))
            if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
                continue
            cleaned.append({
                "class_id": cid,
                "class_name": class_id_to_name(cid),
                "square": b.get("square"),
                "x0": round(x0, 1),
                "y0": round(y0, 1),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
            })

        yolo_lines = boxes_to_yolo_lines(cleaned, cw, ch)
        lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        meta["boxes"] = cleaned
        meta["verified"] = bool(verified)
        if fen is not None:
            meta["fen"] = fen
        if has_hand is not None:
            meta["has_hand"] = bool(has_hand)
        meta["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def delete_sample(self, session_id: str, stem: str) -> bool:
        sdir = self._session_dir(session_id)
        removed = False
        for sub, ext in (("images", ".jpg"), ("raw", ".jpg"), ("labels", ".txt"), ("meta", ".json")):
            p = sdir / sub / f"{stem}{ext}"
            if p.exists():
                p.unlink()
                removed = True
        return removed

    def list_samples(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not self.sessions_dir.exists():
            return out
        for sdir in sorted(self.sessions_dir.iterdir()):
            if not sdir.is_dir() or not (sdir / "session.json").exists():
                continue
            if session_id and sdir.name != session_id:
                continue
            sinfo = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
            for mp in sorted((sdir / "meta").glob("*.json")):
                m = json.loads(mp.read_text(encoding="utf-8"))
                out.append({
                    "session_id": sdir.name,
                    "split": sinfo.get("split", "train"),
                    "stem": m["stem"],
                    "fen": m["fen"],
                    "verified": bool(m.get("verified", False)),
                    "has_hand": bool(m.get("has_hand", False)),
                    "box_count": len(m.get("boxes", [])),
                    "timestamp": m.get("timestamp"),
                })
        return out

    def get_stats(self) -> Dict[str, Any]:
        class_counts: Dict[str, int] = {name: 0 for name in YOLO_CLASSES}
        per_split_counts: Dict[str, Dict[str, int]] = {
            sp: {name: 0 for name in YOLO_CLASSES} for sp in VALID_SPLITS
        }
        split_frames: Dict[str, int] = {sp: 0 for sp in VALID_SPLITS}
        sessions_summary: List[Dict[str, Any]] = []
        total_frames = 0
        verified_frames = 0

        if self.sessions_dir.exists():
            for sdir in sorted(self.sessions_dir.iterdir()):
                if not sdir.is_dir() or not (sdir / "session.json").exists():
                    continue
                sinfo = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
                sp = sinfo.get("split", "train")
                metas = sorted((sdir / "meta").glob("*.json"))
                s_ver = 0
                s_boxes = 0
                for mp in metas:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    total_frames += 1
                    split_frames[sp] = split_frames.get(sp, 0) + 1
                    if m.get("verified"):
                        verified_frames += 1
                        s_ver += 1
                    for b in m.get("boxes", []):
                        cname = class_id_to_name(int(b["class_id"]))
                        class_counts[cname] += 1
                        per_split_counts[sp][cname] += 1
                        s_boxes += 1
                sessions_summary.append({
                    "session_id": sdir.name,
                    "split": sp,
                    "frames": len(metas),
                    "verified": s_ver,
                    "boxes": s_boxes,
                    "camera": sinfo.get("camera", "usb"),
                    "note": sinfo.get("note", ""),
                })

        return {
            "root": str(self.root),
            "total_frames": total_frames,
            "verified_frames": verified_frames,
            "split_frames": split_frames,
            "sessions": sessions_summary,
            "class_counts": class_counts,
            "per_split_class_counts": per_split_counts,
        }

    def export_yolo_manifests(self, verified_only: bool = True) -> Dict[str, Any]:
        """Write train.txt, val.txt, test.txt and dataset.yaml enforcing strict session separation."""
        self.root.mkdir(parents=True, exist_ok=True)
        split_paths: Dict[str, List[str]] = {sp: [] for sp in VALID_SPLITS}
        split_sessions: Dict[str, set[str]] = {sp: set() for sp in VALID_SPLITS}

        if self.sessions_dir.exists():
            for sdir in sorted(self.sessions_dir.iterdir()):
                if not sdir.is_dir() or not (sdir / "session.json").exists():
                    continue
                sinfo = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
                sp = sinfo.get("split", "train")
                if sp not in VALID_SPLITS:
                    raise ValueError(f"Invalid split {sp!r} in session {sdir.name}")
                for mp in sorted((sdir / "meta").glob("*.json")):
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    if verified_only and not m.get("verified", False):
                        continue
                    img_p = (sdir / "images" / f"{m['stem']}.jpg").resolve()
                    if img_p.exists():
                        split_paths[sp].append(str(img_p))
                        split_sessions[sp].add(sdir.name)

        # Assert strict zero-overlap session & image split
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap_sess = split_sessions[a] & split_sessions[b]
            overlap_imgs = set(split_paths[a]) & set(split_paths[b])
            if overlap_sess or overlap_imgs:
                raise RuntimeError(f"Session split leakage between {a} and {b}: {overlap_sess}")

        for sp in VALID_SPLITS:
            (self.root / f"{sp}.txt").write_text(
                "\n".join(split_paths[sp]) + ("\n" if split_paths[sp] else ""),
                encoding="utf-8",
            )

        names_yaml = "\n".join(f"  {i}: {name}" for i, name in enumerate(YOLO_CLASSES))
        yaml_text = (
            f"# Generated by YoloDatasetManager (strict session-level split)\n"
            f"path: {self.root.resolve()}\n"
            f"train: train.txt\n"
            f"val: val.txt\n"
            f"test: test.txt\n"
            f"names:\n{names_yaml}\n"
        )
        yaml_path = self.root / "dataset.yaml"
        yaml_path.write_text(yaml_text, encoding="utf-8")

        return {
            "dataset_yaml": str(yaml_path),
            "counts": {sp: len(split_paths[sp]) for sp in VALID_SPLITS},
            "sessions": {sp: sorted(split_sessions[sp]) for sp in VALID_SPLITS},
        }
