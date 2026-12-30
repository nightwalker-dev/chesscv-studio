"""USB-only camera discovery.

The Mac's built-in FaceTime/MacBook camera is deliberately classified as ``builtin`` and is never
selected automatically. On macOS the device list is queried from AVFoundation through ctypes (no
pyobjc dependency) in the same order OpenCV's CAP_AVFOUNDATION backend uses (sorted by uniqueID).
"""

from __future__ import annotations

import ctypes
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

_BUILTIN_TOKENS = ("macbook", "facetime", "built-in", "builtin", "isight", "integrated")
_CONTINUITY_TOKENS = ("iphone", "ipad", "continuity", "desk view", "deskview")
_CACHE: Dict[str, Any] = {"ts": 0.0, "devices": []}
_REPO_ROOT = Path(__file__).resolve().parent.parent


def classify_device(name: str, avf_type: str = "") -> str:
    """Return ``builtin`` | ``continuity`` | ``usb`` for a camera name / AVFoundation type."""
    low = f"{name} {avf_type}".lower()
    if any(t in low for t in _CONTINUITY_TOKENS):
        return "continuity"
    if any(t in low for t in _BUILTIN_TOKENS) or "builtin" in avf_type.lower():
        return "builtin"
    return "usb"


def query_avfoundation_inproc() -> List[Dict[str, str]]:
    """Enumerate macOS video devices sorted by uniqueID (== OpenCV index order)."""
    if platform.system() != "Darwin":
        return []
    try:
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
        avf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]

        msg_0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_1 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_ulong = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_idx = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))

        sel_count = objc.sel_registerName(b"count")
        sel_obj_at = objc.sel_registerName(b"objectAtIndex:")
        sel_name = objc.sel_registerName(b"localizedName")
        sel_uid = objc.sel_registerName(b"uniqueID")
        sel_dtype = objc.sel_registerName(b"deviceType")
        sel_utf8 = objc.sel_registerName(b"UTF8String")

        def to_py(ns_obj: Optional[int]) -> str:
            if not ns_obj:
                return ""
            raw = msg_cstr(ns_obj, sel_utf8)
            return raw.decode("utf-8", errors="ignore").strip() if raw else ""

        media_video = ctypes.c_void_p.in_dll(avf, "AVMediaTypeVideo").value
        cls = objc.objc_getClass(b"AVCaptureDevice")
        if not media_video or not cls:
            return []
        arr = msg_1(cls, objc.sel_registerName(b"devicesWithMediaType:"), media_video)
        out: List[Dict[str, str]] = []
        seen: set = set()
        for i in range(int(msg_ulong(arr, sel_count)) if arr else 0):
            dev = msg_idx(arr, sel_obj_at, i)
            if not dev:
                continue
            name = to_py(msg_0(dev, sel_name))
            uid = to_py(msg_0(dev, sel_uid)) or f"avf_{i}"
            dtype = to_py(msg_0(dev, sel_dtype))
            if not name or uid in seen or "desk view" in name.lower():
                continue
            seen.add(uid)
            out.append({"name": name, "unique_id": uid, "avf_type": dtype})
        out.sort(key=lambda d: d["unique_id"])
        return out
    except Exception:
        return []


def _query_fresh() -> List[Dict[str, str]]:
    """Query in a short-lived subprocess so hot-plugged devices are always visible."""
    code = "import json; from backend.camera_discovery import query_avfoundation_inproc as q; print(json.dumps(q()))"
    try:
        res = subprocess.run([sys.executable, "-c", code], cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=8)
        for line in reversed(res.stdout.strip().splitlines()):
            if line.startswith("["):
                return json.loads(line)
    except Exception:
        pass
    return query_avfoundation_inproc()


def _probe_indices(max_probe: int = 4) -> List[int]:
    found: List[int] = []
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx)
        try:
            if cap.isOpened():
                found.append(idx)
        finally:
            cap.release()
    return found


def discover_cameras(force: bool = False) -> List[Dict[str, Any]]:
    """Return ``[{index, name, unique_id, kind, is_builtin, is_usb}]`` for every local camera."""
    now = time.time()
    if not force and now - float(_CACHE["ts"]) < 2.0:
        return list(_CACHE["devices"])

    devices: List[Dict[str, Any]] = []
    if platform.system() == "Darwin":
        for idx, d in enumerate(_query_fresh()):
            kind = classify_device(d["name"], d.get("avf_type", ""))
            devices.append({"index": idx, "name": d["name"], "unique_id": d["unique_id"], "kind": kind,
                            "is_builtin": kind == "builtin", "is_usb": kind == "usb"})
    else:
        for idx in _probe_indices():
            devices.append({"index": idx, "name": f"Camera {idx}", "unique_id": str(idx), "kind": "usb",
                            "is_builtin": False, "is_usb": True})
    _CACHE.update(ts=now, devices=devices)
    return list(devices)


def pick_usb_camera(force: bool = False) -> Optional[Dict[str, Any]]:
    """First external USB camera, or ``None`` (built-in and Continuity cameras are never returned)."""
    for d in discover_cameras(force):
        if d["is_usb"]:
            return d
    return None


def device_for_index(index: int) -> Optional[Dict[str, Any]]:
    for d in discover_cameras():
        if d["index"] == index:
            return d
    return None
