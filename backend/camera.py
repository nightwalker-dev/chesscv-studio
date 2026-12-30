"""Background-threaded camera capture supporting webcam, video file, and mock mode."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np

from backend.camera_discovery import device_for_index, discover_cameras, pick_usb_camera

logger = logging.getLogger(__name__)


def allow_builtin_camera() -> bool:
    """The built-in laptop camera is refused unless explicitly enabled (CHESSCV_ALLOW_BUILTIN=1)."""
    return os.environ.get("CHESSCV_ALLOW_BUILTIN", "0") == "1"


class HandMotionWatcher:
    """Detects hand enter -> leave + short stability window via frame differencing."""

    def __init__(
        self,
        pixel_diff_threshold: int = 24,
        motion_ratio_threshold: float = 0.035,
        settle_frames: int = 5,
    ) -> None:
        self.pixel_diff_threshold = pixel_diff_threshold
        self.motion_ratio_threshold = motion_ratio_threshold
        self.settle_frames = max(1, settle_frames)
        self._prev_gray: Optional[np.ndarray] = None
        self._motion_seen = False
        self._quiet_streak = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._motion_seen = False
        self._quiet_streak = 0

    def update(self, frame: np.ndarray) -> Tuple[bool, bool, float]:
        """Return ``(motion_now, move_settled, motion_ratio)``."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(small, (5, 5), 0)

        if self._prev_gray is None:
            self._prev_gray = blurred
            return False, False, 0.0

        diff = cv2.absdiff(blurred, self._prev_gray)
        self._prev_gray = blurred
        motion_ratio = float(np.mean(diff > self.pixel_diff_threshold))
        motion_now = motion_ratio >= self.motion_ratio_threshold

        if motion_now:
            self._motion_seen = True
            self._quiet_streak = 0
            return True, False, motion_ratio

        if self._motion_seen:
            self._quiet_streak += 1
            if self._quiet_streak >= self.settle_frames:
                self._motion_seen = False
                self._quiet_streak = 0
                return False, True, motion_ratio
        return False, False, motion_ratio


def list_cameras(force: bool = False) -> List[Dict[str, Any]]:
    """Described cameras (name, kind, usb/builtin flags); built-in ones are flagged as refused."""
    allow = allow_builtin_camera()
    out = []
    for d in discover_cameras(force):
        out.append({**d, "selectable": bool(d["is_usb"] or (allow and d["is_builtin"]))})
    return out


def encode_jpeg(frame: np.ndarray, quality: int = 78) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buf.tobytes()


class MockCamera:
    """In-memory frame source for testing without a physical board."""

    def __init__(self, frames: Iterable[np.ndarray]) -> None:
        self._frames: List[np.ndarray] = [f.copy() for f in frames]
        self._index = 0

    def push_frame(self, frame: np.ndarray) -> None:
        self._frames.append(frame.copy())

    def set_frame(self, frame: np.ndarray) -> None:
        self._frames = [frame.copy()]
        self._index = 0

    def read(self) -> Optional[np.ndarray]:
        if not self._frames:
            return None
        if self._index >= len(self._frames):
            return self._frames[-1].copy()
        frame = self._frames[self._index].copy()
        self._index += 1
        return frame


class CameraService:
    """Manages a background capture thread and exposes the latest frame safely."""

    def __init__(
        self,
        source: Union[int, str] = "usb",
        auto_capture: bool = False,
        on_settled: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._source: str = str(source)
        self._device: Optional[Dict[str, Any]] = None
        self._last_reconnect = 0.0
        self._cap: Optional[cv2.VideoCapture] = None
        self._mock: Optional[MockCamera] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._last_frame_ts: float = 0.0
        self._status: str = "disconnected"  # connected | dark | disconnected | mock
        self._error: Optional[str] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.auto_capture = auto_capture
        self.on_settled = on_settled
        self.motion_watcher = HandMotionWatcher()
        self.motion_now = False
        self.last_motion_ratio = 0.0

    @property
    def source(self) -> str:
        with self._lock:
            return self._source

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def error(self) -> Optional[str]:
        with self._lock:
            return self._error

    @property
    def calibration_key(self) -> str:
        """Stable per-device key so calibrations survive index changes and re-plugging."""
        with self._lock:
            if self._device and self._device.get("unique_id"):
                return str(self._device["unique_id"])
            return self._source

    @staticmethod
    def _resolve_source(requested: str) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        """Map ``usb``/index/path to a concrete capture target; refuse the built-in camera."""
        low = requested.lower()
        if low == "mock":
            return "mock", None, None
        if low in ("usb", "auto", ""):
            dev = pick_usb_camera(force=True)
            if dev is None:
                return "usb", None, "No USB camera detected. Plug in your USB webcam - the built-in Mac camera is never used."
            return str(dev["index"]), dev, None
        if requested.isdigit():
            dev = device_for_index(int(requested))
            if dev is not None and not dev["is_usb"] and not (allow_builtin_camera() and dev["is_builtin"]):
                return requested, dev, f"Camera {requested} is '{dev['name']}' ({dev['kind']}), not a USB camera - refused."
            return requested, dev, None
        return requested, None, None

    def ensure_usb(self, every_sec: float = 3.0) -> bool:
        """Auto-(re)connect when the source is 'usb' and the camera was unplugged / replugged."""
        with self._lock:
            wanted = self._source.lower() in ("usb", "auto") or (self._device is not None and self._device.get("is_usb"))
            needs = wanted and self._status in ("disconnected", "no_usb")
            due = time.time() - self._last_reconnect >= every_sec
        if needs and due:
            self._last_reconnect = time.time()
            return self.start("usb")
        return False

    def start(self, source: Optional[str] = None) -> bool:
        """Open the requested source and start the background capture loop."""
        self.stop()
        requested = str(source).strip() if source is not None else self.source
        resolved, device, refusal = self._resolve_source(requested)
        with self._lock:
            self._source = requested if requested.lower() in ("usb", "auto") else resolved
            self._device = device
            src = resolved
            self.motion_watcher.reset()
            self._error = None
            if refusal is not None:
                self._status = "no_usb"
                self._error = refusal
                self._latest_frame = None
                return False

            if src.lower() == "mock":
                if self._mock is None:
                    self._mock = MockCamera([])
                self._status = "mock"
                self._running = True
                return True

            cap_target: Union[int, str] = int(src) if src.isdigit() else src
            try:
                cap = cv2.VideoCapture(cap_target)
                if not cap.isOpened():
                    cap.release()
                    self._cap = None
                    self._status = "disconnected"
                    self._error = f"Could not open camera source '{src}'."
                    return False
                if isinstance(cap_target, int):
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self._cap = cap
                self._status = "connected"
                self._running = True
            except Exception as exc:
                self._cap = None
                self._status = "disconnected"
                self._error = f"Camera error: {exc}"
                return False

        self._thread = threading.Thread(target=self._loop, name="chesscv-camera", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running = False
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            if self._status != "mock":
                self._status = "disconnected"

    def set_mock_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            if self._mock is None:
                self._mock = MockCamera([frame])
            else:
                self._mock.set_frame(frame)
            self._latest_frame = frame.copy()
            self._last_frame_ts = time.time()
            self._status = "mock"
            self._error = None

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._status == "mock" and self._mock is not None:
                f = self._mock.read()
                if f is not None:
                    self._latest_frame = f
                return self._latest_frame.copy() if self._latest_frame is not None else None
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_status_dict(self) -> dict:
        with self._lock:
            return {
                "source": self._source,
                "device_name": self._device["name"] if self._device else ("Mock Camera" if self._status == "mock" else None),
                "device_kind": self._device["kind"] if self._device else None,
                "status": self._status,
                "error": self._error,
                "auto_capture": self.auto_capture,
                "motion_now": self.motion_now,
                "motion_ratio": round(self.last_motion_ratio, 4),
                "has_frame": self._latest_frame is not None,
                "frame_age_sec": round(time.time() - self._last_frame_ts, 2) if self._last_frame_ts else None,
            }

    @staticmethod
    def is_dark_or_blocked(frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return float(np.mean(gray)) < 12.0 or float(np.std(gray)) < 5.0

    def _loop(self) -> None:
        miss_count = 0
        while self._running:
            with self._lock:
                cap = self._cap
            if cap is None:
                break
            try:
                ok, frame = cap.read()
            except Exception as exc:
                logger.warning("Camera read error: %s", exc)
                ok, frame = False, None

            if not ok or frame is None or frame.size == 0:
                miss_count += 1
                if miss_count >= 10:
                    with self._lock:
                        self._status = "disconnected"
                        self._error = "Lost signal from camera — retrying..."
                time.sleep(0.08)
                continue

            miss_count = 0
            is_dark = self.is_dark_or_blocked(frame)
            settled_frame: Optional[np.ndarray] = None
            with self._lock:
                self._latest_frame = frame
                self._last_frame_ts = time.time()
                self._status = "dark" if is_dark else "connected"
                self._error = "Camera looks dark or blocked — check lens & lighting." if is_dark else None
                if self.auto_capture and not is_dark:
                    motion_now, settled, ratio = self.motion_watcher.update(frame)
                    self.motion_now = motion_now
                    self.last_motion_ratio = ratio
                    if settled:
                        settled_frame = frame.copy()

            if settled_frame is not None and self.on_settled is not None:
                try:
                    self.on_settled(settled_frame)
                except Exception as exc:
                    logger.warning("Auto-capture callback error: %s", exc)

            time.sleep(0.03)
