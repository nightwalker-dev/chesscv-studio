"""Tests for enhancement, USB-only camera policy, individual piece detection, and VisionPipeline."""

from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np

from backend.board_vision import BoardVision
from backend.camera import CameraService
from backend.camera_discovery import classify_device
from backend.enhance import enhance_frame
from backend.pipeline import VisionPipeline
from backend.recognition import BoardRecognizer
from tests.test_api_and_game import _render_board


def test_camera_classifier_blocks_builtin_and_continuity():
    assert classify_device("Full HD webcam") == "usb"
    assert classify_device("MacBook Pro Camera") == "builtin"
    assert classify_device("FaceTime HD Camera", "AVCaptureDeviceTypeBuiltInWideAngleCamera") == "builtin"
    assert classify_device("iPhone Continuity Camera") == "continuity"


def test_enhance_frame_brightens_dim_image_and_detects_blocked():
    dark = np.zeros((180, 320, 3), dtype=np.uint8)
    assert enhance_frame(dark).blocked is True

    board_img = _render_board(chess.Board())
    dim = np.clip(board_img.astype(np.float32) * 0.32, 0, 255).astype(np.uint8)
    res = enhance_frame(dim)
    assert res.blocked is False
    assert float(cv2.cvtColor(res.image, cv2.COLOR_BGR2GRAY).mean()) > float(cv2.cvtColor(dim, cv2.COLOR_BGR2GRAY).mean())


def test_vision_pipeline_detects_all_32_individual_pieces(tmp_path: Path):
    bv = BoardVision(tmp_path / "cal.json")
    bv.set_corners([[40, 40], [679, 40], [679, 679], [40, 679]], orientation="white_bottom", camera_key="mock")
    rec = BoardRecognizer()
    pipe = VisionPipeline(bv, rec)

    b0 = chess.Board()
    out0 = pipe.calibrate_baseline(_render_board(b0), b0, allow_auto_detect=False)
    assert out0.ok is True
    assert len(out0.pieces) == 32
    assert sum(1 for p in out0.pieces if p["color"] == "white") == 16
    assert sum(1 for p in out0.pieces if p["color"] == "black") == 16
    assert out0.timings_ms["total"] >= 0.0

    # Move e2 -> e4 and verify individual piece detection updates e2=empty, e4=white
    b1 = b0.copy()
    b1.push_san("e4")
    out1 = pipe.run(_render_board(b1), board=b0, allow_auto_detect=False)
    assert out1.ok is True
    assert out1.states["e2"].label == "empty"
    assert out1.states["e4"].label == "white"


def test_camera_service_mock_status():
    cam = CameraService(source="mock")
    assert cam.start("mock") is True
    cam.set_mock_frame(_render_board(chess.Board()))
    st = cam.get_status_dict()
    assert st["status"] == "mock" and st["has_frame"] is True
