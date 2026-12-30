"""FastAPI + WebSocket server serving the ChessCV backend and claymorphism SPA."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import chess
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.board_vision import BoardVision, detect_aruco_corners
from backend.camera import CameraService, encode_jpeg, list_cameras
from backend.chessvision import YOLO_CLASSES, YoloDatasetManager
from backend.db import Database
from backend.engine import StockfishEngine
from backend.enhance import enhance_frame
from backend.game import GameManager
from backend.models import (
    AutoCaptureRequest,
    CalibrationRequest,
    CameraSelectRequest,
    ConfirmMoveRequest,
    DatasetCaptureRequest,
    DatasetSessionSplitRequest,
    DatasetUpdateBoxesRequest,
    DisagreementResolveRequest,
    EngineSettings,
    LoopCheckNowRequest,
    LoopSettingsRequest,
    NewGameRequest,
    PromotionRequest,
    UserCreate,
    UserUpdate,
    VisionBootstrapRequest,
    VisionCalibrateRequest,
    VisionFrameRequest,
    VisionSampleRequest,
    VisionSnapRequest,
)
from backend.recognition import BoardRecognizer

logger = logging.getLogger(__name__)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class WebSocketHub:
    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def broadcast_threadsafe(self, payload: Dict[str, Any]) -> None:
        if self._loop is not None and not self._loop.is_closed():
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self._loop)


db = Database(os.environ.get("CHESSCV_DB_PATH", "data/chesscv.db"))
vision = BoardVision(os.environ.get("CHESSCV_CALIBRATION_PATH", "data/calibrations.json"))
weights_default = Path("models/piece_cnn.pt")
recognizer = BoardRecognizer(weights_path=weights_default if weights_default.exists() else None)
engine = StockfishEngine(os.environ.get("STOCKFISH_PATH"))
ws_hub = WebSocketHub()


def _on_auto_settled(frame) -> None:
    res = manager.capture_and_process(force_frame=frame)
    ws_hub.broadcast_threadsafe({"type": "detection", "result": res, "state": manager.get_state()})


camera = CameraService(source=os.environ.get("CHESSCV_CAMERA_SOURCE", "usb"), on_settled=_on_auto_settled)
manager = GameManager(db=db, camera=camera, vision=vision, recognizer=recognizer, engine=engine)


async def _clock_broadcaster() -> None:
    yolo_tick = 0
    auto_cal_cooldown = 0
    while True:
        await asyncio.sleep(0.25)
        yolo_tick += 1
        if auto_cal_cooldown > 0:
            auto_cal_cooldown -= 1
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            if camera.ensure_usb():
                vision.activate_camera(camera.calibration_key)

            # Zero-click auto-board-lock + auto-bootstrap + continuous motion-settled & 5s evaluation + live 12-class piece tracking
            if manager.phase != "game_over" and camera.calibration_key != "mock":
                cam_st = camera.get_status_dict()
                frame = camera.get_latest_frame()
                if cam_st.get("status") != "connected" or frame is None:
                    if manager.vision_session is not None and manager.vision_session.model.fitted and not manager.paused and manager.loop.enabled:
                        st = manager.handle_camera_disconnect("Camera disconnected — paused automatically.")
                        await ws_hub.broadcast({"type": "state", "event": "camera_disconnected", "state": st})
                else:
                    if manager.vision_session is None:
                        if auto_cal_cooldown == 0:
                            auto_cal_cooldown = 16  # retry at most every 4s if board isn't in view yet
                            auto_res = manager.cv_auto_detect_board(frame, save=True)
                            if auto_res.get("ok"):
                                await ws_hub.broadcast({"type": "state", "event": "auto_calibrated", "state": manager.get_state()})
                    elif not manager.vision_session.model.fitted:
                        boot_res = manager.cv_auto_bootstrap_if_ready(frame)
                        if boot_res and boot_res.get("ok"):
                            await ws_hub.broadcast({"type": "state", "event": "auto_bootstrapped", "state": manager.get_state()})
                    elif not manager.paused and manager.loop.enabled:
                        obs = manager.cv_observe_motion(frame)
                        if obs.get("ready"):
                            res = manager.cv_process_frame(frame, check_stillness=False, trigger_infer=True)
                            if res.get("status") not in ("none", "busy", "watching"):
                                await ws_hub.broadcast({
                                    "type": "detection",
                                    "result": {k: v for k, v in res.items() if k != "state"},
                                    "state": res["state"],
                                })
                        elif yolo_tick % 10 == 0 and not obs.get("loop", {}).get("is_moving") and manager.yolo_detector.is_available:
                            det = manager.cv_detect_pieces(frame)
                            if det.get("ok") and ws_hub._clients:
                                await ws_hub.broadcast({"type": "state", "event": "pieces_updated", "state": det["state"]})

        event = manager.tick_clock()
        if event is not None:
            await ws_hub.broadcast({"type": "state", "event": event, "state": manager.get_state()})
        elif ws_hub._clients:
            st = manager.get_state()
            await ws_hub.broadcast({
                "type": "clock",
                "clocks": st["clocks"],
                "camera": st["camera"],
                "loop": st["loop"],
                "loop_state": st["loop_state"],
            })


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ws_hub.set_loop(asyncio.get_running_loop())
    init_src = os.environ.get("CHESSCV_CAMERA_SOURCE", "usb")
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        camera.start(init_src)
        vision.activate_camera(camera.calibration_key)
    task = asyncio.create_task(_clock_broadcaster())
    try:
        yield
    finally:
        task.cancel()
        camera.stop()
        engine.close()


app = FastAPI(title="ChessCV", version="1.0.0", lifespan=lifespan)

if (FRONTEND_DIR / "css").is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "stockfish": engine.is_available, "camera": camera.get_status_dict()}


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    return manager.get_state()


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws_hub.connect(ws)
    try:
        await ws.send_json({"type": "state", "state": manager.get_state()})
        while True:
            _ = await ws.receive_text()
    except WebSocketDisconnect:
        ws_hub.disconnect(ws)
    except Exception:
        ws_hub.disconnect(ws)


# ---------------- Users & Stats ----------------
@app.get("/api/users")
def list_users() -> List[Dict[str, Any]]:
    return db.list_users()


@app.post("/api/users")
async def create_user(req: UserCreate) -> Dict[str, Any]:
    try:
        user = db.create_user(req.name, req.avatar_color)
    except Exception:
        raise HTTPException(status_code=400, detail="A user with that name already exists.")
    manager.active_user_id = user["id"]
    await ws_hub.broadcast({"type": "state", "state": manager.get_state()})
    return user


@app.patch("/api/users/{user_id}")
async def update_user(user_id: int, req: UserUpdate) -> Dict[str, Any]:
    updated = db.update_user(user_id, name=req.name, avatar_color=req.avatar_color)
    if not updated:
        raise HTTPException(status_code=404, detail="User not found.")
    await ws_hub.broadcast({"type": "state", "state": manager.get_state()})
    return updated


@app.post("/api/users/{user_id}/switch")
async def switch_user(user_id: int) -> Dict[str, Any]:
    user = db.get_user(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    manager.active_user_id = user_id
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.get("/api/users/{user_id}/stats")
def user_stats(user_id: int) -> Dict[str, Any]:
    if not db.get_user(user_id):
        raise HTTPException(status_code=404, detail="User not found.")
    return db.get_user_stats(user_id)


@app.get("/api/games")
def list_games(user_id: int | None = None) -> List[Dict[str, Any]]:
    return db.list_games(user_id=user_id)


@app.get("/api/games/{game_id}")
def get_game(game_id: int) -> Dict[str, Any]:
    g = db.get_game(game_id)
    if not g:
        raise HTTPException(status_code=404, detail="Game not found.")
    return g


@app.get("/api/data/export")
def export_data() -> JSONResponse:
    return JSONResponse(db.export_all())


@app.post("/api/data/import")
async def import_data(payload: Dict[str, Any]) -> Dict[str, int]:
    res = db.import_all(payload)
    await ws_hub.broadcast({"type": "state", "state": manager.get_state()})
    return res


# ---------------- Game Actions ----------------
@app.post("/api/game/new")
async def new_game(req: NewGameRequest) -> Dict[str, Any]:
    st = manager.new_game(
        user_id=req.user_id,
        color=req.color,
        time_control=req.time_control,
        engine_settings=req.engine,
    )
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/game/capture")
async def capture_move() -> Dict[str, Any]:
    res = manager.capture_and_process()
    await ws_hub.broadcast({"type": "detection", "result": {k: v for k, v in res.items() if k != "state"}, "state": res["state"]})
    return res


@app.post("/api/game/confirm")
async def confirm_move(req: ConfirmMoveRequest) -> Dict[str, Any]:
    res = manager.confirm_move(req.uci)
    await ws_hub.broadcast({"type": "state", "state": res["state"]})
    return res


@app.post("/api/game/promotion")
async def choose_promotion(req: PromotionRequest) -> Dict[str, Any]:
    pt_map = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
    res = manager.capture_and_process(promotion_choice=pt_map[req.piece])
    await ws_hub.broadcast({"type": "state", "state": res["state"]})
    return res


@app.post("/api/game/resign")
async def resign() -> Dict[str, Any]:
    st = manager.resign()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/game/draw")
async def offer_draw() -> Dict[str, Any]:
    st = manager.offer_draw()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/game/undo")
async def undo() -> Dict[str, Any]:
    st = manager.undo()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/game/pause")
async def toggle_pause() -> Dict[str, Any]:
    st = manager.toggle_pause()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/game/resume")
async def resume_game() -> Dict[str, Any]:
    st = manager.resume()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/game/switch-side")
async def switch_side(color: Optional[str] = None) -> Dict[str, Any]:
    st = manager.switch_player_side(color=color)
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/loop/settings")
async def update_loop_settings(req: LoopSettingsRequest) -> Dict[str, Any]:
    if req.interval_sec is not None:
        manager.loop.set_interval(req.interval_sec)
    if req.still_required_sec is not None:
        manager.loop.still_required_sec = req.still_required_sec
    if req.enabled is not None:
        manager.loop.enabled = req.enabled
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/loop/check-now")
async def loop_check_now(req: LoopCheckNowRequest) -> Dict[str, Any]:
    pt_map = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
    promo = pt_map[req.promotion] if req.promotion else None
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        st = manager.handle_camera_disconnect("Camera disconnected — paused automatically.")
        await ws_hub.broadcast({"type": "state", "event": "camera_disconnected", "state": st})
        return {"status": "paused", "message": "Camera disconnected — paused automatically.", "state": st}
    res = manager.cv_process_frame(frame, promotion_choice=promo, check_stillness=False, trigger_infer=True)
    if res.get("status") not in ("busy", "watching"):
        await ws_hub.broadcast({
            "type": "detection",
            "result": {k: v for k, v in res.items() if k != "state"},
            "state": res["state"],
        })
    return res


@app.post("/api/loop/confirm-ai-promotion")
async def confirm_ai_promotion() -> Dict[str, Any]:
    res = manager.confirm_ai_underpromotion()
    await ws_hub.broadcast({"type": "state", "state": res["state"]})
    return res


@app.post("/api/engine/settings")
async def update_engine(req: EngineSettings) -> Dict[str, Any]:
    manager.engine_settings = req
    engine.configure(req)
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


@app.post("/api/engine/eval")
async def toggle_eval(enabled: bool = False) -> Dict[str, Any]:
    st = manager.set_eval_enabled(enabled)
    await ws_hub.broadcast({"type": "state", "state": st})
    return st


# ---------------- Camera & Calibration ----------------
@app.get("/api/camera/list")
def get_camera_list(force: bool = False) -> Dict[str, Any]:
    devices = list_cameras(force=force)
    return {
        "devices": devices,
        "indices": [d["index"] for d in devices if d.get("selectable")],
        "active": camera.get_status_dict(),
    }


@app.post("/api/camera/select")
async def select_camera(req: CameraSelectRequest) -> Dict[str, Any]:
    ok = camera.start(req.source)
    vision.activate_camera(camera.calibration_key)
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return {"ok": ok, "camera": st["camera"], "calibration": st["calibration"]}


@app.post("/api/camera/auto-detect")
async def auto_detect_board() -> Dict[str, Any]:
    frame = camera.get_latest_frame()
    if frame is None:
        return {"ok": False, "message": "No USB camera frame available."}
    enh = enhance_frame(frame)
    if enh.blocked:
        return {"ok": False, "message": "Camera looks dark or blocked."}
    res = manager.cv_auto_detect_board(frame, save=True)
    if not res.get("ok"):
        # Fallback to legacy contour/SB detector if sub-lattice lock couldn't confirm
        found = vision.auto_detect(enh.image)
        if found is None:
            return res
        st = manager.cv_set_geometry(found["corners"], camera_key=camera.calibration_key, save=True)
        await ws_hub.broadcast({"type": "state", "state": st})
        return {"ok": True, "method": found["method"], "score": found["score"], "corners": found["corners"], "message": "Board locked via contour fallback.", "calibration": st["calibration"], "state": st}
    st = res["state"]
    await ws_hub.broadcast({"type": "state", "state": st})
    return {
        "ok": True,
        "method": res["method"],
        "score": res["score"],
        "snap_score": res["snap_score"],
        "white_side": res["white_side"],
        "near_color": res["near_color"],
        "corners": res["corners"],
        "message": f"Locked 8x8 board ({res['method']}, snap {res['snap_score']:.0%}, White={res['white_side']}).",
        "calibration": st["calibration"],
        "state": st,
    }


@app.post("/api/vision/detect-raw")
def vision_detect_raw(req: VisionBootstrapRequest) -> Dict[str, Any]:
    """Grid-free piece detection directly in raw camera space (no 4-corner calibration needed)."""
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available.")
    raw = manager.yolo_detector.detect_uncalibrated_frame(frame, conf_thr=0.20)
    return {
        "ok": raw.ok,
        "skipped": raw.skipped,
        "skip_reason": raw.skip_reason,
        "latency_ms": raw.latency_ms,
        "pieces": [
            {
                "name": d.class_name,
                "color": d.color,
                "piece_type": d.piece_type,
                "confidence": d.confidence,
                "box": d.box_full,
                "base_px": d.base_px,
            }
            for d in raw.detections
        ],
    }


@app.post("/api/camera/auto")
async def set_auto_capture(req: AutoCaptureRequest) -> Dict[str, Any]:
    camera.auto_capture = req.enabled
    camera.motion_watcher.reset()
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return st["camera"]


@app.post("/api/camera/baseline")
async def calibrate_baseline() -> Dict[str, Any]:
    ok, msg = manager.calibrate_baseline()
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return {"ok": ok, "message": msg, "state": st}


@app.post("/api/camera/aruco")
async def detect_aruco() -> Dict[str, Any]:
    frame = camera.get_latest_frame()
    if frame is None:
        return {"ok": False, "message": "No USB camera frame available."}
    corners = detect_aruco_corners(frame)
    if corners is None:
        return {"ok": False, "message": "4 ArUco markers (IDs 0,1,2,3) not found in frame."}
    vision.set_corners(corners.tolist(), orientation=vision.orientation, camera_key=camera.calibration_key, save=True, source="aruco")
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return {"ok": True, "corners": corners.tolist(), "calibration": st["calibration"]}


@app.post("/api/camera/calibrate")
async def save_calibration(req: CalibrationRequest) -> Dict[str, Any]:
    key = req.camera_key or camera.calibration_key
    vision.set_corners(req.corners, orientation=req.orientation, camera_key=key, save=True, source="manual")
    ok_base, base_msg = manager.calibrate_baseline(allow_auto_detect=False)
    st = manager.get_state()
    await ws_hub.broadcast({"type": "state", "state": st})
    return {"ok": True, "baseline_ok": ok_base, "message": base_msg, "calibration": st["calibration"]}


@app.get("/api/camera/frame")
def get_raw_frame(quad: bool = False) -> Response:
    frame = camera.get_latest_frame()
    if frame is None:
        return Response(status_code=204)
    out = vision.draw_quad(frame) if quad and vision.is_calibrated else frame
    return Response(content=encode_jpeg(out, 78), media_type="image/jpeg")


@app.get("/api/camera/enhanced")
def get_enhanced_frame() -> Response:
    frame = camera.get_latest_frame()
    if frame is None:
        return Response(status_code=204)
    enh = enhance_frame(frame)
    out = vision.draw_quad(enh.image) if vision.is_calibrated else enh.image
    return Response(content=encode_jpeg(out, 80), media_type="image/jpeg")


@app.get("/api/camera/warped")
def get_warped_frame() -> Response:
    frame = camera.get_latest_frame()
    if frame is None or not vision.is_calibrated:
        return Response(status_code=204)
    out = manager.pipeline.run(frame, board=manager.board, allow_auto_detect=False)
    if not out.ok or out.warped is None:
        return Response(status_code=204)
    hl = manager.pending_engine_move or manager.last_move
    overlay = manager.pipeline.draw_rich_overlay(out, highlight_move=hl)
    if overlay is None:
        return Response(status_code=204)
    return Response(content=encode_jpeg(overlay, 82), media_type="image/jpeg")


@app.post("/api/camera/pipeline")
async def run_pipeline_inspect() -> Dict[str, Any]:
    """Run enhance -> detect/warp -> individual piece detection and return full telemetry."""
    frame = camera.get_latest_frame()
    if frame is None:
        return {"ok": False, "error": "No USB camera frame available."}
    out = manager.pipeline.run(frame, board=manager.board, allow_auto_detect=True)
    if out.ok:
        manager._store_pipeline_output(out)
    return {
        "ok": out.ok,
        "blocked": out.blocked,
        "error": out.error,
        "auto_detected": out.auto_detected,
        "calibration": vision.get_calibration_info(),
        "recognizer": recognizer.info(),
        "pieces_count": len(out.pieces),
        "pieces": out.pieces,
        "metrics": out.metrics,
        "timings_ms": out.timings_ms,
    }


# ---------------- Integrated ChessVision Engine Endpoints ----------------
def _decode_frame_or_camera(image_b64: Optional[str]) -> Optional[np.ndarray]:
    if image_b64:
        raw = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        try:
            buf = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is not None:
                return img
        except Exception:
            return None
    return camera.get_latest_frame()


@app.get("/api/vision/config")
def get_vision_config() -> Dict[str, Any]:
    return manager.cv_config.to_dict()


@app.post("/api/vision/snap")
def vision_snap_corners(req: VisionSnapRequest) -> Dict[str, Any]:
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available to snap corners.")
    return manager.cv_snap_corners(frame, req.corners)


@app.post("/api/vision/calibrate")
async def vision_save_calibration(req: VisionCalibrateRequest) -> Dict[str, Any]:
    st = manager.cv_set_geometry(req.corners, camera_key=req.camera_key, save=True)
    await ws_hub.broadcast({"type": "state", "state": st})
    return {"ok": True, "cv_vision": st["cv_vision"], "state": st}


@app.post("/api/vision/bootstrap")
async def vision_bootstrap(req: VisionBootstrapRequest) -> Dict[str, Any]:
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available to learn position.")
    res = manager.cv_bootstrap(frame, fen=req.fen)
    if res.get("ok"):
        await ws_hub.broadcast({"type": "state", "state": res["state"]})
    return res


@app.post("/api/vision/frame")
async def vision_process_frame(req: VisionFrameRequest) -> Dict[str, Any]:
    pt_map = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT}
    promo = pt_map[req.promotion] if req.promotion else None
    if promo is not None and manager.pending_promotion_move is not None:
        res = manager.cv_apply_promotion(promo)
        await ws_hub.broadcast({"type": "state", "state": res["state"]})
        return res

    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available.")
    res = manager.cv_process_frame(
        frame,
        promotion_choice=promo,
        check_stillness=req.check_stillness,
        trigger_infer=req.trigger_infer,
    )
    if res.get("status") in ("move", "engine_move_verified", "promotion_needed", "wrong_move", "uncertain", "game_over"):
        await ws_hub.broadcast({
            "type": "detection",
            "result": {k: v for k, v in res.items() if k != "state"},
            "state": res["state"],
        })
    return res


@app.post("/api/vision/quality")
async def vision_check_quality(req: VisionBootstrapRequest) -> Dict[str, Any]:
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available for quality check.")
    q = manager.cv_check_quality(frame)
    await ws_hub.broadcast({"type": "state", "state": manager.get_state()})
    return q


@app.post("/api/vision/save-sample")
def vision_save_sample(req: VisionSampleRequest) -> Dict[str, Any]:
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available to save.")
    return manager.cv_save_regression_sample(frame, session_id=req.session_id, note=req.note)


# ---------------- Step 2: 12-Class YOLO Dataset & Box Correction Tool ----------------
dataset_mgr = YoloDatasetManager(os.environ.get("CHESSCV_YOLO_DATASET_DIR", "datasets/yolo_chess"))


@app.get("/api/dataset/stats")
def dataset_stats() -> Dict[str, Any]:
    return {"classes": list(YOLO_CLASSES), **dataset_mgr.get_stats()}


@app.get("/api/dataset/samples")
def dataset_samples(session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    return dataset_mgr.list_samples(session_id=session_id)


@app.get("/api/dataset/sample/{session_id}/{stem}")
def dataset_get_sample(session_id: str, stem: str) -> Dict[str, Any]:
    try:
        return {"classes": list(YOLO_CLASSES), **dataset_mgr.get_sample(session_id, stem)}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Sample not found.")


@app.get("/api/dataset/image/{session_id}/{stem}")
def dataset_get_image(session_id: str, stem: str, raw: bool = False) -> Response:
    try:
        p = dataset_mgr.get_image_path(session_id, stem, raw=raw)
        return FileResponse(str(p), media_type="image/jpeg")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Image not found.")


@app.post("/api/dataset/capture")
def dataset_capture(req: DatasetCaptureRequest) -> Dict[str, Any]:
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available to capture.")
    if manager.vision_session is None:
        raise HTTPException(status_code=400, detail="Calibrate the 4 board corners (a1, h1, h8, a8) first.")
    corners = manager.vision_session.geom.corners
    try:
        meta = dataset_mgr.capture_sample(
            frame,
            corners,
            req.fen,
            session_id=req.session_id,
            split=req.split,
            camera=camera.get_status_dict().get("device_name") or "usb",
            has_hand=req.has_hand,
            lighting=req.lighting,
            verified=False,
            note=req.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}")
    dataset_mgr.export_yolo_manifests(verified_only=True)
    return {"ok": True, "sample": meta, "stats": dataset_mgr.get_stats()}


@app.put("/api/dataset/sample/{session_id}/{stem}")
def dataset_update_sample(session_id: str, stem: str, req: DatasetUpdateBoxesRequest) -> Dict[str, Any]:
    try:
        meta = dataset_mgr.update_sample_boxes(
            session_id, stem, req.boxes, verified=req.verified, fen=req.fen, has_hand=req.has_hand
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Sample not found.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    dataset_mgr.export_yolo_manifests(verified_only=True)
    return {"ok": True, "sample": meta, "stats": dataset_mgr.get_stats()}


@app.delete("/api/dataset/sample/{session_id}/{stem}")
def dataset_delete_sample(session_id: str, stem: str) -> Dict[str, Any]:
    ok = dataset_mgr.delete_sample(session_id, stem)
    if not ok:
        raise HTTPException(status_code=404, detail="Sample not found.")
    dataset_mgr.export_yolo_manifests(verified_only=True)
    return {"ok": True, "stats": dataset_mgr.get_stats()}


@app.post("/api/dataset/session-split")
def dataset_set_session_split(req: DatasetSessionSplitRequest) -> Dict[str, Any]:
    try:
        info = dataset_mgr.set_session_split(req.session_id, req.split)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found.")
    export = dataset_mgr.export_yolo_manifests(verified_only=True)
    return {"ok": True, "session": info, "export": export}


# ---------------- Steps 4 & 5: 12-Class YOLO Detection & Reconciliation ----------------
@app.post("/api/vision/detect-pieces")
async def vision_detect_pieces(req: VisionBootstrapRequest) -> Dict[str, Any]:
    frame = _decode_frame_or_camera(req.image_b64)
    if frame is None:
        raise HTTPException(status_code=400, detail="No camera frame available.")
    res = manager.cv_detect_pieces(frame)
    if res.get("ok"):
        await ws_hub.broadcast({"type": "state", "state": res["state"]})
    return res


@app.post("/api/vision/resolve-disagreement")
async def vision_resolve_disagreement(req: DisagreementResolveRequest) -> Dict[str, Any]:
    res = manager.cv_resolve_disagreement(req.action, fen=req.fen)
    if res.get("ok"):
        await ws_hub.broadcast({"type": "state", "state": res["state"]})
    return res


@app.get("/api/vision/memory-stats")
def vision_memory_stats() -> Dict[str, Any]:
    return {"ok": True, "piece_memory": manager.piece_memory.summary()}


@app.post("/api/vision/learn-memory")
async def vision_learn_memory(req: VisionBootstrapRequest) -> Dict[str, Any]:
    frame = _decode_frame_or_camera(req.image_b64)
    res = manager.cv_learn_piece_and_empty_memory(frame=frame)
    if res.get("ok"):
        await ws_hub.broadcast({"type": "state", "state": res["state"]})
    return res
