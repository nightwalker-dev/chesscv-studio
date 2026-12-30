"""Pydantic schemas for ChessCV REST & WebSocket APIs."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class UserCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=32)
    avatar_color: str = Field(default="#7c6cf0", max_length=16)


class UserUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=32)
    avatar_color: Optional[str] = Field(default=None, max_length=16)


class UserOut(BaseModel):
    id: int
    name: str
    avatar_color: str
    created_at: str


class TimeControlConfig(BaseModel):
    preset: str = "rapid_10_0"
    minutes: float = Field(default=10.0, ge=0.0, le=180.0)
    increment: float = Field(default=0.0, ge=0.0, le=120.0)
    enabled: bool = True


class EngineSettings(BaseModel):
    skill_level: int = Field(default=5, ge=0, le=20)
    move_time: float = Field(default=0.5, ge=0.05, le=10.0)
    depth_cap: Optional[int] = Field(default=None, ge=1, le=30)
    human_like: bool = False
    target_elo: int = Field(default=1350, ge=1320, le=3190)


class NewGameRequest(BaseModel):
    user_id: Optional[int] = None
    color: Literal["white", "black", "random"] = "white"
    time_control: TimeControlConfig = Field(default_factory=TimeControlConfig)
    engine: EngineSettings = Field(default_factory=EngineSettings)


class CameraSelectRequest(BaseModel):
    source: str = "0"  # "0", "1", video file path, or "mock"


class CalibrationRequest(BaseModel):
    corners: List[List[float]] = Field(..., min_length=4, max_length=4)
    orientation: Literal["auto", "white_bottom", "white_right", "white_top", "white_left"] = "auto"
    camera_key: Optional[str] = None


class PromotionRequest(BaseModel):
    piece: Literal["q", "r", "b", "n"]


class ConfirmMoveRequest(BaseModel):
    uci: Optional[str] = None


class AutoCaptureRequest(BaseModel):
    enabled: bool


class VisionSnapRequest(BaseModel):
    corners: List[List[float]] = Field(..., min_length=4, max_length=4)
    image_b64: Optional[str] = None


class VisionCalibrateRequest(BaseModel):
    corners: List[List[float]] = Field(..., min_length=4, max_length=4)
    camera_key: Optional[str] = None


class VisionBootstrapRequest(BaseModel):
    image_b64: Optional[str] = None
    fen: Optional[str] = None


class VisionFrameRequest(BaseModel):
    image_b64: Optional[str] = None
    check_stillness: bool = False
    promotion: Optional[Literal["q", "r", "b", "n"]] = None
    trigger_infer: bool = True


class VisionSampleRequest(BaseModel):
    image_b64: Optional[str] = None
    session_id: Optional[str] = None
    note: Optional[str] = None


class LoopSettingsRequest(BaseModel):
    interval_sec: Optional[float] = Field(default=None, ge=1.0, le=60.0)
    still_required_sec: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    enabled: Optional[bool] = None


class LoopCheckNowRequest(BaseModel):
    image_b64: Optional[str] = None
    promotion: Optional[Literal["q", "r", "b", "n"]] = None


class DatasetCaptureRequest(BaseModel):
    session_id: str = Field(default="usb_session_1", min_length=1, max_length=64)
    split: Literal["train", "val", "test"] = "train"
    fen: str = Field(default="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    has_hand: bool = False
    lighting: str = "normal"
    note: str = ""
    image_b64: Optional[str] = None


class DatasetUpdateBoxesRequest(BaseModel):
    boxes: List[dict]
    verified: bool = True
    fen: Optional[str] = None
    has_hand: Optional[bool] = None


class DatasetSessionSplitRequest(BaseModel):
    session_id: str
    split: Literal["train", "val", "test"]


class DisagreementResolveRequest(BaseModel):
    action: Literal["keep_game", "accept_camera_fen", "sync_from_camera"]
    fen: Optional[str] = None




