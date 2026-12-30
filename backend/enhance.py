"""Stage 1 of the vision pipeline: make every camera frame look the same to the model.

Real rooms have colour casts, dim light, glare and sensor noise. Enhancement normalises each frame
(gray-world white balance -> adaptive gamma -> CLAHE on luminance -> highlight roll-off -> optional
denoise -> unsharp mask) so the recognizer sees a consistent image whatever the lighting is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import cv2
import numpy as np


@dataclass
class EnhanceResult:
    image: np.ndarray
    metrics: Dict[str, float] = field(default_factory=dict)
    blocked: bool = False


def gray_world(img: np.ndarray, limit: float = 1.35) -> np.ndarray:
    """Scale channels so their means match (removes warm/cool lighting casts)."""
    means = img.reshape(-1, 3).mean(axis=0) + 1e-6
    gains = np.clip(means.mean() / means, 1.0 / limit, limit)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def adaptive_gamma(img: np.ndarray, target: float = 122.0) -> tuple[np.ndarray, float]:
    """Pick a gamma that moves the mean luminance toward ``target`` (brightens dark rooms)."""
    mean = float(np.clip(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean(), 8.0, 247.0))
    gamma = float(np.clip(np.log(target / 255.0) / np.log(mean / 255.0), 0.55, 1.9))
    if abs(gamma - 1.0) < 0.04:
        return img, 1.0
    lut = (np.linspace(0.0, 1.0, 256) ** gamma * 255.0).astype(np.uint8)
    return cv2.LUT(img, lut), gamma


def clahe_luminance(img: np.ndarray, clip: float = 2.2, grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def rolloff_highlights(img: np.ndarray, knee: int = 232) -> tuple[np.ndarray, float]:
    """Soft-compress specular glare so glossy wood doesn't read as a piece edge."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    glare_mask = (hsv[..., 2] >= 245) & (hsv[..., 1] < 40)
    ratio = float(glare_mask.mean())
    if ratio < 0.002:
        return img, ratio
    v = hsv[..., 2].astype(np.float32)
    over = np.maximum(v - knee, 0.0)
    hsv[..., 2] = np.clip(v - over * 0.7, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), ratio


def estimate_noise(gray: np.ndarray) -> float:
    """Robust sensor-noise estimate (MAD of the Laplacian)."""
    small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA) if gray.shape[1] > 400 else gray
    lap = cv2.Laplacian(small, cv2.CV_32F)
    return float(np.median(np.abs(lap - np.median(lap))) * 1.4826)


def unsharp(img: np.ndarray, amount: float = 0.55, sigma: float = 1.3) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def enhance_frame(frame: np.ndarray, *, sharpen: float = 0.55, target_luma: float = 122.0) -> EnhanceResult:
    """Run the full enhancement chain; also reports quality metrics for the UI."""
    gray0 = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean0, std0 = float(gray0.mean()), float(gray0.std())
    if mean0 < 10.0 or std0 < 4.0:
        return EnhanceResult(frame.copy(), {"mean_luma": round(mean0, 1), "contrast": round(std0, 1)}, blocked=True)

    img = gray_world(frame)
    img, gamma = adaptive_gamma(img, target_luma)
    img = clahe_luminance(img)
    img, glare = rolloff_highlights(img)
    noise = estimate_noise(gray0)
    if noise > 3.2:
        img = cv2.bilateralFilter(img, 5, 28, 5)
    if sharpen > 0:
        img = unsharp(img, sharpen)

    sharpness = float(cv2.Laplacian(cv2.resize(gray0, (640, 360)), cv2.CV_64F).var())
    return EnhanceResult(
        img,
        {
            "mean_luma": round(mean0, 1),
            "contrast": round(std0, 1),
            "gamma": round(gamma, 2),
            "glare_ratio": round(glare, 4),
            "noise": round(noise, 2),
            "sharpness": round(sharpness, 1),
        },
    )
