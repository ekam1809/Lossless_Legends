"""Real-time composite polish: feather alpha, apply person silhouette mask."""
from __future__ import annotations

import cv2
import numpy as np


def feather_alpha_channel(garment_bgra: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur on alpha only (keeps RGB). sigma<=0 skips."""
    if sigma <= 0 or garment_bgra.ndim < 3 or garment_bgra.shape[2] < 4:
        return garment_bgra
    k = int(max(3, round(sigma * 4)) | 1)
    out = garment_bgra.copy()
    a = out[:, :, 3].astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (k, k), sigmaX=sigma, sigmaY=sigma)
    out[:, :, 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
    return out


def apply_person_mask_to_garment(
    garment_bgra: np.ndarray,
    person_mask: np.ndarray | None,
    mask_power: float = 1.0,
    mask_blur_sigma: float = 0.0,
) -> np.ndarray:
    """Multiply garment alpha by (optionally blurred) person confidence mask."""
    if person_mask is None:
        return garment_bgra
    if garment_bgra.ndim < 3 or garment_bgra.shape[2] < 4:
        return garment_bgra
    h, w = garment_bgra.shape[:2]
    pm = person_mask.astype(np.float32)
    if pm.shape[:2] != (h, w):
        pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_LINEAR)
    if mask_blur_sigma > 0:
        kb = int(max(3, round(mask_blur_sigma * 4)) | 1)
        pm = cv2.GaussianBlur(pm, (kb, kb), sigmaX=mask_blur_sigma, sigmaY=mask_blur_sigma)
    pm = np.clip(pm, 0.0, 1.0)
    if mask_power != 1.0:
        pm = np.power(pm, float(mask_power))
    out = garment_bgra.copy()
    a = out[:, :, 3].astype(np.float32) / 255.0
    a = np.clip(a * pm, 0.0, 1.0)
    out[:, :, 3] = (a * 255.0).astype(np.uint8)
    return out
