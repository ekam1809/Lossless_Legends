"""
Detect a scooped / U-shaped neck opening from garment alpha (transparent hole).
Computed once per garment image and cached by array id() for real-time warp.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from garment.content_bbox import content_bbox


@dataclass
class NeckOpeningModel:
    ok: bool
    # Image-space (full garment) coordinates: opening endpoints + deepest point of U
    left_xy: tuple[float, float] = (0.0, 0.0)
    right_xy: tuple[float, float] = (0.0, 0.0)
    notch_xy: tuple[float, float] = (0.0, 0.0)


_NECK_CACHE: dict[int, NeckOpeningModel] = {}


def clear_neck_cache() -> None:
    _NECK_CACHE.clear()


def register_garment(shirt_bgra: np.ndarray) -> NeckOpeningModel:
    """Compute (or refresh) neck model for this buffer; call after load_garment."""
    model = compute_neck_opening_model(shirt_bgra)
    _NECK_CACHE[id(shirt_bgra)] = model
    return model


def get_neck_model(shirt_bgra: np.ndarray) -> NeckOpeningModel:
    i = id(shirt_bgra)
    if i not in _NECK_CACHE:
        _NECK_CACHE[i] = compute_neck_opening_model(shirt_bgra)
    return _NECK_CACHE[i]


def compute_neck_opening_model(shirt_bgra: np.ndarray, alpha_thresh: int = 20) -> NeckOpeningModel:
    if shirt_bgra.ndim < 3 or shirt_bgra.shape[2] < 4:
        return NeckOpeningModel(ok=False)

    alpha = shirt_bgra[:, :, 3]
    x0, y0, x1, y1 = content_bbox(shirt_bgra, alpha_thresh)
    bw, bh = x1 - x0, y1 - y0
    if bw < 20 or bh < 20:
        return NeckOpeningModel(ok=False)

    roi = alpha[y0:y1, x0:x1]
    hole = (roi < alpha_thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    opaque_area = int((roi > alpha_thresh).sum())
    min_hole_area = max(200, int(0.004 * max(opaque_area, 1)))

    best = None
    best_area = 0
    cx_mid = 0.5 * bw

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_hole_area:
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        # Opening should sit in upper half of garment and near horizontal center
        if cy > 0.58 * bh:
            continue
        if abs(cx - cx_mid) > 0.42 * bw:
            continue
        if area > best_area:
            best_area = area
            best = cnt

    if best is None:
        return NeckOpeningModel(ok=False)

    cnt = best.reshape(-1, 2)
    xs = cnt[:, 0].astype(np.float32)
    ys = cnt[:, 1].astype(np.float32)
    ymin_c, ymax_c = float(ys.min()), float(ys.max())
    vspan = ymax_c - ymin_c
    # Ignore tiny holes (e.g. dataset collar anti-alias); real scoops are deep relative to garment height
    if vspan < max(28.0, 0.055 * bh):
        return NeckOpeningModel(ok=False)
    span = max(vspan, 1.0)

    band = ymin_c + 0.14 * span
    top_mask = ys <= band
    if top_mask.sum() < 2:
        band = ymin_c + 0.28 * span
        top_mask = ys <= band
    if top_mask.sum() < 2:
        return NeckOpeningModel(ok=False)

    idx_top = np.where(top_mask)[0]
    li = idx_top[int(np.argmin(xs[top_mask]))]
    ri = idx_top[int(np.argmax(xs[top_mask]))]
    # Deepest point of the U near horizontal center (avoids shoulder corners)
    xspan = float(xs.max() - xs.min())
    xc = 0.5 * (float(xs.min()) + float(xs.max()))
    mid_mask = np.abs(xs - xc) <= max(0.22 * xspan, 8.0)
    if mid_mask.sum() < 1:
        mid_mask = np.ones_like(xs, dtype=bool)
    idx_mid = np.where(mid_mask)[0]
    ni = int(idx_mid[int(np.argmax(ys[mid_mask]))])

    lx, ly = float(xs[li] + x0), float(ys[li] + y0)
    rx, ry = float(xs[ri] + x0), float(ys[ri] + y0)
    nx, ny = float(xs[ni] + x0), float(ys[ni] + y0)

    if abs(rx - lx) < 0.08 * bw:
        return NeckOpeningModel(ok=False)

    # Real scoops drop well below the shoulder line; tiny collar gaps (e.g. dataset PNGs) fail here
    top_y = min(ly, ry)
    scoop_depth = ny - top_y
    if scoop_depth < max(22.0, 0.034 * bh):
        return NeckOpeningModel(ok=False)

    return NeckOpeningModel(ok=True, left_xy=(lx, ly), right_xy=(rx, ry), notch_xy=(nx, ny))
