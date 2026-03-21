"""
Mask out the back collar (neck hole) in garment images so the interior
doesn't show as a flat cutout. The top-center region is made transparent.
"""
import numpy as np
import cv2


def _content_bbox(img, alpha_thresh=20):
    """Bounding box of non-transparent pixels (x_min, y_min, x_max, y_max)."""
    if img.ndim < 3 or img.shape[2] < 4:
        h, w = img.shape[:2]
        return 0, 0, w, h
    alpha = img[:, :, 3]
    ys, xs = np.where(alpha > alpha_thresh)
    if ys.size == 0 or xs.size == 0:
        h, w = img.shape[:2]
        return 0, 0, w, h
    x_min, x_max = int(np.min(xs)), int(np.max(xs)) + 1
    y_min, y_max = int(np.min(ys)), int(np.max(ys)) + 1
    if x_max - x_min < 10 or y_max - y_min < 10:
        h, w = img.shape[:2]
        return 0, 0, w, h
    return x_min, y_min, x_max, y_max


def _get_neck_exclusion_config():
    try:
        from config import (
            NECK_EXCLUSION,
            NECK_EXCLUSION_TOP_RATIO,
            NECK_EXCLUSION_WIDTH_RATIO,
        )
        if not NECK_EXCLUSION:
            return None
        return float(NECK_EXCLUSION_TOP_RATIO), float(NECK_EXCLUSION_WIDTH_RATIO)
    except ImportError:
        return 0.22, 0.35


def mask_neck_hole(img):
    """
    Set alpha to 0 in the top-center (neck hole) so the back collar / tag
    is excluded. Returns a copy of img with that region transparent.
    """
    if img is None or img.ndim < 3 or img.shape[2] < 4:
        return img
    cfg = _get_neck_exclusion_config()
    if cfg is None:
        return img
    top_ratio, width_ratio = cfg
    out = img.copy()
    x_min, y_min, x_max, y_max = _content_bbox(out)
    w = x_max - x_min
    h = y_max - y_min
    # Ellipse in top-center of content bbox
    cx = (x_min + x_max) // 2
    cy = y_min + int(h * top_ratio * 0.6)
    rx = int(w * width_ratio * 0.5)
    ry = int(h * top_ratio * 0.6)
    if rx < 2 or ry < 2:
        return out
    mask = np.zeros((out.shape[0], out.shape[1]), dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    out[:, :, 3] = np.where(mask > 0, 0, out[:, :, 3])
    return out
