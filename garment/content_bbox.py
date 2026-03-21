"""Axis-aligned bounding box of non-transparent garment pixels."""
import numpy as np


def content_bbox(shirt, alpha_thresh: int = 20):
    """Returns (x_min, y_min, x_max, y_max). x_max/y_max are exclusive upper bounds."""
    if shirt.ndim < 3 or shirt.shape[2] < 4:
        h, w = shirt.shape[:2]
        return 0, 0, w, h
    alpha = shirt[:, :, 3]
    ys, xs = np.where(alpha > alpha_thresh)
    if ys.size == 0 or xs.size == 0:
        h, w = shirt.shape[:2]
        return 0, 0, w, h
    x_min, x_max = int(np.min(xs)), int(np.max(xs)) + 1
    y_min, y_max = int(np.min(ys)), int(np.max(ys)) + 1
    if x_max - x_min < 10 or y_max - y_min < 10:
        h, w = shirt.shape[:2]
        return 0, 0, w, h
    return x_min, y_min, x_max, y_max
