"""Extra garment-space points for richer homography (torso side samples on alpha)."""
from __future__ import annotations

import numpy as np

from garment.content_bbox import content_bbox


def garment_torso_side_points(
    shirt_bgra: np.ndarray,
    alpha_thresh: int = 20,
    y_frac: float = 0.38,
    x_inset_frac: float = 0.045,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """
    Left / right sample on garment image (small x = wearer's right / rs in our warp convention).
    Returns ((x_left, y), (x_right, y)) in full image coords, or None if not reliably opaque.
    """
    if shirt_bgra.ndim < 3 or shirt_bgra.shape[2] < 4:
        return None
    alpha = shirt_bgra[:, :, 3]
    x0, y0, x1, y1 = content_bbox(shirt_bgra, alpha_thresh)
    bw, bh = x1 - x0, y1 - y0
    if bw < 30 or bh < 30:
        return None

    xl = int(x0 + x_inset_frac * bw)
    xr = int(x1 - x_inset_frac * bw)
    xl = max(x0, min(xl, x1 - 1))
    xr = max(x0, min(xr, x1 - 1))

    candidates = [int(y0 + y_frac * bh)]
    for extra in (0.05, 0.10, 0.15, 0.22, 0.30):
        candidates.append(int(y0 + extra * bh))
    for y in candidates:
        y = max(y0, min(y, y1 - 1))
        if alpha[y, xl] >= alpha_thresh and alpha[y, xr] >= alpha_thresh:
            return (float(xl), float(y)), (float(xr), float(y))
    return None
