"""
Arm-aware occlusion: reduce garment alpha along upper-arm bones so cloth doesn't paint over arms.
Uses pose only (no segmentation model).
"""
from __future__ import annotations

import cv2
import numpy as np

# MediaPipe pose indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16


def arm_occlusion_mask(
    landmarks: list,
    height: int,
    width: int,
    line_thickness: int = 28,
    dilate_iter: int = 2,
) -> np.ndarray:
    """
    Float32 HxW mask in [0, 1]: 1 = suppress garment (arm region), 0 = keep.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    if landmarks is None or len(landmarks) <= RIGHT_WRIST:
        return np.zeros((height, width), dtype=np.float32)

    def seg(a: int, b: int) -> None:
        p1 = landmarks[a]
        p2 = landmarks[b]
        if p1 is None or p2 is None:
            return
        x1, y1 = int(p1[0]), int(p1[1])
        x2, y2 = int(p2[0]), int(p2[1])
        cv2.line(mask, (x1, y1), (x2, y2), 255, line_thickness)

    seg(LEFT_SHOULDER, LEFT_ELBOW)
    seg(LEFT_ELBOW, LEFT_WRIST)
    seg(RIGHT_SHOULDER, RIGHT_ELBOW)
    seg(RIGHT_ELBOW, RIGHT_WRIST)

    if dilate_iter > 0:
        k = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, k, iterations=dilate_iter)
    return (mask.astype(np.float32) / 255.0).clip(0.0, 1.0)
