import numpy as np


def overlay(frame, garment, arm_occlusion_mask=None):
    """
    arm_occlusion_mask: optional float HxW in [0,1], multiplies garment alpha (1 = hide cloth there).
    """
    if garment is None:
        return frame

    if garment.shape[2] < 4:
        return frame

    alpha = garment[:, :, 3].astype(np.float32) / 255.0
    if arm_occlusion_mask is not None:
        alpha = alpha * (1.0 - arm_occlusion_mask).clip(0.0, 1.0)
    alpha = alpha[..., None]

    frame = frame.astype(float)
    garment_rgb = garment[:, :, :3].astype(float)

    result = frame * (1 - alpha) + garment_rgb * alpha

    return result.astype(np.uint8)