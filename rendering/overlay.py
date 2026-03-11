import numpy as np


def overlay(frame, garment):

    if garment is None:
        return frame

    if garment.shape[2] < 4:
        return frame

    alpha = garment[:,:,3] / 255.0
    alpha = alpha[..., None]

    frame = frame.astype(float)
    garment_rgb = garment[:,:,:3].astype(float)

    result = frame*(1-alpha) + garment_rgb*alpha

    return result.astype(np.uint8)