import cv2
import numpy as np


LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24


def warp_shirt(frame, shirt, landmarks):

    if len(landmarks) < 25:
        return frame

    ls = landmarks[LEFT_SHOULDER]
    rs = landmarks[RIGHT_SHOULDER]
    lh = landmarks[LEFT_HIP]
    rh = landmarks[RIGHT_HIP]

    pts_dst = np.array([
        ls,
        rs,
        rh,
        lh
    ], dtype=np.float32)

    h, w = shirt.shape[:2]

    pts_src = np.array([
        [0,0],
        [w,0],
        [w,h],
        [0,h]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(pts_src, pts_dst)

    warped = cv2.warpPerspective(
        shirt,
        M,
        (frame.shape[1], frame.shape[0]),
        borderMode=cv2.BORDER_TRANSPARENT
    )

    return warped