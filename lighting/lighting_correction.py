import numpy as np

# MediaPipe Pose landmark indices for face ROI (nose, left eye, right eye)
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5


def luminance(region):

    if region.size == 0:
        return 1

    B = region[:,:,0]
    G = region[:,:,1]
    R = region[:,:,2]

    return (0.299*R + 0.587*G + 0.114*B).mean()


def apply_gamma(img, gamma):

    gamma = max(0.5, min(gamma, 2.0))   # clamp gamma

    img = img.astype(float)/255.0
    img = np.power(img, gamma)
    img = (img*255).astype(np.uint8)

    return img


def face_roi_bounds(landmarks, frame_height, frame_width, padding_ratio=0.4):
    """
    Face ROI as (y_min, y_max, x_min, x_max) for numpy/tensor slicing.
    Uses fallback center-top window when landmarks are missing or degenerate.
    """
    h, w = frame_height, frame_width
    if landmarks is None or len(landmarks) <= max(NOSE, LEFT_EYE, RIGHT_EYE):
        return int(h * 0.1), int(h * 0.3), int(w * 0.4), int(w * 0.6)

    nose = landmarks[NOSE]
    left_eye = landmarks[LEFT_EYE]
    right_eye = landmarks[RIGHT_EYE]

    xs = [nose[0], left_eye[0], right_eye[0]]
    ys = [nose[1], left_eye[1], right_eye[1]]
    x_min = max(0, int(min(xs) - abs(left_eye[0] - right_eye[0]) * padding_ratio))
    x_max = min(w, int(max(xs) + abs(left_eye[0] - right_eye[0]) * padding_ratio))
    y_min = max(0, int(min(ys) - abs(left_eye[0] - right_eye[0]) * padding_ratio))
    y_max = min(h, int(max(ys) + abs(left_eye[0] - right_eye[0]) * padding_ratio))

    if x_max <= x_min or y_max <= y_min:
        return int(h * 0.1), int(h * 0.3), int(w * 0.4), int(w * 0.6)

    return y_min, y_max, x_min, x_max


def _face_roi_from_landmarks(frame, landmarks, padding_ratio=0.4):
    """Extract face region from pose landmarks (nose + eyes). Returns a 2D slice of frame."""
    h, w = frame.shape[:2]
    y_min, y_max, x_min, x_max = face_roi_bounds(landmarks, h, w, padding_ratio)
    return frame[y_min:y_max, x_min:x_max]


def lighting_adjust(frame, garment, landmarks=None):

    if garment is None:
        return garment

    # Copy so we never modify the caller's buffer (e.g. when warp returns frame)
    garment = np.copy(garment)

    face_region = _face_roi_from_landmarks(frame, landmarks)

    L_face = luminance(face_region)
    L_cloth = luminance(garment[:,:,:3])

    if L_cloth <= 1:
        return garment

    gamma = np.log(L_face + 1) / np.log(L_cloth + 1)

    garment[:,:,:3] = apply_gamma(garment[:,:,:3], gamma)

    return garment