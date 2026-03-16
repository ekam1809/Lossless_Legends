"""
Pose detection using MediaPipe Tasks API (MediaPipe 0.10+).
Uses PoseLandmarker in VIDEO mode; outputs 33 body landmarks as (x, y) pixel coords.
"""
import os
import time
import urllib.request

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Default model: lite (fast, good for real-time). Download to project assets.
_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_MODEL_PATH = os.path.join(_SCRIPT_DIR, "..", "assets", "pose_landmarker_lite.task")


def _ensure_model(path=None):
    path = path or _DEFAULT_MODEL_PATH
    path = os.path.normpath(path)
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Downloading pose_landmarker_lite.task...")
        try:
            import ssl
            ssl_ctx = ssl.create_default_context()
            try:
                import certifi
                ssl_ctx.load_verify_locations(certifi.where())
            except ImportError:
                pass
            with urllib.request.urlopen(_MODEL_URL, context=ssl_ctx, timeout=60) as resp:
                with open(path, "wb") as f:
                    f.write(resp.read())
            print("Saved to", path)
        except Exception as e:
            print("Download failed:", e)
            print("Please download the model manually and save to:", path)
            print("URL:", _MODEL_URL)
            raise FileNotFoundError(
                f"Pose model not found at {path}. Download from {_MODEL_URL}"
            ) from e
    return path


class PoseDetector:
    def __init__(self, model_path=None):
        model_path = _ensure_model(model_path)
        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def detect(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # MediaPipe Image expects uint8 RGB
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._timestamp_ms += int(1000.0 / 30)  # assume ~30 fps for timestamp
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)

        landmarks = []
        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            for lm in result.pose_landmarks[0]:
                x = int((lm.x or 0) * w)
                y = int((lm.y or 0) * h)
                landmarks.append((x, y))

        return landmarks
