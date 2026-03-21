"""
MediaPipe Image Segmenter (selfie model): person vs background confidence mask.
Clamps try-on alpha so floating shirt pixels don't appear outside the body silhouette.
"""
import os
import ssl
import urllib.request

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks.python import vision

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_MODEL_PATH = os.path.join(_SCRIPT_DIR, "..", "assets", "selfie_segmenter.tflite")


def _ensure_selfie_model(path=None):
    path = path or _DEFAULT_MODEL_PATH
    path = os.path.normpath(path)
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Downloading selfie_segmenter.tflite for person masking...")
        try:
            ssl_ctx = ssl.create_default_context()
            try:
                import certifi

                ssl_ctx.load_verify_locations(certifi.where())
            except ImportError:
                pass
            with urllib.request.urlopen(_MODEL_URL, context=ssl_ctx, timeout=120) as resp:
                with open(path, "wb") as f:
                    f.write(resp.read())
            print("Saved to", path)
        except Exception as e:
            print("Selfie segmenter download failed:", e)
            raise FileNotFoundError(
                f"Segmentation model not found at {path}. Download from {_MODEL_URL}"
            ) from e
    return path


class PersonSegmenter:
    def __init__(self, model_path=None):
        model_path = _ensure_selfie_model(model_path)
        BaseOptions = mp.tasks.BaseOptions
        ImageSegmenter = mp.tasks.vision.ImageSegmenter
        ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self._segmenter = ImageSegmenter.create_from_options(options)
        self._ts_ms = 0

    def person_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Float32 HxW in [0, 1]: confidence that pixel belongs to person (not background).
        """
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._ts_ms += int(1000.0 / 30)
        result = self._segmenter.segment_for_video(mp_image, self._ts_ms)
        if not result.confidence_masks:
            return np.ones((h, w), dtype=np.float32)
        m = np.array(result.confidence_masks[0].numpy_view(), dtype=np.float32).squeeze()
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(m, 0.0, 1.0)

    def close(self) -> None:
        self._segmenter.close()
