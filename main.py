# Reduce TensorFlow/MediaPipe log noise (set before importing pose)
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import glob
import json
import numpy as np
import time

from config import *

from pose.pose_detector import PoseDetector
from filters.kalman_filter import Kalman2D
from warp.tps_warp import warp_shirt
from lighting.lighting_correction import lighting_adjust
from rendering.arm_occlusion import arm_occlusion_mask
from rendering.overlay import overlay
from rendering.realtime_post import apply_person_mask_to_garment, feather_alpha_channel
from evaluation.fps_counter import FPSCounter
from garment.neck_geometry import register_garment

gpu_tryon = None
try:
    _use_gpu = USE_GPU_PIPELINE
except NameError:
    _use_gpu = False
try:
    _use_tps = USE_TPS_WARP
except NameError:
    _use_tps = False

if _use_gpu:
    if _use_tps:
        print("USE_GPU_PIPELINE is ignored while USE_TPS_WARP is True (TPS is CPU-only).")
    else:
        try:
            from rendering.gpu_tryon import try_create_gpu_tryon

            try:
                _gpu_pref = GPU_DEVICE
            except NameError:
                _gpu_pref = "auto"
            gpu_tryon, _gpu_label = try_create_gpu_tryon(_gpu_pref)
            print("GPU try-on pipeline:", _gpu_label)
        except ImportError as exc:
            print("USE_GPU_PIPELINE: PyTorch not installed or failed to load:", exc)
            gpu_tryon = None

person_segmenter = None
try:
    _seg_on = USE_PERSON_SEGMENTATION
except NameError:
    _seg_on = False
if _seg_on:
    try:
        from pose.person_segmentation import PersonSegmenter

        person_segmenter = PersonSegmenter()
        print("Person segmentation: on (clamps try-on to silhouette)")
    except Exception as _seg_exc:
        print("Person segmentation: off (", _seg_exc, ")")

homography_smoother = None
try:
    _hsmooth = USE_HOMOGRAPHY_SMOOTHING
except NameError:
    _hsmooth = False
if _hsmooth:
    try:
        from filters.homography_smoother import HomographySmoother

        try:
            _hw = float(HOMOGRAPHY_SMOOTH_NEW_WEIGHT)
        except NameError:
            _hw = 0.28
        try:
            _snap = float(HOMOGRAPHY_SMOOTH_SNAP_RATIO)
        except NameError:
            _snap = 0.55
        homography_smoother = HomographySmoother(
            new_frame_weight=_hw, snap_frobenius_ratio=_snap
        )
        print("Homography temporal smoothing: on")
    except Exception:
        homography_smoother = None


# -------------------------------
# Camera auto-detection
# -------------------------------
def open_camera():

    for i in range(5):

        cap = cv2.VideoCapture(i)

        if cap.isOpened():

            ret, frame = cap.read()

            if ret:
                print(f"Camera opened on index {i}")
                return cap

        cap.release()

    return None


# -------------------------------
# Initialize pose detector
# -------------------------------
pose = PoseDetector()

filters = [Kalman2D() for _ in range(33)]


# -------------------------------
# Garment list and loading
# -------------------------------
def get_garment_paths():
    pattern = os.path.join(GARMENTS_DIR, "*.png")
    paths = sorted(glob.glob(pattern))
    if not paths:
        paths = [FALLBACK_GARMENT_PATH]
    return paths


def load_garment(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    register_garment(img)
    return img


garment_paths = get_garment_paths()
current_garment_index = GARMENT_INDEX % len(garment_paths)
shirt = load_garment(garment_paths[current_garment_index])

if shirt is None:
    print("ERROR: Garment not found:", garment_paths[current_garment_index])
    exit()

print("Garments loaded:", len(garment_paths), "(press N to switch)")
print(
    "Keys: N=next garment, S=save overlay, E=capture (person/cloth/preview + meta for offline refine), ESC=quit"
)

if gpu_tryon is not None:
    gpu_tryon.set_garment(shirt)


# -------------------------------
# Open camera
# -------------------------------
cap = open_camera()

if cap is None:
    print("ERROR: No working camera found.")
    exit()


# set resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# warmup camera
time.sleep(2)


# -------------------------------
# FPS counter
# -------------------------------
fps_counter = FPSCounter()

# Optional: reuse last valid pose for one frame when detection fails (reduces flicker)
last_valid_smooth_landmarks = None

# Frame capture for evaluation (press S to save)
eval_output_dir = "eval_output"
frame_save_counter = 0

# Capture for enhancement with IDM-VTON (press E): save person + cloth
enhance_capture_dir = "captures_for_enhancement"
enhance_capture_counter = 0


def _arm_occlusion_for_display(landmarks, height: int, width: int):
    try:
        if not USE_ARM_OCCLUSION:
            return None
    except NameError:
        return None
    try:
        t = ARM_OCCLUSION_LINE_THICKNESS
        d = ARM_OCCLUSION_DILATE_ITER
    except NameError:
        t, d = 28, 2
    return arm_occlusion_mask(landmarks, height, width, line_thickness=t, dilate_iter=d)


def _cpu_enhance_garment(garment_bgra: np.ndarray, person_mask: np.ndarray | None) -> np.ndarray:
    try:
        fe = float(ALPHA_FEATHER_SIGMA)
    except NameError:
        fe = 0.0
    g = feather_alpha_channel(garment_bgra, fe)
    try:
        use_seg = USE_PERSON_SEGMENTATION
        mpow = float(PERSON_MASK_POWER)
        mblur = float(PERSON_MASK_BLUR_SIGMA)
    except NameError:
        use_seg, mpow, mblur = False, 1.0, 0.0
    if use_seg and person_mask is not None:
        g = apply_person_mask_to_garment(g, person_mask, mask_power=mpow, mask_blur_sigma=mblur)
    return g


# -------------------------------
# Main Loop
# -------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame capture failed")
        continue

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    # Optional: reduce sensor/fluorescent noise (helps in low light or with noisy webcams)
    try:
        if DENOISE_FRAMES:
            frame = cv2.bilateralFilter(frame, 3, 30, 30)
    except NameError:
        pass

    # -------------------------------
    # Pose detection
    # -------------------------------
    landmarks = pose.detect(frame)

    smooth_landmarks = []

    if landmarks and len(landmarks) >= 25:
        for i, pt in enumerate(landmarks):
            smooth_landmarks.append(filters[i].update(pt))
        last_valid_smooth_landmarks = smooth_landmarks
    elif last_valid_smooth_landmarks is not None:
        # Reuse last valid pose for one frame to reduce flicker (see SCOPE.md)
        smooth_landmarks = last_valid_smooth_landmarks
        last_valid_smooth_landmarks = None

    # -------------------------------
    # Person mask (silhouette) for live composite
    # -------------------------------
    person_mask = None
    if person_segmenter is not None:
        try:
            person_mask = person_segmenter.person_mask(frame)
        except Exception:
            person_mask = None

    # -------------------------------
    # Warp + lighting + composite (GPU path or CPU)
    # -------------------------------
    if gpu_tryon is not None:
        output = gpu_tryon.process_frame(
            frame,
            smooth_landmarks,
            person_mask=person_mask,
            homography_smoother=homography_smoother,
        )
        if output is None:
            output = frame.copy()
    else:
        warped_shirt = warp_shirt(
            frame, shirt, smooth_landmarks, homography_smoother=homography_smoother
        )

        if warped_shirt is frame:
            output = frame.copy()
        else:
            corrected = lighting_adjust(frame, warped_shirt, smooth_landmarks)
            corrected = _cpu_enhance_garment(corrected, person_mask)
            fh, fw = frame.shape[:2]
            omask = _arm_occlusion_for_display(smooth_landmarks, fh, fw)
            output = overlay(frame, corrected, arm_occlusion_mask=omask)


    # -------------------------------
    # FPS display
    # -------------------------------
    fps = fps_counter.update()

    cv2.putText(
        output,
        f"FPS: {fps}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )


    # -------------------------------
    # Show window
    # -------------------------------
    cv2.imshow("Virtual Try-On", output)

    key = cv2.waitKey(1)

    if key == 27:  # ESC key
        break
    if key == ord("n") or key == ord("N"):
        current_garment_index = (current_garment_index + 1) % len(garment_paths)
        shirt = load_garment(garment_paths[current_garment_index])
        if shirt is not None:
            print("Switched to garment:", garment_paths[current_garment_index])
            if gpu_tryon is not None:
                gpu_tryon.set_garment(shirt)
            if homography_smoother is not None:
                homography_smoother.reset()
    if key == ord("s") or key == ord("S"):
        os.makedirs(eval_output_dir, exist_ok=True)
        frame_save_counter += 1
        path = os.path.join(eval_output_dir, f"frame_{frame_save_counter:03d}.png")
        cv2.imwrite(path, output)
        print("Saved", path)
    if key == ord("e") or key == ord("E"):
        os.makedirs(enhance_capture_dir, exist_ok=True)
        enhance_capture_counter += 1
        sub = os.path.join(enhance_capture_dir, f"capture_{enhance_capture_counter:03d}")
        os.makedirs(sub, exist_ok=True)
        person_path = os.path.join(sub, "person.png")
        cloth_path = os.path.join(sub, "cloth.png")
        cv2.imwrite(person_path, frame)
        # Premultiply alpha onto black so transparent regions stay black in cloth.png
        if shirt.shape[2] == 4:
            alpha = shirt[:, :, 3:4] / 255.0
            cloth_bgr = shirt[:, :, :3]
            cloth_out = (alpha * cloth_bgr).astype(np.uint8)
        else:
            cloth_out = shirt
        cv2.imwrite(cloth_path, cloth_out)
        preview_path = os.path.join(sub, "preview_live.png")
        cv2.imwrite(preview_path, output)
        meta_path = os.path.join(sub, "meta.json")
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "person": "person.png",
                    "cloth": "cloth.png",
                    "preview_live": "preview_live.png",
                    "garment_path": garment_paths[current_garment_index],
                    "frame_width": FRAME_WIDTH,
                    "frame_height": FRAME_HEIGHT,
                    "refine_hint": "python3 scripts/refine_capture.py "
                    + sub.replace("\\", "/")
                    + "  # set REFINE_CMD for IDM-VTON-class models",
                },
                mf,
                indent=2,
            )
        print("Capture:", sub, "| refine: python3 scripts/refine_capture.py", sub)


# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()
if person_segmenter is not None:
    try:
        person_segmenter.close()
    except Exception:
        pass