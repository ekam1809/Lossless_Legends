# Reduce TensorFlow/MediaPipe log noise (set before importing pose)
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import glob
import numpy as np
import time

from config import *

from pose.pose_detector import PoseDetector
from filters.kalman_filter import Kalman2D
from warp.tps_warp import warp_shirt
from lighting.lighting_correction import lighting_adjust
from rendering.overlay import overlay
from evaluation.fps_counter import FPSCounter
from garment.neck_exclusion import mask_neck_hole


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
    try:
        if NECK_EXCLUSION:
            img = mask_neck_hole(img)
    except NameError:
        pass
    return img


garment_paths = get_garment_paths()
current_garment_index = GARMENT_INDEX % len(garment_paths)
shirt = load_garment(garment_paths[current_garment_index])

if shirt is None:
    print("ERROR: Garment not found:", garment_paths[current_garment_index])
    exit()

print("Garments loaded:", len(garment_paths), "(press N to switch)")
print("Keys: N=next garment, S=save overlay to eval_output/, E=capture for IDM-VTON enhancement, ESC=quit")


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
    # Warp garment
    # -------------------------------
    warped_shirt = warp_shirt(frame, shirt, smooth_landmarks)

    # When pose failed, warp returns frame; skip lighting/overlay to avoid corrupting the frame
    if warped_shirt is frame:
        output = frame.copy()
    else:
        # -------------------------------
        # Lighting correction
        # -------------------------------
        corrected = lighting_adjust(frame, warped_shirt, smooth_landmarks)

        # -------------------------------
        # Overlay garment
        # -------------------------------
        output = overlay(frame, corrected)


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
        # Save cloth with neck excluded: composite onto black so transparent (back collar) stays black
        if shirt.shape[2] == 4:
            alpha = shirt[:, :, 3:4] / 255.0
            cloth_bgr = shirt[:, :, :3]
            cloth_out = (alpha * cloth_bgr).astype(np.uint8)
        else:
            cloth_out = shirt
        cv2.imwrite(cloth_path, cloth_out)
        print("Capture for enhancement:", sub, "(person.png + cloth.png)")


# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()