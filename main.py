import cv2
import time

from config import *

from pose.pose_detector import PoseDetector
from filters.kalman_filter import Kalman2D
from warp.tps_warp import warp_shirt
from lighting.lighting_correction import lighting_adjust
from rendering.overlay import overlay
from evaluation.fps_counter import FPSCounter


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
# Load garment
# -------------------------------
shirt = cv2.imread(SHIRT_PATH, cv2.IMREAD_UNCHANGED)

if shirt is None:
    print("ERROR: Shirt asset not found:", SHIRT_PATH)
    exit()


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


# -------------------------------
# Main Loop
# -------------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame capture failed")
        continue

    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))


    # -------------------------------
    # Pose detection
    # -------------------------------
    landmarks = pose.detect(frame)

    smooth_landmarks = []

    if landmarks:

        for i, pt in enumerate(landmarks):
            smooth_landmarks.append(filters[i].update(pt))


    # -------------------------------
    # Warp garment
    # -------------------------------
    warped_shirt = warp_shirt(frame, shirt, smooth_landmarks)


    # -------------------------------
    # Lighting correction
    # -------------------------------
    corrected = lighting_adjust(frame, warped_shirt)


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


# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()