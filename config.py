CAMERA_ID = 0

# Single default garment (legacy)
SHIRT_PATH = "assets/garments/shirt.png"

# Multiple garments: directory to scan for PNGs; fallback if empty
GARMENTS_DIR = "assets/garments"
FALLBACK_GARMENT_PATH = "assets/garments/shirt.png"

# Index of garment to use at startup (0 = first in list)
GARMENT_INDEX = 0

FRAME_WIDTH = 960
FRAME_HEIGHT = 720

TARGET_FPS = 20

# Reduce dense sensor/fluorescent noise (slight FPS cost). Set False if you need max FPS.
DENOISE_FRAMES = True

# Warp: False = fast perspective (real-time), True = TPS with neck/collar morph (smoother, slow on CPU)
USE_TPS_WARP = False

# PyTorch GPU path for perspective warp + lighting + composite (CUDA or Apple MPS). Ignored when USE_TPS_WARP True.
USE_GPU_PIPELINE = True
# Device: "auto" (CUDA then MPS then CPU), or "cuda", "mps", "cpu"
GPU_DEVICE = "auto"

# 5-point homography from detected neck opening (alpha hole) → shoulders / neck / hips. Falls back to legacy 4-pt bbox.
USE_NECK_ALIGNED_WARP = True

# Extra garment torso side samples + matching body targets → 7-point (with neck) or 6-point (bbox) homography.
USE_EXTENDED_GARMENT_BODY_POINTS = True

# Zero garment alpha along upper-arm bones (pose-only; coarse occlusion cue).
USE_ARM_OCCLUSION = True
ARM_OCCLUSION_LINE_THICKNESS = 28
ARM_OCCLUSION_DILATE_ITER = 2

# --- Real-time “next level” polish ---
# MediaPipe selfie segmenter: remove try-on from background (downloads assets/selfie_segmenter.tflite once).
USE_PERSON_SEGMENTATION = True
PERSON_MASK_POWER = 0.92
PERSON_MASK_BLUR_SIGMA = 2.0

# Low-pass homography (reduces jitter). new_frame_weight: higher = snappier, lower = smoother.
USE_HOMOGRAPHY_SMOOTHING = True
HOMOGRAPHY_SMOOTH_NEW_WEIGHT = 0.28

# Gaussian blur on warped garment alpha (softer edges). 0 = off.
ALPHA_FEATHER_SIGMA = 1.15

# When TPS is used: neck point = shoulder midpoint shifted up by this fraction of shoulder width (collar morph)
NECK_UP_RATIO = 0.35

# In perspective warp: pull shoulder points up toward neck by this factor (0.2–0.4) to reduce collar gap
COLLAR_LIFT = 0.28

# Torso quad: extend hip points down by this fraction of shoulder width (0.1–0.2 typical)
TORSO_EXTEND = 0.12

# Scale the body quad outward from center (1.0 = exact fit; 1.1–1.2 helps coverage / less narrow overlay)
TORSO_SCALE = 1.14