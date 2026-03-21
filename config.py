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
USE_GPU_PIPELINE = False
# Device: "auto" (CUDA then MPS then CPU), or "cuda", "mps", "cpu"
GPU_DEVICE = "auto"

# When TPS is used: neck point = shoulder midpoint shifted up by this fraction of shoulder width (collar morph)
NECK_UP_RATIO = 0.35

# In perspective warp: pull shoulder points up toward neck by this factor (0.2–0.4) to reduce collar gap
COLLAR_LIFT = 0.28

# Torso quad: extend hip points down by this fraction of shoulder width (0.1–0.2 typical)
TORSO_EXTEND = 0.12

# Scale the body quad outward from center (1.0 = exact fit; 1.1–1.2 helps coverage / less narrow overlay)
TORSO_SCALE = 1.14

# Mask out back collar (neck hole) so interior/tag is transparent. Set False to keep original garment.
NECK_EXCLUSION = True
# Neck exclusion ellipse: top fraction of content height, half-width as fraction of content width (0.2–0.4)
NECK_EXCLUSION_TOP_RATIO = 0.22
NECK_EXCLUSION_WIDTH_RATIO = 0.35