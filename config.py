CAMERA_ID = 0

# Single default garment (legacy)
SHIRT_PATH = "assets/shirt.png"

# Multiple garments: directory to scan for PNGs; fallback if empty
GARMENTS_DIR = "assets/garments"
FALLBACK_GARMENT_PATH = "assets/shirt.png"

# Index of garment to use at startup (0 = first in list)
GARMENT_INDEX = 0

FRAME_WIDTH = 960
FRAME_HEIGHT = 720

TARGET_FPS = 20

# Warp: False = fast perspective (real-time), True = TPS (smoother but slow on CPU)
USE_TPS_WARP = False

# Torso quad: extend hip points down by this fraction of shoulder width (0.1–0.2 typical)
TORSO_EXTEND = 0.12

# Scale the body quad outward from center (1.0 = exact fit; 1.05–1.15 helps coverage)
TORSO_SCALE = 1.08