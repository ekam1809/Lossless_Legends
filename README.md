# Lossless_Legends

Group project for CMPUT 414. WINTER 2026.

Real-time virtual try-on: pose (MediaPipe) → Kalman smoothing → warp (perspective or TPS) → perceptual lighting → overlay.

## Quick start

```bash
pip install -r requirements.txt
python main.py
```

- **N** to switch garment; **ESC** to quit.
- Garment images: place PNGs (with alpha) in `assets/garments/` (see [assets/garments/README.md](assets/garments/README.md)).
- In [config.py](config.py): `USE_TPS_WARP = False` (default) uses fast perspective warp for real-time; set `True` for TPS (smoother but slow on CPU).

## Docs

- [SCOPE.md](SCOPE.md) — Scope, limitations, pose-failure behavior.
- [REPORT_ALIGNMENT.md](REPORT_ALIGNMENT.md) — How the implementation aligns with the report/proposal; evaluation and user-study summary.
- [evaluation/README.md](evaluation/README.md) — FPS and SSIM evaluation; how to produce reference composites.
- [evaluation/USER_STUDY.md](evaluation/USER_STUDY.md) — User study protocol and ethics note.
