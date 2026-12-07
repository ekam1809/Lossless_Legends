> Copy of the CMPUT 414 (Winter 2026) team repository [harshman7/Lossless_Legends](https://github.com/harshman7/Lossless_Legends), kept with its full history.
> Team: [@harshman7](https://github.com/harshman7), [@avreet-14](https://github.com/avreet-14) and me ([@ekam1809](https://github.com/ekam1809)).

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
- **Neck-aligned warp:** With `USE_NECK_ALIGNED_WARP = True` (default), garments that have a **large transparent neck scoop** (like manually edited flat lays) get a **5-point homography**: opening left/right + deepest point of the U map to shoulders and neck; hem corners map to hips. Dataset shirts with only tiny alpha gaps keep the legacy **4-point** bbox warp.
- **GPU:** `USE_GPU_PIPELINE = True` by default runs warp, lighting, and composite on **CUDA** or **MPS** when PyTorch is installed; set `False` to force OpenCV/NumPy on CPU. Use `GPU_DEVICE = "auto"` (CUDA → MPS → CPU) or pin `cuda` / `mps`. Install PyTorch from [pytorch.org](https://pytorch.org) for a matching CUDA build. TPS mode (`USE_TPS_WARP = True`) always uses the CPU path.
- **Extended correspondences / occlusion:** `USE_EXTENDED_GARMENT_BODY_POINTS` adds torso side keypoints to the homography. `USE_ARM_OCCLUSION` thins garment alpha along upper-arm pose bones.
- **Live “next level” polish:** `USE_PERSON_SEGMENTATION` runs MediaPipe selfie segmentation (downloads `assets/selfie_segmenter.tflite` once) so the shirt doesn’t leak into the background. `USE_HOMOGRAPHY_SMOOTHING` + `HOMOGRAPHY_SMOOTH_NEW_WEIGHT` stabilize the warp. `ALPHA_FEATHER_SIGMA` softens garment edges. Tune `PERSON_MASK_BLUR_SIGMA` / `PERSON_MASK_POWER` if the silhouette cut is too hard or soft.
- **E** saves `preview_live.png` + `meta.json`; run `python3 scripts/refine_capture.py …` with `REFINE_CMD` or `--opencv` for offline refinement.

## Docs

- [SCOPE.md](SCOPE.md) — Scope, limitations, pose-failure behavior.
- [REPORT_ALIGNMENT.md](REPORT_ALIGNMENT.md) — How the implementation aligns with the report/proposal; evaluation and user-study summary.
- [evaluation/README.md](evaluation/README.md) — FPS and SSIM evaluation; how to produce reference composites.
- [evaluation/USER_STUDY.md](evaluation/USER_STUDY.md) — User study protocol and ethics note.
