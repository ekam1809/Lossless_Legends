# Report and proposal alignment

Use this document to update your written report/proposal so it matches the current implementation and evaluation.

---

## 1. Method section

### Warp

- **Implementation:** Thin-Plate Spline (TPS) warp is used (see [warp/tps_warp.py](warp/tps_warp.py)), implemented via `skimage.transform.ThinPlateSplineTransform`. The warp minimizes bending energy and maps four garment corners to body landmarks.
- **Control-point mapping:** See the table below.

### Face ROI for lighting

- **Implementation:** The face region for perceptual lighting is derived from **pose landmarks** (nose, left eye, right eye — MediaPipe indices 0, 2, 5). A bounding box around these points (with padding) is used to sample skin luminance. Fallback: if landmarks are unavailable, a fixed center-top rectangle is used. See [lighting/lighting_correction.py](lighting/lighting_correction.py).

### Gamma

- **Implementation:** Gamma correction uses \( \gamma = \ln(L_{\text{face}}+1) / \ln(L_{\text{cloth}}+1) \) with \( L+1 \) to avoid log(0). Gamma is **clamped to [0.5, 2.0]** for stability. See `apply_gamma` in [lighting/lighting_correction.py](lighting/lighting_correction.py).

---

## 2. Control-point table (TPS warp)

| Garment image corner | (row, col) on shirt | MediaPipe Pose landmark |
|----------------------|---------------------|--------------------------|
| Top-left             | (0, 0)              | Left shoulder (11)       |
| Top-right            | (0, W)              | Right shoulder (12)      |
| Bottom-right         | (H, W)              | Right hip (24)           |
| Bottom-left          | (H, 0)              | Left hip (23)            |

---

## 3. Scope and limitations

See [SCOPE.md](SCOPE.md). Summary for the report:

- Single user, frontal view, upper-body garment; face visible for lighting; CPU-only.
- Pose failure: if fewer than 25 landmarks, no garment is drawn; optionally the last valid pose is reused for one frame to reduce flicker.
- Lighting: gamma clamped; very dark/bright scenes may not match perfectly.

---

## 4. Evaluation

### FPS

- Measured in the live window ([evaluation/fps_counter.py](evaluation/fps_counter.py)). For the report: record min/mean/max over 30–60 s at 960×720, CPU-only.

### SSIM

- Script: [evaluation/ssim_eval.py](evaluation/ssim_eval.py). Compares output frames to a **reference composite**.
- **Reference:** See [evaluation/README.md](evaluation/README.md). Options: (A) manually composited frame, (B) one pipeline output frame as reference for consistency, (C) first/middle frame of a fixed-pose sequence.
- Command: `python evaluation/ssim_eval.py <output_dir> <reference.png>`; optional `--roi` for center (garment) region only.

### User study

- Baselines, protocol, and **ethics/consent** are defined in [evaluation/USER_STUDY.md](evaluation/USER_STUDY.md). Include the ethics note in the report (consent, privacy, anonymized data, course compliance).

---

## 5. Optional: comparison table (for report)

| Aspect        | VITON / CP-VTON–style | Our method                    |
|---------------|------------------------|-------------------------------|
| Real-time     | No (GPU, multi-stage)  | Yes (CPU)                     |
| Warp          | Learned / TPS in net   | Analytic TPS (skimage)        |
| Temporal      | Not emphasized         | Kalman smoothing              |
| Lighting      | Implicit in GAN        | Explicit perceptual (gamma)   |
| Hardware      | GPU                     | CPU-only                      |

---

## 6. Risks and future work (optional for report)

- **Risks:** TPS can be slower than perspective on very weak CPUs; pose loss can cause brief shirt dropout (mitigated by one-frame pose holdover).
- **Future work:** More control points or learned refinement; GPU acceleration; multiple garment categories; 3D body prior (e.g. DoubleFusion-style).
