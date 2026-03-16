# Evaluation

## VITON-HD offline evaluation

The script [run_vitonhd_eval.py](run_vitonhd_eval.py) runs the pipeline on **VITON-HD dataset pairs** (person image + cloth) and computes SSIM between the pipeline output and the person image (ground truth).

1. Download and extract the VITON-HD dataset from [Kaggle](https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset) so you have `<root>/train/image/`, `<root>/train/cloth/`, `<root>/train/cloth-mask/`.
2. Run:
   ```bash
   python evaluation/run_vitonhd_eval.py /path/to/vitonhd_extracted --split train --max 50
   ```
   Use `--roi` to restrict SSIM to the center region; `--save-pairs DIR` to save a few ref-vs-output side-by-sides.

## FPS

FPS is shown in the live try-on window and is computed in [fps_counter.py](fps_counter.py). For the report, record min/mean/max FPS over a 30–60 second run at 960×720 (CPU-only).

## SSIM (structural similarity)

The script [ssim_eval.py](ssim_eval.py) compares pipeline output frames to a **reference composite** and reports mean SSIM. During the live try-on, press **S** to save the current frame to `eval_output/`; then run `ssim_eval.py` on that folder with a reference image.

### How to produce the reference composite

The reference is a single image (or one per sequence) that represents “ground truth” for the try-on result, so that SSIM measures how close the pipeline output is to that reference.

**Option A – Manually composited:** For one frame, take the same camera frame and composite the garment onto the person in an image editor (e.g. GIMP, Photoshop), using the same pose. Save as `reference.png`. This gives a perceptual target for that pose.

**Option B – Same pipeline, single frame:** Run the pipeline, save one frame where the try-on looks correct (e.g. `frame_000.png`). Use that frame as the reference for other frames from the same run. SSIM then measures temporal consistency (how similar other frames are to this one).

**Option C – Fixed pose sequence:** Record a short video where the user holds a fixed pose; run the pipeline offline on that video and save all frames. Use the first (or middle) frame as the reference. Compare all other frames to it.

### How to run SSIM evaluation

1. Save pipeline output frames to a directory (e.g. `eval_output/`): during the live try-on, press **S** to save the current frame; or run the pipeline on a recorded video and write frames.
2. Place the reference image (e.g. `reference.png`) somewhere.
3. Run:
   ```bash
   python evaluation/ssim_eval.py eval_output/ path/to/reference.png
   ```
4. Optional: use `--roi` to restrict SSIM to the center 50% of the image (rough garment region):
   ```bash
   python evaluation/ssim_eval.py eval_output/ reference.png --roi
   ```

Output: number of frames compared, mean SSIM, min/max, and optionally per-frame scores.
