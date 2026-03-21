# Enhancement with IDM-VTON

The live try-on uses a fast warp so you get real-time AR. For **higher-quality, diffusion-based try-on** on a specific pose, you can capture that frame and run [IDM-VTON](https://github.com/yisol/IDM-VTON) on it.

## 1. Capture from the live app

1. Run the live try-on (`python main.py`).
2. Pose in front of the camera and pick the garment (N to switch).
3. Press **E** to capture for enhancement.

This saves to `captures_for_enhancement/capture_XXX/`:

- **person.png** – raw camera frame (you in current pose)
- **cloth.png** – current garment image

No overlay is applied to these files; they are the inputs you’ll pass to IDM-VTON.

## 2. Run IDM-VTON on a capture

IDM-VTON expects a person image and a cloth image. You can use either their **Gradio demo** (easiest) or their **batch inference** with a test set.

### Option A – Gradio demo (recommended)

1. Clone and set up IDM-VTON (see their repo for conda env and checkpoints):
   ```bash
   git clone https://github.com/yisol/IDM-VTON.git
   cd IDM-VTON
   conda env create -f environment.yaml
   conda activate idm
   ```
2. Download their checkpoints (human parsing, DensePose, etc.) and place under `ckpt/`.
3. Start the demo:
   ```bash
   python gradio_demo/app.py
   ```
4. In the Gradio UI, upload:
   - **Person image:** `captures_for_enhancement/capture_001/person.png`
   - **Cloth image:** `captures_for_enhancement/capture_001/cloth.png`
5. Run the model; the result is the high-quality try-on for that single frame.

### Option B – Batch inference (VITON-HD style)

To use their script `inference.py`, you need a test directory with `image/`, `cloth/`, and a JSON that lists (person, cloth) pairs. You can:

- Copy one capture into that structure, e.g.:
  - `IDM_VTON/test/image/0.png` ← `person.png`
  - `IDM_VTON/test/cloth/0.png` ← `cloth.png`
- Add an entry for `0` in their `vitonhd_test_tagged.json` (see their repo for the exact format).
- Run:
  ```bash
  accelerate launch inference.py --data_dir /path/to/IDM_VTON/test ...
  ```

## Summary

| Step | What you do |
|------|-------------|
| Live AR | Run `main.py`, use N/S/E as needed |
| Capture | Press **E** → saves `person.png` + `cloth.png` in `captures_for_enhancement/capture_XXX/` |
| Enhance | Open IDM-VTON Gradio (or batch), use that person + cloth as inputs |

This keeps the app real-time while still letting you get IDM-VTON-quality results for chosen poses.
