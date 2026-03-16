"""
SSIM evaluation for virtual try-on output.

Compares pipeline output frames to a reference composite and reports
structural similarity (SSIM). See evaluation/README.md for how to produce
the reference composite.
"""
import argparse
import os
import sys

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

# Allow importing from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def compute_ssim_pair(img_a, img_b, data_range=255):
    """Compute SSIM between two grayscale images (same size)."""
    if img_a.shape != img_b.shape:
        return None
    return ssim(img_a, img_b, data_range=data_range)


def run_ssim_eval(output_dir, reference_path, roi_only=False):
    """
    Compare frames in output_dir to a single reference image.

    output_dir: directory containing frame_000.png, frame_001.png, ... (or any .png)
    reference_path: path to reference composite image (e.g. one manually composited frame)
    roi_only: if True, crop to center 50% (rough garment ROI) before SSIM
    """
    if not os.path.isfile(reference_path):
        print("Reference image not found:", reference_path)
        return

    ref = load_image(reference_path)
    if ref is None:
        print("Could not load reference image.")
        return

    paths = sorted(
        p for p in os.listdir(output_dir)
        if p.lower().endswith(".png") or p.lower().endswith(".jpg")
    )
    if not paths:
        print("No images found in", output_dir)
        return

    def maybe_roi(img):
        if not roi_only or img is None:
            return img
        h, w = img.shape[:2]
        y0, y1 = int(h * 0.25), int(h * 0.75)
        x0, x1 = int(w * 0.25), int(w * 0.75)
        return img[y0:y1, x0:x1]

    ref_roi = maybe_roi(ref)
    scores = []

    for name in paths:
        path = os.path.join(output_dir, name)
        out = load_image(path)
        if out is None:
            continue
        out_roi = maybe_roi(out)
        if ref_roi.shape != out_roi.shape:
            # Resize output ROI to match reference ROI
            out_roi = cv2.resize(out_roi, (ref_roi.shape[1], ref_roi.shape[0]))
        s = compute_ssim_pair(ref_roi, out_roi)
        if s is not None:
            scores.append((name, s))

    if not scores:
        print("No valid comparisons.")
        return

    mean_ssim = np.mean([s for _, s in scores])
    print("SSIM (structural similarity) vs reference:", reference_path)
    print("  Frames compared:", len(scores))
    print("  Mean SSIM:", round(mean_ssim, 4))
    print("  Min:", round(min(s for _, s in scores), 4), "Max:", round(max(s for _, s in scores), 4))
    if len(scores) <= 10:
        for name, s in scores:
            print("   ", name, round(s, 4))
    return mean_ssim


def main():
    parser = argparse.ArgumentParser(
        description="Compute SSIM between try-on output frames and a reference composite."
    )
    parser.add_argument(
        "output_dir",
        help="Directory containing output frames (e.g. from recorded run)",
    )
    parser.add_argument(
        "reference",
        help="Path to reference composite image (see evaluation/README.md)",
    )
    parser.add_argument(
        "--roi",
        action="store_true",
        help="Restrict SSIM to center 50%% region (garment ROI)",
    )
    args = parser.parse_args()
    run_ssim_eval(args.output_dir, args.reference, roi_only=args.roi)


if __name__ == "__main__":
    main()
