"""
Offline evaluation on VITON-HD dataset pairs.

Runs the virtual try-on pipeline on (person image, cloth) pairs and computes
SSIM between the pipeline output and the person image (ground truth).

Requires the VITON-HD dataset to be extracted locally. Download from:
  https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset
Then extract the zip so you have:
  <dataset_root>/train/image/
  <dataset_root>/train/cloth/
  <dataset_root>/train/cloth-mask/
  (and optionally test/)

Usage:
  python3 evaluation/run_vitonhd_eval.py /path/to/vitonhd_extracted --split train --max 50
  python3 evaluation/run_vitonhd_eval.py /path/to/vitonhd_extracted --roi  # SSIM on center ROI only
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

# Project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import FRAME_HEIGHT, FRAME_WIDTH
from pose.pose_detector import PoseDetector
from filters.kalman_filter import Kalman2D
from warp.tps_warp import warp_shirt
from lighting.lighting_correction import lighting_adjust
from rendering.overlay import overlay


def cloth_from_pair(cloth_path, mask_path, target_height=512):
    """Load cloth + mask, return RGBA numpy (BGR + alpha) for pipeline."""
    cloth = np.array(Image.open(cloth_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))
    if mask.shape[:2] != cloth.shape[:2]:
        mask = np.array(
            Image.fromarray(mask).resize((cloth.shape[1], cloth.shape[0]), Image.LANCZOS)
        )
    h, w = cloth.shape[:2]
    new_w = int(w * target_height / h)
    cloth = np.array(
        Image.fromarray(cloth).resize((new_w, target_height), Image.LANCZOS)
    )
    mask = np.array(
        Image.fromarray(mask).resize((new_w, target_height), Image.LANCZOS)
    )
    # BGR + alpha for OpenCV pipeline
    bgra = np.zeros((cloth.shape[0], cloth.shape[1], 4), dtype=np.uint8)
    bgra[:, :, :3] = cv2.cvtColor(cloth, cv2.COLOR_RGB2BGR)
    bgra[:, :, 3] = mask
    return bgra


def find_pairs(image_dir, cloth_dir, mask_dir, max_pairs):
    """Yield (person_path, cloth_path, mask_path) with aligned filenames."""
    if not os.path.isdir(image_dir):
        return
    exts = (".jpg", ".jpeg", ".png")
    images = sorted(
        f for f in os.listdir(image_dir)
        if f.lower().endswith(exts)
    )[:max_pairs]
    for name in images:
        stem = os.path.splitext(name)[0]
        cloth_path = None
        for ext in exts:
            c = os.path.join(cloth_dir, stem + ext)
            if os.path.isfile(c):
                cloth_path = c
                break
        if cloth_path is None:
            continue
        mask_path = None
        for ext in exts:
            m = os.path.join(mask_dir, stem + ext)
            if os.path.isfile(m):
                mask_path = m
                break
        if mask_path is None:
            continue
        yield os.path.join(image_dir, name), cloth_path, mask_path


def run_eval(dataset_root, split, max_pairs, roi_only, save_pairs_dir):
    image_dir = os.path.join(dataset_root, split, "image")
    cloth_dir = os.path.join(dataset_root, split, "cloth")
    mask_dir = os.path.join(dataset_root, split, "cloth-mask")

    for d in (image_dir, cloth_dir, mask_dir):
        if not os.path.isdir(d):
            print(f"Missing directory: {d}")
            print("Extract VITON-HD so that dataset_root contains train/image, train/cloth, train/cloth-mask")
            sys.exit(1)

    pose = PoseDetector()
    filters = [Kalman2D() for _ in range(33)]

    scores = []
    pairs = list(find_pairs(image_dir, cloth_dir, mask_dir, max_pairs))
    if not pairs:
        print("No pairs found (check image/cloth/cloth-mask filenames match)")
        sys.exit(1)

    print(f"Evaluating {len(pairs)} pairs (split={split})...")
    for i, (person_path, cloth_path, mask_path) in enumerate(pairs):
        frame = cv2.imread(person_path)
        if frame is None:
            continue
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        shirt = cloth_from_pair(cloth_path, mask_path)

        landmarks = pose.detect(frame)
        smooth_landmarks = []
        if landmarks and len(landmarks) >= 25:
            for j, pt in enumerate(landmarks):
                smooth_landmarks.append(filters[j].update(pt))

        warped = warp_shirt(frame, shirt, smooth_landmarks)
        if warped is frame:
            continue
        corrected = lighting_adjust(frame, warped, smooth_landmarks)
        output = overlay(frame, corrected)

        # Ground truth = person image (same size as output after resize)
        ref = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out_gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)

        if roi_only:
            h, w = ref.shape[:2]
            y0, y1 = int(h * 0.25), int(h * 0.75)
            x0, x1 = int(w * 0.25), int(w * 0.75)
            ref = ref[y0:y1, x0:x1]
            out_gray = out_gray[y0:y1, x0:x1]

        if ref.shape != out_gray.shape:
            out_gray = cv2.resize(out_gray, (ref.shape[1], ref.shape[0]))
        s = ssim(ref, out_gray, data_range=255)
        scores.append(s)

        if save_pairs_dir and i < 5:
            os.makedirs(save_pairs_dir, exist_ok=True)
            combined = np.hstack([frame, output])
            cv2.imwrite(
                os.path.join(save_pairs_dir, f"pair_{i:02d}_ref_vs_out.png"),
                combined,
            )

    if not scores:
        print("No valid pairs processed.")
        return
    scores = np.array(scores)
    print(f"\nSSIM (vs person image): mean={scores.mean():.4f} std={scores.std():.4f} min={scores.min():.4f} max={scores.max():.4f}")
    if save_pairs_dir:
        print(f"Sample side-by-sides saved to {save_pairs_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Run pipeline on VITON-HD pairs and compute SSIM vs ground truth.",
    )
    parser.add_argument(
        "dataset_root",
        help="Path to extracted VITON-HD root (contains train/image, train/cloth, train/cloth-mask)",
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "test"],
        help="Split to use (default: train)",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=100,
        help="Max pairs to evaluate (default: 100)",
    )
    parser.add_argument(
        "--roi",
        action="store_true",
        help="Restrict SSIM to center 50%% ROI",
    )
    parser.add_argument(
        "--save-pairs",
        metavar="DIR",
        default="",
        help="Save first 5 ref-vs-output side-by-sides to this directory",
    )
    args = parser.parse_args()

    run_eval(
        args.dataset_root,
        args.split,
        args.max,
        args.roi,
        args.save_pairs if args.save_pairs else None,
    )


if __name__ == "__main__":
    main()
