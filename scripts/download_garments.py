"""
download_garments.py
====================
Downloads garment images from the VITON-HD Zalando Kaggle dataset and
prepares them for the virtual try-on pipeline.

Dataset: https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset
  (VITON-HD Zalando — high-resolution virtual try-on)
  - Uses cloth/ (clean garment images) + cloth-mask/ (binary alpha masks)
  - No background removal needed — masks are already provided
  - Images are 1024x768, resized to --height (default 512)

Requires ~/.kaggle/kaggle.json with your API key.
Get it from: https://www.kaggle.com/settings -> API -> Create New Token

Usage:
    python3 scripts/download_garments.py --max 100

Optional args:
    --split    train or test (default: train)
    --max      max number of garments (default: 100)
    --height   resize target height in px (default: 512)
"""
import argparse
import importlib.util
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "assets", "garments")
os.makedirs(OUT_DIR, exist_ok=True)

DATASET_SLUG = "marquis03/high-resolution-viton-zalando-dataset"


def _has_pkg(name):
    return importlib.util.find_spec(name) is not None


def apply_mask_and_resize(cloth_path, mask_path, out_path, target_height):
    """
    Combine cloth image + binary mask into an RGBA PNG.
    The mask white=garment, black=background.
    """
    from PIL import Image
    import numpy as np

    cloth = Image.open(cloth_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")

    # Make sure mask matches cloth size
    if mask.size != cloth.size:
        mask = mask.resize(cloth.size, Image.LANCZOS)

    rgba = cloth.convert("RGBA")
    rgba.putalpha(mask)

    # Resize to target height preserving aspect ratio
    w, h = rgba.size
    new_w = int(w * target_height / h)
    rgba = rgba.resize((new_w, target_height), Image.LANCZOS)

    rgba.save(out_path, "PNG")
    return True


def download(split, max_images, target_height):
    try:
        import kaggle
    except ImportError:
        print("Kaggle package not installed. Run: pip install kaggle")
        sys.exit(1)

    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.isfile(kaggle_json):
        print("Kaggle credentials not found at ~/.kaggle/kaggle.json")
        print("Get yours: https://www.kaggle.com/settings -> API -> Create New Token")
        sys.exit(1)

    print(f"Downloading VITON-HD ({DATASET_SLUG}) — this may take a while (~3GB)...")
    with tempfile.TemporaryDirectory() as tmp:
        kaggle.api.dataset_download_files(DATASET_SLUG, path=tmp, unzip=True, quiet=False)

        # Find cloth/ and cloth-mask/ under the chosen split
        cloth_dir = None
        mask_dir = None
        for root, dirs, _ in os.walk(tmp):
            for d in dirs:
                full = os.path.join(root, d)
                rel = os.path.relpath(full, tmp)
                if split in rel and d == "cloth":
                    cloth_dir = full
                if split in rel and d == "cloth-mask":
                    mask_dir = full

        # Fallback: search without split filter
        if cloth_dir is None:
            for root, dirs, _ in os.walk(tmp):
                for d in dirs:
                    if d == "cloth":
                        cloth_dir = os.path.join(root, d)
                    if d == "cloth-mask":
                        mask_dir = os.path.join(root, d)

        if cloth_dir is None:
            print("Could not find cloth/ folder in download.")
            print("Dataset contents:", os.listdir(tmp))
            sys.exit(1)

        if mask_dir is None:
            print("Warning: cloth-mask/ not found — using white alpha (no mask).")

        cloth_files = sorted(
            f for f in os.listdir(cloth_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )[:max_images]

        print(f"Found {len(cloth_files)} garments in {cloth_dir}")
        kept = 0
        for name in cloth_files:
            cloth_path = os.path.join(cloth_dir, name)
            stem = os.path.splitext(name)[0]
            mask_path = None
            if mask_dir:
                for ext in (".jpg", ".png", ".jpeg"):
                    candidate = os.path.join(mask_dir, stem + ext)
                    if os.path.isfile(candidate):
                        mask_path = candidate
                        break

            out_path = os.path.join(OUT_DIR, f"hrviton_{stem}.png")

            if mask_path:
                ok = apply_mask_and_resize(cloth_path, mask_path, out_path, target_height)
            else:
                # No mask: just resize and save as RGBA with full opacity
                from PIL import Image
                img = Image.open(cloth_path).convert("RGBA")
                w, h = img.size
                new_w = int(w * target_height / h)
                img = img.resize((new_w, target_height), Image.LANCZOS)
                img.save(out_path, "PNG")
                ok = True

            if ok:
                kept += 1
                print(f"  [{kept}/{len(cloth_files)}] {stem}")

    print(f"\nDone. {kept} garments saved to {OUT_DIR}")
    if kept == 0:
        print("\nNo garments found — dataset folder structure may differ.")
        print("Dump of extracted contents:")
        for root, dirs, files in os.walk(tmp):
            level = root.replace(tmp, "").count(os.sep)
            if level <= 3:
                indent = "  " * level
                print(f"{indent}{os.path.basename(root)}/")
                if level == 3:
                    for f in files[:5]:
                        print(f"{indent}  {f}")
    print("Run python3 main.py and press N to cycle through them.")


def main():
    parser = argparse.ArgumentParser(
        description="Download HR-VITON garments from Kaggle.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "test"],
        help="Dataset split to use (default: train)",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=100,
        help="Maximum number of garments to download (default: 100)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Resize garments to this height in pixels (default: 512)",
    )
    args = parser.parse_args()

    if not _has_pkg("PIL"):
        print("Pillow not installed. Run: pip install Pillow")
        sys.exit(1)

    download(args.split, args.max, args.height)


if __name__ == "__main__":
    main()
