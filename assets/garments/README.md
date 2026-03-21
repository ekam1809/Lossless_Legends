# Garment assets

Garment images in this folder are used by the virtual try-on pipeline. They are produced from the **VITON-HD** (high-resolution virtual try-on Zalando) Kaggle dataset.

- **Dataset:** [VITON-HD on Kaggle](https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset)
- **Format:** PNG with alpha channel (4 channels). The pipeline uses the alpha channel for blending.
- **Manual neck scoops:** For a wide U-shaped opening, use **real transparency** (alpha 0) in the hole so the detector can align that opening to the wearer’s shoulders and neck. Opaque black does not count as a hole.
- **Content:** Upper-body garments at 1024×768 (resized when downloaded). Each file is cloth + binary mask combined.

## (Re)download garments

From the project root:

```bash
python3 scripts/download_garments.py --max 100
```

Options: `--split train|test`, `--max N`, `--height 512`. Requires `~/.kaggle/kaggle.json` (see [Kaggle API](https://github.com/Kaggle/kaggle-api#api-credentials)).

The app loads all `.png` files from this directory. During a try-on session, press **N** to cycle through garments.
