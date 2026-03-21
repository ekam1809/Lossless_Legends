#!/usr/bin/env python3
"""
Offline refinement hook for E-key captures (person.png + cloth.png).

IDM-VTON / diffusion class models are not bundled here. Use either:

  1) External command (recommended for IDM-VTON, CatVTON, etc.):

       export REFINE_CMD="python /path/to/your/infer.py"
       python3 scripts/refine_capture.py captures_for_enhancement/capture_001

     Your script should accept: PERSON_PATH CLOTH_PATH OUT_PATH (three argv extras).

  2) Lightweight OpenCV harmonization (no extra weights):

       python3 scripts/refine_capture.py captures_for_enhancement/capture_001 --opencv

     Writes refined_opencv.png (naive paste + edge preserve on composite region).
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys


def _run_external(person: str, cloth: str, out_path: str) -> int:
    cmd = os.environ.get("REFINE_CMD", "").strip()
    if not cmd:
        print(
            "REFINE_CMD is not set. Example:\n"
            '  export REFINE_CMD="python /path/to/idm_vton/infer.py"\n'
            "  (infer.py should take person cloth output as three path arguments.)",
            file=sys.stderr,
        )
        return 1
    parts = shlex.split(cmd) + [person, cloth, out_path]
    print("Running:", " ".join(parts))
    return subprocess.call(parts)


def _opencv_stub(person: str, cloth: str, out_dir: str) -> None:
    import cv2
    import numpy as np

    p = cv2.imread(person)
    c = cv2.imread(cloth)
    if p is None or c is None:
        raise SystemExit("Could not read person.png or cloth.png")
    h, w = p.shape[:2]
    if c.shape[:2] != (h, w):
        c = cv2.resize(c, (w, h))
    # Cloth from E-capture is RGB on black; treat nonzero as alpha
    gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    alpha = (gray.astype(np.float32) / 255.0).clip(0, 1)
    alpha = np.power(alpha, 0.85)
    a3 = alpha[..., None]
    comp = p.astype(np.float32) * (1 - a3) + c.astype(np.float32) * a3
    comp = comp.astype(np.uint8)
    comp = cv2.edgePreservingFilter(comp, flags=1, sigma_s=32, sigma_r=0.12)
    out = os.path.join(out_dir, "refined_opencv.png")
    cv2.imwrite(out, comp)
    print("Wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Refine E-capture folders for try-on enhancement.")
    ap.add_argument("capture_dir", help="e.g. captures_for_enhancement/capture_001")
    ap.add_argument(
        "--opencv",
        action="store_true",
        help="Run built-in OpenCV harmonization (writes refined_opencv.png)",
    )
    ap.add_argument(
        "--output",
        default="refined.png",
        help="Output filename for REFINE_CMD path (under capture_dir). Default: refined.png",
    )
    args = argparse.parse_args()
    d = args.capture_dir
    person = os.path.join(d, "person.png")
    cloth = os.path.join(d, "cloth.png")
    if not os.path.isfile(person) or not os.path.isfile(cloth):
        print("Need person.png and cloth.png in", d, file=sys.stderr)
        return 1

    if args.opencv:
        _opencv_stub(person, cloth, d)

    cmd = os.environ.get("REFINE_CMD", "").strip()
    if cmd:
        out = os.path.join(d, args.output)
        return _run_external(person, cloth, out)

    if not args.opencv:
        print("Set REFINE_CMD or pass --opencv. See docstring.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
