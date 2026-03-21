"""
GPU path: perspective warp (grid_sample) + same lighting rule as lighting_correction + alpha composite.
Uses CUDA when available, else Apple MPS, else CPU (slow). Requires USE_TPS_WARP = False.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from lighting.lighting_correction import face_roi_bounds, luminance
from rendering.arm_occlusion import arm_occlusion_mask
from warp.tps_warp import get_perspective_matrix


def _want_arm_occlusion() -> bool:
    try:
        from config import USE_ARM_OCCLUSION

        return bool(USE_ARM_OCCLUSION)
    except ImportError:
        return False


def _arm_mask_np(landmarks: list, fh: int, fw: int) -> np.ndarray | None:
    if not _want_arm_occlusion():
        return None
    try:
        from config import ARM_OCCLUSION_DILATE_ITER, ARM_OCCLUSION_LINE_THICKNESS

        t = int(ARM_OCCLUSION_LINE_THICKNESS)
        d = int(ARM_OCCLUSION_DILATE_ITER)
    except ImportError:
        t, d = 28, 2
    return arm_occlusion_mask(landmarks, fh, fw, line_thickness=t, dilate_iter=d)


def _cfg(name: str, default):
    try:
        import config as _c

        return getattr(_c, name, default)
    except ImportError:
        return default


def _feather_alpha_hw(alpha_1x1hw: torch.Tensor, sigma: float, device: torch.device) -> torch.Tensor:
    if sigma <= 0:
        return alpha_1x1hw
    a = alpha_1x1hw.squeeze().detach().cpu().numpy().astype(np.float32)
    if a.ndim != 2:
        return alpha_1x1hw
    k = int(max(3, round(sigma * 4)) | 1)
    a = cv2.GaussianBlur(a, (k, k), sigmaX=sigma, sigmaY=sigma)
    t = torch.from_numpy(a).to(device=device, dtype=torch.float32)
    return t.view(1, 1, t.shape[0], t.shape[1])


def resolve_torch_device(preferred: str) -> torch.device:
    pref = (preferred or "auto").lower()
    if pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_sample_grid(
    M: torch.Tensor,
    out_h: int,
    out_w: int,
    in_h: int,
    in_w: int,
) -> torch.Tensor:
    """
    OpenCV warpPerspective: dst(x,y) samples src at transformed (x,y) with x=column, y=row.
    grid_sample expects normalized x,y in [-1,1] for input (align_corners=False).
    """
    dtype = M.dtype
    device = M.device
    ys = torch.arange(out_h, device=device, dtype=dtype).view(out_h, 1).expand(out_h, out_w)
    xs = torch.arange(out_w, device=device, dtype=dtype).view(1, out_w).expand(out_h, out_w)
    denom = M[2, 0] * xs + M[2, 1] * ys + M[2, 2]
    eps = torch.tensor(1e-8, device=device, dtype=dtype)
    src_x = (M[0, 0] * xs + M[0, 1] * ys + M[0, 2]) / (denom + eps)
    src_y = (M[1, 0] * xs + M[1, 1] * ys + M[1, 2]) / (denom + eps)
    gx = 2.0 * (src_x + 0.5) / in_w - 1.0
    gy = 2.0 * (src_y + 0.5) / in_h - 1.0
    return torch.stack([gx, gy], dim=-1).unsqueeze(0)


class TryOnGPU:
    def __init__(self, device: torch.device):
        self.device = device
        self._shirt_np: np.ndarray | None = None
        self._garment_t: torch.Tensor | None = None

    def set_garment(self, shirt_bgra: np.ndarray) -> None:
        """Call when the active garment numpy buffer changes."""
        self._shirt_np = shirt_bgra
        # BGRA HWC uint8 -> NCHW float [0,1]
        t = torch.from_numpy(np.ascontiguousarray(shirt_bgra)).permute(2, 0, 1).unsqueeze(0)
        self._garment_t = t.to(device=self.device, dtype=torch.float32) / 255.0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        landmarks: list,
        person_mask: np.ndarray | None = None,
        homography_smoother=None,
    ) -> np.ndarray | None:
        """
        Returns BGR uint8 HxWx3, or None if pose is invalid (caller shows raw frame).
        person_mask: optional float32 HxW [0,1] from PersonSegmenter.
        """
        if self._shirt_np is None or self._garment_t is None:
            return None
        if len(landmarks) < 25:
            return None

        M_np = get_perspective_matrix(
            frame_bgr, self._shirt_np, landmarks, homography_smoother=homography_smoother
        )
        if M_np is None:
            return None

        fh, fw = frame_bgr.shape[:2]
        _, _, gh, gw = self._garment_t.shape

        M = torch.from_numpy(M_np.astype(np.float32)).to(device=self.device, dtype=torch.float32)
        grid = _build_sample_grid(M, fh, fw, gh, gw)

        warped = F.grid_sample(
            self._garment_t,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        frame_t = (
            torch.from_numpy(np.ascontiguousarray(frame_bgr))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
            / 255.0
        )

        y0, y1, x0, x1 = face_roi_bounds(landmarks, fh, fw)
        face_np = frame_bgr[y0:y1, x0:x1]
        L_face = float(luminance(face_np))

        b, g, r = warped[0, 0], warped[0, 1], warped[0, 2]
        a = warped[0, 3]
        mask = a > (20.0 / 255.0)
        if mask.sum().item() == 0:
            L_cloth = 1.0
        else:
            L_cloth = (
                (0.114 * b[mask] + 0.587 * g[mask] + 0.299 * r[mask]).mean().item() * 255.0
            )

        if L_cloth <= 1.0:
            gamma = 1.0
        else:
            gamma = float(np.log(L_face + 1.0) / np.log(L_cloth + 1.0))
            gamma = max(0.5, min(gamma, 2.0))

        rgb = warped[:, :3].clamp(min=0.0, max=1.0)
        # Bilinear grid_sample mixes RGB and A independently → chroma fringes at soft edges.
        if bool(_cfg("GPU_ALPHA_DECHROME", True)):
            a3 = warped[:, 3:4]
            y = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
            mix = torch.clamp((a3 - (14.0 / 255.0)) / (42.0 / 255.0), 0.0, 1.0)
            rgb = mix * rgb + (1.0 - mix) * y.expand_as(rgb)
        rgb = torch.pow(rgb, gamma)

        alpha = warped[:, 3:4]
        feather = float(_cfg("ALPHA_FEATHER_SIGMA", 0.0))
        alpha = _feather_alpha_hw(alpha, feather, self.device)

        if person_mask is not None:
            pm = person_mask.astype(np.float32)
            if pm.shape[:2] != (fh, fw):
                pm = cv2.resize(pm, (fw, fh), interpolation=cv2.INTER_LINEAR)
            pblur = float(_cfg("PERSON_MASK_BLUR_SIGMA", 0.0))
            if pblur > 0:
                kb = int(max(3, round(pblur * 4)) | 1)
                pm = cv2.GaussianBlur(pm, (kb, kb), sigmaX=pblur, sigmaY=pblur)
            pw = float(_cfg("PERSON_MASK_POWER", 1.0))
            if pw != 1.0:
                pm = np.power(np.clip(pm, 0.0, 1.0), pw)
            pm_t = (
                torch.from_numpy(np.clip(pm, 0.0, 1.0))
                .to(device=self.device, dtype=torch.float32)
                .view(1, 1, fh, fw)
            )
            alpha = alpha * pm_t

        arm_np = _arm_mask_np(landmarks, fh, fw)
        if arm_np is not None:
            arm_t = (
                torch.from_numpy(arm_np)
                .to(device=self.device, dtype=torch.float32)
                .view(1, 1, fh, fw)
            )
            alpha = alpha * (1.0 - arm_t).clamp(0.0, 1.0)

        out = frame_t * (1.0 - alpha) + rgb * alpha
        out = (out * 255.0).clamp(0, 255)
        return out.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy().astype(np.uint8)


def try_create_gpu_tryon(gpu_device_pref: str) -> tuple[TryOnGPU | None, str]:
    """
    Returns (TryOnGPU, device_label) or (None, reason) if PyTorch is missing or pipeline unavailable.
    """
    try:
        device = resolve_torch_device(gpu_device_pref)
    except Exception as e:
        return None, f"torch device error: {e}"

    label = str(device)
    if device.type == "cpu":
        label = "cpu (no CUDA/MPS)"

    return TryOnGPU(device), label
