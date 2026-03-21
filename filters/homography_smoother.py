"""Temporal low-pass on 3x3 homography matrices to stabilize live try-on."""
import numpy as np


class HomographySmoother:
    def __init__(self, new_frame_weight: float = 0.28, snap_frobenius_ratio: float = 0.55):
        self.beta = float(np.clip(new_frame_weight, 0.05, 0.95))
        self.snap_ratio = float(np.clip(snap_frobenius_ratio, 0.15, 0.95))
        self._m: np.ndarray | None = None

    def smooth(self, m: np.ndarray | None) -> np.ndarray | None:
        if m is None:
            return None
        m = m.astype(np.float64)
        if self._m is None:
            self._m = m.copy()
            return m.astype(np.float32)
        prev = self._m
        pn = float(np.linalg.norm(prev, ord="fro") + 1e-8)
        dn = float(np.linalg.norm(m - prev, ord="fro"))
        if dn / pn > self.snap_ratio:
            self._m = m.copy()
            return m.astype(np.float32)
        self._m = (1.0 - self.beta) * self._m + self.beta * m
        return self._m.astype(np.float32)

    def reset(self) -> None:
        self._m = None
