"""Protocol-compatible video quality metrics (PSNR-Y, SSIM-Y, tOF, optional LPIPS).

All image functions expect RGB uint8 arrays ``[H, W, 3]``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    """BT.601 luma in ``[16/255, 235/255]`` float32."""
    im = img.astype(np.float32) / 255.0
    return (65.481 * im[..., 0] + 128.553 * im[..., 1] + 24.966 * im[..., 2] + 16.0) / 255.0


def psnr_y(pred: np.ndarray, gt: np.ndarray) -> float:
    y1, y2 = rgb_to_y(pred), rgb_to_y(gt)
    if y1.shape != y2.shape:
        raise ValueError(f"shape mismatch: {y1.shape} vs {y2.shape}")
    mse = float(np.mean((y1 - y2) ** 2))
    return float("inf") if mse == 0.0 else float(-10.0 * math.log10(mse))


def psnr_rgb(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    mse = float(np.mean((pred.astype(np.float64) / 255.0 - gt.astype(np.float64) / 255.0) ** 2))
    return float("inf") if mse == 0.0 else float(-10.0 * math.log10(mse))


_SSIM_WINDOW = np.outer(cv2.getGaussianKernel(11, 1.5), cv2.getGaussianKernel(11, 1.5).T)


def _ssim_channel(y1: np.ndarray, y2: np.ndarray) -> float:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2

    def filt(x: np.ndarray) -> np.ndarray:
        return cv2.filter2D(x, -1, _SSIM_WINDOW)[5:-5, 5:-5]

    mu1, mu2 = filt(y1), filt(y2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1 * mu2
    sigma1_sq = filt(y1**2) - mu1_sq
    sigma2_sq = filt(y2**2) - mu2_sq
    sigma12 = filt(y1 * y2) - mu1_mu2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean())


def ssim_y(pred: np.ndarray, gt: np.ndarray) -> float:
    y1 = (rgb_to_y(pred) * 255.0).astype(np.float64)
    y2 = (rgb_to_y(gt) * 255.0).astype(np.float64)
    if y1.shape != y2.shape:
        raise ValueError(f"shape mismatch: {y1.shape} vs {y2.shape}")
    return _ssim_channel(y1, y2)


def ssim_rgb(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    return float(
        np.mean(
            [_ssim_channel(pred[..., c].astype(np.float64), gt[..., c].astype(np.float64)) for c in range(3)]
        )
    )


def tof(gt0: np.ndarray, gt1: np.ndarray, pred0: np.ndarray, pred1: np.ndarray) -> float:
    """Temporal optical-flow error (Farnebäck on PNG-round-tripped grayscale frames)."""

    def gray(x: np.ndarray) -> np.ndarray:
        ok, buf = cv2.imencode(".png", cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 0])
        if not ok:
            raise RuntimeError("PNG encoding failed")
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

    args = (None, 0.5, 3, 15, 3, 5, 1.2, 0)
    true_flow = cv2.calcOpticalFlowFarneback(gray(gt0), gray(gt1), *args)
    pred_flow = cv2.calcOpticalFlowFarneback(gray(pred0), gray(pred1), *args)
    return float(np.mean(np.sqrt(np.sum((true_flow - pred_flow) ** 2, axis=-1))))


class LPIPSMetric:
    """Optional AlexNet LPIPS wrapper (requires ``pip install 'obs-splat[eval]'``)."""

    def __init__(self, net: str = "alex", device: str | torch.device = "cuda"):
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError(
                "LPIPS evaluation requires the `lpips` package (install with `pip install --no-deps lpips`)"
            ) from exc
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, pred: np.ndarray, gt: np.ndarray) -> float:
        p = (
            torch.from_numpy(np.ascontiguousarray(pred)).to(self.device).permute(2, 0, 1).float() / 127.5
            - 1.0
        )
        g = torch.from_numpy(np.ascontiguousarray(gt)).to(self.device).permute(2, 0, 1).float() / 127.5 - 1.0
        return float(self.model(p.unsqueeze(0), g.unsqueeze(0)).item())
