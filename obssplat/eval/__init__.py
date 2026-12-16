"""Evaluation metrics and side-by-side model comparison for ObsSplat."""

from __future__ import annotations

from obssplat.eval.metrics import LPIPSMetric, psnr_rgb, psnr_y, rgb_to_y, ssim_rgb, ssim_y, tof
from obssplat.eval.runner import evaluate_weights, format_eval_report

__all__ = [
    "LPIPSMetric",
    "evaluate_weights",
    "format_eval_report",
    "psnr_rgb",
    "psnr_y",
    "rgb_to_y",
    "ssim_rgb",
    "ssim_y",
    "tof",
]
