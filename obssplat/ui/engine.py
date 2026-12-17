"""Framework-independent backend engine powering the ObsSplat interactive Web Studio.

Keeps model loading, LoRA hot-swapping, single-frame Before/After preview generation, and
constant-memory streaming video upscaling decoupled from Gradio so every callback is directly
unit-testable without a UI server.
"""

from __future__ import annotations

import itertools
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch

from obssplat.api import load_model, upscale, upscale_video
from obssplat.diagnostics import format_system_info, system_info
from obssplat.video_io import iter_frames_auto, probe_stream_info


class StudioEngine:
    """Thread-safe model cache and media runner for interactive ObsSplat UIs."""

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str = "cuda",
        *,
        default_lora: str | Path | None = None,
        backend: str = "auto",
    ):
        self.default_weights = str(weights) if weights is not None else None
        self.device = device
        self.backend = backend
        self.default_lora = str(default_lora) if default_lora is not None else None
        self._lock = threading.Lock()
        self._cache_key: tuple | None = None
        self._model = None

    def get_model(
        self,
        *,
        weights: str | Path | None = None,
        lora: str | Path | None = None,
        lora_scale: float = 1.0,
    ):
        w = str(weights) if weights else self.default_weights
        lo = str(lora) if lora else self.default_lora
        key = (w, lo, round(float(lora_scale), 6), self.device, self.backend)
        with self._lock:
            if self._model is not None and self._cache_key == key:
                return self._model
            if self._model is not None:
                self._model = None
                if self.device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._model = load_model(
                w, device=self.device, lora=lo, lora_scale=float(lora_scale), backend=self.backend
            )
            self._cache_key = key
            return self._model

    @staticmethod
    def parse_roi(roi_text: str | None) -> tuple[int, int, int, int] | None:
        if not roi_text or not roi_text.strip():
            return None
        parts = [int(x.strip()) for x in roi_text.replace(",", " ").split() if x.strip()]
        if len(parts) != 4:
            raise ValueError("ROI must contain 4 integers: Y0 X0 Y1 X1")
        return (parts[0], parts[1], parts[2], parts[3])

    def upscale_file(
        self,
        input_path: str | Path,
        *,
        out_path: str | Path | None = None,
        weights: str | Path | None = None,
        lora: str | Path | None = None,
        lora_scale: float = 1.0,
        scale: int = 4,
        time_scale: int = 1,
        codec: str = "h264",
        crf: int = 14,
        keep_audio: bool = True,
        scene_cut: bool | str = "auto",
        hdr_tonemap: str = "auto",
        exposure: float | None = None,
        roi: tuple[int, int, int, int] | None = None,
        max_frames: int | None = None,
        on_progress: Callable[[int, int | None], None] | None = None,
    ) -> tuple[str, dict]:
        model = self.get_model(weights=weights, lora=lora, lora_scale=lora_scale)
        in_p = Path(input_path)
        if out_path is None:
            ext = ".mov" if codec == "prores" else ".mp4"
            tmp_dir = Path(tempfile.mkdtemp(prefix="obssplat_ui_"))
            dst = tmp_dir / f"{in_p.stem}_x{scale}t{time_scale}{ext}"
        else:
            dst = Path(out_path)
        report = upscale_video(
            model,
            in_p,
            dst,
            scale=int(scale),
            time_scale=int(time_scale),
            exposure=exposure,
            roi=roi,
            max_frames=max_frames,
            crf=int(crf),
            codec=codec,
            keep_audio=bool(keep_audio),
            scene_cut=scene_cut,
            hdr_tonemap=hdr_tonemap,
            on_progress=on_progress,
        )
        return str(dst), report

    def preview_frame(
        self,
        input_path: str | Path,
        frame_index: int = 0,
        *,
        weights: str | Path | None = None,
        lora: str | Path | None = None,
        lora_scale: float = 1.0,
        scale: int = 4,
        roi: tuple[int, int, int, int] | None = None,
        hdr_tonemap: str = "auto",
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Renders a fast local-window preview returning ``(bicubic_rgb, obssplat_rgb, metadata)``."""
        t0 = time.perf_counter()
        in_p = Path(input_path)
        info = probe_stream_info(in_p)
        target_idx = max(0, int(frame_index))
        if info.frame_count is not None and info.frame_count > 0:
            target_idx = min(target_idx, info.frame_count - 1)
        win_start = max(0, target_idx - 2)
        win_stop = win_start + 6  # small 6-frame temporal neighborhood for instant preview

        raw = iter_frames_auto(in_p, max_frames=win_stop, hdr_tonemap=hdr_tonemap, stream_info=info)
        frames_list = list(itertools.islice(raw, win_start, win_stop))
        if not frames_list:
            raise OSError(f"could not decode frames around index {target_idx} from {in_p}")
        if len(frames_list) == 1:
            frames_list.append(frames_list[0])
        local_idx = min(target_idx - win_start, len(frames_list) - 1)
        clip = np.stack(frames_list, axis=0)

        model = self.get_model(weights=weights, lora=lora, lora_scale=lora_scale)
        out = np.concatenate(list(upscale(model, clip, scale=int(scale), time_scale=1, roi=roi)), axis=0)
        pred_rgb = out[local_idx]

        src_frame = clip[local_idx]
        if roi is not None:
            y0, x0, y1, x1 = roi
            src_frame = src_frame[y0:y1, x0:x1]
        bicubic_rgb = cv2.resize(
            src_frame,
            (pred_rgb.shape[1], pred_rgb.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        )
        meta = {
            "frame_index": target_idx,
            "scale": int(scale),
            "input_size": [int(src_frame.shape[1]), int(src_frame.shape[0])],
            "output_size": [int(pred_rgb.shape[1]), int(pred_rgb.shape[0])],
            "seconds": round(time.perf_counter() - t0, 3),
        }
        return bicubic_rgb, pred_rgb, meta

    def diagnostics_text(self, *, weights: str | Path | None = None, lora: str | Path | None = None) -> str:
        w = weights or self.default_weights
        lo = lora or self.default_lora
        w_arg = Path(w) if w and Path(w).is_file() else None
        lo_arg = Path(lo) if lo and Path(lo).is_file() else None
        return format_system_info(system_info(weights=w_arg, lora=lo_arg))
