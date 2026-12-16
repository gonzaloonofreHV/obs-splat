"""ComfyUI nodes wrapping ObsSplat constant-memory streaming inference and LoRA merge-on-load."""

from __future__ import annotations

import numpy as np
import torch

import obssplat

_MODEL_CACHE: dict[tuple, object] = {}


def _tensor_to_uint8_frames(images: torch.Tensor) -> np.ndarray:
    """ComfyUI IMAGE ``[T, H, W, 3]`` float32 in ``[0, 1]`` -> ``[T, H, W, 3]`` uint8 RGB."""
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"expected ComfyUI IMAGE tensor [T, H, W, 3], got {tuple(images.shape)}")
    rgb = images[..., :3].detach().float().clamp(0.0, 1.0).mul(255.0).add(0.5).floor().to(torch.uint8)
    return np.ascontiguousarray(rgb.cpu().numpy())


def _uint8_frames_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """``[N, H, W, 3]`` uint8 RGB -> ComfyUI IMAGE ``[N, H, W, 3]`` float32 in ``[0, 1]``."""
    return torch.from_numpy(np.ascontiguousarray(frames)).float().div_(255.0)


class ObsSplatLoader:
    """Loads ``obssplat.safetensors`` with optional LoRA adapter merged at load time (zero overhead)."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("OBSSPLAT_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "weights_path": ("STRING", {"default": "obssplat.safetensors"}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
            },
            "optional": {
                "lora_path": ("STRING", {"default": ""}),
                "lora_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    def load(
        self,
        weights_path: str,
        device: str = "cuda",
        lora_path: str = "",
        lora_scale: float = 1.0,
    ) -> tuple:
        lora_arg = lora_path.strip() or None
        key = (weights_path.strip(), device, lora_arg, round(float(lora_scale), 6))
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = obssplat.load_model(
                weights_path.strip() or None,
                device=device,
                lora=lora_arg,
                lora_scale=float(lora_scale),
            )
        return (_MODEL_CACHE[key],)


class ObsSplatUpscale:
    """Constant-memory space-time video super-resolution on ComfyUI IMAGE batches."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("OBSSPLAT_MODEL",),
                "images": ("IMAGE",),
                "scale": ([2, 4, 6, 8], {"default": 4}),
                "time_scale": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": {
                "exposure": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "scene_cut": (["auto", "on", "off"], {"default": "auto"}),
                "tile": ("INT", {"default": 448, "min": 64, "max": 2048, "step": 16}),
                "overlap": ("INT", {"default": 32, "min": 0, "max": 256, "step": 8}),
                "halo": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
            },
        }

    def run(
        self,
        model,
        images: torch.Tensor,
        scale: int = 4,
        time_scale: int = 1,
        exposure: float = 0.0,
        scene_cut: str = "auto",
        tile: int = 448,
        overlap: int = 32,
        halo: int = 16,
    ) -> tuple[torch.Tensor, int]:
        frames_u8 = _tensor_to_uint8_frames(images)
        exp_arg = float(exposure) if exposure and float(exposure) > 0.0 else None
        cut_arg: bool | str = "auto" if scene_cut == "auto" else (scene_cut == "on")
        chunks = list(
            obssplat.upscale_stream(
                model,
                iter(frames_u8),
                scale=int(scale),
                time_scale=int(time_scale),
                exposure=exp_arg,
                tile=int(tile),
                overlap=int(overlap),
                halo=int(halo),
                scene_cut=cut_arg,
            )
        )
        out_u8 = np.concatenate(chunks, axis=0)
        return (_uint8_frames_to_tensor(out_u8), int(len(out_u8)))


class ObsSplatUpscaleROI:
    """Region-of-interest zoom upscale on a ComfyUI IMAGE batch (LR coordinates Y0, X0, Y1, X1)."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("OBSSPLAT_MODEL",),
                "images": ("IMAGE",),
                "scale": ([2, 4, 6, 8], {"default": 8}),
                "time_scale": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
                "y0": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "x0": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "y1": ("INT", {"default": 128, "min": 1, "max": 8192}),
                "x1": ("INT", {"default": 128, "min": 1, "max": 8192}),
            },
            "optional": {
                "halo": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
            },
        }

    def run(
        self,
        model,
        images: torch.Tensor,
        scale: int = 8,
        time_scale: int = 1,
        y0: int = 0,
        x0: int = 0,
        y1: int = 128,
        x1: int = 128,
        halo: int = 16,
    ) -> tuple[torch.Tensor, int]:
        frames_u8 = _tensor_to_uint8_frames(images)
        chunks = list(
            obssplat.upscale_stream(
                model,
                iter(frames_u8),
                scale=int(scale),
                time_scale=int(time_scale),
                roi=(int(y0), int(x0), int(y1), int(x1)),
                halo=int(halo),
            )
        )
        out_u8 = np.concatenate(chunks, axis=0)
        return (_uint8_frames_to_tensor(out_u8), int(len(out_u8)))


NODE_CLASS_MAPPINGS = {
    "ObsSplatLoader": ObsSplatLoader,
    "ObsSplatUpscale": ObsSplatUpscale,
    "ObsSplatUpscaleROI": ObsSplatUpscaleROI,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsSplatLoader": "ObsSplat Load Model (+ LoRA)",
    "ObsSplatUpscale": "ObsSplat Video Upscale",
    "ObsSplatUpscaleROI": "ObsSplat ROI Zoom Upscale",
}
