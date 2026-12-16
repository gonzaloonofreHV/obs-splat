# ComfyUI-ObsSplat

Native ComfyUI custom nodes for **ObsSplat** continuous space-time video super-resolution (`×2 / ×4 / ×6 / ×8` spatial, `×1–×8` temporal, scene-cut-aware streaming, ROI zoom, and zero-overhead LoRA adapters).

## Installation

1. Install `obs-splat` in your ComfyUI Python environment:
   ```bash
   pip install obs-splat
   ```
2. Symlink or copy this directory into `ComfyUI/custom_nodes/ComfyUI-ObsSplat`:
   ```bash
   ln -s /path/to/obs-splat/integrations/comfyui /path/to/ComfyUI/custom_nodes/ComfyUI-ObsSplat
   ```
3. Restart ComfyUI. The nodes appear under **`video/ObsSplat`**.

## Included Nodes

| Node | Inputs | Outputs | Description |
|---|---|---|---|
| **ObsSplat Load Model (+ LoRA)** (`ObsSplatLoader`) | `weights_path`, `device`, optional `lora_path`, `lora_scale` | `OBSSPLAT_MODEL` | Loads `obssplat.safetensors`, merges optional `.lora.safetensors` in FP32 with zero inference overhead, and caches by configuration. |
| **ObsSplat Video Upscale** (`ObsSplatUpscale`) | `model`, `images`, `scale`, `time_scale`, optional `exposure`, `scene_cut`, `tile`, `overlap`, `halo` | `IMAGE`, `frame_count` | Constant-memory streaming upscale (`(T - 1) * time_scale + 1` output frames). |
| **ObsSplat ROI Zoom Upscale** (`ObsSplatUpscaleROI`) | `model`, `images`, `scale`, `time_scale`, `y0`, `x0`, `y1`, `x1`, `halo` | `IMAGE`, `frame_count` | High-scale zoom (e.g. `×8`) on a specific LR bounding box with context halo. |
