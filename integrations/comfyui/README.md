# ComfyUI-ObsSplat

Native ComfyUI custom nodes for **ObsSplat** continuous space-time video super-resolution (`×2 / ×4 / ×6 / ×8` spatial, `×1–×8` temporal, scene-cut-aware streaming, automatic VRAM-aware tiling, ROI zoom, and zero-overhead LoRA adapters).

Works on **Linux and Windows** (including ComfyUI Portable), with **Triton 3.6 / 3.7 / 3.8**, `triton-windows`, or **zero Triton** via the built-in Pure PyTorch CUDA backend.

## Installation

### Linux / Standard Python Environment

1. Install `obs-splat` in your ComfyUI Python environment:
   ```bash
   pip install -U obs-splat
   ```
2. Symlink or copy this directory into `ComfyUI/custom_nodes/ComfyUI-ObsSplat`:
   ```bash
   git clone https://github.com/latrixlabs/obs-splat.git
   ln -s "$PWD/obs-splat/integrations/comfyui" /path/to/ComfyUI/custom_nodes/ComfyUI-ObsSplat
   ```
3. Restart ComfyUI. The nodes appear under **`video/ObsSplat`**.

### Windows (ComfyUI Portable / Embedded Python)

Run from your `ComfyUI_windows_portable` root folder:

```powershell
.\python_embeded\python.exe -m pip install -U obs-splat
git clone https://github.com/latrixlabs/obs-splat.git
xcopy /E /I obs-splat\integrations\comfyui ComfyUI\custom_nodes\ComfyUI-ObsSplat
```

Restart ComfyUI.

> **Windows & Triton compatibility note:** You do **not** need to upgrade PyTorch or Triton. In `v0.1.1+`, `backend = "auto"` automatically disables experimental Gluon/TMA kernels and CUDA graphs on Windows and Triton `< 3.8`, probes `triton-windows` with a 1 ms smoke check, and falls back seamlessly to the Pure PyTorch CUDA backend if Triton is missing or cannot compile. You can also select `backend = "pytorch"` directly on **ObsSplat Load Model (+ LoRA)** at any time.

## Ready-to-Use Workflows

Drag and drop any JSON file from [`workflows/`](workflows/) directly onto the ComfyUI canvas:

| Workflow | Nodes Required | Purpose |
|---|---|---|
| [`workflows/obssplat_video_upscale_core.json`](workflows/obssplat_video_upscale_core.json) | Built-in ComfyUI core video nodes only | Zero extra custom nodes: `LoadVideo` → `ObsSplatUpscale` (`×4` space, `×2` time, auto-tiling) → `SaveVideo` |
| [`workflows/obssplat_video_upscale_vhs.json`](workflows/obssplat_video_upscale_vhs.json) | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | Standard Wan / LTX video pipeline with audio passthrough |
| [`workflows/obssplat_roi_zoom_vhs.json`](workflows/obssplat_roi_zoom_vhs.json) | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | Low-VRAM `×8` Region-of-Interest zoom upscale on a specific LR bounding box |

## Included Nodes

| Node | Inputs | Outputs | Description |
|---|---|---|---|
| **ObsSplat Load Model (+ LoRA)** (`ObsSplatLoader`) | `weights_path` (optional), `device`, optional `lora_path`, `lora_scale`, `backend` (`auto` / `triton` / `pytorch`), `auto_download`, `offload_to_cpu` | `OBSSPLAT_MODEL` | Resolves weights from `weights_path`, `ComfyUI/models/obssplat/`, `$OBSSPLAT_WEIGHTS`, or cache; auto-downloads verified `obssplat.safetensors` (77.2 MiB) when `auto_download=true`; merges LoRA in FP32 with zero inference overhead; offloads back to CPU between runs. |
| **ObsSplat Video Upscale** (`ObsSplatUpscale`) | `model`, `images`, `scale`, `time_scale`, optional `exposure`, `scene_cut`, `tile` (`0` = Auto VRAM), `overlap`, `halo` | `IMAGE`, `frame_count` | Constant-VRAM streaming upscale (`(T - 1) * time_scale + 1` output frames) with live progress bar, cancel/interrupt support, automatic `comfy.model_management` VRAM handoff, and auto-tiling. |
| **ObsSplat ROI Zoom Upscale** (`ObsSplatUpscaleROI`) | `model`, `images`, `scale`, `time_scale`, `y0`, `x0`, `y1`, `x1`, optional `halo`, `tile`, `overlap` | `IMAGE`, `frame_count` | High-scale zoom (e.g. `×8`) on a specific LR bounding box with spatial context halo. |

## VRAM & Video Length Tips

- **Auto-tiling (`tile = 0`, default):** Queries live free VRAM before each run and automatically steps tile size down (`448 → 384 → 320 → 256 → 192 → 128`) so 8–16 GB cards and multi-model Wan/LTX workflows do not OOM. For 4K/8K tiled outputs, canvas stitching automatically moves to CPU RAM when GPU headroom is tight.
- **CPU Offloading (`offload_to_cpu = true`, default):** Unloads other ComfyUI models cleanly before running, clears private CUDA graph pools after running, and moves the 77 MiB weights back to CPU RAM.
- **Frame Rate:** ComfyUI `IMAGE` tensors carry no FPS metadata. In `CreateVideo` or `VHS_VideoCombine`, set output frame rate to `input_fps × time_scale`.
- **Long Videos:** ObsSplat's GPU VRAM usage stays bounded regardless of clip length (~20-frame sliding window), but ComfyUI holds the full output `IMAGE` batch in **system RAM** (`N × sH × sW × 3 × 4` bytes, ~1.1 GB per 100 frames at 720p). For multi-minute 1080p/4K videos, use the CLI (`obssplat upscale`), which streams directly to FFmpeg in constant RAM.
