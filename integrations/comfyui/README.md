# ComfyUI-ObsSplat

Native ComfyUI custom nodes for **ObsSplat** continuous space-time video super-resolution (`×2 / ×4 / ×6 / ×8` spatial, `×1–×8` temporal, scene-cut-aware streaming, automatic VRAM-aware tiling, ROI zoom, and zero-overhead LoRA adapters).

Works on **Linux and Windows** (including ComfyUI Portable), with **Triton 3.6 / 3.7 / 3.8**, `triton-windows`, or **zero Triton** via the built-in Pure PyTorch CUDA backend.

## Installation

### ComfyUI Manager (Recommended)

Use the dedicated standalone ComfyUI Manager & Comfy Registry repository: **[`https://github.com/latrixlabs/ComfyUI-ObsSplat`](https://github.com/latrixlabs/ComfyUI-ObsSplat)**.

- **Install via Git URL:** Open **ComfyUI Manager → Install via Git URL**, paste `https://github.com/latrixlabs/ComfyUI-ObsSplat`, and restart ComfyUI.
- **Custom Nodes Manager:** Search for **`ObsSplat`** and click **Install**.
- ComfyUI automatically discovers the bundled workflows under **Workflow → Browse Templates → ComfyUI-ObsSplat**.

### Manual Install — Linux / Standard Python Environment

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/latrixlabs/ComfyUI-ObsSplat.git
pip install -r ComfyUI-ObsSplat/requirements.txt
```

### Manual Install — Windows (ComfyUI Portable / Embedded Python)

Run from your `ComfyUI_windows_portable` root folder:

```powershell
git clone https://github.com/latrixlabs/ComfyUI-ObsSplat.git ComfyUI\custom_nodes\ComfyUI-ObsSplat
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-ObsSplat\requirements.txt
```

Restart ComfyUI. The nodes appear under **`video/ObsSplat`**.

> **Windows & Triton compatibility note:** You do **not** need to upgrade PyTorch or Triton. In `v0.1.1+`, `backend = "auto"` automatically disables experimental Gluon/TMA kernels and CUDA graphs on Windows and Triton `< 3.8`, probes `triton-windows` with a 1 ms smoke check, and falls back seamlessly to the Pure PyTorch CUDA backend if Triton is missing or cannot compile. You can also select `backend = "pytorch"` directly on **ObsSplat Load Model (+ LoRA)** at any time.

## Ready-to-Use Workflows

Drag and drop any JSON file from [`workflows/`](workflows/) directly onto the ComfyUI canvas:

| Workflow | Nodes Required | Purpose |
|---|---|---|
| [`workflows/obssplat_video_upscale_core.json`](workflows/obssplat_video_upscale_core.json) | Built-in ComfyUI core video nodes only | Zero extra custom nodes: `LoadVideo` → `ObsSplatUpscale` (`×4` space, `×2` time, auto-tiling) → `ObsSplatStabilize` → `SaveVideo` |
| [`workflows/obssplat_video_upscale_vhs.json`](workflows/obssplat_video_upscale_vhs.json) | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | Standard Wan / LTX video pipeline with post-upscale HR stabilization and audio passthrough |
| [`workflows/obssplat_roi_zoom_vhs.json`](workflows/obssplat_roi_zoom_vhs.json) | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | Low-VRAM `×8` Region-of-Interest zoom upscale followed by HR stabilization |

## Included Nodes

| Node | Inputs | Outputs | Description |
|---|---|---|---|
| **ObsSplat Load Model (+ LoRA)** (`ObsSplatLoader`) | `weights_path` (optional), `device`, optional `lora_path`, `lora_scale`, `backend` (`auto` / `triton` / `pytorch`), `auto_download`, `offload_to_cpu` | `OBSSPLAT_MODEL` | Resolves weights from `weights_path`, `ComfyUI/models/obssplat/`, `$OBSSPLAT_WEIGHTS`, or cache; auto-downloads verified `obssplat.safetensors` (77.2 MiB) when `auto_download=true`; merges LoRA in FP32 with zero inference overhead; offloads back to CPU between runs. |
| **ObsSplat Video Stabilize** (`ObsSplatStabilize`) | `images`, optional `enabled`, `smoothing_radius`, `strength`, `border_mode` (`auto_crop_zoom` / `reflect` / `replicate` / `black`), `max_zoom`, `stabilize_rotation`, `scene_cut`, `scene_cut_threshold` | `IMAGE`, `crop_zoom` | Scene-cut-aware optical-flow (forward-backward LK + RANSAC) video stabilization. Placed **after** `ObsSplatUpscale` so ObsSplat preserves full multi-frame sub-pixel detail from raw LR frames before HR stabilization; single-pass FP32 cubic warp with automatic minimal border-free zoom and `enabled` bypass toggle. |
| **ObsSplat Video Upscale** (`ObsSplatUpscale`) | `model`, `images`, `scale`, `time_scale`, optional `exposure`, `scene_cut`, `tile` (`0` = Auto VRAM), `overlap`, `halo` | `IMAGE`, `frame_count` | Constant-VRAM streaming upscale (`(T - 1) * time_scale + 1` output frames) with live progress bar, cancel/interrupt support, automatic `comfy.model_management` VRAM handoff, and auto-tiling. |
| **ObsSplat ROI Zoom Upscale** (`ObsSplatUpscaleROI`) | `model`, `images`, `scale`, `time_scale`, `y0`, `x0`, `y1`, `x1`, optional `halo`, `tile`, `overlap` | `IMAGE`, `frame_count` | High-scale zoom (e.g. `×8`) on a specific LR bounding box with spatial context halo. |

## VRAM & Video Length Tips

- **Auto-tiling (`tile = 0`, default):** Queries live free VRAM before each run and automatically steps tile size down (`448 → 384 → 320 → 256 → 192 → 128`) so 8–16 GB cards and multi-model Wan/LTX workflows do not OOM. For 4K/8K tiled outputs, canvas stitching automatically moves to CPU RAM when GPU headroom is tight.
- **CPU Offloading (`offload_to_cpu = true`, default):** Unloads other ComfyUI models cleanly before running, clears private CUDA graph pools after running, and moves the 77 MiB weights back to CPU RAM.
- **Frame Rate:** ComfyUI `IMAGE` tensors carry no FPS metadata. In `CreateVideo` or `VHS_VideoCombine`, set output frame rate to `input_fps × time_scale`.
- **Long Videos:** ObsSplat's GPU VRAM usage stays bounded regardless of clip length (~20-frame sliding window), but ComfyUI holds the full output `IMAGE` batch in **system RAM** (`N × sH × sW × 3 × 4` bytes, ~1.1 GB per 100 frames at 720p). For multi-minute 1080p/4K videos, use the CLI (`obssplat upscale`), which streams directly to FFmpeg in constant RAM.
