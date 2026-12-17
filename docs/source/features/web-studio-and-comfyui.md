# Web Studio, ComfyUI & Docker

Besides the CLI and the Python API, ObsSplat runs in three other environments: a Gradio web application for interactive use, custom nodes for ComfyUI workflows, and Docker images for servers. All three call the same `load_model` and streaming functions, so they produce the same frames as the CLI with the same settings.

## Web Studio

The Web Studio is a Gradio application for upscaling videos, comparing a frame against bicubic, and checking the installation from a browser. It needs the `ui` extra:

```bash
pip install "obs-splat[ui]"
obssplat ui
```

The server starts on port 7860 and loads the model on the first request. Its options:

| Option | Default | Meaning |
|---|---|---|
| `-w`, `--weights` | `$OBSSPLAT_WEIGHTS`, then the cache | Weights file |
| `--lora` | none | Adapter preselected for every request |
| `--device` | `cuda` | Device for the model, for example `cuda:1` or `cpu` |
| `--host` | `0.0.0.0` | Bind address |
| `--port` | `7860` | HTTP port |
| `--share` | off | Also create a public Gradio share link |

> [!WARNING]
> The default host `0.0.0.0` accepts connections from every network interface, and `--share` publishes a public URL. Anyone who can reach the server can upload videos and run the model on your GPU. On a shared machine, start it with `--host 127.0.0.1`.

Without Gradio, the command stops with:

```text
RuntimeError: ObsSplat Web Studio requires `gradio` (install with `pip install 'obs-splat[ui]'`)
```

The application has three tabs.

### Upscale Video

Upload a video, choose the settings and run. The output video appears next to the input, together with the same JSON report the CLI prints (under Run Telemetry), and a progress bar counts the rendered frames.

| Control | Choices | Default | CLI equivalent |
|---|---|---|---|
| Spatial Scale | 2, 4, 6, 8 | 4 | `--scale` |
| Time Scale | 1, 2, 4, 8 | 1 | `--time-scale` |
| Codec | Every `--codec` value | `h264` | `--codec` |
| CRF / CQ | 0 to 35 | 14 | `--crf` |
| Keep Audio | on, off | on | `--no-audio` |
| Scene-Cut Split | auto, on, off | auto | `--scene-cut`, `--no-scene-cut` |
| HDR Tone-Map | auto, on, off | auto | `--hdr-tonemap` |
| LoRA Adapter | A `.lora.safetensors` file | the `--lora` of `obssplat ui` | `--lora` |
| LoRA Strength | 0 to 2, in steps of 0.05 | 1.0 | `PATH:SCALE` |
| ROI | `Y0 X0 Y1 X1` in input pixels, separated by spaces or commas | full frame | `--roi` |
| Max Input Frames | 0 for all | 0 | `--max-frames` |

Each run writes its output to a new directory under the system's temporary directory, as `<name>_x<scale>t<time_scale>.mp4` (`.mov` for ProRes); download it from the output player. These directories are not deleted automatically. Exposure, tiling, PNG output and multiple GPUs are not exposed in the Studio; use the CLI for them.

The Studio keeps one model in memory. Selecting a different adapter or strength reloads the weights and merges the adapter into them before the first frame, so an adapter adds no cost per frame; switching back loads the previous combination again. Gradio queues incoming requests, and each tab handles one request at a time.

### Before / After Inspector

Renders a single frame for a quick look: choose a frame index, a scale and optionally an adapter and a region. The Inspector decodes six frames starting two frames before the chosen one, upscales them at time factor 1, and shows the chosen frame next to an OpenCV bicubic resize of the input, as a slider when the installed Gradio has one (`gr.ImageSlider`) and side by side otherwise. Preview Info reports the frame index, the sizes and the time taken, for example:

```text
{'frame_index': 10, 'scale': 4, 'input_size': [320, 180], 'output_size': [1280, 720], 'seconds': 1.634}
```

Because the preview has only six frames of temporal context, its frame can differ from the same frame in a full run: on the example clip, frame 10 of the preview was 41.93 dB PSNR from frame 10 of the full ×4 output. Use the Upscale Video tab for final output.

### System & Adapter Info

Shows `obssplat info` for the running server, including the header of the default weights file and adapter when they exist; Refresh Diagnostics updates it.

### Hugging Face Spaces

`apps/gradio_app.py` in the repository builds the same application from environment variables, for a Hugging Face Space or any host where command-line options are inconvenient:

```bash
OBSSPLAT_WEIGHTS=/path/to/obssplat.safetensors python apps/gradio_app.py
```

| Variable | Default | Effect |
|---|---|---|
| `OBSSPLAT_WEIGHTS` | not set | Weights file |
| `OBSSPLAT_AUTO_DOWNLOAD` | `0` | With `1` and no `OBSSPLAT_WEIGHTS`, download the verified weights at start-up (`obssplat download`) |
| `OBSSPLAT_DEVICE` | `cuda` if available, else `cpu` | Device for the model |
| `OBSSPLAT_LORA` | not set | Adapter preselected for every request |
| `GRADIO_SERVER_NAME` | `0.0.0.0` | Bind address |
| `GRADIO_SERVER_PORT`, then `PORT` | `7860` | HTTP port |
| `OBSSPLAT_SHARE` | `0` | With `1`, create a public Gradio share link |

Unlike `obssplat ui`, the entrypoint falls back to the CPU when no GPU is present. For a Space, use `apps/gradio_app.py` as the application file and set `OBSSPLAT_AUTO_DOWNLOAD=1`, or provide the weights through `OBSSPLAT_WEIGHTS`. `apps/requirements.txt` lists `obs-splat[ui,hub]`; because the package does not depend on PyTorch, the Space's requirements also need `torch` and `torchvision`.

## ComfyUI

ObsSplat ships a dedicated ComfyUI Manager & Comfy Registry node pack at [`latrixlabs/ComfyUI-ObsSplat`](https://github.com/latrixlabs/ComfyUI-ObsSplat) (also mirrored in `integrations/comfyui/`) with **Linux and Windows Portable** support, automatic VRAM-aware tiling, native ComfyUI progress bar and cancel support, automatic CPU offloading, and three auto-discovered example workflows.

### Installation (ComfyUI Manager, Linux & Windows Portable)

1. **ComfyUI Manager (Recommended):** Open **ComfyUI Manager → Install via Git URL** (or search **`ObsSplat`** in Custom Nodes Manager) and enter:

   ```text
   https://github.com/latrixlabs/ComfyUI-ObsSplat
   ```

   ComfyUI Manager automatically installs `obs-splat>=0.1.1` from `requirements.txt` (no Triton or PyTorch upgrade required — works with Triton 3.6/3.7, `triton-windows`, or Pure PyTorch CUDA).

2. **Manual install (Linux / Windows ComfyUI Portable):**

   ```bash
   # Linux / standard venv ComfyUI:
   cd /path/to/ComfyUI/custom_nodes
   git clone https://github.com/latrixlabs/ComfyUI-ObsSplat.git
   pip install -r ComfyUI-ObsSplat/requirements.txt

   # Windows ComfyUI Portable (run from the ComfyUI_windows_portable folder):
   git clone https://github.com/latrixlabs/ComfyUI-ObsSplat.git ComfyUI\custom_nodes\ComfyUI-ObsSplat
   .\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-ObsSplat\requirements.txt
   ```

3. Restart ComfyUI. The nodes appear under `video/ObsSplat`, and the bundled workflows appear automatically under **Workflow → Browse Templates → ComfyUI-ObsSplat**. With `auto_download=True` (default), `obssplat.safetensors` (77.2 MiB, SHA-256 verified) downloads automatically on first use — or place it manually in `ComfyUI/models/obssplat/obssplat.safetensors`.

### Ready-to-Import Workflows

Drag any JSON file from [`integrations/comfyui/workflows/`](https://github.com/latrixlabs/obs-splat/tree/main/integrations/comfyui/workflows) straight onto the ComfyUI canvas:

| Workflow | Required packs | What it does |
|---|---|---|
| `obssplat_video_upscale_core.json` | **None** (100% built-in ComfyUI core nodes) | `LoadVideo` → `GetVideoComponents` → `ObsSplatStabilize` → `ObsSplatUpscale` (×4 space, ×2 time, Auto VRAM tile) → `CreateVideo` → `SaveVideo` |
| `obssplat_video_upscale_vhs.json` | [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | `VHS_LoadVideo` → `ObsSplatStabilize` → `ObsSplatUpscale` (×4 space, ×2 time, Auto VRAM tile) → `VHS_VideoCombine` |
| `obssplat_roi_zoom_vhs.json` | [VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | `VHS_LoadVideo` → `ObsSplatStabilize` → `ObsSplatUpscaleROI` (×8 zoom on a crop) → `VHS_VideoCombine` |

### Nodes

| Node (class) | Inputs | Outputs |
|---|---|---|
| ObsSplat Load Model (+ LoRA) (`ObsSplatLoader`) | `weights_path`, `device`, `backend`; optional `lora_path`, `lora_scale`, `auto_download`, `offload_to_cpu` | `model` (`OBSSPLAT_MODEL`) |
| ObsSplat Video Stabilize (`ObsSplatStabilize`) | `images`; optional `enabled`, `smoothing_radius`, `strength`, `border_mode`, `max_zoom`, `stabilize_rotation`, `scene_cut`, `scene_cut_threshold` | `images` (`IMAGE`), `crop_zoom` (`FLOAT`) |
| ObsSplat Video Upscale (`ObsSplatUpscale`) | `model`, `images`, `scale`, `time_scale`; optional `exposure`, `scene_cut`, `tile`, `overlap`, `halo` | `images` (`IMAGE`), `frame_count` (`INT`) |
| ObsSplat ROI Zoom Upscale (`ObsSplatUpscaleROI`) | `model`, `images`, `scale`, `time_scale`, `y0`, `x0`, `y1`, `x1`; optional `halo`, `tile`, `overlap` | `images` (`IMAGE`), `frame_count` (`INT`) |

| Input | Node | Type | Default | Range / Meaning |
|---|---|---|---|---|
| `weights_path` | Loader | string | `obssplat.safetensors` | Path, or `ComfyUI/models/obssplat/<name>`, or `$OBSSPLAT_WEIGHTS`, or cache. |
| `device` | Loader | choice | `cuda` | `cuda`, `cpu` |
| `backend` | Loader | choice | `auto` | `auto` (Triton if healthy, else Pure PyTorch CUDA), `triton`, `pytorch` (zero Triton) |
| `lora_path` | Loader | string | empty | A `.lora.safetensors` adapter, merged at load time |
| `lora_scale` | Loader | float | 1.0 | 0 to 2, step 0.05 |
| `auto_download` | Loader | bool | `True` | Automatically download verified weights (77.2 MiB) when missing |
| `offload_to_cpu` | Loader | bool | `True` | Offload weights to CPU and clear CUDA cache/graphs after each run so upstream diffusion models (Wan / LTX / Hunyuan) reclaim VRAM cleanly |
| `scale` | Upscale, ROI | choice | 4 (Upscale), 8 (ROI) | 2, 4, 6, 8 |
| `time_scale` | Upscale, ROI | int | 1 | 1 to 8 |
| `exposure` | Upscale | float | 0.0 | 0 to 1, step 0.05. 0 means unknown. |
| `scene_cut` | Upscale | choice | `auto` | `auto`, `on`, `off` |
| `tile` | Upscale, ROI | int | `0` | `0` = Auto VRAM (picks `128`–`448` from live free VRAM); `64`–`2048` (step 16) sets manual tile size |
| `overlap` | Upscale, ROI | int | 32 | 0 to 256, step 8 |
| `halo` | Upscale, ROI | int | 16 | 0 to 128, step 4 |
| `y0`, `x0`, `y1`, `x1` | ROI | int | 0, 0, 128, 128 | 0 to 8192 (`y1`, `x1` from 1); input pixels, end exclusive |

### Behavior, VRAM & Video Length

- **VRAM management.** Before encoding, the node asks `comfy.model_management.unload_all_models()` and `soft_empty_cache()` to release VRAM held by upstream video generators (Wan, LTX, Hunyuan, etc.), then resolves `tile=0` from live free VRAM. With `offload_to_cpu=True`, it moves ObsSplat's 77.2 MiB weights back to CPU and clears encode graphs in a `finally:` block.
- **Progress & cancellation.** Streams output frames one chunk at a time, updating ComfyUI's progress bar (`comfy.utils.ProgressBar`) and checking `throw_exception_if_processing_interrupted()` so you can cancel cleanly mid-video.
- **Video length & system RAM.** Model GPU VRAM stays **constant regardless of video length** (20-frame sliding window), starting at ~3.5–4.5 GB on 8 GB GPUs (`tile=192`) and ~6–8 GB on 12–16 GB GPUs (`tile=256`). Inside ComfyUI, maximum clip length is bounded by **host RAM** because ComfyUI passes full `IMAGE` tensors (`float32`, $N \cdot sH \cdot sW \cdot 3 \cdot 4$ bytes: e.g., ~1.1 GB RAM per 100 frames at 720p, or ~2.4 GB per 100 frames at 1080p). For hour-long or 4K/8K videos, use `obssplat upscale` on the CLI, which streams directly to FFmpeg with constant RAM and VRAM.
- **Frame rate.** An `IMAGE` batch carries no frame rate. Set your output video node (`CreateVideo` / `VHS_VideoCombine`) frame rate to `input_fps * time_scale`.

The nodes are plain Python classes, so they can be called directly, as ComfyUI calls them:

```python
import os
import sys

import torch

sys.path.insert(0, "obs-splat/integrations")
from comfyui.nodes import ObsSplatLoader, ObsSplatUpscale, ObsSplatUpscaleROI

from obssplat.video_io import read_video

images = torch.from_numpy(read_video("camera.mp4", max_frames=6)).float() / 255  # ComfyUI IMAGE
print("IMAGE in ", tuple(images.shape), images.dtype)

(model,) = ObsSplatLoader().load(os.environ["OBSSPLAT_WEIGHTS"], device="cuda")
out, n = ObsSplatUpscale().run(model, images, scale=4, time_scale=2)
print("Upscale  ", tuple(out.shape), out.dtype, "frame_count =", n)
roi, m = ObsSplatUpscaleROI().run(model, images, scale=8, time_scale=1, y0=40, x0=80, y1=104, x1=208)
print("ROI      ", tuple(roi.shape), roi.dtype, "frame_count =", m)
(again,) = ObsSplatLoader().load(os.environ["OBSSPLAT_WEIGHTS"], device="cuda")
print("loader cached:", again is model)
```

```text
IMAGE in  (6, 180, 320, 3) torch.float32
Upscale   (11, 720, 1280, 3) torch.float32 frame_count = 11
ROI       (6, 512, 1024, 3) torch.float32 frame_count = 6
loader cached: True
```

## Docker

The repository has a CUDA and a CPU Dockerfile. Both use `obssplat` as the entrypoint, so the arguments after the image name are a subcommand and its options; without arguments the container runs `obssplat info`. [Installation](/installation/install#docker-images) covers the build arguments, the base images and the caches.

| Image | Dockerfile | Runs on |
|---|---|---|
| CUDA | `docker/Dockerfile.cuda` | NVIDIA GPUs, with `docker run --gpus all` (NVIDIA Container Toolkit) |
| CPU | `docker/Dockerfile.cpu` | ARM64 and x86_64 CPUs, with `--device cpu` |

The weights are not in the images; mount them, or download them into a volume. To upscale a video in the current directory:

```bash
docker build -f docker/Dockerfile.cuda \
    --build-arg BASE_IMAGE=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime -t obssplat:cuda .
docker run --gpus all -v "$PWD:/data" obssplat:cuda \
    upscale -i /data/in.mp4 -o /data/out.mp4 -w /data/obssplat.safetensors --scale 4
```

To serve the Web Studio, build with the `ui` extra and publish its port. Inside the container the Studio listens on `0.0.0.0`, which the port mapping needs; `-p 127.0.0.1:7860:7860` keeps it reachable only from the host itself:

```bash
docker build -f docker/Dockerfile.cuda \
    --build-arg BASE_IMAGE=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime --build-arg EXTRAS=ui,hub -t obssplat:cuda-ui .
docker run --gpus all -p 127.0.0.1:7860:7860 -v "$PWD:/data" obssplat:cuda-ui \
    ui -w /data/obssplat.safetensors
```

The images do not include ComfyUI. To use the nodes in a container, install `obs-splat` into a ComfyUI image instead.

Next: [Data Preparation](/finetuning/data-preparation).
