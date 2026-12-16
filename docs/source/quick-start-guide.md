# Quick Start

This guide installs ObsSplat, checks which GPU or CPU backend it selected, downloads the weights, and upscales a video from the command line and from Python. It ends with the two things that set ObsSplat apart from a fixed-factor upscaler: several output scales from one set of weights, and output frames at any instant between two input frames.

## Prerequisites

- Linux and Python 3.10 or later.
- An NVIDIA GPU with a CUDA build of PyTorch, or a CPU build of PyTorch on ARM64 or x86_64. See [Installation](/installation/install) for the backends each platform gets.
- PyTorch 2.9 or later and torchvision, installed before ObsSplat. `obs-splat` does not list them as dependencies, so pip never replaces the build you chose with a different one.
- FFmpeg (`ffmpeg` and `ffprobe` on `PATH`) to read and write video files. NumPy arrays, and frame directories upscaled to frame directories, work without it.
- For CPU inference only: `g++` and `ninja`. The CPU kernels are compiled the first time they run.

## Install

Install PyTorch for your platform first. The [PyTorch install selector](https://pytorch.org/get-started/locally/) gives the exact command; for example:

```bash
# NVIDIA GPU, CUDA 12.8 wheels
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then install ObsSplat:

```bash
pip install obs-splat
```

The package itself depends only on NumPy, OpenCV (`opencv-python-headless`) and `safetensors`. Optional features are extras:

| Extra | Adds | Needed for |
|---|---|---|
| `eval` | `lpips` | LPIPS in `obssplat evaluate` and the LPIPS fine-tuning loss |
| `hub` | `huggingface-hub` | Downloading the weights through the Hugging Face client (plain HTTPS works without it) |
| `logging` | `tensorboard`, `wandb` | `--tensorboard` and `--wandb` in `obssplat finetune` |
| `ui` | `gradio>=4.0` | The Web Studio, `obssplat ui` |
| `all` | All of the above | |

```bash
pip install "obs-splat[ui,hub]"
```

[Installation](/installation/install) covers source installs, the Docker images, Triton and Gluon, and troubleshooting.

## Verify the installation

`obssplat info` reports what ObsSplat found, without loading a model:

```bash
obssplat info
```

```text
ObsSplat 0.1.0 | Python 3.12.3 | PyTorch 2.15.0a0+875d815502.nv26.10
CPU:     aarch64 (72 logical cores) | backend=grace_arm64_sve_neon
Triton:  3.8.0 (gluon=available)
Logging: tensorboard=available, wandb=available
FFmpeg:  available (encoders: h264, h265, av1)
GPU[0]:  NVIDIA GH200 480GB (sm_90, 95.0 GiB, backend=hopper_sm90)
```

This machine is a GH200: the GPU uses the Hopper kernels (`hopper_sm90`), and Triton includes Gluon, so the fastest kernel variants are available. Without Gluon the line reads `gluon=unavailable (standard fallback)` and the standard Triton kernels run instead. `backend` on the CPU line is the CPU kernel set: `grace_arm64_sve_neon`, `x86_64_avx512bf16`, `x86_64_avx512`, `x86_64_avx2` or `portable_pytorch`. Without a GPU, the GPU line reads `GPU:     none (CPU inference mode)`.

## Download the weights

```bash
obssplat download
```

```text
{
  "path": "/home/user/.cache/obssplat/obssplat.safetensors",
  "bytes": 80977916,
  "sha256": "763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf"
}
```

The file (77.2 MiB) comes from the Hugging Face repository `latrixlabs/obs-splat`. It is written to a temporary `.part` file, checked against the SHA-256 digest of the v0.1.0 release and the ObsSplat header, and only then renamed into place. If the file already exists, `download` checks it and returns without downloading again.

Every command and `load_model` then find the weights on their own. The weights file is, in order:

1. the `-w` / `--weights` option, or the `weights` argument of `load_model`;
2. the `OBSSPLAT_WEIGHTS` environment variable;
3. `obssplat.safetensors` in the cache directory: `$OBSSPLAT_CACHE_DIR`, else `$XDG_CACHE_HOME/obssplat`, else `~/.cache/obssplat`.

## Upscale a video

The example input is a 2-second clip, 320×180 at 25 frames per second, with an AAC audio track. This command upscales it ×4 in space and ×2 in time:

```bash
obssplat upscale -i camera.mp4 -o camera_x4t2.mp4 --scale 4 --time-scale 2
```

While it runs, a progress line on stderr shows the frames written, the throughput and the remaining time:

```text
[camera.mp4] 99/99 (100.0%) |  45.1 FPS | ETA 00:00
```

When it finishes, the report is printed to stdout:

```text
{
  "input": "camera.mp4",
  "input_frames": 50,
  "output": "camera_x4t2.mp4",
  "output_frames": 99,
  "output_size": [
    1280,
    720
  ],
  "output_fps": "50",
  "codec": "h264",
  "audio_preserved": true,
  "hdr_tonemapped": false,
  "seconds": 2.268,
  "frames_per_second": 43.653,
  "peak_gpu_gib": 10.845
}
```

50 input frames give $(50 - 1) \cdot 2 + 1 = 99$ output frames: output frame $n$ is the instant $n / 2$ in input-frame units, so one new frame lies halfway between each pair of input frames, and the output plays at twice the input frame rate. The audio track was copied into the output in the same FFmpeg pass.

`seconds` and `frames_per_second` are wall-clock figures for the whole call, including decoding, encoding and warm-up, so they understate the model's throughput on a clip this short; [Throughput](/performance/throughput) has measured numbers. `peak_gpu_gib` is not a requirement either: the renderer sizes its batches of output frames to a working-set budget of a quarter of the GPU's memory, so it uses less on a smaller GPU.

> [!NOTE]
> The first run of a new input size compiles Triton kernels for it, and Triton caches them on disk (by default in `~/.triton/cache`). On the GH200 above, this command took 47.6 s with an empty Triton cache and 2.7 s on the next run.

The same command works for a directory of PNG or JPEG frames and for a folder of videos, and takes `--codec hevc`, `av1`, `prores` or an NVENC encoder. [Streaming Video I/O](/features/video-io) covers inputs, outputs, audio, HDR and scene cuts.

## Use the Python API

`load_model` reads the weights, moves the model to a device (`"cuda"` by default, or `"cpu"`) and selects the kernels for it. `upscale` takes a `[T, H, W, 3]` `uint8` RGB array and yields `uint8` chunks of output frames in order:

```python
import numpy as np

import obssplat
from obssplat.video_io import read_video

model = obssplat.load_model()  # weights from $OBSSPLAT_WEIGHTS or the cache, on "cuda"

frames = read_video("camera.mp4", max_frames=8)  # [T, H, W, 3] uint8 RGB
print(frames.shape, frames.dtype)

chunks = list(obssplat.upscale(model, frames, scale=4, time_scale=2))
video = np.concatenate(chunks)
print(len(chunks), video.shape, video.dtype)
```

```text
(8, 180, 320, 3) uint8
1 (15, 720, 1280, 3) uint8
```

`upscale` needs the whole clip in memory. `upscale_stream` takes any iterable of `[H, W, 3]` frames instead and holds only a bounded window of them, so its memory use does not depend on the length of the video. `upscale_video` adds decoding, encoding and audio around it and returns the same report as the CLI:

```python
from obssplat.video_io import iter_frames

written = 0
for chunk in obssplat.upscale_stream(model, iter_frames("camera.mp4"), scale=4, time_scale=2):
    written += len(chunk)  # chunk: [n, 720, 1280, 3] uint8, in output order
print(written)

report = obssplat.upscale_video(model, "camera.mp4", "camera_x4t2.mp4", scale=4, time_scale=2, codec="hevc")
print(report)
```

```text
99
{'input': 'camera.mp4', 'input_frames': 50, 'output': 'camera_x4t2.mp4', 'output_frames': 99, 'output_size': [1280, 720], 'output_fps': '50', 'codec': 'hevc', 'audio_preserved': True, 'hdr_tonemapped': False, 'seconds': 3.277, 'frames_per_second': 30.211, 'peak_gpu_gib': 10.299}
```

All three accept `exposure` (the shutter time as a fraction of the frame interval, when you know it), `roi` and the tiling options; `upscale_stream` and `upscale_video` also accept `scene_cut`. [Python API: Inference](/reference/python/inference) lists every argument.

## Render other scales and arbitrary instants

One set of weights renders ×2, ×4, ×6 and ×8. The ×4 grid is the model's own; ×2 is an antialiased downscale of it, and ×6 and ×8 come from a learned scale head on top of it. For the 320×180 input above:

| `scale` | Output frame | How it is produced |
|---|---|---|
| `2` | 640×360 | ×4 frame, antialiased bicubic downscale |
| `4` | 1280×720 | Core grid |
| `6` | 1920×1080 | ×4 frame, bicubic resize plus the learned scale head |
| `8` | 2560×1440 | ×4 frame, bicubic resize plus the learned scale head |

`time_scale` places output frames on a regular grid. For other instants, the model's `video` method takes explicit targets: for each output frame, the input interval it falls in and its position τ inside that interval. This renders three instants at ×6:

```python
import torch

from obssplat.api import quantize

frames = read_video("camera.mp4", max_frames=5)  # 5 input frames: instants 0 to 4
device = next(model.parameters()).device
lr = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2)  # [T, 3, h, w] uint8

times = torch.tensor([0.25, 1.5, 3.75])  # in input-frame units
interval = times.floor().long()  # the input frame before each instant
tau = times - interval  # position inside that interval, in [0, 1]
out = torch.cat(list(model.video(lr, 6, 1, targets=(interval, tau))))  # float RGB [N, 3, 6h, 6w]
rgb = quantize(out).permute(0, 2, 3, 1).cpu().numpy()  # uint8 [N, 6h, 6w, 3]
print(interval.tolist(), tau.tolist(), rgb.shape)
```

```text
[0, 1, 3] [0.25, 0.5, 0.75] (3, 1080, 1920, 3)
```

The flow, the encoder and the trajectories are computed once per window of input frames; each requested instant costs one render on top of that. [Continuous Space and Time](/features/space-time-rendering) explains the output grid, exposure conditioning, scene cuts and this cost model.

## Next steps

- [Installation](/installation/install) covers every install method, the Docker images and troubleshooting.
- [Continuous Space and Time](/features/space-time-rendering) and [Streaming Video I/O](/features/video-io) describe what `upscale` can render and read.
- [Tiling, ROI & Multi-GPU](/features/tiling-roi-multi-gpu) covers large frames, zooming into a region at ×8 and splitting a video across GPUs.
- [Fine-Tuning Guide](/finetuning/guide) and [LoRA Adapters](/finetuning/lora) adapt the model to your own camera or footage.
- [Command-Line Interface](/reference/cli) lists every option of every command.

Next: [Installation](/installation/install).
