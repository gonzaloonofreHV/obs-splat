---
license: apache-2.0
library_name: obs-splat
pipeline_tag: video-to-video
tags:
  - video-super-resolution
  - space-time-video-super-resolution
  - frame-interpolation
  - video-upscaling
  - video-restoration
  - super-resolution
  - computer-vision
  - pytorch
  - safetensors
  - lora
---

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/brand/banner-dark.svg">
    <img alt="ObsSplat by LatrixLabs" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/brand/banner-light.svg" width="100%" align="top">
  </picture>
</p>

# ObsSplat (`obssplat.safetensors`)

**ObsSplat** is a unified **20.21M-parameter** continuous space-time video super-resolution model
designed for real-world camera footage. Given a low-resolution video, it predicts continuous
sub-pixel trajectories for each input pixel, splats observed colors onto the high-resolution target
grid in strict IEEE FP32 geometry, and adds a learned residual refinement at **×2, ×4, ×6, or ×8**
spatial scale and any arbitrary output time (**×1, ×2, ×4, ×8** temporal interpolation).

## Model Details

- **Artifact:** `obssplat.safetensors` (`80,977,916` bytes / `77.23 MiB`, 967 FP32 tensors, v0.1.0).
- **SHA-256:** `763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf`
- **Format:** Self-describing `safetensors` v1 (`format="obssplat"`, `format_version="1"`).
- **Architecture:** RAFT optical flow + RVRT-128 encoder with IART alignment + continuous B-spline
  trajectory & visibility heads + FP32 Gaussian splatting & set fusion + FiLM S2D decoder +
  continuous learned scale head (`> ×4`) + global exposure conditioning.
- **Precision Policy:** Strict IEEE FP32 (TF32 disabled) for flow lookup, trajectories, splatting,
  RGB base/outputs, and losses; BF16 with FP32 accumulation for heavy convolutions and attention.
- **License:** [Apache License 2.0](https://github.com/latrixlabs/obs-splat/blob/main/LICENSE).

## Quick Usage

```bash
pip install obs-splat
obssplat download
obssplat upscale -i input.mp4 -o output_x4t2.mp4 --scale 4 --time-scale 2
```

```python
import obssplat

model = obssplat.load_model(device="cuda")  # auto-finds ~/.cache/obssplat/obssplat.safetensors
report = obssplat.upscale_video(model, "input.mp4", "output_x4t2.mp4", scale=4, time_scale=2)
```

### LoRA Domain Adaptation (~6.7 MB Adapters, Zero Inference Overhead)

```bash
obssplat finetune --data ./my_dataset -o ./runs/my_lora \
  --lora --lora-rank 16 --steps 3000 --tensorboard

obssplat upscale -i input.mp4 -o adapted.mp4 \
  --lora ./runs/my_lora/final.lora.safetensors
```

## Results & Multi-Platform Throughput

End-to-end host-to-host throughput (`uint8` RGB in → `uint8` RGB out, strict IEEE FP32 geometry):

| Workload | GH200 (`sm_90a`) | RTX 5090 (`sm_120`) | RTX 4090 (`sm_89`) | A100 (`sm_80`) | RTX 3090 (`sm_86`) | Grace ARM64 (32c) | Ryzen 9 9900X (12c) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **×4, 8× time** (`320×180 → 1280×720`) | **355.9 FPS** | **230.2 FPS** | **151.2 FPS** | **145.7 FPS** | **72.3 FPS** | — | — |
| **×4, 4× time** (`224×128 → 896×512`) | — | — | — | — | — | **16.41 FPS** | **11.52 FPS** |
| **×4, 1× time** (`320×180 → 1280×720` GPU / `224×128 → 896×512` CPU) | **61.5 FPS** | **50.5 FPS** | **33.8 FPS** | **30.6 FPS** | **16.2 FPS** | **3.84 FPS** | **2.61 FPS** |
| **×8, 2× time** (`240×135 → 1920×1080` GPU / `160×96 → 1280×768` CPU) | **215.3 FPS** | **172.0 FPS** | **117.0 FPS** | **93.0 FPS** | **58.8 FPS** | **17.63 FPS** | **12.68 FPS** |
| **×2, 1× time tiled** | **5.19 FPS** (720p→1440p) | **3.86 FPS** (720p→1440p) | **2.42 FPS** (720p→1440p) | **2.43 FPS** (720p→1440p) | **1.16 FPS** (720p→1440p) | **2.71 FPS** (464×180→928×360) | **2.14 FPS** (464×180→928×360) |

Clean protocol PSNR-Y (RMS Table 1): GoPro **33.63 / 32.92 dB** (C/A), Adobe240 **33.56 / 32.84 dB**
(C/A), Vid4 **27.04 dB**. Real-world degraded ×4 board gains up to **+3.64 dB** on exposure blur
(`exp7`) and **+2.21 dB** on night camera footage over clean-trained weights.

## Training Data

ObsSplat was trained on our private dataset. None of the evaluation videos (GoPro test, Adobe240
test and valid, Vid4, BSD, FANVID) is part of it.

## Intended Use & Limitations

- **Intended Use:** Video super-resolution, deblurring, compression-artifact recovery, and smooth
  frame interpolation on real camera, security, handheld, drone, dashcam, and archival footage.
- **Limitations:** Extreme motion blur or severe occlusion beyond the local temporal window may
  soften fine text/details, and heavy compression/night noise can cause confident wrong characters
  on small text or plates. Use `--scene-cut` (enabled automatically for `--time-scale > 1`) on
  multi-shot videos to prevent cross-cut interpolation artifacts.

## Citation

```bibtex
@software{kultur2026obssplat,
  author  = {K{\"u}lt{\"u}r, Hamza Yi{\u{g}}it and Sat{\i}lm{\i}{\c{s}}, Talha and G{\"u}ler, {\.I}smail},
  title   = {{ObsSplat}: continuous space-time video super-resolution for real-world footage},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/latrixlabs/obs-splat}
}
```
