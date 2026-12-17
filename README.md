<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/brand/banner-dark.svg">
    <img alt="ObsSplat by LatrixLabs" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/brand/banner-light.svg" width="100%" align="top">
  </picture>
</p>

<p align="center">
  <a href="https://docs.latrixlabs.com/obssplat/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-documentation-dark.svg"><img alt="Documentation" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-documentation-light.svg" height="44" align="top"></picture></a><a
     href="https://huggingface.co/latrixlabs/obs-splat"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-huggingface-dark.svg"><img alt="Hugging Face" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-huggingface-light.svg" height="44" align="top"></picture></a><a
     href="https://huggingface.co/spaces/hamuz/obs-splat"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-hf-demo-dark.svg"><img alt="HF Demo" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-hf-demo-light.svg" height="44" align="top"></picture></a><a
     href="https://docs.latrixlabs.com/obssplat/quick-start-guide"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-quick-start-dark.svg"><img alt="Quick Start" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-quick-start-light.svg" height="44" align="top"></picture></a><a
     href="https://docs.latrixlabs.com/obssplat/performance/protocol-results"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-results-dark.svg"><img alt="Results" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-results-light.svg" height="44" align="top"></picture></a><a
     href="https://github.com/latrixlabs/obs-splat/blob/main/CHANGELOG.md"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-changelog-dark.svg"><img alt="Changelog" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/button-changelog-light.svg" height="44" align="top"></picture></a>
</p>

ObsSplat is a continuous space-time video super-resolution model for real-world footage. One 20.21M-parameter model renders frames at ×2, ×4, ×6 or ×8 spatial scale and at any instant between two input frames, splatting observed camera pixels in strict IEEE FP32 geometry before adding a learned residual. It ships as the `obs-splat` Python package under the Apache-2.0 license.

## Visual examples

<table>
  <thead>
    <tr>
      <th width="22%">Input</th>
      <th width="26%">Bicubic ×8</th>
      <th width="26%">ObsSplat ×8</th>
      <th width="26%">Ground Truth</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plate-context.webp" width="100%" alt="GoPro test license plate 136p input"><br>
        <a href="examples/videos/gopro_plate.mp4"><code>gopro_plate.mp4</code></a><br><sub>GOPR0854_11_00 · 240×136 → 1920×1088</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plate-bicubic.webp" width="100%" alt="GoPro license plate bicubic ×8 crop"><br>
        <sub>26.03 dB PSNR-Y</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plate-obssplat.webp" width="100%" alt="GoPro license plate ObsSplat ×8 crop"><br>
        <sub><strong>32.56 dB</strong> (+6.53 dB)</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plate-gt.webp" width="100%" alt="GoPro license plate 720p ground truth crop"><br>
        <sub>Reference (720p)</sub>
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/street-context.webp" width="100%" alt="GoPro test street storefront 90p input"><br>
        <a href="examples/videos/gopro_street.mp4"><code>gopro_street.mp4</code></a><br><sub>GOPR0384_11_05 · 160×90 → 1280×720</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/street-bicubic.webp" width="100%" alt="GoPro street storefront bicubic ×8 crop"><br>
        <sub>24.70 dB PSNR-Y</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/street-obssplat.webp" width="100%" alt="GoPro street storefront ObsSplat ×8 crop"><br>
        <sub><strong>27.42 dB</strong> (+2.72 dB)</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/street-gt.webp" width="100%" alt="GoPro street storefront 720p ground truth crop"><br>
        <sub>Reference (720p)</sub>
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/flowers-context.webp" width="100%" alt="GoPro test hibiscus flowers 90p input"><br>
        <a href="examples/videos/gopro_flowers.mp4"><code>gopro_flowers.mp4</code></a><br><sub>GOPR0396_11_00 · 160×90 → 1280×720</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/flowers-bicubic.webp" width="100%" alt="GoPro flowers bicubic ×8 crop"><br>
        <sub>21.84 dB PSNR-Y</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/flowers-obssplat.webp" width="100%" alt="GoPro flowers ObsSplat ×8 crop"><br>
        <sub><strong>23.41 dB</strong> (+1.57 dB)</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/flowers-gt.webp" width="100%" alt="GoPro flowers 720p ground truth crop"><br>
        <sub>Reference (720p)</sub>
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plaza-context.webp" width="100%" alt="GoPro test plaza 90p input"><br>
        <a href="examples/videos/gopro_plaza.mp4"><code>gopro_plaza.mp4</code></a><br><sub>GOPR0384_11_00 · 160×90 → 1280×720</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plaza-bicubic.webp" width="100%" alt="GoPro plaza bicubic ×8 crop"><br>
        <sub>25.24 dB PSNR-Y</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plaza-obssplat.webp" width="100%" alt="GoPro plaza ObsSplat ×8 crop"><br>
        <sub><strong>26.96 dB</strong> (+1.73 dB)</sub>
      </td>
      <td align="center">
        <img src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/examples/plaza-gt.webp" width="100%" alt="GoPro plaza 720p ground truth crop"><br>
        <sub>Reference (720p)</sub>
      </td>
    </tr>
  </tbody>
</table>

Direct ×8 upscales (`obssplat upscale --scale 8`) of held-out [GoPro](https://seungjunnah.github.io/Datasets/gopro) test clips (Nah et al., CVPR 2017; downsampled to 90p–136p @ 30 fps, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) in [`examples/videos/`](examples/videos/), with no post-processing. Crop PSNR-Y is measured against the original 720p ground truth (area-downscaled where >720p). Click any crop to view at full resolution.

## Performance

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/comparison-dark.svg">
    <img alt="ObsSplat real-world degradation PSNR-Y board and GH200 / RTX 5090 end-to-end inference throughput" src="https://raw.githubusercontent.com/latrixlabs/obs-splat/main/docs/_static/readme/comparison-light.svg" width="100%" align="top">
  </picture>
</p>

On the clean protocol of RMS Table 1 (×4 space, ×8 time; ×2 time on Vid4), PSNR-Y in dB for Center (C) and Average (A):

| Model | GoPro C | GoPro A | Adobe240 C | Adobe240 A | Vid4 |
|---|---:|---:|---:|---:|---:|
| [V3](https://arxiv.org/abs/2509.26325) | 32.96 | 32.26 | 32.91 | 32.29 | 26.76 |
| [RMS](https://arxiv.org/abs/2610.38499) | 33.40 | 32.54 | 33.55 | 32.78 | 26.87 |
| **ObsSplat** | **33.63** | **32.92** | **33.56** | **32.84** | **27.04** |

V3 and RMS rows are from the RMS paper (trained on Adobe240); ObsSplat is trained on our private dataset and achieves lower AlexNet LPIPS across all five columns.

End-to-end throughput (`uint8` RGB host-to-host, FPS):

| Workload | GH200 | RTX 5090 |
|---|---:|---:|
| ×4 space, ×8 time (`320×180 → 1280×720`) | 355.9 | 230.2 |
| ×4 space, ×1 time (`320×180 → 1280×720`) | 61.5 | 50.5 |
| ×8 space, ×2 time (`240×135 → 1920×1080`) | 215.3 | 172.0 |
| ×2 space, tiled (`1280×720 → 2560×1440`) | 5.19 | 3.86 |

Full benchmarks for RTX 4090, A100, RTX 3090, CPUs, real-world degradations (BSD, FANVID), and methodology are in the documentation: [Protocol Results](https://docs.latrixlabs.com/obssplat/performance/protocol-results), [Real-World Results](https://docs.latrixlabs.com/obssplat/performance/real-world-results) and [Throughput](https://docs.latrixlabs.com/obssplat/performance/throughput).

## Installation

```bash
pip install obs-splat
obssplat download
```

Install a CUDA or CPU build of PyTorch and torchvision first, and keep `ffmpeg` on `PATH` (Linux or Windows, Python 3.10+). One wheel covers NVIDIA GPUs and CPUs and selects its backend at runtime — Triton with Gluon on Linux Triton 3.8+, portable Triton on Triton 3.6/3.7 and Windows (`triton-windows`), or Pure PyTorch CUDA (`--backend pytorch`) with zero Triton dependency. Run `obssplat info` to inspect the active kernels. See [Installation](https://docs.latrixlabs.com/obssplat/installation/install) for optional extras (`eval`, `hub`, `logging`, `ui`, `all`) and Docker images.

## Usage

```bash
obssplat upscale -i examples/videos/gopro_plate.mp4 -o output_x8.mp4 --scale 8
```

[`examples/videos/`](examples/videos/) includes four held-out GoPro test clips downsampled to 90p–136p @ 30 fps (`gopro_plate.mp4`, `gopro_street.mp4`, `gopro_flowers.mp4`, `gopro_plaza.mp4`; [CC BY 4.0](examples/videos/LICENSE.txt)).

```python
import obssplat

model = obssplat.load_model()
report = obssplat.upscale_video(model, "examples/videos/gopro_plate.mp4", "output_x8.mp4", scale=8)

# Streaming iterator over uint8 RGB frames [H, W, 3]
for chunk in obssplat.upscale_stream(model, frames, scale=4, time_scale=2):
    ...  # [n, 4H, 4W, 3] uint8 RGB
```

Fine-tune or adapt to a specific camera with a 6.76 MiB LoRA adapter:

```bash
obssplat prepare -i ./raw_videos -o ./my_dataset --max-height 720
obssplat finetune --data ./my_dataset -o ./runs/my_lora --lora --steps 3000
```

See the [Quick Start](https://docs.latrixlabs.com/obssplat/quick-start-guide), [Fine-Tuning Guide](https://docs.latrixlabs.com/obssplat/finetuning/guide), [Web Studio & ComfyUI](https://docs.latrixlabs.com/obssplat/features/web-studio-and-comfyui) (`apps/`, `integrations/comfyui/` with ready-to-import workflows), and [CLI Reference](https://docs.latrixlabs.com/obssplat/reference/cli).

## Citation

```bibtex
@software{kultur2026obssplat,
  author  = {K{\"u}lt{\"u}r, Hamza Yi{\u{g}}it and Sat{\i}lm{\i}{\c{s}}, Talha and G{\"u}ler, {\.I}smail},
  title   = {{ObsSplat}: continuous space-time video super-resolution for real-world footage},
  year    = {2026},
  version = {0.1.1},
  url     = {https://github.com/latrixlabs/obs-splat}
}
```

## Acknowledgements

- [Residual Motion Splatting](https://arxiv.org/abs/2610.38499) by Herfeld et al. and [V3](https://github.com/prs-eth/v3) by Becker et al. ([arXiv:2509.26325](https://arxiv.org/abs/2509.26325)).
- [RVRT](https://github.com/JingyunLiang/RVRT), [IART](https://github.com/kai422/IART), [RAFT](https://github.com/princeton-vl/RAFT) (via torchvision), [VideoINR](https://github.com/Picsart-AI-Research/VideoINR-Continuous-Space-Time-Super-Resolution), and [LPIPS](https://github.com/richzhang/PerceptualSimilarity).
- Evaluation benchmarks: [Adobe240](https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/), [GoPro](https://seungjunnah.github.io/Datasets/gopro), Vid4, [BSD](https://github.com/zzh-tech/ESTRNN), and [FANVID](https://arxiv.org/abs/2506.07304).

## License

Code and weights: [Apache License 2.0](https://github.com/latrixlabs/obs-splat/blob/main/LICENSE). Sample clips in [`examples/videos/`](examples/videos/) and visual example crops are derived from the GoPro dataset under [CC BY 4.0](examples/videos/LICENSE.txt). See [Model Card](MODEL_CARD.md), [Contributing](CONTRIBUTING.md), and [Security](SECURITY.md).
