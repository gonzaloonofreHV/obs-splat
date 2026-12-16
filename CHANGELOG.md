# Changelog

All notable changes to **ObsSplat** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-16

### Added
- Unified continuous space-time video super-resolution model (**ObsSplat**, 20.21M parameters)
  supporting `×2`, `×4`, `×6`, and `×8` spatial scaling and arbitrary temporal interpolation (`×1`,
  `×2`, `×4`, `×8`) with strict IEEE FP32 geometry.
- Multi-platform native inference kernels with automatic runtime dispatch and standard Triton /
  PyTorch fallbacks:
  - NVIDIA Hopper (`sm_90a`: TMA + WGMMA + CUDA graphs)
  - NVIDIA Blackwell (`sm_120`: TMA + `mma_v2` + pipelined D2H)
  - NVIDIA Ada Lovelace (`sm_89`: staged `cp.async` + `mma_v2` FiLM/branch/head convs, FP32 affine
    scale head, L2-banded splat/fusion, overlapping-window shallow feature sharing, and shared-pool
    `EncodeGraphs` for 24 GB VRAM tiled 1440p)
  - NVIDIA Ampere (`ampere_sm80` for A100 / `sm_80` and `ampere_sm86` for RTX 3090 / A40 / `sm_86`:
    eight-warp 128-row `cp.async` + `mma_v2` FiLM convolutions with `K=64` on 164 KiB `sm_80` and
    `K=32` on `sm_86` and large tiles, `cp.async` RVRT branch/window/guided/head kernels,
    L2-calibrated guided sampling bands, unbanded set fusion, overlapping-window shallow feature
    sharing, FP32 affine scale head, and pipelined pinned device-to-host copies)
  - ARM64 Grace (C++20 SVE/NEON/BFMMLA/Winograd)
  - x86_64 (C++20 AVX-512 BF16 / AVX-512 / portable AVX2+FMA3)
- Documentation site at https://docs.latrixlabs.com/obssplat/: quick start, installation, core
  features, fine-tuning and LoRA, architecture, performance, Python API, CLI and file format
  reference, and developer guide.
- Constant-memory streaming video super-resolution (`obssplat.upscale_stream`,
  `obssplat.upscale_video`), online scene-cut-aware interpolation, single-pass audio preservation
  (`--keep-audio` / `--no-audio`), automatic HDR10/HLG Mobius tone-mapping & orientation
  normalization, H.264 / HEVC / AV1 / ProRes / NVENC codec support, lossless PNG frame-sequence
  I/O, batch folder upscaling, ROI zoom, segment-parallel multi-GPU upscaling (`--gpus`), and live
  stderr progress/ETA.
- End-user media inspection and leakage-free dataset preparation pipeline (`obssplat inspect`,
  `obssplat prepare`) with HDR10/HLG tone-mapping, VFR normalization, duplicate removal, shot-cut
  splitting, quality filtering, contact sheets, and paired LR–HR support.
- End-to-end fine-tuning engine (`obssplat finetune`) with camera + FFmpeg codec degradation,
  calibrated VRAM presets (`8gb` to `gh200`), per-stage `torch.compile`, selective module freezing,
  optional frozen IEEE-FP32 perceptual LPIPS loss (`--loss-lpips`), DDP via `torchrun`, atomic
  exact `--resume`, and direct v1 `safetensors` EMA export.
- Native zero-dependency LoRA adapter fine-tuning (`--lora`, `obssplat_lora` v1
  `.lora.safetensors`), zero-overhead FP32 merge-on-load in `load_model` / `upscale` / `evaluate`,
  multi-adapter stacking, `obssplat merge-lora`, and `obssplat info --lora`.
- Optional TensorBoard (`--tensorboard`) and Weights & Biases (`--wandb`) fine-tuning loggers with
  exact `wandb_run_id` persistence across `--resume`.
- Evaluation suite (`obssplat evaluate` with PSNR-Y, SSIM-Y, tOF, optional LPIPS, visual panels),
  hardware/Triton/Gluon/codec diagnostics (`obssplat info`), and SHA-256-verified weights
  downloader (`obssplat download`) with automatic default cache lookup.
- Interactive Gradio Web Studio (`obssplat ui`, `apps/gradio_app.py`), ComfyUI custom nodes
  (`integrations/comfyui/`), CUDA/CPU Dockerfiles, and automated CI + GitHub/PyPI release workflows.
