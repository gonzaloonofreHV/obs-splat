# Changelog

All notable changes to **ObsSplat** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.1] - 2026-12-17

### Added
- **Windows and Triton 3.6/3.7 compatibility layer (`obssplat/utils/triton_compat.py`).**
  - Automatic detection and gating of Triton versions below `3.8.0` and Windows (`triton-windows`):
    disables Linux/3.8-only Gluon kernels, TMA descriptors, and Windows-unsafe CUDA graphs
    automatically while keeping fast portable Triton kernels active.
  - On Windows (`backend="auto"`), runs a cached ~1 ms Triton CUDA smoke probe on first use and
    automatically falls back to the Pure PyTorch CUDA backend if `libtriton` fails to compile.
  - Explicit CUDA backend selection (`auto`, `triton`, `pytorch`) via `load_model(..., backend=...)`,
    CLI `--backend`, ComfyUI Loader `backend` dropdown, and `OBSSPLAT_BACKEND` (plus optional
    `OBSSPLAT_GLUON`, `OBSSPLAT_TMA`, and `OBSSPLAT_CUDA_GRAPHS` overrides).
- **VRAM-aware auto-tiling (`tile="auto"` / ComfyUI `tile=0`) and 4K/8K CPU canvas stitching.**
  - Automatically selects the largest safe tile size (`448 → 384 → 320 → 256 → 192 → 128`) from
    live free GPU VRAM and active backend (`triton+gluon`, portable `triton`, or `pytorch`).
  - Automatically stitches ultra-high-resolution outputs (such as 1080p → 8K ×4) in CPU RAM when
    the FP32 stitch canvas would crowd GPU VRAM, enabling 1080p → 4K and 1080p → 8K workflows on
    12–16 GB GPUs without GPU OOM.
- **Drag-and-drop ComfyUI workflows (`integrations/comfyui/workflows/`).**
  - `obssplat_video_upscale_core.json` (100% built-in ComfyUI core nodes, zero extra packs).
  - `obssplat_video_upscale_vhs.json` (VideoHelperSuite load/combine pipeline).
  - `obssplat_roi_zoom_vhs.json` (×8 region-of-interest zoom pipeline).
- **ComfyUI node pack upgrades (`integrations/comfyui/nodes.py`).**
  - Native `comfy.model_management` integration (`unload_all_models`, `soft_empty_cache`, cancel
    checks), live `comfy.utils.ProgressBar` updates, `ComfyUI/models/obssplat/` lookup via
    `folder_paths`, optional `auto_download`, `offload_to_cpu` (clears encode graphs and moves
    weights to CPU after execution), `backend` selector, and `tile=0` (`Auto VRAM`).
- **PyTorch ≤ 2.8 precision & matmul compatibility.**
  - Clean fallback to legacy `allow_tf32 = False` when `torch.backends.fp32_precision` is absent
    (never mixed on PyTorch 2.9+), and PyTorch < 2.10 fallback for `torch.mm(..., out_dtype=...)`
    in IART alignment.
- Enhanced `obssplat info` diagnostics reporting active `cuda_backend`, `gluon_reason`,
  `tma_available`, and `cuda_graphs_available`.

### Fixed
- **Triton 3.6/3.7 and `triton-windows` kernel compilation errors across all `@triton.jit` kernels.**
  - Unpacked all tuple `tl.constexpr` stride subscripts (eliminating `'constexpr' object is not
    subscriptable` errors in `flow/upsampling.py`, `motion/convolutions.py`, `motion/source_maps.py`,
    `rvrt/branch_flows.py`, `rvrt/shallow_input.py`, `decoders/implicit_scale.py`,
    `decoders/affine_scale.py`, `decoders/scale_tile.py`, and `motion/head_sm120.py`).
  - Removed host `triton.next_power_of_2` / `triton.cdiv` calls and non-portable `tl.clamp` inside
    `@triton.jit` kernels (`splat/kernels.py`, `splat/token_blur.py`, `fusion_pair.py`,
    `encoders/iart_triton.py`).
  - Fixed sub-kernel `BACK` constexpr compilation crash in `motion/packed.py` by launching the
    top-level directional kernel cleanly for forward and backward passes.
- **High VRAM spikes on Triton < 3.8, Windows, and Pure PyTorch CUDA fallback.**
  - Added memory-efficient per-clip BF16 RVRT `shallow_features`, `propagate`, and `reconstruction`
    when the Gluon plane bank is unavailable, cutting 20-frame 480×480 encode peak allocated VRAM
    from 41.03 GiB down to 9.30 GiB (portable Triton) and 13.03 GiB (Pure PyTorch CUDA).
  - Replaced full-frame `grid_sample` / attention materialization in `rvrt/deform_attn.py`,
    `encoders/iart_align.py`, and `decoders/scale_head.py` with row-chunked no-grad CUDA paths and
    in-place `scatter_add_` in `splat/reference.py` (cutting Pure PyTorch ×8 VRAM from 8.75 GiB to
    1.78 GiB while preserving > 57 dB PSNR parity with `triton+gluon`).
  - Guarded `EncodeGraphs` capture against low free VRAM headroom and Windows platforms, preventing
    `cudaMalloc` crashes inside shared ComfyUI sessions.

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
