# AGENTS.md

ObsSplat is a PyTorch model for continuous space-time video super-resolution of real-world footage:
from a low-resolution video it renders frames at ×2, ×4, ×6 or ×8 spatial scale and at any instant
between input frames. This repository is the public Apache-2.0 release: inference, dataset
preparation, fine-tuning, LoRA adapters, evaluation, Gradio Web Studio, and ComfyUI integration. It
holds one model, called **ObsSplat**, and nothing else. The Python package is `obssplat`; the
reference hardware is the NVIDIA GH200 (Hopper, `sm_90a`), with native backends for Blackwell
(`sm_120`), Ada Lovelace (`sm_89`), Ampere (`sm_80`, `sm_86`), ARM64 Grace (SVE/NEON), and x86_64
(AVX-512 BF16 / AVX2+FMA3).

## Rules

- **Scope.** Inference, dataset preparation, fine-tuning, LoRA adaptation, and evaluation of the
  released model. No pre-training pipelines, experiment queues, dashboards or research records; no
  other model variants.
- **Public by default.** Everything here is published. No internal host names, user names, IP
  addresses, absolute paths of a development machine, credentials, run identifiers or references to
  private repositories, decision logs or internal phase names.
- **Training data.** Never name, list or hint at the data ObsSplat was trained on (sources, mixes,
  ratios, excluded splits). Say "our private dataset". Evaluation benchmarks (GoPro test, Adobe240
  test / valid, Vid4, BSD, FANVID) may be named.
- **License.** Apache-2.0. Add only code you wrote or code under a license compatible with Apache-2.0,
  with its notice. No non-commercial (CC BY-NC) code, and no prebuilt extension from such code.
- **Fidelity first.** The output must stay the released model's function. A faster path is acceptable
  only if its frames match the reference implementation within the accuracy of an exact
  reimplementation (different kernels, fusion, compilation, reduction order). Changing what the model
  computes (fewer RAFT iterations, a shorter encoder window, other tiling, dropped inputs, lower
  precision of geometry) is not an optimization.
- **Numerics.**
  - Entry points call `obssplat.utils.precision.use_ieee_fp32()` before GPU work (`load_model` does);
    no TF32, no global fast-math, no `allow_tf32` flags.
  - Coordinates, trajectories, splat accumulation and normalisation, visibility weights, the RGB
    base, losses, and the final RGB stay FP32 outside autocast.
  - Heavy convolutions, linears and attention run in BF16 autocast.
  - Kernels that take BF16 inputs accumulate in FP32.
- **Kernels.** Every Triton, Gluon, or C++ SIMD kernel has a PyTorch reference in the package and a
  test comparing them. Expose ops through `torch.library` (`custom_op` / `triton_op`) with a
  `register_fake`, so `torch.compile(fullgraph=True)` keeps working. Guard optional Gluon /
  `TensorDescriptor` imports with `try ... except (ImportError, AttributeError)` so standard Triton
  installations degrade cleanly. Nothing compiles at import time.
- **No hidden state across calls.** `upscale` computes its output from its inputs and the weights. No
  caching of outputs, inputs or intermediate results across calls or processes.
- **Weights.** `load_model` reads an ObsSplat v1 safetensors file (`obssplat/weights.py`) and optional
  `obssplat_lora` v1 `.lora.safetensors` adapters (`obssplat/lora.py`); weight files are not in git.
  Keep both formats and state-dict keys stable: released weights must keep loading.

## Layout

| Path | Contents |
|---|---|
| `obssplat/api.py` | `load_model`, `upscale`, `upscale_stream`, `upscale_video`, runtime configuration |
| `obssplat/cli.py` | Unified CLI: `upscale`, `inspect`, `prepare`, `finetune`, `evaluate`, `merge-lora`, `ui`, `info`, `download` |
| `obssplat/weights.py` | v1 `safetensors` weights format, cache resolution, SHA-256 download verification |
| `obssplat/lora.py` | Native zero-dependency LoRA training, stacking, and zero-overhead FP32 merging |
| `obssplat/video_io.py` | OpenCV/FFmpeg HDR10/HLG & rotation decode, single-pass audio mux, modern codecs |
| `obssplat/models/` | RAFT flow, RVRT + IART encoder, motion, splat, fusion, FiLM S2D decoder, scale head, Hopper/Blackwell/Ada kernels |
| `obssplat/cpu/` | ARM64 Grace (SVE/NEON/BFMMLA) & x86_64 (AVX-512 BF16 / AVX2+FMA3) C++20 JIT kernels |
| `obssplat/runtime/` | Spatial tiling, ROI rendering, shared-pool `EncodeGraphs`, $O(1)$ streaming, multi-GPU worker orchestration |
| `obssplat/data/` | Media inspection (`probe.py`), dataset preparation (`prepare.py`), and integrity validation |
| `obssplat/finetune/` | Fine-tuning engine, camera/codec degradation, VRAM presets, Charbonnier/LPIPS losses, TensorBoard/W&B loggers |
| `obssplat/eval/` | Base vs fine-tuned vs bicubic evaluation (PSNR-Y, SSIM-Y, tOF, optional LPIPS) |
| `obssplat/ui/` & `apps/` | Interactive Gradio Web Studio (`obssplat ui`, Hugging Face Spaces entrypoint) |
| `integrations/comfyui/` | Native ComfyUI custom nodes (`ObsSplatLoader`, `ObsSplatUpscale`, `ObsSplatUpscaleROI`) |
| `benchmarks/` | End-to-end throughput harness (`inference.py`) and README chart renderer |
| `docs/` | Documentation site (VitePress): pages in `docs/source/`, sidebar in `docs/.vitepress/sections.ts`, README assets in `docs/_static/` |
| `tests/` | CPU unit tests (`tests/unit`) and GPU tests (`tests/gpu`, skipped without CUDA) |

## Commands

| Task | Command |
|---|---|
| Install (with a CUDA or CPU build of PyTorch already installed) | `pip install -e ".[dev]"` |
| Lint and format | `ruff check obssplat benchmarks tests integrations apps` and `ruff format --check obssplat benchmarks tests integrations apps` |
| CPU tests | `python -m pytest tests/unit` |
| GPU tests | `python -m pytest tests/gpu` |
| Download weights | `obssplat download` |
| Upscale a video | `obssplat upscale -i in.mp4 -o out.mp4 -s 4 -t 2` |
| Prepare a dataset | `obssplat prepare -i ./raw_videos -o ./my_dataset --max-height 720` |
| Fine-tune with LoRA | `obssplat finetune --data ./my_dataset -o ./runs/lora --lora --steps 3000` |
| Throughput | `python -m benchmarks.inference --weights obssplat.safetensors --input clips.npz` |
| Build or preview the documentation (Node.js 20+) | `make -C docs html` (fails on dead links) or `make -C docs dev` |

## Documentation

The site at https://docs.latrixlabs.com/obssplat/ is built from `docs/source/`. Register every new
page in `docs/.vitepress/sections.ts`, which drives the sidebar, the home page index and the cards
of parent pages. Pages are in US English with one `#` title and descriptive, unnumbered headings;
link other pages by site-root path without `.md`. Signatures, flags and defaults must match the
code, and every number must come from a measurement in the repository or a command shown on the
page. Update the affected pages in the same change as the code.

## Style

Python ≥ 3.10, ruff (line length 110). `from __future__ import annotations` and type hints on public
functions. Docstrings and comments explain the code as it stands; the history of a change goes in the
commit message. Commit titles follow `type(scope): description`, one concern per commit.
