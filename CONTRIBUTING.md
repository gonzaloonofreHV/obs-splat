# Contributing to ObsSplat

Thank you for your interest in contributing to **ObsSplat**! All contributions are licensed under
the [Apache License 2.0](LICENSE).

## Development Setup

Install PyTorch and torchvision matching your hardware first, then install `obs-splat` in editable
mode with development tools:

```bash
pip install -e ".[dev]"
```

Optional extras for testing additional integrations:

```bash
pip install -e ".[eval,hub,logging,ui]"
```

## Engineering & Numerics Rules

1. **Preserve the public contract.** Keep the v1 `obssplat.safetensors` and `obssplat_lora` v1
   formats, `obssplat.load_model` / `obssplat.upscale` signatures, and CLI subcommands backward
   compatible.
2. **Strict IEEE FP32 geometry.** Never enable TF32, `--use_fast_math`, or approximate transcendentals
   on coordinates, optical flow, trajectories, visibility, splat accumulation, RGB base/outputs, or
   losses. Heavy convolutions, linear projections, and attention layers use BF16 with FP32
   accumulation.
3. **Reference + test for every custom kernel.** Any new Triton, Gluon, CUDA, or C++ SIMD kernel
   must ship alongside a pure PyTorch reference, register with `torch.library.custom_op` +
   `register_fake`, never compile at import time, and pass unit/GPU numerical parity tests.
4. **Zero mandatory dependency bloat.** Keep base `dependencies` minimal (`numpy`,
   `opencv-python-headless`, `safetensors`). Optional features belong under
   `[project.optional-dependencies]`.
5. **Apache-2.0 compatibility only.** Do not copy or vendor non-Apache / non-commercial code.
6. **Training data stays private.** Do not name or describe the data ObsSplat was trained on
   anywhere (code, docs, model card, examples). Refer to it as "our private dataset".

## Running Checks Before Opening a PR

```bash
ruff check obssplat benchmarks tests integrations apps
ruff format --check obssplat benchmarks tests integrations apps
pytest tests/unit
pytest tests/gpu   # on CUDA hardware
```

## Pull Request Checklist

- [ ] Focused changes with clear commit messages (`type(scope): description`).
- [ ] Unit tests (and GPU tests if touching CUDA/Triton kernels or training) added and passing.
- [ ] `ruff check` and `ruff format --check` pass with zero warnings.
- [ ] User-visible additions documented in `CHANGELOG.md` under `[Unreleased]` and relevant docs.
