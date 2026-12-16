# Testing

A change is checked in four ways: Ruff, the CPU unit suite, the GPU suite on CUDA hardware, and the documentation build. CI runs everything except the GPU suite on every pull request; GPU tests run on a machine with an NVIDIA GPU. Install the development tools first, in an environment that already has a CUDA or CPU build of PyTorch:

```bash
pip install -e ".[dev]"
```

The `dev` extra adds `pytest`, `ruff` and `build`. Tests that need `lpips` or FFmpeg skip without them; install `obs-splat[eval]` and FFmpeg to run those too.

## Test layout

| Path | Tests | Runs on |
|---|---:|---|
| [`tests/unit/`](https://github.com/latrixlabs/obs-splat/blob/main/tests/unit) | 371 | CPU. CUDA is never required. |
| [`tests/gpu/`](https://github.com/latrixlabs/obs-splat/blob/main/tests/gpu) | 206 | A CUDA GPU. Skipped without one. |
| [`tests/conftest.py`](https://github.com/latrixlabs/obs-splat/blob/main/tests/conftest.py) | | Skip rules and one fixture shared by both suites |

The tests build small model configurations with random weights in a temporary directory, so they do not need the released weights file or a dataset.

`conftest.py` does two things. At collection time it marks every test under `tests/gpu/` as skipped when `torch.cuda.is_available()` is false, and every test module that imports `obssplat.cpu.modules` or `obssplat.cpu.ops` as skipped when the CPU has no SVE with BF16. Its autouse fixture calls `torch._dynamo.reset()` after each test, so a test that compiles a function does not leave compiled graphs behind for the next one.

All skip conditions, from `conftest.py` and from the test modules:

| Condition | Skip reason | Tests |
|---|---|---|
| No CUDA GPU | `needs a CUDA GPU` | All of `tests/gpu/` |
| CPU without SVE and BF16 | `needs aarch64 SVE+BF16 CPU` | Grace CPU kernels (`tests/unit/test_cpu_*.py` that use the native ops) |
| CPU without AVX2 and FMA | `needs AVX2 + FMA` | x86_64 CPU kernels (`tests/unit/test_x86_*.py`) |
| GPU of another architecture | `requires Ada`, `requires sm_120`, `requires Hopper TMA im2col`, … | Kernels specific to `sm_89`, `sm_120` or `sm_90` |
| `ffmpeg` or `ffprobe` not on `PATH` | `needs ffmpeg and ffprobe` | Video files, audio, codecs and multi-GPU stitching |
| `lpips` not installed | `lpips package not installed` | The LPIPS loss |

## Running the tests

Run from the repository root. `pyproject.toml` sets `testpaths = ["tests"]` and `addopts = "-q"`.

| Task | Command |
|---|---|
| Both suites | `python -m pytest` |
| CPU unit suite | `python -m pytest tests/unit` |
| GPU suite | `python -m pytest tests/gpu` |
| One file | `python -m pytest tests/gpu/test_kernels.py` |
| One test | `python -m pytest tests/gpu/test_kernels.py::test_splat_matches_reference` |
| One parametrized case | `python -m pytest "tests/gpu/test_kernels.py::test_splat_matches_reference[hw0]"` |
| By keyword | `python -m pytest tests/unit -k lora` |
| Show skip reasons | add `-ra` |
| Full output, as in CI | `python -m pytest -o addopts= -ra tests/unit` |

`-o addopts=` clears the default `-q`; `python -m pytest -o addopts= --collect-only -q` lists every test ID.

Below is the CPU unit suite on a GH200 with the GPU hidden (`CUDA_VISIBLE_DEVICES=""`), as on a CI runner. The 66 skipped tests are the x86_64 kernel tests; on an x86_64 machine the Grace kernel tests skip instead:

```text
$ python -m pytest tests/unit -ra
...
SKIPPED [3] tests/unit/test_x86_splat.py:12: needs AVX2 + FMA
SKIPPED [4] tests/unit/test_x86_stl.py:15: needs AVX2 + FMA
SKIPPED [2] tests/unit/test_x86_stl.py:42: needs AVX2 + FMA
SKIPPED [3] tests/unit/test_x86_swin_stage.py:13: needs AVX2 + FMA
SKIPPED [3] tests/unit/test_x86_winograd.py:11: needs AVX2 + FMA
SKIPPED [3] tests/unit/test_x86_winograd_multi.py:11: needs AVX2 + FMA
305 passed, 66 skipped, 2 warnings in 187.19s (0:03:07)
```

The two warnings come from torchvision when `lpips` loads AlexNet. A keyword selection:

```text
$ python -m pytest tests/unit -k lora
.....                                                                    [100%]
5 passed, 366 deselected in 37.38s
```

Without a GPU, the GPU suite is skipped at collection:

```text
$ CUDA_VISIBLE_DEVICES="" python -m pytest tests/gpu
ssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss [ 34%]
ssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss [ 69%]
ssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss           [100%]
206 skipped in 0.18s
```

A skip is not a pass. A change to a kernel of one architecture needs a run on that architecture: the Ada tests skip on Hopper, and the Hopper tests skip on Blackwell.

## Kernel equivalence tests

Every Triton, Gluon and C++ kernel has a PyTorch reference in the package, and a test runs both on the same seeded inputs. The tolerance depends on what the kernel is allowed to change:

| Kind of kernel | Check | Examples |
|---|---|---|
| Same FP32 arithmetic, rearranged | Bit-exact: `torch.equal`, or `assert_close(..., atol=0, rtol=0)` | FiLM and skip epilogues; the `sm_120` head convolutions; recorded CUDA graph encodes against eager encodes; the Charbonnier loss gradient |
| FP32 kernels with a different reduction order | Maximum error relative to the largest reference value below `1e-5` for outputs and `1e-4` for gradients (GPU); `assert_close` with `rtol` `1e-5` to `1e-6` (CPU) | Triton splat forward and backward; deformable attention; the C++ FP32 convolution, splat and scale-head MLP |
| BF16 operands with FP32 accumulation | Bounds on the mean and the maximum absolute error | Ada direct convolutions: mean below `1e-5`, maximum below `0.063`; Triton window attention against SDPA under BF16 autocast: maximum below `0.05`; C++ BF16 window attention and fused MLP: `rtol` and `atol` `2e-2` |

A differentiable kernel is checked in both directions. The splat test, for example, compares the output and its log-normalizer with the reference, then the gradients with respect to the payload, the positions and the weights:

```python
x_ref, log_ref = reference.splat(payload, pos, weight, hw)
x, log = kernels.splat(payload, pos, weight, hw)
assert _rel(x, x_ref) < 1e-5 and _rel(log, log_ref) < 1e-5
grads_ref = torch.autograd.grad((x_ref.sum() + log_ref.sum()), (payload, pos, weight))
grads = torch.autograd.grad((x.sum() + log.sum()), (payload, pos, weight))
for got, want in zip(grads, grads_ref, strict=True):
    assert _rel(got, want) < 1e-4
```

where `_rel(a, b)` is `max|a − b| / max|b|` in FP64. The inputs include the cases that kernels get wrong: partial tiles at the frame edges, odd widths, channel counts that are not a multiple of the vector width, points outside the frame, coincident points and samples with zero weight.

Tests above the kernel level check that a faster path computes the same frames:

- Streaming against a whole-clip upscale, bit for bit: 3, 6, 7 and 13 frames at ×2 space with ×1 time and at ×4 space with ×2 time, with per-frame exposure; tiled and ROI streaming on CPU; streaming under CUDA graphs on GPU.
- Base weights loaded with an adapter against the merged weights file, bit for bit on GPU.
- CPU inference on a host without a native backend, which must run without compiling a C++ extension.
- Every dispatcher that imports a Gluon module guards the import, so `import obssplat` works with a Triton build without Gluon or `TensorDescriptor`.

See [Numerics & Precision](/architecture/numerics-and-precision) for the precision rules the references encode.

## Other unit tests

| Area | Files | What is checked |
|---|---|---|
| API and runtime | `test_api.py`, `test_render_*.py`, `test_pipeline_tail.py` | Configuration checks, weights round trip, tiles covering the frame with blend weights summing to one, input validation, round-half-up quantization |
| Streaming and video I/O | `test_streaming_and_video_io.py` | Scene-cut splitting without ghost frames and with the exact frame count; audio, codecs, PNG output and batch folders through the CLI |
| Data preparation | `test_data_prepare.py` | Duplicate and shot-cut detection, HR, paired and segment-split datasets, split leakage detection |
| Fine-tuning | `test_finetune_*.py`, `test_loggers.py` | Degradation, losses, freezing, exact resume, paired data, flow unfreezing, TensorBoard and Weights & Biases loggers |
| LoRA | `test_lora.py` | Exact forward, backward and merge of LoRA layers, target presets, stacking, a config mismatch, exact resume, the example recipe |
| Evaluation and CLI | `test_eval_and_cli.py` | Metrics, `obssplat info`, and `prepare`, `inspect`, `finetune` and `evaluate` end to end |
| Multi-GPU and LPIPS | `test_lpips_and_multi_gpu.py` | Segment plans that cover every output frame exactly once, GPU list parsing, lossless stitching with audio, the LPIPS loss |
| Packaging and release | `test_packaging_and_weights.py`, `test_triton_compat.py`, `test_integrations_and_release.py` | Weights metadata, the default cache path, the built-in SHA-256 check, Web Studio and ComfyUI nodes, release files, version consistency and pinned workflow actions |

## GPU tests

`tests/gpu/` holds the Triton and Gluon kernel tests, the architecture-specific paths for Hopper (`sm_90`), Blackwell (`sm_120`), Ada Lovelace (`sm_89`) and Ampere (`sm_80`, `sm_86`), CUDA graph capture, RAFT inference, LoRA training with the Triton backward pass and `torch.compile`, and a CUDA fine-tuning step. Tests for one architecture compare `torch.cuda.get_device_capability()` with their target and skip otherwise, so a full run on one GPU covers the portable tests and that GPU's own kernels.

```bash
python -m pytest tests/gpu -ra
```

## Lint and format

Ruff checks style and formatting with the configuration in `pyproject.toml`: line length 110, target Python 3.10, rule sets `E4`, `E9`, `F`, `W`, `I`, `UP` and `B`.

```text
$ ruff check obssplat benchmarks tests integrations apps
All checks passed!
$ ruff format --check obssplat benchmarks tests integrations apps
226 files already formatted
```

`ruff format obssplat benchmarks tests integrations apps` rewrites the files in place.

## Continuous integration

[`.github/workflows/ci.yml`](https://github.com/latrixlabs/obs-splat/blob/main/.github/workflows/ci.yml) runs on pull requests to `main`, on pushes to `main` and on manual dispatch. A newer push to a pull request cancels its running workflow; runs on `main` are never cancelled. Actions are pinned to full commit SHAs.

| Job | Runner | Python |
|---|---|---|
| Documentation | Hosted Ubuntu, Node.js 22 | |
| Lint, unit tests and wheel, `x86_64` | `ubuntu-24.04` | 3.10 |
| Lint, unit tests and wheel, `x86_64` | `ubuntu-24.04` | 3.12 |
| Lint, unit tests and wheel, `arm64` | `ubuntu-24.04-arm` | 3.12 |

The documentation job installs the pinned npm dependencies and builds the site, which fails on a dead link. Each test job:

1. Installs FFmpeg, `g++` and `ninja-build`, the CPU build of PyTorch and torchvision, the base dependencies, `pytest`, `ruff`, `build` and `twine`, then the package in editable mode.
2. Runs `ruff check` and `ruff format --check`.
3. Runs `python -m pytest -o addopts= -ra tests/unit`.
4. Builds the wheel and the sdist, runs `twine check`, and checks that both contain the two C++ sources.
5. Installs the wheel in a fresh virtual environment and runs `obssplat info` and `obssplat --help`.

CI has no GPU, so `tests/gpu/` is skipped there, and `lpips` is not installed. On the `x86_64` runners the Grace kernel tests skip, and on the `arm64` runner the x86_64 kernel tests skip. Run the GPU suite yourself for any change to a CUDA kernel, the model, the runtime or fine-tuning, and say in the pull request which GPUs it ran on.

## Documentation build

The site is built with VitePress and requires Node.js 20 or later. `make` installs the pinned npm dependencies on first use and writes the static site to `docs/build/html`:

```bash
make -C docs html      # production build (fails on dead links)
make -C docs dev       # live-reload server at http://localhost:5173/obssplat/
make -C docs preview   # serve the production build locally
make -C docs clean     # remove build output and caches
```

Pages are Markdown files in `docs/source/`; the sidebar comes from `docs/.vitepress/sections.ts`. Links between pages use site-root paths without `.md`, such as `/finetuning/lora`. [Building & Releasing](/developer/building-and-releasing#documentation-site) describes how versions of the site are published.
