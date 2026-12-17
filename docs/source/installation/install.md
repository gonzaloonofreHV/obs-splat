# Installation

ObsSplat is one pure-Python package, `obs-splat` on PyPI, that runs on NVIDIA GPUs and on ARM64 and x86_64 CPUs. It has no compiled extension of its own in the wheel: GPU kernels are Triton (and, where available, Gluon) kernels compiled on first use, and the CPU kernels are C++ sources compiled on first use. This page covers the requirements, every way to install the package, the Docker images, the weights file, and how to check and troubleshoot the result.

## Requirements

| Component | Requirement | Notes |
|---|---|---|
| Operating system | Linux or Windows | Linux (`x86_64`, `aarch64`) and Windows (`x86_64`) |
| Python | 3.10 or later | 3.10 to 3.13 are listed in the package metadata |
| PyTorch and torchvision | PyTorch 2.7 or later, CUDA or CPU build, installed first | Not a dependency of `obs-splat`; see [Install PyTorch first](#install-pytorch-first). On PyTorch 2.9+, `load_model` uses `fp32_precision = "ieee"`; on PyTorch 2.8 and earlier it clears the legacy `allow_tf32` flags instead. torchvision provides the RAFT architecture. |
| GPU (optional) | Any CUDA GPU supported by your PyTorch build | Native Gluon kernels on Linux Triton 3.8+ for Hopper (`sm_90a`), Blackwell (`sm_120`), Ada Lovelace (`sm_89`) and Ampere (`sm_80`, `sm_86`); portable Triton kernels on Triton 3.6/3.7 and Windows (`triton-windows`); Pure PyTorch CUDA fallback (`--backend pytorch`) when Triton is absent or disabled |
| Triton (optional on CUDA) | Ships with Linux CUDA PyTorch; `triton-windows` optional on Windows | Works with Triton 3.6, 3.7, 3.8+, and `triton-windows`. Without Triton (or with `--backend pytorch`), CUDA runs Pure PyTorch kernels automatically. See [Triton, Windows and Pure PyTorch CUDA](#triton-and-gluon). |
| FFmpeg | `ffmpeg` and `ffprobe` on `PATH` | Needed for video files. HDR10 / HLG tone mapping needs the `zscale` filter (FFmpeg built with zimg). Each output codec needs its encoder: `libx264`, `libx265`, `libsvtav1`, `prores_ks` or an NVENC encoder. |
| C++ compiler (CPU inference) | `g++` with C++20 and `ninja` | Compiles the CPU kernels on first use |
| Disk | 77.2 MiB for the weights | Plus the Triton and PyTorch extension caches |

The reference environment is a GH200 in the NGC PyTorch 26.10 container: Python 3.12, PyTorch 2.15 and Triton 3.8.0.

## Install PyTorch first

PyTorch is the one dependency whose build depends on your hardware, so `obs-splat` leaves it out: installing the package never replaces a CUDA build of PyTorch with a CPU build, or the reverse. Install `torch` and `torchvision` from the [PyTorch install selector](https://pytorch.org/get-started/locally/) for your platform, for example:

```bash
# NVIDIA GPU, CUDA 12.8 wheels
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# CPU only (ARM64 or x86_64)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

In a container that already ships PyTorch, such as the NGC PyTorch images, keep its build. A constraints file stops pip from changing it when an extra pulls in a package that depends on `torch`; the CUDA Dockerfile does the same:

```bash
pip list --format=freeze | grep -iE '^(torch|torchvision|numpy|triton)==' > constraints.txt
pip install -c constraints.txt "obs-splat[all]"
```

## Install from PyPI

```bash
pip install obs-splat
```

This installs the `obssplat` command and the `obssplat` Python package, with three dependencies: NumPy, `opencv-python-headless` and `safetensors` (and `tomli` on Python 3.10, to read TOML fine-tuning recipes).

### Optional extras

| Extra | Installs | Enables |
|---|---|---|
| `eval` | `lpips` | `obssplat evaluate --lpips` and the LPIPS fine-tuning loss (`--loss-lpips`) |
| `hub` | `huggingface-hub` | `obssplat download` through the Hugging Face client instead of a plain HTTPS request |
| `logging` | `tensorboard`, `wandb` | `obssplat finetune --tensorboard` and `--wandb` |
| `ui` | `gradio>=4.0` | The Web Studio, `obssplat ui` |
| `all` | `lpips`, `huggingface-hub`, `tensorboard`, `wandb`, `gradio>=4.0` | Every optional feature |
| `dev` | `pytest`, `ruff`, `build` | Running the tests, linting and building the wheel |

Extras combine:

```bash
pip install "obs-splat[ui,hub]"
```

## Install from source

A source checkout includes what the wheel does not: the Gradio Spaces entrypoint (`apps/`), the ComfyUI nodes (`integrations/comfyui/`), the fine-tuning recipes (`examples/`), the Dockerfiles, the benchmarks and the tests. With PyTorch already installed:

```bash
git clone https://github.com/latrixlabs/obs-splat.git
cd obs-splat
pip install -e ".[dev]"
python -m pytest tests/unit      # CPU unit tests
python -m pytest tests/gpu       # GPU tests, skipped without CUDA
```

An editable install (`-e`) uses the checkout directly, so code changes take effect without reinstalling. To build a wheel instead, run `python -m build`; the wheel contains the `obssplat` package and the C++ sources of the CPU kernels.

## Docker images

The repository has two Dockerfiles. Both install FFmpeg, `g++` and `ninja`, copy the package, set `obssplat` as the entrypoint and run `obssplat info` by default.

| | `docker/Dockerfile.cuda` | `docker/Dockerfile.cpu` |
|---|---|---|
| Base image | `--build-arg BASE_IMAGE=...`, any image with PyTorch; default `pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime` | `python:3.12-slim` with the latest CPU wheels of `torch` and `torchvision` |
| Targets | NVIDIA GPUs | ARM64 Grace (SVE / NEON) and x86_64 (AVX-512 BF16, AVX-512, AVX2 + FMA3) |
| Extras | `--build-arg EXTRAS=ui,hub` (any list); the base image's PyTorch, torchvision, NumPy and Triton are pinned while extras install | None |

> [!WARNING]
> The default CUDA base image ships PyTorch 2.7.0, which predates the `fp32_precision` API that `load_model` uses. Pass a `BASE_IMAGE` with PyTorch 2.9 or later, as in the commands below.

Build from the repository root:

```bash
# CUDA, standard PyTorch image: standard Triton kernels
docker build -f docker/Dockerfile.cuda \
    --build-arg BASE_IMAGE=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime -t obssplat:cuda .

# CUDA on the NGC PyTorch container: Triton with Gluon, for the fastest Hopper, Blackwell, Ada and Ampere kernels
docker build -f docker/Dockerfile.cuda --build-arg BASE_IMAGE=nvcr.io/nvidia/pytorch:26.10-py3 -t obssplat:cuda-ngc .

# CUDA with the Web Studio
docker build -f docker/Dockerfile.cuda \
    --build-arg BASE_IMAGE=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime --build-arg EXTRAS=ui,hub -t obssplat:cuda-ui .

# CPU
docker build -f docker/Dockerfile.cpu -t obssplat:cpu .
```

The weights are not part of the image (`.dockerignore` excludes `*.safetensors`). Mount a directory that holds them, or download them once into a volume. Arguments after the image name go to `obssplat`:

```bash
# GPU: weights and video in the current directory
docker run --gpus all -v "$PWD:/data" obssplat:cuda \
    upscale -i /data/in.mp4 -o /data/out.mp4 -w /data/obssplat.safetensors --scale 4

# CPU
docker run -v "$PWD:/data" obssplat:cpu \
    upscale -i /data/in.mp4 -o /data/out.mp4 -w /data/obssplat.safetensors --device cpu
```

`--gpus` needs the NVIDIA Container Toolkit on the host. The images run as `root`, so the weights cache is `/root/.cache/obssplat` and Triton's kernel cache is `/root/.triton/cache`. Mounting volumes there keeps the weights and the compiled kernels between containers:

```bash
docker run --gpus all -v obssplat-cache:/root/.cache -v obssplat-triton:/root/.triton obssplat:cuda download
docker run --gpus all -v obssplat-cache:/root/.cache -v obssplat-triton:/root/.triton -v "$PWD:/data" \
    obssplat:cuda upscale -i /data/in.mp4 -o /data/out.mp4 --scale 4
```

[Web Studio, ComfyUI & Docker](/features/web-studio-and-comfyui#docker) shows how to serve the Web Studio from a container.

## Weights

The model is one file, `obssplat.safetensors`: 80,977,916 bytes (77.23 MiB), 967 FP32 tensors, with the model configuration in its header. Its SHA-256 digest is:

```text
763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf
```

### Download

`obssplat download` fetches the file from the Hugging Face repository [`latrixlabs/obs-splat`](https://huggingface.co/latrixlabs/obs-splat) into the cache directory. It writes to `obssplat.safetensors.part`, checks the SHA-256 digest and the ObsSplat header, and only then renames the file; a failed or corrupted download leaves nothing behind. With `huggingface-hub` installed (the `hub` extra) the download goes through the Hugging Face client and its cache; otherwise it is a plain HTTPS request with a progress line on a terminal.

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

If the destination already exists, nothing is downloaded: the file goes through the same checks and the command prints the same report. `--force` downloads it again.

| Option | Default | Meaning |
|---|---|---|
| `-o`, `--out` | `<cache dir>/obssplat.safetensors` | Destination file |
| `--url` | `$OBSSPLAT_WEIGHTS_URL` | Download from this URL instead of Hugging Face. Any URL that Python's `urllib` opens works, including `file://`. |
| `--repo-id` | `latrixlabs/obs-splat` | Hugging Face repository |
| `--filename` | `obssplat.safetensors` | File in the repository |
| `--revision` | `main` | Branch, tag or commit |
| `--sha256` | built-in v0.1.0 digest | Expected digest |
| `--no-verify` | | Skip the built-in digest check |
| `--force` | | Download even if the destination exists |

The built-in digest is checked only when the source is the default: no URL, the default repository, file name and revision. A mirror, another revision or a fine-tuned file is checked only against a digest you pass with `--sha256`:

```bash
obssplat download --url file:///srv/models/obssplat.safetensors -o weights/obssplat.safetensors \
    --sha256 763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf
```

```text
{
  "path": "weights/obssplat.safetensors",
  "bytes": 80977916,
  "sha256": "763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf"
}
```

A digest that does not match stops the download, and the partial file is deleted:

```text
ValueError: downloaded weights SHA-256 mismatch: expected 0000000000000000000000000000000000000000000000000000000000000000, got 763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf
```

To check a copy by hand, compare `sha256sum obssplat.safetensors` with the digest above. The same download is available from Python as `obssplat.download_weights(dest=None, *, url=None, repo_id=None, filename="obssplat.safetensors", revision="main", sha256=None, verify_default=True, force=False)`, which returns the path of the file.

### Cache directory and environment variables

| Variable | Effect |
|---|---|
| `OBSSPLAT_WEIGHTS` | Weights file used when no `--weights` / `weights` argument is given |
| `OBSSPLAT_CACHE_DIR` | Cache directory for the default weights file |
| `XDG_CACHE_HOME` | When `OBSSPLAT_CACHE_DIR` is not set, the cache directory is `$XDG_CACHE_HOME/obssplat` |
| `OBSSPLAT_WEIGHTS_URL` | Download URL used by `obssplat download` when `--url` is not given |
| `OBSSPLAT_BACKEND` | Default CUDA backend: `auto` (default), `triton`, or `pytorch` (Pure PyTorch CUDA, no Triton required) |
| `OBSSPLAT_GLUON` | Set `0` to disable Gluon kernels (already disabled automatically on Windows and Triton < 3.8) |
| `OBSSPLAT_TMA` | Set `0` to disable Triton TMA descriptors (already disabled automatically on Windows and Triton < 3.8) |
| `OBSSPLAT_CUDA_GRAPHS` | Set `0` to disable encode CUDA graph capture (already disabled automatically on Windows and Pure PyTorch) |

Without either cache variable the cache directory is `~/.cache/obssplat`. `obssplat upscale`, `obssplat ui`, `obssplat merge-lora` and `obssplat.load_model()` use the first of: the explicit weights argument, `$OBSSPLAT_WEIGHTS`, and `obssplat.safetensors` in the cache directory. When none exists they stop with:

```text
FileNotFoundError: no weights file given: pass a path, set OBSSPLAT_WEIGHTS, or run `obssplat download`
```

## Triton and Gluon

On a CUDA device, `load_model` selects kernels by compute capability:

| Compute capability | `obssplat info` backend | Kernels |
|---|---|---|
| 9.0 (Hopper: GH200, H200, H100) | `hopper_sm90` | Gluon TMA + WGMMA, Triton, CUDA graphs |
| 12.0 (Blackwell: RTX 5090, RTX 5080, RTX PRO Blackwell) | `blackwell_sm120` | Gluon TMA + `mma_v2`, pipelined device-to-host copies, Triton |
| 8.9 (Ada Lovelace: RTX 4090, RTX 4080, L40S, L40, L4) | `ada_sm89` | Gluon `cp.async` + `mma_v2`, overlapping window sharing, shared CUDA graph pool |
| 8.0 (Ampere: A100, A30) | `ampere_sm80` | Gluon `cp.async` + `mma_v2` (wide 128-row FiLM `K=64/32`), unbanded set fusion, overlapping window sharing |
| 8.6 (Ampere: RTX 3090, A40, RTX A6000, RTX 3080, A10) | `ampere_sm86` | Gluon `cp.async` + `mma_v2` (wide 128-row FiLM `K=32`), unbanded set fusion, overlapping window sharing, shared CUDA graph pool |
| Any other | `cuda_sm<NN>` | Portable Triton and PyTorch |

Gluon is Triton's lower-level kernel language, in the `triton.experimental.gluon` module. ObsSplat enables Gluon and TMA descriptors automatically on **Linux with Triton 3.8.0 or later**. On **Triton 3.6 / 3.7** (such as standard PyTorch wheels and Hugging Face ZeroGPU) and on **Windows (`triton-windows`)**, ObsSplat automatically disables Gluon and TMA and runs portable Triton kernels with identical IEEE FP32 geometry (> 57 dB PSNR parity with `triton+gluon`).

On **Windows** with `backend="auto"` (the default), ObsSplat runs a ~1 ms Triton CUDA smoke probe before the first GPU pass. If `triton-windows` is not installed or fails to compile, ObsSplat falls back cleanly to the **Pure PyTorch CUDA** backend (`--backend pytorch` / `OBSSPLAT_BACKEND=pytorch`) without crashing the process. You can also select the Pure PyTorch CUDA backend explicitly at any time — no Triton upgrade or reinstall is ever required.

`obssplat info` shows the active CUDA backend and Triton/Gluon status:

```text
Triton:  3.8.0 (gluon=available, backend=triton+gluon)
```

With Triton 3.6/3.7 or Windows, `obssplat info` reports `backend=triton` (portable Triton) or `backend=pytorch` (Pure PyTorch CUDA).

Nothing is compiled at import. Triton compiles each kernel the first time it runs in a new configuration, such as a new input size, and caches the result on disk (by default in `~/.triton/cache`; `TRITON_CACHE_DIR` moves it). The first run on a new input size is therefore slower: on a GH200, the [Quick Start](/quick-start-guide#upscale-a-video) example took 47.6 s with an empty Triton cache and 2.7 s on the next run.

All backends keep geometry in IEEE FP32: `load_model` disables TF32 for matrix multiplications and convolutions and, on a CUDA device, checks that FP32 results match a float64 reference before it returns. [Numerics & Precision](/architecture/numerics-and-precision) and [GPU Backends](/architecture/gpu-backends) describe both in detail.

### CPU kernels

On a CPU, `load_model(device="cpu")` compiles the C++ kernels with `torch.utils.cpp_extension` the first time a kernel runs, and PyTorch caches the build in `$TORCH_EXTENSIONS_DIR`. The kernel set depends on the CPU, read from `/proc/cpuinfo`:

| CPU | Required flags | Backend |
|---|---|---|
| ARM64 | SVE and BF16 | `grace_arm64_sve_neon` |
| x86_64 | AVX-512 F, BW, VL, DQ and AVX-512 BF16 on every core | `x86_64_avx512bf16` |
| x86_64 | AVX-512 F, BW, VL and DQ on every core | `x86_64_avx512` |
| x86_64 | AVX2 and FMA on every core | `x86_64_avx2` |
| Anything else | | `portable_pytorch` (no native kernels) |

`TORCH_NUM_THREADS`, or else `OMP_NUM_THREADS`, sets the number of PyTorch threads. [CPU Kernels](/architecture/cpu-kernels) covers the kernels themselves.

## Verify the installation

`obssplat info --json` reports the same information as the text form, machine-readable, and `-w` adds the header of a weights file:

```bash
obssplat info --json -w ~/.cache/obssplat/obssplat.safetensors
```

```text
{
  "obssplat_version": "0.1.0",
  "python": "3.12.3",
  "platform": "Linux-6.8.0-1064-nvidia-64k-aarch64-with-glibc2.39",
  "machine": "aarch64",
  "cpu_count": 72,
  "torch": "2.15.0a0+875d815502.nv26.10",
  "cuda_available": true,
  "triton_available": true,
  "triton_version": "3.8.0",
  "gluon_available": true,
  "tensorboard_available": true,
  "wandb_available": true,
  "ffmpeg_available": true,
  "ffprobe_available": true,
  "ffmpeg_encoders": [
    "h264",
    "h265",
    "av1"
  ],
  "gpus": [
    {
      "index": 0,
      "name": "NVIDIA GH200 480GB",
      "capability": "9.0",
      "backend": "hopper_sm90",
      "vram_gib": 95.0
    }
  ],
  "cpu_backend": "grace_arm64_sve_neon",
  "weights": {
    "path": "/home/user/.cache/obssplat/obssplat.safetensors",
    "size_mb": 77.23,
    "name": "ObsSplat",
    "version": "0.1.0",
    "format_version": "1",
    "encoder": "rvrt128_iart",
    "scale_head": "learned",
    "exposure_cond": "global",
    "decoder": "192x6"
  }
}
```

| Field | Meaning |
|---|---|
| `cuda_available`, `gpus` | Whether PyTorch sees a GPU, and for each one its compute capability, the backend it selects and its memory |
| `cpu_backend` | The CPU kernel set (table above) |
| `triton_available`, `triton_version`, `gluon_available` | Whether Triton and its Gluon module can be imported |
| `ffmpeg_available`, `ffprobe_available` | Whether both tools are on `PATH` |
| `ffmpeg_encoders` | Which of `libx264`, `libx265` and `libsvtav1` FFmpeg has, as `h264`, `h265`, `av1`. These are the codecs the fine-tuning degradation can simulate; `--codec` in `obssplat upscale` can also use ProRes and NVENC. |
| `tensorboard_available`, `wandb_available` | Whether the fine-tuning loggers can be used |
| `weights` | With `-w`: name, release, format version and the main architecture options from the file's header |

`--lora PATH` adds the rank, alpha, targets and module count of a LoRA adapter; see [LoRA Adapters](/finetuning/lora).

## Troubleshooting

| Symptom | Cause | What to do |
|---|---|---|
| `AttributeError: Unknown attribute fp32_precision` from `load_model` | PyTorch 2.8 or earlier | Install PyTorch 2.9 or later |
| `no weights file given: pass a path, set OBSSPLAT_WEIGHTS, or run obssplat download` | No weights argument, no `OBSSPLAT_WEIGHTS`, and no file in the cache directory | Run `obssplat download`, or pass `-w` |
| `weights file not found: <path>` | The path given with `-w` or `OBSSPLAT_WEIGHTS` does not exist | Check the path; `~` is expanded |
| `<path> is not an ObsSplat weights file` | The file is a `safetensors` file without the ObsSplat header, for example a LoRA adapter or another model's weights | Use `obssplat.safetensors` or a file exported by `obssplat finetune` or `merge-lora`; pass adapters with `--lora` |
| `cached weights <path> failed SHA-256 check` | The file in the cache differs from the v0.1.0 release | `obssplat download --force` |
| `downloaded weights SHA-256 mismatch` | The source served a different file than the digest you expect | Check the URL, revision and `--sha256` |
| `ffprobe is required for video files; install FFmpeg` | FFmpeg is not on `PATH` | Install FFmpeg (for example `apt install ffmpeg`) |
| `ffmpeg failed writing ...: ... OpenEncodeSessionEx failed: unsupported device` | An NVENC codec on a GPU without a video encoder. The GH200 and H100 have none. | Use `--codec h264`, `hevc` or `av1` |
| `ffmpeg failed writing ...` naming an unknown encoder | This FFmpeg build lacks the encoder for `--codec` | Check `ffmpeg -encoders`, or choose another codec |
| HDR input fails to decode with an error about `zscale` | FFmpeg was built without zimg | Use an FFmpeg build with `--enable-libzimg` |
| `gluon=unavailable (standard fallback)` | Your Triton build has no Gluon module | Nothing is wrong. For the fastest kernels, use the NGC PyTorch container. |
| The first run on a new input size is slow | Triton compiles kernels for the new shapes | Later runs reuse `~/.triton/cache`; in containers, mount it as a volume |
| The first CPU run fails while compiling | `g++` or `ninja` is missing | Install them (for example `apt install g++ ninja-build`) |
| `ObsSplat Web Studio requires gradio` | The `ui` extra is not installed | `pip install "obs-splat[ui]"` |
| `torch.cuda.is_available()` became `False` after installing an extra | pip replaced the CUDA build of PyTorch with another one | Reinstall the CUDA build, then install extras with a constraints file ([above](#install-pytorch-first)) |
| `CUDA out of memory` on large frames | The tiles, the region or the scale need more memory than the GPU has | Lower `--tile`, render a region with `--roi`, or use a smaller `--scale`; see [Tiling, ROI & Multi-GPU](/features/tiling-roi-multi-gpu) |

Next: [Quick Start](/quick-start-guide) or [Continuous Space and Time](/features/space-time-rendering).
