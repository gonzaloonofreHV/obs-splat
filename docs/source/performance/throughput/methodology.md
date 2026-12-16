# Throughput Methodology

Every throughput number on these pages comes from [`benchmarks/inference.py`](https://github.com/latrixlabs/obs-splat/blob/main/benchmarks/inference.py). The harness calls the public API, [`obssplat.upscale`](/reference/python/inference), on prepared clips and times each clip from `uint8` frames in host memory to `uint8` frames in host memory. This page describes what it times, its input format and flags, the workloads behind the published numbers, and how to run it on your own hardware.

## What the harness times

The harness runs in four steps:

1. **Load.** `obssplat.load_model(weights, device)` reads the weights, switches every FP32 backend of PyTorch to IEEE (no TF32) and selects the kernels for the device. On a GPU it also checks that FP32 matrix multiplications and convolutions really run in IEEE precision. Loading is not timed.
2. **Warm-up.** `--warmup` untimed passes run over a mirrored copy of the first clip (each frame flipped left to right). Triton compilation and autotuning, the recording of CUDA graphs, and the first-use compilation of the C++ CPU kernels happen here. The mirrored copy has the same shape as the timed clips but different pixels.
3. **Timed clips.** For every clip the harness synchronizes the GPU, starts a timer, consumes the whole `obssplat.upscale` generator, concatenates its chunks into one host array, synchronizes again and stops the timer.
4. **Report.** It prints one JSON object and, with `--output`, writes the outputs.

The timed region of a clip includes:

- the copy of the `uint8` input frames to the device,
- every streaming encoder window: RAFT optical flow in both directions, the RVRT encoder with IART alignment, and the motion and payload heads,
- every render: splatting, fusion, the decoder and, at ×6 and ×8, the learned scale head,
- spatial tiling and blending for inputs larger than one 448-pixel tile,
- the quantization to `uint8` RGB, the copy back to the host and the concatenation of the chunks.

It excludes reading the input file, loading the weights, the warm-up and writing `--output`.

The JSON object has one entry per clip in each list:

| Key | Meaning |
|---|---|
| `ms_per_frame` | `1000 × seconds / frames` of each clip |
| `frames` | Output frames of each clip: (T − 1) · t + 1 for T input frames at time factor t |
| `seconds` | Timed seconds of each clip |
| `output_shape` | `[height, width, 3]` of one output frame |

The published value of a workload is the median of its per-clip `ms_per_frame` samples, and FPS is 1000 divided by it.

## Precision

The harness measures the same function on every platform:

- Geometry stays in IEEE FP32 outside autocast: coordinates, trajectories, splat accumulation and normalization, visibility weights, the RGB base and the final RGB.
- Heavy convolutions, linear layers and attention run in BF16, and kernels with BF16 inputs accumulate in FP32.
- TF32 and fast-math are off on every platform. The C++ CPU kernels are compiled with `-ffp-contract=off` and without `-ffast-math`.

A faster kernel counts only if the frames it produces match the reference implementation within the accuracy of an exact reimplementation. On the workloads below, every backend's output was compared with reference frames of the released model: at least 55.5 dB PSNR in every frame, at least 56.0 dB on average over the frames, and at most 0.002% of values more than 16 levels off. See [Numerics & Precision](/architecture/numerics-and-precision).

## Input format

The input is one NPZ file:

| Array | Type | Meaning |
|---|---|---|
| `frames` | `uint8` `[K, T, H, W, 3]` | K clips of T RGB frames each |
| `scale` | integer | Spatial factor: 2, 4, 6 or 8 |
| `time_scale` | integer | Output frames per input frame interval |
| `exposure` | `float32` `[K]` | The fraction of the frame interval the shutter was open, for every frame of a clip; 0 means unknown |

With `--output`, the harness writes the outputs of all clips, concatenated in clip order, as one `uint8` NPY array of shape `[K·N, s·H, s·W, 3]`, where N is the number of output frames per clip.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--weights` | required | Path to `obssplat.safetensors` |
| `--input` | required | The NPZ workload |
| `--output` | none | Write all output frames to this NPY file |
| `--warmup` | `1` | Untimed passes over the mirrored first clip before the timed clips |
| `--device` | `cuda` | PyTorch device; `cpu` runs the CPU kernels |

On the CPU, `TORCH_NUM_THREADS` or `OMP_NUM_THREADS` sets the number of PyTorch threads.

## Workloads

The published numbers use short clips of real camera footage, downscaled to the input size with the MATLAB-compatible bicubic of the [evaluation protocol](/performance/protocol-results#methodology). The clips are not distributed with the release.

GPU workloads, three clips each, the first two with unknown exposure and the third with exposure 0.5:

| Workload | Input | Frames per clip | Output | Output frames per clip | Path |
|---|---|---:|---|---:|---|
| ×4 space, ×8 time | 320×180 | 7 | 1280×720 | 49 | One encoder window, eight outputs per input interval |
| ×4 space, ×1 time | 320×180 | 24 | 1280×720 | 24 | Two overlapping 20-frame encoder windows |
| ×8 space, ×2 time | 240×135 | 6 | 1920×1080 | 11 | Learned ×8 scale head |
| ×2 space, ×1 time, tiled | 1280×720 | 4 | 2560×1440 | 4 | Six 448-pixel tiles, rendered at ×4 and downscaled |

CPU workloads, one clip each, with exposure 0.5:

| Workload | Input | Frames per clip | Output | Output frames per clip | Path |
|---|---|---:|---|---:|---|
| ×4 space, ×4 time | 224×128 | 4 | 896×512 | 13 | One encoder window, four outputs per input interval |
| ×4 space, ×1 time | 224×128 | 22 | 896×512 | 22 | Two overlapping 20-frame encoder windows |
| ×8 space, ×2 time | 160×96 | 4 | 1280×768 | 7 | Learned ×8 scale head |
| ×2 space, ×1 time, tiled | 464×180 | 2 | 928×360 | 2 | Two tiles with a shared context, rendered at ×4 and downscaled |

The 464-pixel-wide CPU input is just wider than one tile. Its two tiles read the same 464×180 context with their halos, so the tiled path encodes and renders it once and blends the result into both tiles.

## Reproducing

Install the package from a clone of the repository, because `benchmarks/` is not part of the wheel. Install the PyTorch build for your hardware first.

```bash
git clone https://github.com/latrixlabs/obs-splat
cd obs-splat
pip install -e .
obssplat download   # ~/.cache/obssplat/obssplat.safetensors
obssplat info       # reports the GPU or CPU backend that will run
```

Make a workload from your own footage. `read_video` decodes with OpenCV, and `downsample_uint8` is the MATLAB-compatible bicubic downscale that rounds to `uint8` after each axis:

```python
import numpy as np
from obssplat.finetune.degrade import downsample_uint8
from obssplat.video_io import read_video

def clip(path, start, length, size):  # size = (height, width) of the input
    frames = read_video(path, max_frames=start + length)[start:]
    return np.stack([downsample_uint8(f, size) for f in frames])

clips = np.stack([clip("street.mp4", 0, 7, (180, 320)), clip("street.mp4", 300, 7, (180, 320))])
np.savez("x4t8.npz", frames=clips, scale=np.int64(4), time_scale=np.int64(8),
         exposure=np.zeros(len(clips), np.float32))
```

Run it from the repository root, as a module:

```bash
# GPU
python -m benchmarks.inference --weights ~/.cache/obssplat/obssplat.safetensors \
    --input x4t8.npz --warmup 1

# CPU: one thread per core, pinned (here cores 40-71 of a 72-core Grace)
TORCH_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 40-71 \
    python -m benchmarks.inference --device cpu \
    --weights ~/.cache/obssplat/obssplat.safetensors --input x4t4.npz --warmup 1
```

The first process on a machine compiles Triton kernels or the C++ CPU kernels during the warm-up, which can take several minutes; later processes read them from the cache. Use `--warmup 2` if the first timed clip is still slower than the others.

To compare two backends or two versions, write the outputs of the same workload with `--output` and compare the arrays:

```python
import numpy as np

a, b = np.load("gpu.npy").astype(np.float64), np.load("cpu.npy").astype(np.float64)
mse = ((a - b) ** 2).reshape(len(a), -1).mean(axis=1)
print("worst frame PSNR:", (10 * np.log10(255**2 / np.maximum(mse, 1e-12))).min())
```

## What varies between platforms

- **Kernels.** The package selects its kernels at load time from the GPU's compute capability or the CPU's instruction set: Gluon TMA and WGMMA kernels on Hopper, TMA and `mma_v2` on Blackwell, `cp.async` and `mma_v2` on Ada and Ampere (`sm_80` / `sm_86`), SVE, NEON and BFMMLA on Grace, and AVX-512 BF16, AVX-512 or AVX2 with FMA3 on x86_64. Other CUDA GPUs use portable Triton and PyTorch kernels. See [GPU Backends](/architecture/gpu-backends) and [CPU Kernels](/architecture/cpu-kernels).
- **Host link.** GH200 copies frames over NVLink-C2C; Blackwell, Ada and Ampere use PCIe. On Ampere, Ada and Blackwell, the copy of each rendered chunk to the host overlaps with the next render, and on Ampere and Ada the input upload is asynchronous.
- **Memory.** The number of output frames rendered in one batch is bounded by a quarter of the GPU's memory, so it can differ between GPUs.
- **Warm-up.** The RTX 4090, A100 and RTX 3090 numbers use `--warmup 2`; the other platforms use `--warmup 1`.
- **CPU threads.** Grace runs 32 threads pinned to 32 cores of one NUMA node; the Ryzen 9 9900X runs 12 threads, one per physical core.
- **Workload sizes.** The CPU workloads use smaller inputs than the GPU workloads, and the CPUs run ×4 time where the GPUs run ×8 time.
- **Software.** Each platform page lists the software versions of its run.
