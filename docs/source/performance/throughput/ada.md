# Ada RTX 4090

The GeForce RTX 4090 is an Ada Lovelace GPU with compute capability 8.9 (`sm_89`). Its backend is `ada_sm89`: Gluon kernels that stage tiles with `cp.async` and multiply with warp-level `mma_v2`, shared shallow features between overlapping encoder windows, and one CUDA graph memory pool for all recorded encodes, which lets the tiled 1440p workload run in 24 GB. All numbers come from `benchmarks/inference.py`, from `uint8` RGB frames in host memory to `uint8` RGB frames in host memory; see [Throughput Methodology](/performance/throughput/methodology).

## Results

| Workload | Input → output | Frames per clip, in → out | ms per output frame | FPS | GH200, ms per output frame |
|---|---|---:|---:|---:|---:|
| ×4 space, ×8 time | 320×180 → 1280×720 | 7 → 49 | 6.61 | 151.2 | 2.81 |
| ×4 space, ×1 time | 320×180 → 1280×720 | 24 → 24 | 29.61 | 33.8 | 16.26 |
| ×8 space, ×2 time | 240×135 → 1920×1080 | 6 → 11 | 8.55 | 117.0 | 4.64 |
| ×2 space, ×1 time, tiled | 1280×720 → 2560×1440 | 4 → 4 | 413.9 | 2.42 | 192.5 |

The workloads and clips are the same as on [GH200](/performance/throughput/hopper) and the [RTX 5090](/performance/throughput/blackwell). The values are the median of the per-clip samples.

The RTX 4090 is closest to GH200 on the ×4 space, ×1 time workload (29.61 against 16.26 ms per output frame) and furthest on ×4 space, ×8 time (6.61 against 2.81 ms).

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, Ada Lovelace (`sm_89`), 128 SMs, 72 MiB L2, 24 GB GDDR6X |
| Host link | PCIe 4.0 x16 |
| Software | PyTorch 2.15, CUDA 13.5, cuDNN 9.28, Triton 3.9 with Gluon |
| Harness | `--warmup 2`, three clips per workload |

## Notes on the kernels

`sm_89` has neither TMA nor warpgroup MMA, and 99 KiB of shared memory per block. The Ada kernels stage their tiles with `cp.async` and multiply with warp-level `mma_v2`. They are described in [GPU Backends](/architecture/gpu-backends).

- **Decoder.** The 3×3 FiLM convolutions are direct convolutions on channels-last data, without an im2col buffer. Each CTA computes a tile of 64 output pixels × 192 channels, or 128 pixels × 48 channels for the RGB head, multiplying in BF16 and accumulating in FP32. Three `cp.async` stages of 32 input channels take 48 KiB, so two CTAs fit on one SM.
- **Encoder and heads.** The RVRT encoder's input projection and the 64-channel convolution heads of the motion, payload and guided-alignment stages stage their inputs with `cp.async` and multiply with `mma_v2`. The encoder's attention and guided alignment use the `sm_120` kernels with Ada-specific settings.
- **Splatting and fusion.** As on the RTX 5090, splatting and fusion run together in full-width row bands sized to fit L2.
- **Scale head.** At ×6 and ×8 the learned scale head runs in FP32 as a Gluon kernel on the output grid, with the smallest per-pixel allowance of the three GPUs.
- **Window sharing.** When a clip spans several overlapping encoder windows, the shallow encoder features of the frames that two windows share are computed once in the `upscale` call and reused by the next window. The result is the same as encoding each window on its own. Nothing is kept after the call returns.
- **CUDA graphs in one pool.** The recorded window encodes share one CUDA graph memory pool per device, which keeps the tiled 1440p workload within 24 GB.
- **Transfers.** The input upload is asynchronous, and each rendered chunk is copied to pinned host memory on a separate stream while the next chunk renders.

Geometry stays in IEEE FP32 and TF32 is off ([Numerics & Precision](/architecture/numerics-and-precision)).

## Reproducing

```bash
git clone https://github.com/latrixlabs/obs-splat
cd obs-splat
pip install -e .        # with a CUDA build of PyTorch
obssplat download
obssplat info           # GPU[0]: ... backend=ada_sm89, Triton with gluon=available

# Make the four workloads from your own footage (see Throughput Methodology), then:
for w in x4t8 x4t1 x8t2 x2t1_720p; do
  python -m benchmarks.inference --weights ~/.cache/obssplat/obssplat.safetensors \
      --input "$w.npz" --warmup 2
done
```

The same kernels are selected on other `sm_89` GPUs, such as the RTX 4080, L40S, L40 and L4; only the RTX 4090 was measured. Without Triton Gluon, the package falls back to standard Triton and PyTorch kernels.
