# Throughput

ObsSplat's throughput is measured end to end with [`benchmarks/inference.py`](https://github.com/latrixlabs/obs-splat/blob/main/benchmarks/inference.py): from `uint8` RGB frames in host memory to `uint8` RGB frames in host memory. The timed region includes the upload, every streaming encoder window, every render, the quantization to `uint8` and the copy back to the host. The released weights run on seven platforms, five GPUs and two CPUs, and every backend keeps IEEE FP32 geometry with no TF32 and no fast-math. The pages below have the per-platform results, the hardware and software of each run, and the commands to reproduce them.

<PageCards parent="/performance/throughput" />

## Summary

Output frames per second, with milliseconds per output frame in brackets. A dash means that the workload was not measured on that platform.

| Workload | GH200 (`sm_90a`) | RTX 5090 (`sm_120`) | RTX 4090 (`sm_89`) | A100 (`sm_80`) | RTX 3090 (`sm_86`) | Grace, 32 cores | Ryzen 9 9900X, 12 cores |
|---|---:|---:|---:|---:|---:|---:|---:|
| ×4 space, ×8 time | 355.9 (2.81 ms) | 230.2 (4.34 ms) | 151.2 (6.61 ms) | 145.7 (6.86 ms) | 72.3 (13.82 ms) | — | — |
| ×4 space, ×4 time | — | — | — | — | — | 16.41 (60.9 ms) | 11.52 (86.8 ms) |
| ×4 space, ×1 time | 61.5 (16.26 ms) | 50.5 (19.82 ms) | 33.8 (29.61 ms) | 30.6 (32.64 ms) | 16.2 (61.87 ms) | 3.84 (260.2 ms) | 2.61 (382.8 ms) |
| ×8 space, ×2 time | 215.3 (4.64 ms) | 172.0 (5.81 ms) | 117.0 (8.55 ms) | 93.0 (10.75 ms) | 58.8 (17.00 ms) | 17.63 (56.7 ms) | 12.68 (78.8 ms) |
| ×2 space, ×1 time, tiled | 5.19 (192.5 ms) | 3.86 (259.1 ms) | 2.42 (413.9 ms) | 2.43 (411.8 ms) | 1.16 (864.4 ms) | 2.71 (369.3 ms) | 2.14 (468.1 ms) |

The GPU and CPU columns use different input sizes, so the two groups cannot be compared row by row:

| Workload | GPU input → output | CPU input → output |
|---|---|---|
| ×4 space, ×8 time | 320×180 → 1280×720 | — |
| ×4 space, ×4 time | — | 224×128 → 896×512 |
| ×4 space, ×1 time | 320×180 → 1280×720 | 224×128 → 896×512 |
| ×8 space, ×2 time | 240×135 → 1920×1080 | 160×96 → 1280×768 |
| ×2 space, ×1 time, tiled | 1280×720 → 2560×1440 | 464×180 → 928×360 |

Clip lengths, clip counts and the exposure input of every workload are on [Throughput Methodology](/performance/throughput/methodology#workloads).

<BenchChart id="throughput-gpu" />

<BenchChart id="throughput-cpu" />

## Notes

- **Time interpolation is cheap.** Optical flow, the encoder and the trajectories run once per input frame, and each additional output instant costs one render. On GH200 the ×4 workload takes 2.81 ms per output frame at ×8 time and 16.26 ms at ×1 time.
- **Tiling is the slowest path.** Inputs wider or taller than 448 pixels are split into 448-pixel tiles with 32 pixels of overlap, and every tile is encoded with a 16-pixel halo and rendered. ×2 output is rendered at the model's ×4 core scale and downscaled. The 1280×720 input of the GPU workload has six tiles and takes 192.5 ms per output frame on GH200. See [Tiling, ROI & Multi-GPU](/features/tiling-roi-multi-gpu).
- **The host link is inside the timer.** The GH200 GPU reaches its Grace host over NVLink-C2C; the Blackwell, Ada and Ampere cards use PCIe. On PCIe GPUs the copy of each rendered chunk to the host overlaps with the next render.
- **The same function everywhere.** Each backend is an implementation of the same model, and its frames match the reference implementation within the accuracy of an exact reimplementation. No backend changes the RAFT iterations, the encoder window, the tiling or the precision of the geometry to run faster ([Numerics & Precision](/architecture/numerics-and-precision)).

## Comparison with published numbers

The [RMS paper](https://arxiv.org/abs/2610.38499) reports 14.5 FPS for RMS and 1.3 FPS for V3 on an RTX 6000 Ada, at ×4 space and ×8 time with 1280×720 output. These numbers come from a different GPU and a different harness: the RMS paper times only the model's forward pass on the GoPro test clips, while `benchmarks/inference.py` also times the upload, the quantization and the copy back to the host. The closest row above is ×4 space, ×8 time.
