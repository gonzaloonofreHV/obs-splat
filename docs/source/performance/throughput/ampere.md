# Ampere A100 & RTX 3090

NVIDIA Ampere covers two compute capabilities: `8.0` (`sm_80`, datacenter GA100 such as A100) and `8.6` (`sm_86`, workstation and consumer GA102/GA104 such as RTX 3090, A40, RTX A6000 and RTX 3080). Their backends are `ampere_sm80` and `ampere_sm86`: Gluon kernels that stage tiles with `cp.async` and multiply with warp-level `mma_v2`, an eight-warp 128-row FiLM decoder kernel tuned to each GPU's shared-memory envelope, L2-calibrated guided sampling, unbanded set fusion, shared shallow features across overlapping encoder windows, and pipelined pinned device-to-host copies. All numbers come from `benchmarks/inference.py`, from `uint8` RGB frames in host memory to `uint8` RGB frames in host memory; see [Throughput Methodology](/performance/throughput/methodology).

## Results

| Workload | Input → output | Frames per clip, in → out | A100 (`sm_80`), ms/f (FPS) | RTX 3090 (`sm_86`), ms/f (FPS) | GH200, ms/f |
|---|---|---:|---:|---:|---:|
| ×4 space, ×8 time | 320×180 → 1280×720 | 7 → 49 | 6.86 (145.7) | 13.82 (72.3) | 2.81 |
| ×4 space, ×1 time | 320×180 → 1280×720 | 24 → 24 | 32.64 (30.6) | 61.87 (16.2) | 16.26 |
| ×8 space, ×2 time | 240×135 → 1920×1080 | 6 → 11 | 10.75 (93.0) | 17.00 (58.8) | 4.64 |
| ×2 space, ×1 time, tiled | 1280×720 → 2560×1440 | 4 → 4 | 411.8 (2.43) | 864.4 (1.16) | 192.5 |

The workloads and clips are identical to [GH200](/performance/throughput/hopper), [RTX 5090](/performance/throughput/blackwell) and [RTX 4090](/performance/throughput/ada). Values are the median of the three per-clip samples (`--warmup 2`). Every output frame matched the official reference within the exact-reimplementation threshold (worst-frame PSNR 56.96–58.56 dB, mean 58.81–60.46 dB).

Against the portable Triton + PyTorch fallback on the same hardware, the specialized Ampere backends accelerate A100 by **36–50%** (`106.9 → 145.7 FPS` on ×4/×8, `20.5 → 30.6 FPS` on ×4/×1, `64.2 → 93.0 FPS` on ×8/×2, `1.67 → 2.43 FPS` on tiled 1440p) and RTX 3090 by **51–57%** (`47.3 → 72.3 FPS`, `10.4 → 16.2 FPS`, `37.4 → 58.8 FPS`, `0.77 → 1.16 FPS`). On tiled 1440p, the A100 matches the RTX 4090 (`2.43` vs `2.42 FPS`).

## Hardware and software

| Item | A100 (`sm_80`) | RTX 3090 (`sm_86`) |
|---|---|---|
| GPU | NVIDIA A100-SXM4-80GB, 108 SMs, 40 MiB L2, 164 KiB SMEM/SM, 80 GB HBM2e | NVIDIA GeForce RTX 3090, 82 SMs, 6 MiB L2, 100 KiB SMEM/SM, 24 GB GDDR6X |
| Host link | PCIe 4.0 x16 | PCIe x16 |
| Software | PyTorch 2.15, CUDA 13.5, cuDNN 9.28, Triton 3.9 with Gluon | PyTorch 2.15, CUDA 13.5, cuDNN 9.28, Triton 3.9 with Gluon |
| Harness | `--warmup 2`, three clips per workload | `--warmup 2`, three clips per workload |

## Notes on the kernels

Like Ada, Ampere has neither TMA nor warpgroup MMA, so all tensor-core kernels stage operands with `cp.async` and multiply with warp-level `mma_v2` (`m16n8k16` BF16 → FP32). However, `sm_80` and `sm_86` diverge sharply from Ada's 72 MiB L2 cache and from each other:

- **Wide 128-row FiLM decoder.** On Ampere, an eight-warp 128 × 192 tile (`conv_wide` in `decoders/film_ada.py`) keeps the outer 3 × 3 tap loop compact in the instruction cache while doubling weight reuse over Ada's 64-row tile. On `sm_80` (164 KiB SMEM/SM), 64-channel strips (`K=64`, 120 KiB) win on 320×180 and 240×135 frames, while 32-channel strips (`K=32`, 60 KiB, two CTAs per SM) hide HBM latency better on 480×480 tiles. On `sm_86` (100 KiB SMEM/SM), `K=32` runs on large frames and falls back to the four-warp 64-row tile on smaller batches such as ×8/×2.
- **Unbanded splat and set fusion.** Ada and Blackwell use L2 row-banded splat+fusion (`splat_fusion_pair`) calibrated to their 72–96 MiB L2 caches. On `sm_86`'s 6 MiB L2 that banding would collapse to single-row strips, and on `sm_80`'s 2 TB/s HBM2e unbanded `splat_source_tokens` + `fusion_pair` (32-row register-tiled projection) is 1.8–2.25× faster. Both Ampere capabilities therefore use the unbanded path.
- **L2-calibrated guided sampling.** `_spatial_sample` uses 512-tile bands on `sm_80` and 160-tile bands on `sm_86` (avoiding under-occupancy on 82–108 SMs while respecting the 6 MiB L2 on `sm_86`).
- **Window attention and branch projections.** `sm_80` runs single-pass 128-query window attention (`project_sm120`) on 480×480 tiles and 128-row `branch_ada` tiles across all plane counts; `sm_86` uses split 64-query attention to avoid register spills.
- **Scale head, window sharing and transfers.** Both capabilities use the FP32 Gluon scale head (`affine_scale8` and `scale_tile`), overlapping shallow-feature sharing between consecutive encoder windows, asynchronous input upload, a shared CUDA graph memory pool (fitting tiled 1440p in 3.6 GiB on the 24 GB RTX 3090), and pipelined pinned device-to-host copies.

Geometry stays in IEEE FP32 and TF32 is off ([Numerics & Precision](/architecture/numerics-and-precision)).

## Reproducing

```bash
git clone https://github.com/latrixlabs/obs-splat
cd obs-splat
pip install -e .        # with a CUDA build of PyTorch
obssplat download
obssplat info           # backend=ampere_sm80 or backend=ampere_sm86, gluon=available

for w in x4t8 x4t1 x8t2 x2t1_720p; do
  python -m benchmarks.inference --weights ~/.cache/obssplat/obssplat.safetensors \
      --input "$w.npz" --warmup 2
done
```

The `ampere_sm80` path also covers A100 40 GB and A30; `ampere_sm86` covers A40, RTX A6000, RTX A5000, RTX 3080, RTX 3070 and A10. Without Triton Gluon, the package falls back cleanly to standard Triton and PyTorch kernels.
