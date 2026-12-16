# CPU Throughput

ObsSplat runs without a GPU on two CPU backends: `grace_arm64_sve_neon` for ARM64 Grace (SVE, NEON and BF16 matrix instructions) and `x86_64_avx512bf16` for x86_64 CPUs with AVX-512 BF16, with AVX-512 and AVX2 + FMA3 tiers for older x86_64 CPUs. Both are C++20 kernels that the package compiles on first use. This page reports one CPU of each kind: the 72-core NVIDIA Grace of a GH200, limited to 32 cores, and a 12-core AMD Ryzen 9 9900X. All numbers come from `benchmarks/inference.py --device cpu`, from `uint8` RGB frames in host memory to `uint8` RGB frames in host memory; see [Throughput Methodology](/performance/throughput/methodology).

## Results

| Workload | Input → output | Frames per clip, in → out | Grace, ms per output frame | Grace, FPS | Ryzen 9 9900X, ms per output frame | Ryzen 9 9900X, FPS |
|---|---|---:|---:|---:|---:|---:|
| ×4 space, ×4 time | 224×128 → 896×512 | 4 → 13 | 60.9 | 16.41 | 86.8 | 11.52 |
| ×4 space, ×1 time | 224×128 → 896×512 | 22 → 22 | 260.2 | 3.84 | 382.8 | 2.61 |
| ×8 space, ×2 time | 160×96 → 1280×768 | 4 → 7 | 56.7 | 17.63 | 78.8 | 12.68 |
| ×2 space, ×1 time, tiled | 464×180 → 928×360 | 2 → 2 | 369.3 | 2.71 | 468.1 | 2.14 |

Each workload has one clip of real camera footage with exposure 0.5. The CPU workloads use smaller inputs than the [GPU workloads](/performance/throughput/methodology#workloads), so their numbers cannot be compared with the GPU pages row by row.

- Time interpolation amortizes the encoder. At ×4 time, each 224×128 input interval gives four 896×512 frames, at 60.9 ms per output frame on Grace. At ×1 time, every output frame carries a full input frame's share of the encoder, and the cost is 260.2 ms per output frame.
- The tiled workload's 464×180 input is just wider than one 448-pixel tile. Its two tiles read the same context, so it is encoded and rendered once at ×4 and downscaled to ×2.
- Grace with 32 cores is faster than the Ryzen 9 9900X with 12 cores on all four workloads.

## Hardware and software

| Item | Grace | Ryzen 9 9900X |
|---|---|---|
| CPU | NVIDIA Grace (Neoverse V2, ARMv9), 72 cores, the host CPU of a GH200 480GB | AMD Ryzen 9 9900X (Zen 5), 12 cores / 24 threads, 64 MB L3 |
| Instruction set used | SVE, NEON, BF16 (BFMMLA) | AVX-512, AVX-512 BF16 |
| Threads | 32 threads pinned to 32 cores of one NUMA node (`taskset -c 40-71`) | 12 threads, one per physical core |
| Memory | LPDDR5X | DDR5 |
| Software | PyTorch 2.15 (NGC container build with NVPL BLAS, without oneDNN), GCC 13.3 | PyTorch 2.15 |
| Harness | `--device cpu --warmup 1`, no GPU visible | `--device cpu --warmup 1`, no GPU visible |

## Notes on the kernels

The CPU kernels keep the same numerics as the GPU paths: FP32 geometry, BF16 products with FP32 accumulation for the heavy layers, no fast-math, and `-ffp-contract=off`, so that a·b + c rounds as in the PyTorch references. They are compiled with `torch.utils.cpp_extension` the first time a kernel runs, which happens in the warm-up, and cached by PyTorch. Nothing is compiled at import. They are described in [CPU Kernels](/architecture/cpu-kernels).

- **Decoder and encoder convolutions.** The decoder's 3×3 convolutions and the RVRT encoder's input convolutions use Winograd F(2×2, 3×3) with BF16 matrix products on the transformed operands.
- **Encoder.** The RVRT transformer layers run their linear layers in BF16 with FP32 accumulation. Window attention, the guided deformable attention and the IART implicit warp are native kernels; on x86_64 a Swin layer (LayerNorm, attention, projection, residual and MLP) runs as one fused kernel.
- **Optical flow.** RAFT's correlation lookup and its ConvGRU updates are native kernels. The correlation volume, its lookup and the coordinates stay in FP32.
- **Rendering.** Splatting splits the output into chunks, each with its own FP32 scratch grid, so the threads need no locks or atomics. Fusion of the two sources, the RGB base and the learned scale head are native kernels, and the final quantization writes `uint8` RGB directly.
- **Window sharing.** When a clip spans several overlapping encoder windows, the flows and shallow features of the frames that two windows share are computed once per `upscale` call. The ×1 time workload, with two windows, uses this.
- **Memory.** A caching allocator keeps large blocks for reuse instead of returning them to the operating system after every operation.

On x86_64 the package picks the best tier that every core supports: AVX-512 BF16, then AVX-512, then AVX2 with FMA3. On other CPUs it runs portable PyTorch kernels. `obssplat info` reports the backend.

## Reproducing

```bash
git clone https://github.com/latrixlabs/obs-splat
cd obs-splat
pip install -e .        # with a CPU (or CUDA) build of PyTorch
obssplat download
obssplat info           # CPU: ... backend=grace_arm64_sve_neon or backend=x86_64_avx512bf16

# Make the four workloads from your own footage (see Throughput Methodology), then:

# Grace: 32 threads on cores 40-71
for w in x4t4 x4t1 x8t2 x2t1_tiled; do
  CUDA_VISIBLE_DEVICES= TORCH_NUM_THREADS=32 OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores \
  taskset -c 40-71 python -m benchmarks.inference --device cpu \
      --weights ~/.cache/obssplat/obssplat.safetensors --input "$w.npz" --warmup 1
done

# Ryzen 9 9900X: 12 threads, one per physical core
for w in x4t4 x4t1 x8t2 x2t1_tiled; do
  CUDA_VISIBLE_DEVICES= TORCH_NUM_THREADS=12 OMP_NUM_THREADS=12 OMP_PROC_BIND=close OMP_PLACES=cores \
  python -m benchmarks.inference --device cpu \
      --weights ~/.cache/obssplat/obssplat.safetensors --input "$w.npz" --warmup 1
done
```

The first run on a machine compiles the C++ kernels during the warm-up, which can take several minutes.
