# Blackwell RTX 5090

The GeForce RTX 5090 is a consumer Blackwell GPU with compute capability 12.0 (`sm_120`). Its backend is `blackwell_sm120`: Gluon kernels with TMA tile loads and warp-level `mma_v2` tensor-core instructions, and output copies to the host that overlap with the next render. All numbers come from `benchmarks/inference.py`, from `uint8` RGB frames in host memory to `uint8` RGB frames in host memory; see [Throughput Methodology](/performance/throughput/methodology).

## Results

| Workload | Input → output | Frames per clip, in → out | ms per output frame | FPS | GH200, ms per output frame |
|---|---|---:|---:|---:|---:|
| ×4 space, ×8 time | 320×180 → 1280×720 | 7 → 49 | 4.34 | 230.2 | 2.81 |
| ×4 space, ×1 time | 320×180 → 1280×720 | 24 → 24 | 19.82 | 50.5 | 16.26 |
| ×8 space, ×2 time | 240×135 → 1920×1080 | 6 → 11 | 5.81 | 172.0 | 4.64 |
| ×2 space, ×1 time, tiled | 1280×720 → 2560×1440 | 4 → 4 | 259.1 | 3.86 | 192.5 |

The workloads and clips are the same as on [GH200](/performance/throughput/hopper). The values are the median of the per-clip samples.

The RTX 5090 is closest to GH200 on the ×4 space, ×1 time workload (19.82 against 16.26 ms per output frame) and furthest on ×4 space, ×8 time (4.34 against 2.81 ms).

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, Blackwell (`sm_120`), 170 SMs, 96 MiB L2, 32 GB GDDR7 |
| Host link | PCIe 5.0 x16 |
| Software | PyTorch 2.15, CUDA 13.5, cuDNN 9.28, Triton 3.9 with Gluon |
| Harness | `--warmup 1`, three clips per workload |

## Notes on the kernels

`sm_120` has TMA but neither Hopper's warpgroup MMA (WGMMA) nor the tensor memory of datacenter Blackwell, and it has 99 KiB of shared memory per block. The Blackwell kernels therefore use TMA for the tile loads and warp-level `mma_v2` for the products. They are described in [GPU Backends](/architecture/gpu-backends).

- **Decoder.** The 3×3 FiLM convolutions run as direct convolutions: TMA loads the activation tile in im2col mode, and each four-warp CTA computes 64 output pixels × 192 channels with `mma_v2`, multiplying in BF16 and accumulating in FP32. Three stages of 32 input channels take 48 KiB, so two CTAs fit on one SM.
- **Encoder and heads.** The RVRT encoder's input convolutions stream each tap through three TMA stages in strips of 32 channels. The encoder's attention, guided alignment and the motion and payload heads have `sm_120` kernels as well.
- **Splatting and fusion.** One kernel sequence scatters, blurs and fuses the two sources of an output frame in full-width row bands, with the band height chosen so that the FP32 grids of a band fit in L2.
- **Scale head.** At ×6 and ×8 the learned scale head runs in FP32 as a Gluon kernel on the output grid, with a smaller per-pixel allowance than on Hopper so that more output frames are rendered per batch.
- **Pipelined output.** Each rendered chunk is quantized to `uint8` RGB on the GPU and copied to pinned host memory on a separate stream, while the next chunk renders. The last window's render is split so that its final copy is short.
- **CUDA graphs.** As on Hopper, the window encode of frames up to 480×480 pixels is recorded once per input shape and replayed.

Geometry stays in IEEE FP32 and TF32 is off ([Numerics & Precision](/architecture/numerics-and-precision)).

## Reproducing

```bash
git clone https://github.com/latrixlabs/obs-splat
cd obs-splat
pip install -e .        # with a CUDA build of PyTorch that supports sm_120
obssplat download
obssplat info           # GPU[0]: ... backend=blackwell_sm120, Triton with gluon=available

# Make the four workloads from your own footage (see Throughput Methodology), then:
for w in x4t8 x4t1 x8t2 x2t1_720p; do
  python -m benchmarks.inference --weights ~/.cache/obssplat/obssplat.safetensors \
      --input "$w.npz" --warmup 1
done
```

The same kernels are selected on other `sm_120` GPUs, such as the RTX 5080 and the RTX PRO Blackwell cards; only the RTX 5090 was measured. Without Triton Gluon, the package falls back to standard Triton and PyTorch kernels.
