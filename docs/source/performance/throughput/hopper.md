# Hopper GH200

The NVIDIA GH200 is ObsSplat's reference platform. Its backend is `hopper_sm90`: Gluon kernels with TMA and WGMMA, Triton kernels, and CUDA graphs for the window encode. All numbers come from `benchmarks/inference.py`, from `uint8` RGB frames in host memory to `uint8` RGB frames in host memory; see [Throughput Methodology](/performance/throughput/methodology).

## Results

| Workload | Input → output | Frames per clip, in → out | ms per output frame | FPS |
|---|---|---:|---:|---:|
| ×4 space, ×8 time | 320×180 → 1280×720 | 7 → 49 | 2.81 | 355.9 |
| ×4 space, ×1 time | 320×180 → 1280×720 | 24 → 24 | 16.26 | 61.5 |
| ×8 space, ×2 time | 240×135 → 1920×1080 | 6 → 11 | 4.64 | 215.3 |
| ×2 space, ×1 time, tiled | 1280×720 → 2560×1440 | 4 → 4 | 192.5 | 5.19 |

Each workload has three clips of real camera footage. The values are the median of the per-clip samples.

- At ×8 time, flow, encoder and trajectories run once per input frame and serve eight output instants, so an output frame costs 2.81 ms. At ×1 time nothing is shared between output frames, and an output frame costs 16.26 ms.
- ×8 space with ×2 time gives 1920×1080 output at 4.64 ms per frame. The learned scale head renders the ×8 grid directly.
- The tiled workload splits each 1280×720 input frame into six 448-pixel tiles. Every tile is encoded with a 16-pixel halo and rendered at the ×4 core scale before the ×2 downscale, which makes it the most expensive workload per output frame.

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GH200 480GB, Hopper (`sm_90a`), 132 SMs, 60 MiB L2, 96 GB HBM |
| Host | 72-core NVIDIA Grace CPU (Neoverse V2), connected to the GPU by NVLink-C2C |
| Software | PyTorch 2.15 (NGC container build), CUDA 13.4, Triton 3.8 with Gluon |
| Harness | `--warmup 1`, three clips per workload |

## Notes on the kernels

The Hopper paths are selected when the GPU reports compute capability 9.0. They are described in [GPU Backends](/architecture/gpu-backends).

- **Decoder.** The 3×3 FiLM convolutions of the decoder run on every output frame. On Hopper they are direct convolutions in Gluon: TMA loads the activation tiles in im2col mode, and two warpgroups compute 128 output pixels × 192 channels with WGMMA, multiplying in BF16 and accumulating in FP32.
- **Encoder and heads.** The RVRT encoder's input convolutions, which stream each tap through three TMA stages, its window-attention stacks, and the 3×3 convolutions of the motion and payload heads have their own Hopper kernels.
- **Scale head.** At ×6 and ×8 the learned scale head runs in FP32 as a Gluon kernel on the output grid. For the regular ×8 grid, an exact piecewise-affine form of the head skips the channels whose ReLU is constant over a region.
- **CUDA graphs.** On small frames a window encode launches thousands of short kernels, and issuing them takes longer than running them. For frames up to 480×480 pixels, the size of one tile with its halo, the first window of each input shape runs eagerly and is then recorded as a CUDA graph; later windows with the same shape replay it. No value is carried from one `upscale` call to the next.
- **Output.** A Triton kernel quantizes the FP32 render to interleaved `uint8` RGB. On GH200 it writes the bytes directly into pinned host memory over the coherent NVLink-C2C link, so there is no separate device-to-host copy.

Geometry stays in IEEE FP32 and TF32 is off ([Numerics & Precision](/architecture/numerics-and-precision)).

## Reproducing

```bash
git clone https://github.com/latrixlabs/obs-splat
cd obs-splat
pip install -e .        # with a CUDA build of PyTorch already installed
obssplat download
obssplat info           # GPU[0]: ... backend=hopper_sm90, Triton with gluon=available

# Make the four workloads from your own footage (see Throughput Methodology), then:
for w in x4t8 x4t1 x8t2 x2t1_720p; do
  python -m benchmarks.inference --weights ~/.cache/obssplat/obssplat.safetensors \
      --input "$w.npz" --warmup 1
done
```

On a standard PyTorch build without Triton Gluon, the Hopper kernels fall back to standard Triton and PyTorch kernels; `obssplat info` shows whether Gluon is available. The numbers on this page were measured with Gluon.
