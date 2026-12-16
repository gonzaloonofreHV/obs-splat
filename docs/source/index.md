<HomeHero>

# ObsSplat Documentation

</HomeHero>

ObsSplat is a continuous space-time video super-resolution model for real-world footage. From a low-resolution, low-frame-rate video, one set of weights renders frames at ×2, ×4, ×6 or ×8 spatial scale and at any instant between two input frames. It ships as the `obs-splat` Python package with native kernels for Hopper, Blackwell, Ada Lovelace and Ampere GPUs and for ARM64 and x86_64 CPUs, constant-memory streaming video I/O, dataset preparation, fine-tuning and LoRA adapters, under the Apache-2.0 license.

## Architecture

<ArchitectureDiagram />

The name stands for observation splatting. Everything that does not depend on the output instant runs once per input frame, on the low-resolution grid: RAFT computes the optical flow in both directions, an RVRT encoder with IART-style implicit alignment extracts features, and a motion head turns them into a cubic B-spline trajectory, a visibility term and an importance weight for every input pixel. For each output instant $t + \tau$, the two neighbouring frames splat what the camera actually observed, their raw RGB together with a learned payload and the flow error, onto the high-resolution grid in IEEE FP32. Set fusion combines the two sources into an RGB base, and a decoder conditioned on τ and the exposure adds a residual to that base. ×4 is the core grid; ×2 is an antialiased downscale of it and a learned scale head produces ×6 and ×8. [Model Architecture](/architecture/overview) describes every component.

## Capabilities

| Capability | Details |
|---|---|
| Spatial scale | ×2, ×4, ×6, ×8 from one set of weights |
| Temporal scale | ×1, ×2, ×4, ×8, or any instant τ between two input frames |
| Input | Video files, PNG sequences and folders; HDR10 / HLG tone mapping, rotation and variable frame rate handled on decode |
| Output | H.264, HEVC, AV1, ProRes and NVENC encoders, or lossless PNG sequences; audio kept in the same pass |
| Large frames | Spatial tiling, region-of-interest rendering and multi-GPU segment parallelism |
| Adaptation | Full fine-tuning or LoRA adapters on your own footage, from 8 GB GPUs upward |
| Interfaces | Python API, the `obssplat` CLI, a Gradio Web Studio and ComfyUI nodes |

[Continuous Space and Time](/features/space-time-rendering), [Streaming Video I/O](/features/video-io) and [Fine-Tuning Guide](/finetuning/guide) cover each of them.

## Key results

The RMS Table 1 protocol: ×4 space, ×8 time (Vid4 ×2 time); C is the Center and A the Average aggregation. The V3 and RMS rows are the numbers published in the RMS paper.

PSNR-Y in dB, higher is better:

| Model | GoPro C | GoPro A | Adobe240 C | Adobe240 A | Vid4 |
|---|---:|---:|---:|---:|---:|
| V3 | 32.96 | 32.26 | 32.91 | 32.29 | 26.76 |
| RMS | 33.40 | 32.54 | 33.55 | 32.78 | 26.87 |
| ObsSplat | **33.63** | **32.92** | **33.56** | **32.84** | **27.04** |

LPIPS (AlexNet), lower is better:

| Model | GoPro C | GoPro A | Adobe240 C | Adobe240 A | Vid4 |
|---|---:|---:|---:|---:|---:|
| V3 | .1458 | .1485 | .1186 | .1223 | .2649 |
| RMS | .1261 | .1306 | .0986 | .1032 | .2760 |
| ObsSplat | **.1245** | **.1286** | **.0942** | **.0986** | **.2285** |

ObsSplat was trained on our private dataset, while V3 and RMS were trained on Adobe240, so the comparison is not like-for-like. On Adobe240 our protocol scores the official V3 checkpoint above its published numbers, so a lead over RMS there counts only beyond +0.06 dB (Center) and +0.05 dB (Average); the +0.01 dB on Adobe240 Center is within that margin. [Protocol Results](/performance/protocol-results) has the full tables, and [Real-World Results](/performance/real-world-results) the degraded input, real motion blur and license-plate results the model was built for.

## Supported hardware

| Architecture | Devices | Backend |
|---|---|---|
| Hopper (`sm_90a`) | GH200, H200, H100 | Gluon TMA + WGMMA, Triton, CUDA graphs |
| Blackwell (`sm_120`) | RTX 5090, RTX 5080, RTX PRO Blackwell | Gluon TMA + `mma_v2`, pipelined device-to-host copies, Triton |
| Ada Lovelace (`sm_89`) | RTX 4090, RTX 4080, L40S, L40, L4 | Gluon `cp.async` + `mma_v2`, overlapping window sharing, shared graph pool |
| Ampere (`sm_80`, `sm_86`) | A100, A40, RTX A6000, RTX 3090, RTX 3080 | Gluon `cp.async` + `mma_v2`, wide FiLM, unbanded set fusion, overlapping window sharing |
| Other CUDA GPUs | For example Turing (`sm_75`) | Portable Triton and PyTorch |
| ARM64 | Grace (Neoverse V2) | C++20 SVE / NEON / BFMMLA / Winograd, built on first use |
| x86_64 | Zen 5, Zen 4, Sapphire / Emerald Rapids, any AVX2 + FMA3 CPU | C++20 AVX-512 BF16 / AVX-512 / AVX2 + FMA3, built on first use |

One wheel covers every target and picks the backend at run time; `obssplat info` reports the one in use. At ×4 space and ×8 time, 320×180 to 1280×720, ObsSplat renders 355.9 frames per second on a GH200, 230.2 on an RTX 5090, 151.2 on an RTX 4090, 145.7 on an A100 and 72.3 on an RTX 3090, measured host to host. [Throughput](/performance/throughput) has every platform and workload.

## Documentation

<DocSections />
