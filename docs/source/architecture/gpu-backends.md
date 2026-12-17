# GPU Backends

The CUDA kernels of ObsSplat are written in Triton and in Gluon, Triton's lower-level dialect with explicit layouts, TMA and tensor-core instructions. They ship as Python source in the one `obs-splat` wheel and compile on their first launch for the GPU in the machine. Each op chooses its implementation at run time from the compute capability, shape, dtype and layout of its inputs. Where no specialized kernel applies, or the installed Triton lacks Gluon, it falls back to portable Triton and PyTorch kernels that follow the same [precision rules](/architecture/numerics-and-precision).

## Supported GPUs

| Compute capability | GPUs | `obssplat info` label | Specialized kernels |
|---|---|---|---|
| 9.0, Hopper (`sm_90a`) | GH200, H200, H100 | `hopper_sm90` | Gluon TMA + WGMMA, Triton TMA descriptors, direct host writes on GH200 |
| 12.0, Blackwell (`sm_120`) | RTX 5090, RTX 5080, RTX PRO Blackwell | `blackwell_sm120` | Gluon TMA + warp-level `mma_v2`, pipelined device-to-host copies |
| 8.9, Ada Lovelace (`sm_89`) | RTX 4090, RTX 4080, L40S, L40, L4 | `ada_sm89` | Gluon `cp.async` + `mma_v2`, overlapping window sharing, pipelined device-to-host copies |
| 8.0, Ampere (`sm_80`) | A100, A30 | `ampere_sm80` | Gluon `cp.async` + `mma_v2` (wide 128-row FiLM `K=64/32`), unbanded set fusion, window sharing, pipelined D2H |
| 8.6, Ampere (`sm_86`) | RTX 3090, A40, RTX A6000, RTX 3080, A10 | `ampere_sm86` | Gluon `cp.async` + `mma_v2` (wide 128-row FiLM `K=32`), 6 MiB L2-safe unbanded set fusion, window sharing, pipelined D2H |
| Any other | For example Turing (`sm_75`) | `cuda_sm<major><minor>` | None: portable Triton and PyTorch |

ObsSplat supports three CUDA execution tiers selected automatically via `obssplat/utils/triton_compat.py` (or explicitly via `--backend {auto,triton,pytorch}` / `OBSSPLAT_BACKEND`):

1. **`triton+gluon` (Linux, Triton ≥ 3.8.0):** Specialized Gluon + TMA + WGMMA/`mma_v2` kernels on Hopper (`sm_90a`), Blackwell (`sm_120`), Ada (`sm_89`), and Ampere (`sm_80`, `sm_86`), plus CUDA graph capture for small windows.
2. **Portable `triton` (Linux Triton 3.6/3.7, Windows `triton-windows`, or non-specialized GPUs):** Automatically disables Gluon and TMA descriptors (and CUDA graphs on Windows), uses a memory-efficient per-clip BF16 RVRT encoder, and runs portable Triton kernels (> 57 dB PSNR parity with `triton+gluon`).
3. **Pure `pytorch` CUDA (`--backend pytorch`, or automatic fallback on Windows when Triton is absent or fails its ~1 ms CUDA smoke probe):** Zero Triton dependency. Uses chunked BF16/FP32 PyTorch attention, chunked IART alignment, chunked `ScaleHead`, and in-place scatter splatting (> 57 dB PSNR parity with `triton+gluon`).

`EncodeGraphs` capture ([CUDA graphs](#cuda-graphs)) is disabled automatically on Windows and Pure PyTorch CUDA, and checks live free GPU memory headroom before capturing so shared ComfyUI sessions do not hit `cudaMalloc` failures.

## How a kernel is selected

`load_model(device="cuda")` enforces IEEE FP32 (`use_ieee_fp32`, `check_fp32`), loads the weights and calls `configure_runtime` in [`obssplat/api.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/api.py). That function sets process-wide implementation switches. None of them is part of the weights or the model configuration.

| Setting | CUDA value |
|---|---|
| Memory format | Channels-last for the model and the fused set-fusion tokens |
| Splat | Triton kernels (`splat_ops.set_impl("triton")`) |
| RVRT attention and norms | Triton window attention, fused normalization and window stacks |
| RVRT propagation | Batched input convolutions, paired IART warps |
| Set fusion tokens | Triton |
| RAFT | BF16 convolutions (`raft.set_precision("bf16")`) |
| Render batch | Up to 64 output instants, bounded by a quarter of the GPU memory |
| Encode | Recorded and replayed as CUDA graphs (`EncodeGraphs`) |

Each op then dispatches per call. The motion and payload heads in [`obssplat/models/motion/convolutions.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/motion/convolutions.py) are typical:

```python
capability = torch.cuda.get_device_capability(x.device)
if n > 0 and min(h, w) > 1 and capability in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0)):
    try:
        if capability in ((8, 0), (8, 6), (8, 9), (12, 0)):
            from obssplat.models.motion.head_sm120 import convolution as direct
        else:
            from obssplat.models.motion.head_hopper import convolution as direct
    except ImportError:
        pass  # Triton versions without Gluon im2col descriptors
```

When `direct` stays `None`, the heads run as cuDNN BF16 convolutions with a Triton bias-and-activation epilogue.

```mermaid
flowchart TD
    OP["obssplat:: op on a CUDA tensor"] --> CC{"Compute capability"}
    CC -->|"9.0"| H["Hopper: Gluon TMA + WGMMA"]
    CC -->|"12.0"| B["Blackwell sm_120: Gluon TMA + mma_v2"]
    CC -->|"8.9"| A["Ada: Gluon cp.async + mma_v2"]
    CC -->|"8.0 / 8.6"| AM["Ampere: Gluon cp.async + mma_v2 (wide FiLM, unbanded fusion)"]
    CC -->|"other"| P["Portable Triton + PyTorch"]
    H -->|"Gluon missing or shape not covered"| P
    B -->|"Gluon missing or shape not covered"| P
    A -->|"Gluon missing or shape not covered"| P
    AM -->|"Gluon missing or shape not covered"| P
```

## Kernels by stage

Sources are relative to `obssplat/models/` unless they start with `runtime/`. "PyTorch" means cuDNN or cuBLAS under BF16 autocast.

| Stage | Source | Hopper | Blackwell `sm_120` | Ada | Other GPUs |
|---|---|---|---|---|---|
| RAFT update iterations and correlation lookup | `flow/recurrence.py`, `flow/correlation.py` | Triton | Triton | Triton | Triton |
| RAFT convex upsampling | `flow/upsampling.py` | Triton | Triton | Triton | Triton |
| RAFT feature and context encoders | torchvision modules | PyTorch | PyTorch | PyTorch | PyTorch |
| RVRT input convolution of RGB and exposure | `encoders/rvrt/shallow_input.py` | Triton | Triton | Triton | PyTorch |
| RVRT propagation input convolutions over BF16 feature planes | `encoders/rvrt/branch_hopper.py`, `branch_sm120.py`, `branch_ada.py` | Gluon TMA + WGMMA | Gluon TMA + `mma_v2` | Gluon `cp.async` + `mma_v2` | PyTorch |
| RVRT first-round transition flows | `encoders/rvrt/branch_flows.py` | Triton | Triton | Triton | PyTorch |
| Swin window stacks: norms, window attention, projection, MLP | `encoders/rvrt/norm_triton.py`, `window_stack.py`, `project_attention.py`, `window_tail.py`, `project_sm120.py`, `tail_sm120.py` | Triton with TMA descriptors | Gluon `mma_v2`, TMA | Gluon `mma_v2`, `cp.async` | Triton |
| Guided offset network, 3 × 3 layers | `encoders/rvrt/guided_offset.py`, `motion/head_hopper.py`, `motion/head_sm120.py` | Gluon TMA + WGMMA | Gluon TMA + `mma_v2` | Gluon `cp.async` + `mma_v2` | Triton |
| Guided deformable sampling, output projection and MLP | `encoders/rvrt/guided_sample.py`, `guided_sm120.py` | Triton | Triton, Gluon `mma_v2` | Triton, Gluon `mma_v2` | Triton |
| IART implicit alignment, both orderings | `encoders/iart_triton.py` | Triton | Triton | Triton | Triton |
| Encoder output 1 × 1 convolution | `encoders/rvrt/guided_offset.py` | PyTorch | PyTorch | Triton | PyTorch |
| Motion-head input packing and consistency weights | `motion/packed.py` | Triton | Triton | Triton | Triton |
| Motion and payload head convolutions | `motion/convolutions.py`, `head_hopper.py`, `head_sm120.py` | Gluon TMA + WGMMA | Gluon TMA + `mma_v2` | Gluon `cp.async` + `mma_v2` | PyTorch, Triton epilogue |
| Spline and weight evaluation at $\tau$ | `motion/source_maps.py` | Triton | Triton | Triton | Triton |
| Splat and set fusion | `splat/kernels.py`, `splat/token_blur.py`, `fusion_pair.py` | Triton | Triton, row bands | Triton, row bands | Triton |
| Decoder FiLM blocks | `decoders/film_hopper.py`, `film_sm120.py`, `film_ada.py`, `film.py` | Gluon TMA + WGMMA | Gluon TMA + `mma_v2` | Gluon `cp.async` + `mma_v2` | PyTorch, Triton epilogue |
| Decoder head and RGB base | `decoders/rgb_output.py`, `film_ada.py` | PyTorch, Triton | PyTorch, Triton | Gluon `cp.async` + `mma_v2` | PyTorch, Triton |
| Scale head, ×8 | `decoders/affine_scale.py` | Gluon, FP32 | Gluon, FP32 | Gluon, FP32 | Triton, FP32 |
| Scale head, ×6 | `decoders/implicit_scale.py`, `scale_tile.py` | Gluon, FP32 | Gluon, FP32 | Gluon, FP32 | Triton, FP32 |
| Output packing to `uint8` | `runtime/quantize.py` | Triton | Triton | Triton | Triton |

The deformable attention kernels in `encoders/rvrt/deform_attn_triton.py` and the window attention in `encoders/rvrt/window_attn_triton.py` have backward passes. They serve fine-tuning and the shapes the fused inference kernels do not cover.

## Hopper (`sm_90a`)

The Hopper kernels use TMA, including im2col descriptors (`TensorDescriptorIm2Col`), mbarriers and warpgroup MMA (`warpgroup_mma`) with FP32 accumulators.

| Kernel | Source | Mechanism |
|---|---|---|
| Decoder FiLM convolution | `decoders/film_hopper.py` | A CTA owns 128 flattened output pixels and all 192 output channels. Two warpgroups process adjacent bands of 64 pixels and share filter tiles for 128 and 64 output channels. BF16 products accumulate in FP32 over the 3 × 3 × 192 receptive field. |
| RVRT propagation input convolution | `encoders/rvrt/branch_hopper.py` | A CTA owns 128 pixels × 128 output channels. Three TMA stages stream each spatial tap in strips of 64 channels and accumulate across all input feature planes. |
| Frame heads and guided offset 3 × 3 layers | `motion/head_hopper.py` | Direct 3 × 3 BF16 convolution: im2col TMA loads feed WGMMA, then the BF16-rounded bias and activation |
| Window attention projection | `encoders/rvrt/project_attention.py` | Triton `TensorDescriptor` loads stage the projection slabs and bias tiles once there are at least 256 windows |
| Window stack tail | `encoders/rvrt/window_stack.py`, `window_tail.py` | Triton `TensorDescriptor` loads of the packed group linear |

On a GH200, `obssplat::host_rgb8` packs the output bytes straight into pinned host memory: the Grace CPU and the Hopper GPU share a coherent link, so the kernel writes the host buffer directly and no separate copy follows.

## Blackwell (`sm_120`)

RTX Blackwell GPUs have TMA but no warpgroup MMA. The `sm_120` kernels feed warp-level `mma_v2` from TMA loads. The decoder and window-tail kernels are sized so that two CTAs fit on an SM.

| Kernel | Source | Mechanism |
|---|---|---|
| Decoder FiLM convolution | `decoders/film_sm120.py` | A four-warp CTA owns 64 positions and all 192 outputs. The output columns split into 128 and 64 to share one im2col activation tile. Three stages of 32 input channels take 48 KiB plus barriers. |
| RVRT propagation input convolution | `encoders/rvrt/branch_sm120.py` | Direct 128-channel convolution, TMA im2col loads in 32-channel strips |
| Frame heads and guided offset 3 × 3 layers | `motion/head_sm120.py` | Each CTA computes all output channels for a strip of NHWC pixels, TMA im2col loads, warp BF16 MMA |
| Window attention | `encoders/rvrt/project_sm120.py` | One four-warp CTA per head, including the projection from the unpartitioned grid; each warp owns complete query rows and the softmax stays in the warp |
| Window stack tail | `encoders/rvrt/tail_sm120.py` | A four-warp CTA owns 64 rows through projection, residual, LayerNorm, MLP and the next consumer, with five weight panels in flight |
| Guided output projection and MLP | `encoders/rvrt/guided_sm120.py` | Each warp owns 16 complete rows through all three linear layers |
| Splat and set fusion | `fusion_pair.py` (`splat_fusion_pair`) | Scatter, blur and fuse one source pair in full-width row bands sized to the L2 cache |

`upscale` also pipelines the output transfer on `sm_120`: a copy stream moves each packed chunk into pinned host memory while the next chunk renders, with at most one transfer in flight. The renderer allows larger batches here because the scale head keeps its FP32 MLP in registers.

## Ada Lovelace (`sm_89`)

Ada has neither TMA nor warpgroup MMA. Its kernels stage operands with `cp.async` and multiply with `mma_v2`. The `sm_120` kernels for window attention, the window stack tail, the heads and the guided output take an Ada branch with `cp.async` loads.

| Kernel | Source | Mechanism |
|---|---|---|
| Decoder FiLM convolution and RGB head | `decoders/film_ada.py` | A CTA computes a 64 × 192 FiLM tile or a 128 × 48 RGB head tile. Three stages of 32 input channels take 48 KiB, so two CTAs fit on an SM. No im2col buffer is materialized. The RGB head adds the bias, shuffles the sub-pixels and adds the RGB base in the same kernel. |
| RVRT propagation input convolution | `encoders/rvrt/branch_ada.py` | A CTA owns 64 or 128 output pixels and 128 channels. Three 32-channel panels take up to 48 KiB. |
| Encoder output 1 × 1 convolution | `encoders/rvrt/guided_offset.py` (`rvrt_frame_features`) | Triton BF16 128 → 64 projection with LeakyReLU, read straight from the channels-last reconstruction output |
| Splat and set fusion | `fusion_pair.py` (`splat_fusion_pair`) | Row bands as on `sm_120` |

Three runtime features are specific to Ada:

- Overlapping window sharing. Consecutive streaming windows overlap by their halo. On Ada, `ClipModel.video` hands the shallow encoder features of the overlapping frames from one window to the next, runs the reconstruction and the heads only for the frames that the window's rendered intervals read, and encodes once for the identical windows that can occur at the end of a clip. RAFT still runs on the full window, since a different convolution batch could change its rounding. Sharing applies when the encode can be recorded as a CUDA graph and the window fits a budget of 8 KiB per window pixel within two thirds of the GPU memory.
- Asynchronous input upload: `upscale` enqueues the host-to-device copy of the input frames without waiting for it.
- Pipelined output transfer, as on `sm_120`.

On every GPU, the recorded encode graphs of a device share one CUDA graph memory pool ([CUDA graphs](#cuda-graphs)). On Ada and Ampere `sm_86`, this shared pool is what fits tiled 1440p comfortably inside 24 GB of memory.

## Ampere (`sm_80`, `sm_86`)

Ampere shares the same `cp.async` + warp-level `mma_v2` ISA as Ada, so it reuses the Ada `cp.async` Gluon backends for RVRT propagation (`branch_ada.py`), window stacks (`project_sm120.py`, `tail_sm120.py`), guided alignment (`guided_sm120.py`, `guided_offset.py`, `guided_sample.py`), frame heads (`head_ada.py`, `head_sm120.py`), RGB head (`film_ada.py`) and FP32 scale heads (`affine_scale.py`, `scale_tile.py`), with four Ampere-specific adaptations:

- **Wide 128-row FiLM decoder (`conv_wide` in `decoders/film_ada.py`).** An eight-warp `128 × 192` tile keeps the outer 3 × 3 tap loop compact in the instruction cache while doubling filter reuse. On `sm_80` (164 KiB SMEM/SM), 64-channel strips (`K=64`, 120 KiB) run on smaller spatial grids (`h · w < 120,000`) and 32-channel strips (`K=32`, 60 KiB, two CTAs per SM) run on 480 × 480 tiles. On `sm_86` (100 KiB SMEM/SM), `K=32` runs on large grids (`n · h · w >= 500,000`) and Ada's four-warp `64 × 192` tile handles small batches.
- **Unbanded splat and set fusion.** Both `sm_80` (2 TB/s HBM2e, 40 MiB L2) and `sm_86` (6 MiB L2) bypass Ada/Blackwell's L2 row-banded `splat_fusion_pair` in favor of unbanded `splat_source_tokens` + `fusion_pair` (`rows=32` register-tiled projection).
- **L2-calibrated guided sampling and window attention.** `_spatial_sample` uses 512-tile bands on `sm_80` and 160-tile bands on `sm_86`. On 480 × 480 tiles, `sm_80` switches `project_sm120` to single-pass 128-query attention (`M=128`) and uses 128-row tiles across all `branch_ada` plane counts.
- **Overlapping windows and pipelined transfers.** Both `sm_80` and `sm_86` enable overlapping shallow-feature sharing, asynchronous input upload and pipelined pinned device-to-host copies (matching `sm_89` / `sm_120`).

## Portable path

On any other CUDA GPU, and wherever a specialized kernel does not apply, ObsSplat runs the Triton kernels without a capability check together with PyTorch's BF16 convolutions and matrix products. The portable Triton kernels cover the RAFT iterations and upsampling, the window stacks, the guided alignment, the IART warps, the motion packing, the spline evaluation, the splat and set fusion, the FiLM epilogue, the RGB finish, the scale head and the output packing. The rest of the model runs in PyTorch under BF16 autocast. The geometry and accumulation rules are the same as on the specialized paths.

## Optional Gluon, Triton < 3.8, Windows and Pure PyTorch CUDA

Gluon (`triton.experimental.gluon`) and `triton.tools.tensor_descriptor.TensorDescriptor` are gated centrally in [`obssplat/utils/triton_compat.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/utils/triton_compat.py). On Triton versions below `3.8.0` and on Windows (`sys.platform == "win32"`), Gluon and TMA descriptors are disabled automatically before any Gluon module is imported, preventing compile-time failures on older Triton releases or `triton-windows`.

Environment overrides for debugging or pinning behavior:

| Variable | Values | Default |
|---|---|---|
| `OBSSPLAT_BACKEND` | `auto`, `triton`, `pytorch` | `auto` |
| `OBSSPLAT_GLUON` | `0`, `1` | `1` on Linux with Triton ≥ 3.8.0; `0` otherwise |
| `OBSSPLAT_TMA` | `0`, `1` | `1` on Linux with Triton ≥ 3.8.0; `0` otherwise |
| `OBSSPLAT_CUDA_GRAPHS` | `0`, `1` | `1` on Linux Triton backends; `0` on Windows and Pure PyTorch |

`tests/unit/test_triton_compat.py` verifies both the version/platform guard matrix and AST-level Triton portability across every `@triton.jit` kernel in the package. `obssplat info` reports the active `cuda_backend`, `gluon_available` (with reason), `tma_available`, and `cuda_graphs_available`.

Nothing compiles at import time. Triton compiles a kernel on its first launch and keeps the binary in its own cache, so the first call in a new process takes longer than the following ones.

## Custom ops and `torch.compile`

The CUDA kernels are exposed as ops in the `obssplat::` namespace, 46 in total, four of them backward passes. Most are registered with `torch.library.custom_op` and a `register_fake` implementation that returns outputs of the right shape, dtype and layout without running the kernel. The window attention is a `torch.library.triton_op`, which PyTorch traces through. With them, `torch.compile(fullgraph=True)` and fake-tensor tracing see through the model without graph breaks. From [`obssplat/models/decoders/rgb_output.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/decoders/rgb_output.py):

```python
@finish_rgb.register_fake
def _(head, bias, base):
    b, _, h, w = head.shape
    return base.new_empty((b, 3, 4 * h, 4 * w))
```

Four kernels are differentiable and register their backward with `register_autograd`: the splat (`obssplat::splat_triton`), the RVRT deformable attention, the RVRT window attention and the set-fusion source tokens. Fine-tuning uses them; `obssplat finetune --compile` compiles the RVRT stage bodies, the motion head, the set fusion, the decoder and the scale head. See the [Fine-Tuning Guide](/finetuning/guide).

## CUDA graphs

A streaming window of a small clip launches thousands of short kernels: RAFT updates, RVRT blocks, guided alignment, heads. On frames of a few hundred pixels the host spends longer issuing them than the GPU spends running them. `EncodeGraphs` in [`obssplat/runtime/graphs.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/runtime/graphs.py) records the encode of a window once and replays it for every later window with the same signature.

| Rule | Value |
|---|---|
| What is recorded | `ObsSplat.encode` of one streaming window (on Ada, its overlap variant). The render runs eagerly with variable batch sizes. |
| Eligible windows | Batch of one clip, inference mode, at most 480 × 480 = 230,400 LR pixels per frame (one 448-pixel tile with a 16-pixel halo on each side) and at most $3 \cdot 2^{20}$ pixels per window |
| Signature | Shape, strides, dtype and device of the frames, the exposure and any shared prefix; owned range; autocast state; the process-wide kernel selection |
| First window of a signature | Runs eagerly, so Triton compilation, autotuning and library heuristics never happen during capture; its result is used, and the graph is recorded right after |
| Replay | Copies the inputs into the graph's static buffers and replays. The state lives in the graph's buffers until the next replay, which the streaming loop guarantees by encoding one window at a time on one stream. |
| Capacity | 4 graphs per model, least recently used first out; one memory pool per device shared by all of them |
| Failure | A signature that cannot be captured, for example out of memory, stays eager |
| Invalidation | Moving or casting the model clears the recordings |

RAFT is graph-safe because its coordinate grid and lookup offsets are created on the device; torchvision creates them on the host and copies them inside `forward`, which capture forbids.

## Checking the active backend

`obssplat info` prints the backend of every visible GPU, the Triton version and whether Gluon is available. On a GH200:

```bash
obssplat info -w obssplat.safetensors
```

```text
ObsSplat 0.1.0 | Python 3.12.3 | PyTorch 2.15.0a0+875d815502.nv26.10
CPU:     aarch64 (72 logical cores) | backend=grace_arm64_sve_neon
Triton:  3.8.0 (gluon=available)
Logging: tensorboard=available, wandb=available
FFmpeg:  available (encoders: h264, h265, av1)
GPU[0]:  NVIDIA GH200 480GB (sm_90, 95.0 GiB, backend=hopper_sm90)
Weights: obssplat.safetensors (77.2 MB, v0.1.0, encoder=rvrt128_iart, scale_head=learned, exposure=global)
```

The same data is available from Python through `obssplat.diagnostics.system_info`, or as JSON with `obssplat info --json`:

```python
from obssplat.diagnostics import system_info

info = system_info()
print(info["machine"], info["cpu_count"], info["cpu_backend"])
print([(g["name"], g["capability"], g["backend"]) for g in info["gpus"]])
```

```text
aarch64 72 grace_arm64_sve_neon
[('NVIDIA GH200 480GB', '9.0', 'hopper_sm90')]
```

The label reports the compute capability. The kernels still choose per call, so an op whose shape a specialized kernel does not cover runs its portable version on any GPU. [CLI](/reference/cli) documents `obssplat info`, and [Throughput](/performance/throughput) has the measurements per GPU.

Next: [CPU Kernels](/architecture/cpu-kernels).
