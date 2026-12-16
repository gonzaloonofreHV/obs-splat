# CPU Kernels

On the CPU (`device="cpu"`), ObsSplat runs on native C++20 kernels for two CPU families: ARM64 Grace (SVE, NEON and BFMMLA) and x86_64 (AVX-512 BF16, AVX-512 or AVX2 with FMA3). The kernels are in [`obssplat/cpu/`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/cpu/ext.py). They ship as C++ source in the wheel and are compiled for the host the first time they are needed. A host with neither family runs the PyTorch modules of the model.

## Backend selection

`load_model(device="cpu")` calls `configure_cpu_runtime` in [`obssplat/api.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/api.py), which picks one tier from the CPU flags in `/proc/cpuinfo` ([`obssplat/cpu/ext.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/cpu/ext.py)):

| Host | Required CPU flags | Extension | Source | `obssplat info` label |
|---|---|---|---|---|
| ARM64 | `sve`, and `bf16` or `svebf16` | `obssplat_cpu` | `csrc/obssplat_cpu.cpp` | `grace_arm64_sve_neon` |
| x86_64 | `avx2`, `fma`, `avx512f`, `avx512bw`, `avx512vl`, `avx512dq`, `avx512_bf16` | `obssplat_cpu_x86_avx512bf16` | `csrc/obssplat_cpu_x86.cpp` | `x86_64_avx512bf16` |
| x86_64 | `avx2`, `fma`, `avx512f`, `avx512bw`, `avx512vl`, `avx512dq` | `obssplat_cpu_x86_avx512` | `csrc/obssplat_cpu_x86.cpp` | `x86_64_avx512` |
| x86_64 | `avx2`, `fma` | `obssplat_cpu_x86_avx2` | `csrc/obssplat_cpu_x86.cpp` | `x86_64_avx2` |
| Any other | | None | | `portable_pytorch` |

On x86_64 the first tier whose flags are present wins, in the order of the table. A flag counts only if every logical processor reports it, which matters on hybrid CPUs whose core types differ. One x86 source covers the three tiers; the compiler flags select the code paths. The ARM64 check does not look for Grace specifically: any ARM64 host that reports the two flags selects that tier, and the source is compiled with `-mcpu=neoverse-v2`.

`obssplat info` prints the tier on its `CPU:` line; [GPU Backends](/architecture/gpu-backends#checking-the-active-backend) shows the full output. From Python, on a GH200 node:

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

There is no environment variable or option that forces a tier or turns the native kernels off. The tier follows the CPU flags.

## Build on first use

Nothing is compiled at import time. `obssplat.cpu.ext.load()` compiles the source for the selected tier with `torch.utils.cpp_extension.load` the first time it is called. `load_model(device="cpu")` calls it while it installs the extension's caching allocator, so the build happens in the first CPU `load_model` on a host. Later processes load the cached library.

```python
import time

from obssplat.cpu import ext

print(ext.is_available(), ext.x86_isa())
start = time.perf_counter()
module = ext.load()
print(module.__name__, f"{time.perf_counter() - start:.1f} s")
```

The first process on the GH200's Grace CPU, with GCC 13.3, builds the extension:

```text
True None
obssplat_cpu 30.5 s
```

A second process loads it from the cache:

```text
True None
obssplat_cpu 0.1 s
```

| Item | Detail |
|---|---|
| Requirements | A C++ compiler with C++20 support, `ninja`, OpenMP. PyTorch's builder uses `c++`, or the compiler in `$CXX`. The CPU Dockerfile (`docker/Dockerfile.cpu`) installs `g++` and `ninja-build`. |
| Cache | `$TORCH_EXTENSIONS_DIR/<extension>`, by default under `~/.cache/torch_extensions/` in a directory named after the Python and CUDA versions (`py312_cu134` on the machine above) |
| Rebuild | PyTorch rebuilds when the source or the flags change |
| Build failure | `load_model` raises `RuntimeError: Error building extension ...`. There is no automatic fallback to the portable path. |

The compiler flags are fixed in `ext.py`:

| Flags | Tier | Purpose |
|---|---|---|
| `-O3 -fopenmp` | All | Optimization and OpenMP |
| `-fno-math-errno -fno-trapping-math` | All | Lets the compiler inline math functions and vectorize conditional floating-point code; does not change results |
| `-ffp-contract=off` | All | `a * b + c` rounds twice, as in the PyTorch references; the kernels use fused multiply-adds only through explicit intrinsics |
| `-mcpu=neoverse-v2` | ARM64 | Neoverse V2 (Grace) code generation, including SVE and BF16 |
| `-std=c++20 -mavx2 -mfma` | x86_64 | Language standard and the AVX2 base |
| `-mavx512f -mavx512bw -mavx512vl -mavx512dq -mprefer-vector-width=512` | AVX-512 tiers | 512-bit vectors |
| `-mavx512bf16` | AVX-512 BF16 | `VDPBF16PS` BF16 dot products |

No `-ffast-math`: the kernels keep IEEE FP32 semantics. PyTorch's builder adds `-fPIC` and, with the PyTorch build used here, `-std=c++20` on ARM64 as well:

```bash
grep -o -- '-fPIC.*' ~/.cache/torch_extensions/py312_cu134/obssplat_cpu/build.ninja
```

```text
-fPIC -std=c++20 -O3 -fopenmp -fno-math-errno -fno-trapping-math -ffp-contract=off -mcpu=neoverse-v2
```

## ARM64 Grace

`obssplat_cpu.cpp` uses three instruction sets, each where it fits:

| Feature | Used for |
|---|---|
| NEON, 128-bit FP32 | Vector arithmetic in most kernels, for example the splat, LayerNorm, GELU, flow warps, spline sums and set fusion |
| BFMMLA (`vbfmmlaq_f32`) | BF16 matrix products with FP32 accumulation: convolutions, linear layers, window attention $QK^\top$ and $PV$, the Winograd GEMMs. Built when the compiler defines `__ARM_FEATURE_BF16_VECTOR_ARITHMETIC`. |
| SVE, vector-length agnostic | `FEXPA`-based exponentials for attention softmax numerators and the tanh GELU, and predicated FP32-to-BF16 conversion stores |

The kernels compute exponentials with their own polynomial or `FEXPA` approximations. The source documents them at about one FP32 ulp, and at BF16 accuracy for softmax numerators that become BF16 operands of the $PV$ product.

3 × 3 convolutions with enough channels use Winograd $F(2 \times 2, 3 \times 3)$: each 4 × 4 input patch is transformed in FP32 and rounded to BF16, the 16 transform positions become 16 BF16 GEMMs over the input channels against pre-transformed weights with FP32 accumulation, and the output transform is FP32. The bias, the FiLM scale and shift, the activation and the residual are applied in the output transform. The decoder's FiLM blocks and the RVRT stage input convolutions use it.

The Grace extension registers 34 kernels; [`obssplat/cpu/ops.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/cpu/ops.py) wraps them as `torch.library` ops.

## x86_64

`obssplat_cpu_x86.cpp` builds its GEMMs from one packed BF16 weight panel per 32 output channels. The tiers differ in the inner product:

| Tier | Inner product | Register tile |
|---|---|---|
| AVX-512 BF16 | `_mm512_dpbf16_ps` (`VDPBF16PS`): pairs of BF16 products into FP32 | 8 rows × 32 columns |
| AVX-512 | BF16 operands expanded to FP32 by bit shifts, two `_mm512_fmadd_ps` per pair | 4 rows × 32 columns |
| AVX2 + FMA3 | The same expansion with 256-bit `_mm256_fmadd_ps` | 4 rows × 8 columns, four passes per panel |

The x86 extension registers 26 kernels. Several fuse whole model stages: `swin_stage`, `stl_fused` and `rstb_output` run RVRT's Swin layers with each thread owning whole windows, including shifted boundaries; `rvrt_clip_conv` runs the Winograd input convolution of a propagation step straight from the branch features; `projected_deform_attn` forms the deformable attention offsets from the offset network's hidden features inside the attention; `source_fusion` splats both sources and fuses them in one pass.

## Native operations by stage

| Stage | Grace | x86_64 |
|---|---|---|
| RAFT encoders | BF16 convolutions for the stride-1 layers (`conv2d_bf16`); direct FP32 convolution for layers with few input channels (`conv2d_direct_f32`) | ATen FP32 convolutions |
| RAFT update iterations | Correlation lookup (`corr_lookup`), BF16 ConvGRU with the context's share precomputed once per call and native gates (`gru_gates`, `gru_update`), BF16 motion encoder | Correlation lookup, BF16 ConvGRU with native gates |
| RVRT Swin layers | Window attention on the unpartitioned clip (`window_attention_grid`), BF16 linear layers and MLP (`linear_bf16`, `mlp_bf16`), LayerNorm (`layer_norm_f32`), GELU | Fused Swin stages (`swin_stage`, `stl_fused`, `rstb_output`) |
| RVRT input convolutions | BF16 Winograd (`winograd_conv3x3_multi`) | BF16 Winograd per clip step (`rvrt_clip_conv`) |
| Guided deformable attention | Offsets formed in the kernel (`deform_attn_flow_nhwc`), BF16 projections, BF16 offset network | Offset projection fused into the attention (`projected_deform_attn`), Winograd offset network |
| IART alignment | `implicit_warp_attn`, `iart_frac_encoding` | `implicit_warp_attn`, `iart_frac_encoding` |
| Flow warps in propagation | `flow_warp_nhwc` | ATen `grid_sample` |
| Motion and payload heads | BF16 trunk and payload convolutions, FP32 trajectory and visibility output convolutions (`conv2d_f32`), bilinear sampling (`bilinear_sample_border`) | Neighbor gathering (`motion_neighbors`), Winograd trunk; ATen FP32 output and payload convolutions |
| Spline and weights at $\tau$ | `spline_at` | Inside `source_fusion` |
| Splat and set fusion | `splat_fwd`, `set_fusion` | `source_fusion` |
| Decoder | Winograd FiLM blocks with FiLM, ReLU and residual in the output transform; BF16 input and head convolutions; `pixel_shuffle_f32` | Winograd FiLM blocks; ATen FP32 input and head convolutions |
| Scale head | Fused MLP with BF16 hidden layer (`scale_head_mlp_bf16`), BF16 projection, `upsample_bicubic` | Fused MLP with BF16 hidden layer, FP32 projection |
| Output | `quantize_rgb_nhwc` | PyTorch `quantize` |
| Memory | Caching allocator | Caching allocator |

On the portable path, the model runs its PyTorch modules in FP32: CPU autocast is not used, and attention goes through `scaled_dot_product_attention`.

## BF16 handoff rules

The CPU backends follow the precision of the CUDA reference, described in [Numerics & Precision](/architecture/numerics-and-precision), with their own way of getting there:

- Tensors passed between operations are FP32. BF16 exists inside the kernels: activations are rounded to BF16 (round to nearest even) as they are loaded into GEMM panels, products accumulate in FP32, and the epilogue (bias, FiLM scale and shift, activation, residual) runs in FP32 on the accumulator.
- Weights are packed to BF16 once, in `load_model`, after any LoRA adapters have been merged into the FP32 weights. The packings (`pack_conv_bf16`, `pack_linear_bf16`, `pack_winograd_bf16`) are derived from the parameters and are not part of the state dict. Code that changes the weights afterwards has to repack them.
- A kernel hands a BF16 tensor to the next operation only when that operation would round its input to BF16 anyway, so the values are the same as with an FP32 hand-off. The cases are `linear_bf16(..., out_bf16=True)`, the IART-aligned features into the offset network's first convolution, the projected queries, keys and values of the deformable attention, and the padded inputs between chained 3 × 3 convolutions (`conv2d_bf16_*_to_padded`). `tests/unit/test_cpu_bf16_handoff.py` checks such hand-offs for exact equality.
- BF16 inputs are converted to FP32 exactly when a kernel loads them.
- Geometry stays FP32: offsets and sampling positions, spline sums, splat positions and accumulation, set-fusion reductions and the RGB base.
- The Winograd convolutions round the transformed operands to BF16, not the original ones. Their reference, `winograd_conv3x3_reference`, applies the same roundings, and the kernels match it up to FP32 summation order.

Which layers take BF16 operands mostly follows the CUDA path, with exceptions in both directions:

- FP32 on the CPU, BF16 on CUDA: the motion head's trajectory and visibility output convolutions on both families; on x86 also the RAFT encoders, the payload head and the decoder's input and head convolutions, among others.
- BF16 on the CPU, FP32 on CUDA: the scale head's hidden layer on both families, and its input projection on Grace. CUDA runs the scale head in FP32 outside autocast.

The dtype listing from [Numerics & Precision](/architecture/numerics-and-precision#precision-by-component), run with `device="cpu"` on the Grace backend, shows the FP32 hand-offs. On CUDA, `feats` and `payload` are BF16:

```text
flows.fwd        torch.float32   (1, 7, 2, 96, 128)
feats            torch.float32   (1, 8, 64, 96, 128)
fwd.traj.coeffs  torch.float32   (8, 2, 96, 128, 16)
fwd.vis          torch.float32   (8, 96, 128, 4)
fwd.z            torch.float32   (8, 96, 128)
fwd.c            torch.float32   (8, 96, 128)
fwd.err          torch.float32   (8, 1, 96, 128)
payload          torch.float32   (8, 19, 96, 128)
render x8        torch.float32   (2, 3, 768, 1024)
```

Every native op has a PyTorch reference in `obssplat/cpu/ops.py` (the `*_reference` functions) and a test under `tests/unit/` (`test_cpu_*.py` for Grace, `test_x86_*.py` for x86).

## Threading

| Item | Behavior |
|---|---|
| Thread count | `torch.get_num_threads()`. `configure_cpu_runtime` applies `TORCH_NUM_THREADS` or, if that is unset, `OMP_NUM_THREADS` with `torch.set_num_threads` when the value is a positive integer. |
| Grace kernels | ATen's intra-op thread pool (`at::parallel_for`) |
| x86 kernels | OpenMP parallel regions; Swin kernels give each thread whole windows |
| Remaining ATen convolutions (Grace) | `CPUConv2d` from [`obssplat/runtime/cpu_conv.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/runtime/cpu_conv.py) |

ATen's CPU convolution without oneDNN parallelizes over the images of a batch, and each image then runs a single-threaded GEMM. A batch of 2 would use 2 of 32 cores. `CPUConv2d` runs such batches one image at a time, so each im2col and GEMM gets all threads; it is the same kernel on the same data, and the values do not change. It keeps the batched call when there are at least twice as many images as threads, or at least as many images as threads and less than $32 \times 10^6$ FLOPs per image.

To limit the threads of one run:

```bash
OMP_NUM_THREADS=16 obssplat upscale -i in.mp4 -o out.mp4 -s 4 -t 2 --device cpu
```

## Memory and dispatch overhead

- Caching allocator. Both extensions install a caching allocator as PyTorch's CPU allocator. Freed blocks of 1 MiB or more are handed to later allocations of the same size class instead of being unmapped, so the large tensors of each window do not page-fault fresh memory again. The cap is 32 GiB or an eighth of the physical memory, whichever is smaller. Memory is reused, never its contents.
- Eager entry points. A plain eager call of a CPU op, with no autograd, compilation or dispatch mode active, calls the kernel directly and skips the dispatcher round trip, about 10–20 µs per call according to `obssplat/cpu/ops.py`. Under `torch.compile`, autograd or fake tensors the registered op runs instead; both run the same kernel.
- Window sharing. On the CPU, overlapping streaming windows of one call share the flows of each frame pair and the shallow encoder features of each frame, and RAFT encodes each frame once for both directions. The per-frame heads run only on the frames that a window's rendered intervals read. See [Model Architecture](/architecture/overview#streaming-windows-and-halo).

Next: [CPU throughput](/performance/throughput/cpu), measured on Grace and on an AVX-512 BF16 x86 CPU.
