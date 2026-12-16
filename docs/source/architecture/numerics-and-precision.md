# Numerics & Precision

ObsSplat keeps everything that is geometry or accumulation in IEEE FP32 and runs the heavy convolutions, linear layers and attention products with BF16 operands and FP32 accumulation. TF32 and global fast-math are never enabled. The policy follows from the goal of the model: fidelity first. A splat is only as sharp as the positions it lands on, and an RGB base is only as accurate as the sums that form it.

## IEEE FP32, no TF32

TF32 keeps 10 explicit mantissa bits, the same as FP16. PyTorch can run "float32" matrix products and cuDNN convolutions in TF32, and some environments make that the default. The NGC PyTorch container sets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, and cuDNN defaults to TF32 for convolutions. The global `torch.backends.fp32_precision` setting does not override a per-backend value set by the environment, so every backend has to be switched explicitly.

[`obssplat/utils/precision.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/utils/precision.py) has three functions:

| Function | Effect |
|---|---|
| `use_ieee_fp32()` | Sets `fp32_precision = "ieee"` on `torch.backends`, `torch.backends.cuda.matmul`, `torch.backends.cudnn.conv` and `torch.backends.cudnn.rnn` |
| `fp32_settings()` | Returns the four current values |
| `check_fp32(device, tol=1e-5)` | Runs a 256 × 256 matmul and a 3 × 3, 32-channel convolution in FP32, compares them with FP64, returns the relative errors and raises `RuntimeError` if either exceeds `tol` |

`load_model` calls `use_ieee_fp32()` before it builds the model and, on CUDA, `check_fp32()`. Only the `fp32_precision` API is used. The legacy `allow_tf32` flags are never read or written: once the new API is in use, PyTorch raises when the legacy cuDNN flag is read.

On a GH200 in the NGC container:

```python
from obssplat.utils import precision

print(precision.fp32_settings())
precision.use_ieee_fp32()
print(precision.fp32_settings())
print(precision.check_fp32("cuda"))
```

```text
{'global': 'none', 'cuda.matmul': 'tf32', 'cudnn.conv': 'tf32', 'cudnn.rnn': 'tf32'}
{'global': 'ieee', 'cuda.matmul': 'ieee', 'cudnn.conv': 'ieee', 'cudnn.rnn': 'ieee'}
{'matmul': 2.4919420644911755e-07, 'conv': 6.582679588630768e-07}
```

Without `use_ieee_fp32()`, the same check fails on the matmul:

```text
RuntimeError: float32 is not IEEE on cuda (TF32 active?): {'matmul': 0.00032531161771641573}; settings {'global': 'none', 'cuda.matmul': 'tf32', 'cudnn.conv': 'tf32', 'cudnn.rnn': 'tf32'}
```

The relative error drops from $3.3 \times 10^{-4}$ to $2.5 \times 10^{-7}$. Code that builds the model without `load_model` should call both functions itself.

## Precision by component

On CUDA, `ClipModel` runs the model under BF16 autocast. Geometry code disables autocast and works on explicit FP32 tensors. The table lists the CUDA path, which is the reference for the other backends.

| Component | Precision | Notes |
|---|---|---|
| RAFT feature and context encoders, motion encoder, ConvGRU convolutions, flow head, mask head | BF16 operands, FP32 accumulation | The GRU hidden state stays FP32 |
| RAFT correlation volume, pyramid, lookup, coordinates, convex upsampling | FP32 | |
| Flows, forward-backward error, local variance, consistency weight $c$ | FP32 | |
| RVRT convolutions, linear layers, window attention products | BF16 operands, FP32 accumulation | LayerNorm statistics, softmax and residual sums in FP32 |
| Guided deformable attention: offsets, sampling positions, bilinear samples, softmax, weighted sum | FP32 | Runs with autocast off |
| IART alignment: positions, fractional offsets, sine encodings | FP32 | The key and value projections round once to BF16, as the autocast linear does |
| Flow composition in the propagation (`flow_warp`) | FP32 | |
| Motion head and payload head convolutions | BF16 operands, FP32 accumulation | Coefficients, logits and $z$ are converted to FP32; the payload is stored in BF16 |
| Spline evaluation, displacement, HR positions | FP32 | Elementwise multiply-adds over the knots, no matrix product |
| Visibility weights $w$ | FP32 | |
| Splat: scatter, blur, normalization, log-coverage | FP32 | The BF16 payload is read as FP32 |
| Set fusion tokens and 1 × 1 MLP | BF16 operands, FP32 accumulation | |
| Set fusion softmax and reductions | FP32 | The four set statistics are rounded to BF16 for the decoder |
| RGB base | FP32 | |
| Decoder convolutions, $\tau$ and exposure MLPs | BF16 operands, FP32 accumulation | |
| RGB residual and output frame | BF16 head output, FP32 sum | The residual is added to the FP32 base in FP32 |
| Scale head (×6, ×8) | FP32 | Autocast off; matrix products with IEEE inputs |
| ×2 resize | FP32 | Antialiased bicubic |
| Output frames | `uint8` | See [Output quantization](#output-quantization) |

The dtypes of an encoded state show the split. Geometry and weights are FP32, the encoder features and the payload BF16, and the rendered frame FP32:

```python
import torch
import obssplat

model = obssplat.load_model("obssplat.safetensors", device="cuda")
frames = torch.rand(1, 8, 3, 96, 128, device="cuda")
with torch.no_grad(), model.autocast(frames.device):
    state = model.encode(frames)
    out = model.render(state, torch.tensor([3, 3]), torch.tensor([0.25, 0.5]), scale=8)
for name, t in [
    ("flows.fwd", state.flows.fwd),
    ("feats", state.feats),
    ("fwd.traj.coeffs", state.fwd.traj.coeffs),
    ("fwd.vis", state.fwd.vis),
    ("fwd.z", state.fwd.z),
    ("fwd.c", state.fwd.c),
    ("fwd.err", state.fwd.err),
    ("payload", state.payload),
    ("render x8", out),
]:
    print(f"{name:16s} {str(t.dtype):15s} {tuple(t.shape)}")
```

```text
flows.fwd        torch.float32   (1, 7, 2, 96, 128)
feats            torch.bfloat16  (1, 8, 64, 96, 128)
fwd.traj.coeffs  torch.float32   (8, 2, 96, 128, 16)
fwd.vis          torch.float32   (8, 96, 128, 4)
fwd.z            torch.float32   (8, 96, 128)
fwd.c            torch.float32   (8, 96, 128)
fwd.err          torch.float32   (8, 1, 96, 128)
payload          torch.bfloat16  (8, 19, 96, 128)
render x8        torch.float32   (2, 3, 768, 1024)
```

The CPU backends keep the tensors passed between operations in FP32, apart from a few hand-offs to consumers that round to BF16 anyway, and round to BF16 inside the kernels. [CPU Kernels](/architecture/cpu-kernels#bf16-handoff-rules) lists the rules.

## Why geometry stays FP32

BF16 has 8 significant bits. Between 1024 and 2048 its spacing is 8 pixels, and FP16's is 1 pixel. An HR coordinate on a 2560-pixel-wide output does not survive either:

```python
import torch

pos = torch.tensor([319.37, 1283.37, 2047.37])  # HR x coordinates, in pixels
print(pos.tolist())
print(pos.bfloat16().float().tolist())
print(pos.half().float().tolist())
```

```text
[319.3699951171875, 1283.3699951171875, 2047.3699951171875]
[320.0, 1280.0, 2048.0]
[319.25, 1283.0, 2047.0]
```

The model's job is to place each observation at its sub-pixel position. Rounded positions would splat every point onto a coarse lattice. The same argument applies to the other FP32 parts:

- Sampling positions of the deformable attention and the IART alignment are positions too. In BF16 they would round to about one LR pixel.
- The importance factor $\exp(z)$ ranges over $e^{\pm 8}$, and the splat adds many contributions of very different weight before dividing by the coverage. FP32 keeps the small ones.
- Between 0.5 and 1 BF16's spacing is 1/256, about one 8-bit code value. A BF16 RGB base would carry up to half a code value of rounding before the final quantization.

## Accumulation rules for kernels

Every Triton, Gluon and C++ kernel follows the same rules, so that it computes the function of its PyTorch reference. What remains is the summation order and the accuracy of transcendental functions such as `exp`.

| Rule | How it is enforced |
|---|---|
| BF16 operands accumulate in FP32 | Tensor-core MMAs (WGMMA, `mma_v2`), `tl.dot`, Arm BFMMLA and AVX-512 `VDPBF16PS` all accumulate into FP32 registers |
| FP32 matrix products are IEEE | `tl.dot(..., input_precision="ieee")` on FP32 operands; Triton's default for FP32 inputs is TF32 |
| No implicit fused multiply-add where the reference rounds twice | Triton kernels that must match such a reference are launched with `enable_fp_fusion=False`; the C++ extensions build with `-ffp-contract=off` and use FMA only through explicit intrinsics |
| Rounding happens where autocast would round | Fused epilogues reproduce each intermediate BF16 rounding of the eager operations (see below) |
| Reductions run in FP32 | LayerNorm statistics, softmax, splat accumulation and normalization, set-fusion statistics |
| Geometry is FP32 inside the kernel | Offsets, sampling positions, spline sums and splat positions are FP32 even when the features are BF16 |
| No global fast-math | The C++ extensions build without `-ffast-math`; their flags `-fno-math-errno -fno-trapping-math` do not change results |

The decoder's FiLM epilogue is an example of the fourth rule. The reference, `epilogue_reference` in [`obssplat/models/decoders/film.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/decoders/film.py), spells out what eager PyTorch does under BF16 autocast, and the fused kernels apply the same roundings in registers:

```python
def epilogue_reference(
    conv: torch.Tensor, bias: torch.Tensor, operand: torch.Tensor, modulate: bool
) -> torch.Tensor:
    """The eager block operations, including each intermediate BF16 rounding."""
    h = conv + bias.bfloat16()[None, :, None, None]
    if modulate:
        gamma, beta = operand[:, :, None, None].chunk(2, dim=1)
        return (h * (1 + gamma) + beta).relu()
    return operand + h
```

## Output quantization

Rendered frames are FP32 RGB in $[0, 1]$. They become `uint8` by clamping to $[0, 1]$, scaling by 255 and rounding half up:

$$q = \bigl\lfloor 255 \cdot \mathrm{clamp}(x, 0, 1) + 0.5 \bigr\rfloor$$

| Implementation | Where |
|---|---|
| `obssplat.api.quantize` | The PyTorch reference, used on any device |
| `obssplat::device_rgb8`, `obssplat::host_rgb8` | CUDA, [`obssplat/runtime/quantize.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/runtime/quantize.py): one Triton kernel packs strided FP32 `[N, 3, H, W]` into interleaved `[N, H, W, 3]` bytes |
| `obssplat::quantize_rgb_nhwc` | ARM64 Grace CPU extension |

Round half up differs from `torch.round`, which rounds half to even. $2.5/255$ is a value where the two disagree:

```python
import torch
from obssplat.api import quantize
from obssplat.runtime.quantize import device_rgb8, device_rgb8_reference

x = torch.tensor([-0.25, 0.0, 2.5 / 255, 0.5, 1.0, 1.5])
print((x * 255).tolist())
print(quantize(x).tolist())
print(torch.round(x.clamp(0, 1) * 255).to(torch.uint8).tolist())

frames = torch.rand(4, 3, 720, 1280, device="cuda") * 1.2 - 0.1
print(torch.equal(device_rgb8(frames), device_rgb8_reference(frames)))
```

```text
[-63.75, 0.0, 2.5, 127.5, 255.0, 382.5]
[0, 0, 3, 128, 255, 255]
[0, 0, 2, 128, 255, 255]
True
```

The Triton kernel is launched with `enable_fp_fusion=False`, so $255x + 0.5$ is rounded twice, as in the reference, and the bytes match exactly.

## Determinism

- No state crosses calls. `upscale` computes its output from its inputs and the weights. Recorded CUDA graphs reuse a launch sequence, never values, and window sharing lives only for one call.
- The output does not depend on how the work is batched. Output instants are rendered independently, so the render batch size does not change any frame, and with scene-cut detection off, streaming input gives the same bytes as the whole clip.

Repeated calls on the same machine reproduce the output in practice. Three calls on a GH200:

```python
import numpy as np
import obssplat

model = obssplat.load_model("obssplat.safetensors", device="cuda")
clip = np.random.default_rng(0).integers(0, 256, size=(8, 96, 128, 3), dtype=np.uint8)
runs = [np.concatenate(list(obssplat.upscale(model, clip, scale=4, time_scale=2))) for _ in range(3)]
print(runs[0].shape, all(np.array_equal(runs[0], r) for r in runs[1:]))
```

```text
(15, 384, 512, 3) True
```

A similar check on the Grace CPU backend also returned identical bytes.

Two limits apply:

- On CUDA, the code does not guarantee this. The splat scatters with FP32 atomic additions, whose order the hardware schedules. In repeated runs on the GH200, about one run in three had a few pixels of one frame differ by one intensity level. The CPU splat has no atomics: every output cell sums the same terms in the same order, and the reference blur is a fixed-order sum that does not depend on the batch.
- Across backends, for example a Hopper GPU, an Ada GPU and a CPU, the kernels and their summation orders differ, so outputs agree to the accuracy of the kernels, not bit for bit.

## Reference equivalence

Every Triton, Gluon and C++ kernel in the package has a PyTorch reference next to it and a test that compares the two. Differentiable kernels are compared on their gradients as well. References are either the module's own PyTorch path or a `*_reference` function in the kernel's module.

| Kernel | Reference | Test | Tolerance |
|---|---|---|---|
| Splat, `obssplat/models/splat/kernels.py` | `reference.splat` | `tests/gpu/test_kernels.py::test_splat_matches_reference` | Relative $10^{-5}$ forward, $10^{-4}$ gradients |
| Deformable attention, `obssplat/models/encoders/rvrt/deform_attn_triton.py` | `deform_attn.deform_attn_reference` | `tests/gpu/test_kernels.py::test_deform_attn_matches_reference` | Relative $10^{-5}$ |
| Set fusion tokens, `obssplat/models/fusion_tokens_triton.py` | `source_tokens` | `tests/gpu/test_kernels.py::test_fusion_tokens_match_aten` | Bit-exact |
| RGB packing, `obssplat/runtime/quantize.py` | `rgb8_reference` | `tests/gpu/test_host_rgb8.py` | Bit-exact |
| CPU BF16 convolution, `obssplat::conv2d_bf16` | `ops.conv2d_bf16_reference` | `tests/unit/test_cpu_kernels.py` | `rtol=1e-5`, `atol=1e-4` |

A reference reproduces the kernel's roundings, for example BF16 operands with FP32 accumulation, so the tolerance only covers summation order. The RGB packing test also checks the FP32 values at and next to every half-way point between two code values, NaN and the infinities. Every op is registered through `torch.library` with a fake implementation, or as a `triton_op`, which keeps `torch.compile(fullgraph=True)` working; [GPU Backends](/architecture/gpu-backends#custom-ops-and-torch-compile) covers the registrations, and [Testing](/developer/testing) the test suites.

The same rule decides which optimizations are accepted. A faster path must produce the frames of the reference within the accuracy of an exact reimplementation: different kernels, fusion, compilation or reduction order. Changing what the model computes, such as fewer RAFT iterations, a shorter encoder window, other tiling, dropped inputs or lower precision for geometry, is not an optimization.

Next: [GPU Backends](/architecture/gpu-backends).
