# Model Architecture

<ModelFigure />

ObsSplat has 20.21 M parameters in one set of weights. Inference has two phases. The encode runs once per input frame, on the low-resolution (LR) grid, and gives every LR pixel a trajectory through time, a visibility weight and a payload. The render runs once per output instant $t + \tau$: the two neighboring frames splat their observations onto the ×4 grid in IEEE FP32, set fusion turns them into an RGB base, and a decoder adds a residual. Nothing that is independent of $\tau$ runs in the render, so each additional output frame costs one render.

<ArchitectureDiagram />

The model is `ObsSplat` in [`obssplat/models/obssplat.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/obssplat.py). Its base class `ClipModel` in [`obssplat/models/clip_model.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/clip_model.py) schedules streaming windows and output instants.

## Coordinates and notation

| Symbol | Meaning |
|---|---|
| $y_t$, $t = 0 \ldots T-1$ | LR input frames, RGB in $[0, 1]$ |
| $\tau \in [0, 1)$ | Position of the output instant between frames $t$ and $t + 1$ |
| $f_t$, $f^b_t$ | Flow from frame $t$ to $t + 1$ and to $t - 1$, in LR pixels |
| $u$ | An LR pixel position, $(x, y)$ |
| $p$ | A position on the ×4 grid, in HR pixels |

HR pixel $j$ has its center at $j$. An LR pixel $i$ lands at $4i + 1.5$ on the ×4 grid when it does not move, the MATLAB bicubic center alignment (`lr_to_hr` in [`obssplat/models/splat/reference.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/splat/reference.py)).

## Encode: once per input frame

### Optical flow

`RAFTFlow` ([`obssplat/models/flow/raft.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/flow/raft.py)) is torchvision's RAFT-large architecture. Its trained weights are part of the ObsSplat file. It runs 12 update iterations and returns the forward and the backward flow of every consecutive pair:

- Frames are mapped from $[0, 1]$ to $[-1, 1]$ and padded (replicate, bottom and right) to a multiple of 8 and to at least 128 pixels, which the 4-level correlation pyramid needs. The flows are cropped back.
- At inference, the frames of a batch of pairs are encoded once and both directions of each pair are refined together. The two directions share one correlation matrix, transposed.
- Only the final iteration is upsampled. torchvision upsamples every iteration; the result is the same.
- The coordinate grid and the lookup offsets are created on the device, so the flow can be recorded in a CUDA graph.

### Encoder

The encoder is RVRT ([`obssplat/models/encoders/rvrt/model.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/encoders/rvrt/model.py)) at width 128 with IART-style implicit alignment. It takes the frames, standardized with the ImageNet mean and standard deviation, and the RAFT flows, and returns 64 feature channels per LR pixel.

| Setting | Value |
|---|---|
| Width, attention heads | 128, 4 (head dimension 32) |
| Swin window | 2 × 8 × 8 in propagation, 1 × 8 × 8 in the shallow extractor and the reconstruction |
| Residual Swin blocks (each of 2 layers) | 2 shallow, 4 per propagation branch, 2 reconstruction |
| Propagation | Backward, forward, backward, forward, over clips of 2 frames |
| Guided deformable attention | 8 heads, 16 groups, 3 × 3 sampling window, offsets up to ±10 LR pixels around the flow |
| Output | 1 × 1 convolution from 128 to 64 channels, LeakyReLU 0.1 |
| GELU | Tanh approximation |

Unlike the published RVRT, the encoder has no SpyNet (RAFT supplies the flows) and no upsampler (it returns a feature map).

The offset network of each guided deformable attention sees the features of the other frames aligned to the current frame. RVRT aligns them with a bilinear warp. ObsSplat uses IART-style implicit alignment instead (`ImplicitWarp` in [`obssplat/models/encoders/iart_align.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/encoders/iart_align.py)): the integer part of $u + f(u)$ selects a 2 × 2 patch of the source features, the query is the target feature with a sine encoding of the fractional offset, the keys and values are the patch features with a sine encoding of their position in the patch, and one 4-head cross-attention returns the aligned feature. Positions and encodings are FP32.

RVRT processes frames in clips of two. An odd-length window is padded by repeating its last frame with zero flow, and the padding is cropped from the output.

### Exposure conditioning

Every input frame carries two numbers: the exposure fraction $e$, the share of the frame interval the shutter was open, and a flag that says whether $e$ is known. Unknown exposure is $(0, 0)$. The encoder adds them, broadcast to two maps, through a zero-initialized 3 × 3 convolution (`cond_in`) to the output of its first convolution. The decoder receives the pairs of the target's two keyframes (see [Decoder](#decoder)). `upscale` takes `exposure` as one value or one value per input frame, $0 < e \le 1$.

### Motion head and trajectories

`MotionHead` ([`obssplat/models/motion/trajectory_head.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/motion/trajectory_head.py)) runs on every frame in both directions with shared weights. The backward direction is the forward direction of the time-reversed clip. Its 136 input channels are:

| Input | Channels |
|---|---:|
| Encoder features of frame $t$ | 64 |
| Features of frame $t + 1$ warped to $t$ along $f_t$ | 64 |
| $f_t$, $f^b_t$, and $f_{t+1}$ read at the landing point $u + f_t(u)$, each divided by 16 | 6 |
| $\log(1 + e_t)$, forward-backward consistency error | 1 |
| $\log(1 + \mathrm{var}_t)$, local 3 × 3 flow variance | 1 |

Three 3 × 3 convolutions of width 64 (LeakyReLU 0.1) feed two zero-initialized output convolutions: 32 trajectory coefficients (16 per axis) and 5 visibility outputs (4 logit coefficients and an importance $z$). The outputs are FP32.

The displacement of pixel $u$ at time $\tau$, in LR pixels, is the flow base plus a cubic B-spline residual ([`obssplat/models/motion/bspline.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/motion/bspline.py), [`trajectory.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/motion/trajectory.py)):

$$d(u, \tau) = \tau f_t(u) + s(\tau), \qquad s(\tau) = \rho(\tau) - \rho(0), \qquad \rho(\tau) = \sum_{k=0}^{K-1} c_k \, \beta^3\!\left(\frac{\tau - \xi_k}{h}\right)$$

$\beta^3$ is the cardinal cubic B-spline, $K = 16$ uniform knots with $h = 1/(K - 3)$ and $\xi_k = (k - 1)h$. On $[0, 1]$ the four overlapping bases sum to one and reproduce linear motion, and $\rho$ is $C^2$. The residual is zero at the keyframe and free at $\tau = 1$, so it can correct the end point of the flow. The landing position on the ×4 grid is

$$p(u, \tau) = 4\,\bigl(u + d(u, \tau)\bigr) + 1.5$$

The spline is evaluated with elementwise multiply-adds over $K$ in FP32, never as a matrix product.

### Visibility weights

Each splatted point has the weight ([`obssplat/models/visibility.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/visibility.py))

$$w(u, \tau) = \sigma\bigl(v(u, \tau)\bigr) \cdot \exp\bigl(\mathrm{clamp}(z(u), -8, 8)\bigr) \cdot c(u), \qquad c = \frac{1/2}{1 + \alpha e} + \frac{1/2}{1 + \beta \, \mathrm{var}}$$

- $v$ is a time-varying visibility logit, a cubic B-spline with 4 uniform knots and its own coefficients.
- $z$ is a time-independent importance, as in softmax splatting: when two points of one frame land on the same pixel, the one with the larger $z$ dominates.
- $c \in (0, 1]$ lowers the weight where the forward and backward flows disagree ($e$) or the flow varies locally ($\mathrm{var}$). $\alpha$ and $\beta$ are the 2 learned parameters of the module.

All three factors are FP32, outside autocast.

### Payload

`PayloadHead` ([`obssplat/models/payload.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/payload.py)) maps the encoder features to 16 learned channels (3 × 3 convolution, LeakyReLU, 1 × 1 convolution). The raw LR RGB is appended unchanged, which gives the classical shift-and-add estimate a direct path to the output. At render time the forward-backward error $e$ is appended as one more channel, so each source splats 20 channels.

## Render: once per output instant

### Sources

An output instant is an interval $t$ and a position $\tau$. Two sources contribute: frame $t$ in the forward direction at $\tau$, and frame $t + 1$ in the backward direction at $1 - \tau$. A source outside the clip gets weight zero. `source_maps` ([`obssplat/models/motion/source_maps.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/motion/source_maps.py)) evaluates both splines, the positions $p$ and the weights $w$ for all targets of a batch in one pass.

### Splat

For each source with points $n$ at positions $p_n$, weights $w_n$ and payload $f_n \in \mathbb{R}^C$ ([`obssplat/models/splat/`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/splat/reference.py)):

$$A(x) = \sum_n w_n \, [f_n, 1] \, K(x - p_n), \qquad X = \frac{A_{1..C}}{A_{C+1} + \epsilon}, \qquad k = \log(A_{C+1} + \epsilon)$$

This is the sub-pixel splatting formulation of [Residual Motion Splatting](https://arxiv.org/abs/2610.38499) (RMS). $K$ is a bilinear scatter followed by a separable Gaussian blur ($\sigma = 1$ HR pixel, 7 normalized taps) and $\epsilon = 10^{-6}$. $X$ is the normalized map and $k$ the log-coverage. Accumulation runs on a grid padded by the blur radius, so points just outside the frame still contribute their Gaussian tails to the edge pixels. Positions, weights, accumulation and normalization are FP32. The splat has no parameters.

### Set fusion and RGB base

`SetFusion` ([`obssplat/models/fusion.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/fusion.py)) pixel-unshuffles each source's 20 normalized maps and its log-coverage (clamped to $[-10, 5]$) by 4 back to the LR grid and appends the temporal distance $|\Delta t|$: 337 channels per source and LR pixel. A shared 1 × 1 MLP gives each source a 64-channel embedding and 17 logits.

- The first logit weights the sources per token. The decoder receives the softmax-weighted sum, the mean, the variance and the maximum of the embeddings over the sources: 256 channels.
- The other 16 logits are pixel-shuffled back to the ×4 grid and weight the splatted RGB of the sources per HR pixel. That weighted sum is the RGB base, in FP32. One weight per 4 × 4 block would make the base blocky.

Every reduction is symmetric in the sources, so the result does not depend on their order.

### Decoder

`S2DDecoder` ([`obssplat/models/decoders/s2d.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/decoders/s2d.py)) works on the LR token grid. A 1 × 1 convolution maps the 256 fused channels to 192. Six residual blocks follow, each two dense 3 × 3 convolutions with a FiLM scale and shift on the first:

$$h = \mathrm{conv}_1(x) \odot (1 + \gamma) + \delta, \qquad x \leftarrow x + \mathrm{conv}_2\bigl(\mathrm{ReLU}(h)\bigr)$$

$\gamma$ and $\delta$ come from a per-block linear layer of the condition $\mathrm{MLP}_\tau(\mathrm{emb}(\tau)) + \mathrm{MLP}_e(e_t, \kappa_t, e_{t+1}, \kappa_{t+1})$, where $\mathrm{emb}$ is a 16-dimensional sine embedding of $\tau$ and $\kappa$ the known flags. A 3 × 3 head convolution gives 48 channels, which a pixel shuffle turns into the RGB residual on the ×4 grid. The output frame is the RGB base plus the residual, added in FP32. FiLM, the exposure MLP and the head are zero-initialized, so an untrained decoder returns the RGB base.

### Output scale

The model's grid is ×4. The other scales derive from the ×4 frame:

| Scale | Path |
|---|---|
| ×2 | Antialiased bicubic downscale of the ×4 frame |
| ×4 | The ×4 frame |
| ×6, ×8 | Bicubic upscale of the ×4 frame plus a learned residual from `ScaleHead` |

`ScaleHead` ([`obssplat/models/decoders/scale_head.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/decoders/scale_head.py)) is a local implicit function. Each output pixel takes the decoder feature of its nearest LR token (projected to 64 channels), its offset from that token's center and the cell size $1/s$, and passes them through a small MLP. The last layer is zero-initialized, so the head starts as the bicubic resize. On CUDA it runs in FP32, outside autocast.

## Components

| Component | Module | Runs | Inputs → outputs | Parameters |
|---|---|---|---|---:|
| `flow` | [`flow/raft.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/flow/raft.py) | Per frame pair, both directions | LR frames → $f$, $f^b$ `[B, T−1, 2, H, W]` | 5,257,536 |
| `encoder` | [`encoders/rvrt/model.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/encoders/rvrt/model.py), [`encoders/iart_align.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/encoders/iart_align.py) | Per input frame | Frames, flows, exposure → features `[B, T, 64, H, W]` | 10,421,728 |
| `motion` | [`motion/trajectory_head.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/motion/trajectory_head.py) | Per frame and direction | 136 channels → 2 × 16 spline coefficients, 4 logit coefficients, $z$ | 173,605 |
| `spline` | [`motion/bspline.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/motion/bspline.py) | Per output instant | Coefficients, $\tau$ → displacement | 0 |
| `visibility` | [`visibility.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/visibility.py) | Per frame ($c$), per output instant ($w$) | $e$, $\mathrm{var}$, logits, $z$ → $w$ | 2 |
| `payload` | [`payload.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/payload.py) | Per input frame | Features → 16 channels + raw RGB | 37,968 |
| Splat | [`splat/`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/splat/reference.py) | Per output instant and source | 20-channel payload, $p$, $w$ → $X$, $k$ on the ×4 grid | 0 |
| `fusion` | [`fusion.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/fusion.py) | Per output instant | 2 × ($X$, $k$, $\lvert\Delta t\rvert$) → 256-channel tokens, RGB base | 26,897 |
| `decoder` | [`decoders/s2d.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/decoders/s2d.py) | Per output instant | Tokens, $\tau$, exposure → RGB residual at ×4 | 4,275,440 |
| `scale_head` | [`decoders/scale_head.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/decoders/scale_head.py) | Per output instant, ×6 and ×8 only | Decoder features, ×4 frame → ×6 or ×8 frame | 16,963 |

Module paths are relative to `obssplat/models/`. The counts are `numel()` sums over each child module of the loaded model:

```python
import obssplat

model = obssplat.load_model("obssplat.safetensors", device="cuda")
for name, module in model.named_children():
    print(f"{name:11s} {sum(p.numel() for p in module.parameters()):>12,d}")
print(f"{'total':11s} {sum(p.numel() for p in model.parameters()):>12,d}")
```

```text
flow           5,257,536
encoder       10,421,728
motion           173,605
spline                 0
visibility             2
payload           37,968
fusion            26,897
decoder        4,275,440
scale_head        16,963
total         20,210,139
```

The weights file holds 967 tensors. Besides the parameters, they include the batch-norm buffers of RAFT's context encoder (running mean, running variance and step count), which stay frozen.

### Encoder parameters

| Part | Parameters |
|---|---:|
| Shallow feature extractor (`feat_extract`) | 570,640 |
| Guided deformable attention, 4 branches × 469,760 (`deform_align`) | 1,879,040 |
| of which IART implicit alignment, 4 × 61,824 | 247,296 |
| Propagation backbones (`backbone`): `backward_1`, `forward_1`, `backward_2`, `forward_2` | 1,443,040 + 1,590,496 + 1,737,952 + 1,885,408 |
| Reconstruction | 1,304,464 |
| Output 1 × 1 convolution (`conv_before_upsampler`) | 8,256 |
| Exposure input convolution (`cond_in`) | 2,432 |
| Total | 10,421,728 |

The backbones grow because each branch reads the shallow features and the outputs of all earlier branches: $(2 + i) \cdot 128$ input channels for branch $i$. The reconstruction reads all five, 640 channels.

## What runs once and what runs per instant

| Stage | Grid | Runs | Kept in `ClipState` |
|---|---|---|---|
| RAFT flow | LR | Once per consecutive pair, both directions | `flows` (FP32) |
| Encoder | LR | Once per input frame | `feats` |
| Consistency error, variance, $c$ | LR | Once per frame and direction | `err`, `c` (FP32) |
| Motion head | LR | Once per frame and direction | Spline coefficients, logit coefficients, $z$ (FP32) |
| Payload head | LR | Once per input frame | `payload` |
| Spline and weight evaluation at $\tau$ | LR | Once per output instant and source | No |
| Splat | ×4 | Once per output instant and source | No |
| Set fusion | LR tokens, RGB base at ×4 | Once per output instant | No |
| Decoder | LR tokens | Once per output instant | No |
| Scale head | Output grid | Once per output instant at ×6 and ×8 | No |

A clip of $T$ input frames rendered at time factor $r$ has $N = (T - 1) \cdot r + 1$ output frames. The cost per output frame is therefore about

$$\frac{C_\text{encode}}{r} + C_\text{render}$$

Within the render, only the splat, the RGB base and the final addition work at ×4 resolution; the decoder runs on the LR token grid. On a GH200 at ×4 (320×180 to 1280×720), ObsSplat takes 16.26 ms per output frame at 1× time and 2.81 ms at 8× time, where each encode serves eight times as many output frames. [Throughput](/performance/throughput) has the measurements.

`ObsSplat.encode` returns a `ClipState`, and `ObsSplat.render` can be called on it for any number of `(interval, tau)` pairs. [Continuous Space and Time](/features/space-time-rendering) shows how to request arbitrary instants.

## Streaming windows and halo

The encoder's activation memory grows linearly with the number of frames encoded together. `ClipModel.video` therefore encodes long clips in overlapping windows. A window of `encode_window = 20` input frames keeps a halo of 2 frames on each side and owns the 16 frames in between: it renders the output instants of the intervals it owns. Rendering interval $t$ reads frames $t$ and $t + 1$; the halo keeps the recurrent encoder's context on both sides of them.

```python
import obssplat

model = obssplat.load_model("obssplat.safetensors", device="cuda")
print(model.encode_window, model.halo(), model.owned_frames())
for n in (12, 50):
    print(n, model.windows(n))
```

```text
20 (2, 2) 16
12 [(0, 12, 0, 12)]
50 [(0, 20, 0, 16), (14, 34, 16, 32), (30, 50, 32, 48), (30, 50, 48, 50)]
```

Each tuple is `(start, stop, owned_start, owned_stop)` in input frames. A clip of up to 20 frames is one window. The last window is clamped to the end of the clip, so two ownership ranges can share the same encoded frames.

- On long clips, an interior window encodes 20 frames for 16 owned ones, about 1.25 encodes per input frame.
- `obssplat.upscale_stream` holds at most one window of input frames in memory. With scene-cut detection off, its output is the same, byte for byte, as `obssplat.upscale` on the whole clip (`tests/gpu/test_production_gpu.py`).
- Within one call, parts that do not depend on the window are computed once and shared between overlapping windows: on the CPU, the flows of each frame pair and the shallow encoder features of each frame (`WindowShare`); on Ada GPUs, the shallow encoder features. Nothing is kept between calls.
- Output instants are rendered in batches. Targets are independent, so the batch size does not change any frame.
- Frames larger than 448 LR pixels on a side are processed in overlapping spatial tiles around the same path. See [Tiling, ROI & Multi-GPU](/features/tiling-roi-multi-gpu).

## Model configuration

A weights file records its architecture in the `model_config` metadata, a JSON object of `ObsSplatConfig` fields ([`obssplat/models/config.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/models/config.py)). `load_model` builds the model from it:

```python
from obssplat.weights import read_config, read_metadata

meta = read_metadata("obssplat.safetensors")
cfg = read_config("obssplat.safetensors")
print(meta["name"], meta["version"], meta["format"], meta["format_version"])
print(cfg.encoder, cfg.raft, cfg.raft_iters, cfg.feat_ch, cfg.sources)
print(cfg.num_knots, cfg.vis_knots, cfg.payload_ch, cfg.decoder_width, cfg.decoder_blocks)
print(cfg.scale_head, cfg.exposure_cond)
```

```text
ObsSplat 0.1.0 obssplat 1
rvrt128_iart large 12 64 2
16 4 16 192 6
learned global
```

| Field | Released value | Meaning |
|---|---|---|
| `raft`, `raft_iters` | `large`, `12` | RAFT size and update iterations |
| `encoder`, `feat_ch` | `rvrt128_iart`, `64` | Encoder and its output channels |
| `base` | `linear` | Flow base of the trajectory, $\tau f$ |
| `num_knots`, `knots` | `16`, `uniform` | Trajectory spline knots |
| `vis_knots`, `visibility` | `4`, `decoupled` | Visibility spline knots; `decoupled` is $\sigma(v) \cdot e^z \cdot c$ |
| `motion_width`, `motion_depth` | `64`, `4` | Motion head width and depth |
| `consistency_weight` | `true` | Use $c$ in the weights |
| `sources` | `2` | Frames $t$ and $t + 1$ |
| `payload_ch` | `16` | Learned payload channels |
| `fusion`, `fusion_embed`, `fusion_coverage` | `set`, `64`, `true` | Set fusion, embedding width, log-coverage input |
| `rgb_base` | `true` | Output is RGB base plus residual |
| `decoder_width`, `decoder_blocks` | `192`, `6` | Decoder width and FiLM residual blocks |
| `scale_head` | `learned` | `learned` or `bicubic` for ×6 and ×8 |
| `exposure_cond` | `global` | Per-frame $(e, \text{known})$ inputs; `none` disables them |
| `render_chunk` | `8` | Default number of output instants rendered together |

`ObsSplatConfig.check` raises `NotImplementedError` for values this package does not implement, and `from_dict` raises `ValueError` for unknown fields, so a file is never loaded with silently ignored options. `render_chunk` is a runtime default: on CUDA, `load_model` raises it to 64 and bounds each batch by a quarter of the GPU memory. [File Formats](/reference/file-formats) describes the weights file.

Next: [Numerics & Precision](/architecture/numerics-and-precision).
