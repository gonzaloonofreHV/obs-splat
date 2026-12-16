"""``torch.library`` ops of the native CPU kernels (with fake tensors for tracing).

Every op has a PyTorch reference here (the ``*_reference`` functions) and a comparison test
(``tests/unit/test_cpu_kernels.py``).
"""

from __future__ import annotations

import functools

import torch
from torch._library.custom_ops import CustomOpDef

from obssplat.cpu import ext

# fused activations of the BF16 GEMM epilogues
ACT_NONE, ACT_GELU_TANH, ACT_RELU, ACT_LEAKY_RELU, ACT_TANH = 0, 1, 2, 3, 4  # LeakyReLU: slope 0.1


def deform_attn_supported(channels: int, heads: int, groups: int) -> bool:
    """Configurations of :func:`deform_attn_nhwc`: one key and one value group per head, head dim
    16, 32 or 64."""
    return groups == 2 * heads and channels % heads == 0 and channels // heads in (16, 32, 64)


@torch.library.custom_op("obssplat::deform_attn_nhwc", mutates_args=())
def deform_attn_nhwc(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel_h: int,
    kernel_w: int,
    heads: int,
    groups: int,
    clip: int,
) -> torch.Tensor:
    """RVRT's guided deformable attention on channels-last FP32 tensors: ``q [N, H, W, C]``,
    ``kv [N / clip, clip, H, W, 2C]``, ``offset [N, H, W, clip · groups · K · 2]`` (dy, dx) →
    ``[N, H, W, C]``. Same function as :func:`deform_attn_nhwc_reference`."""
    return ext.load().deform_attn_nhwc(q, kv, offset, kernel_h, kernel_w, heads, groups, clip)


@torch.library.custom_op("obssplat::deform_attn_flow_nhwc", mutates_args=())
def deform_attn_flow_nhwc(
    q: torch.Tensor,
    kv: torch.Tensor,
    t: torch.Tensor,
    flow: torch.Tensor,
    residue: float,
    kernel_h: int,
    kernel_w: int,
    heads: int,
    groups: int,
    clip: int,
    want_means: bool,
    v: torch.Tensor | None = None,
    out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`deform_attn_nhwc` with the flow-guided offsets formed in the kernel: the offset of clip block c
    is ``residue · t + flow[..., c, :]`` (``t [N, H, W, clip·G·K·2]`` = tanh of the raw (dy, dx) offsets,
    ``flow [N, H, W, clip, 2]`` (x, y)). Returns (``[N, H, W, C]``, the mean offset of every block
    ``[N, H, W, clip, 2]`` (x, y) if ``want_means``, else empty). With ``v`` the keys (``kv``) and values
    come as two ``[N / clip, clip, H, W, C]`` tensors instead of one concatenation. ``q``, ``kv`` (and ``v``) may also all
    be BF16 (each value converted exactly to FP32 on load). Reference
    :func:`deform_attn_flow_nhwc_reference`."""
    out, means = ext.load().deform_attn_flow_nhwc(
        q, kv, t, flow, residue, kernel_h, kernel_w, heads, groups, clip, want_means, v, out_bf16
    )
    return out, means


@deform_attn_flow_nhwc.register_fake
def _(q, kv, t, flow, residue, kernel_h, kernel_w, heads, groups, clip, want_means, v=None, out_bf16=False):
    n, h, w, _ = q.shape
    means = t.new_empty(n, h, w, clip, 2) if want_means else t.new_empty(0)
    return t.new_empty(q.shape, dtype=torch.bfloat16 if out_bf16 else torch.float32), means


def deform_attn_flow_nhwc_reference(
    q, kv, t, flow, residue, kernel_h, kernel_w, heads, groups, clip, want_means, v=None, out_bf16=False
):
    """:func:`deform_attn_flow_nhwc` in PyTorch (the offset arithmetic of ``GuidedDeformAttn.forward``; BF16 q / kv / v
    converted to FP32 first)."""
    q, kv = q.float(), kv.float()
    if v is not None:
        kv = torch.cat([kv, v.float()], -1)
    n, h, w, _ = q.shape
    blocks = (residue * t).view(n, h, w, clip, -1)
    blocks = blocks + flow.flip(-1).repeat(1, 1, 1, 1, blocks.shape[-1] // 2)
    out = deform_attn_nhwc_reference(
        q, kv, blocks.reshape(n, h, w, -1), kernel_h, kernel_w, heads, groups, clip
    )
    means = blocks.view(n, h, w, clip, -1, 2).mean(-2).flip(-1) if want_means else q.new_empty(0)
    return (out.to(torch.bfloat16) if out_bf16 else out), means


@torch.library.custom_op("obssplat::projected_deform_attn", mutates_args=())
def projected_deform_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    features: torch.Tensor,
    packed: torch.Tensor,
    bias: torch.Tensor | None,
    flow: torch.Tensor,
    residue: float,
    kernel_h: int,
    kernel_w: int,
    heads: int,
    clip: int,
    want_means: bool,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flow-guided attention with its final offset projection computed in spatial tiles.

    The pointwise projection of NHWC ``features`` has BF16 operands with FP32
    accumulation. Tanh, offset formation, sampling and reductions are FP32.
    See :func:`projected_deform_attn_reference` for the unpacked operation.
    """
    out, means = ext.load().projected_deform_attn(
        q, k, v, features, packed, bias, flow, residue, kernel_h, kernel_w, heads, clip, want_means, out_bf16
    )
    return out, means


@projected_deform_attn.register_fake
def _(q, k, v, features, packed, bias, flow, residue, kernel_h, kernel_w, heads, clip, want_means, out_bf16):
    means = flow.new_empty(flow.shape) if want_means else flow.new_empty(0)
    return features.new_empty(q.shape, dtype=torch.bfloat16 if out_bf16 else torch.float32), means


def projected_deform_attn_reference(
    q, k, v, features, weight, bias, flow, residue, kernel_h, kernel_w, heads, clip, want_means, out_bf16
):
    """:func:`projected_deform_attn` with the unpacked 1x1 offset convolution."""
    t = conv2d_bf16_reference(features.permute(0, 3, 1, 2), weight, bias, act=ACT_TANH)
    return deform_attn_flow_nhwc_reference(
        q,
        k,
        t.permute(0, 2, 3, 1),
        flow,
        residue,
        kernel_h,
        kernel_w,
        heads,
        2 * heads,
        clip,
        want_means,
        v,
        out_bf16,
    )


@deform_attn_nhwc.register_fake
def _(q, kv, offset, kernel_h, kernel_w, heads, groups, clip):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


@torch.library.custom_op("obssplat::gelu_tanh", mutates_args=())
def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """GELU with the tanh approximation on an FP32 tensor (contiguous result); same function as
    :func:`gelu_tanh_reference`."""
    return ext.load().gelu_tanh(x)


@gelu_tanh.register_fake
def _(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def gelu_tanh_reference(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(x, approximate="tanh")


@torch.library.custom_op("obssplat::scale_head_mlp", mutates_args=())
def scale_head_mlp(
    feat: torch.Tensor,
    iy: torch.Tensor,
    ix: torch.Tensor,
    dy: torch.Tensor,
    dx: torch.Tensor,
    cell: float,
    pos_w: torch.Tensor,
    pos_b: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    """The learned scale head's per-pixel MLP (``ScaleHead``, hidden width 64) on FP32 tensors:
    ``feat [N, H, W, 64]`` projected LR tokens (channels-last), ``iy / dy [OH]`` and ``ix / dx [OW]``
    the nearest token and the offset from it per output row / column, ``cell`` the cell size, the
    position linear (``pos_w [64, 3]``, ``pos_b``), the MLP (``w1 [64, 64]``, ``b1``, ``w2 [3, 64]``,
    ``b2``) and the bicubic base ``up [N, 3, OH, OW]`` → ``[N, 3, OH, OW]``. Same function as
    :func:`scale_head_mlp_reference`."""
    return ext.load().scale_head_mlp(feat, iy, ix, dy, dx, cell, pos_w, pos_b, w1, b1, w2, b2, up)


@scale_head_mlp.register_fake
def _(feat, iy, ix, dy, dx, cell, pos_w, pos_b, w1, b1, w2, b2, up):
    return torch.empty_like(up, memory_format=torch.contiguous_format)


def scale_head_mlp_reference(feat, iy, ix, dy, dx, cell, pos_w, pos_b, w1, b1, w2, b2, up):
    """:func:`scale_head_mlp` in PyTorch (the computation of ``ScaleHead.forward``)."""
    out_h, out_w = up.shape[-2:]
    rel = torch.stack(
        [
            dx[None, :].expand(out_h, -1),
            dy[:, None].expand(-1, out_w),
            torch.full((out_h, out_w), cell, dtype=feat.dtype, device=feat.device),
        ],
        dim=-1,
    )
    f = feat[:, iy.long()][:, :, ix.long()]  # [N, OH, OW, 64]
    hidden = f + torch.nn.functional.linear(rel.to(f.dtype), pos_w, pos_b)
    h = torch.relu(torch.nn.functional.linear(torch.relu(hidden), w1, b1))
    return up + torch.nn.functional.linear(h, w2, b2).permute(0, 3, 1, 2)


@torch.library.custom_op("obssplat::splat_fwd", mutates_args=())
def splat_fwd(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    height: int,
    width: int,
    taps: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised splat of one source per batch item on FP32 tensors: ``payload [B, N, C]``,
    ``pos [B, N, 2]`` (HR x, y), ``weight [B, N]``, the 1-D blur ``taps`` → (``X [B, C, H, W]``,
    log-coverage ``[B, 1, H, W]``). Same function as :func:`splat_fwd_reference`."""
    maps, log_cov = ext.load().splat_fwd(payload, pos, weight, height, width, taps, eps)
    return maps, log_cov


@splat_fwd.register_fake
def _(payload, pos, weight, height, width, taps, eps):
    b, _, c = payload.shape
    return payload.new_empty(b, c, height, width), payload.new_empty(b, 1, height, width)


def splat_fwd_reference(payload, pos, weight, height, width, taps, eps):
    """:func:`splat_fwd` in PyTorch (``obssplat.models.splat.reference.splat`` with these taps)."""
    from obssplat.models.splat import reference

    radius = (taps.numel() - 1) // 2
    values = torch.cat([payload, torch.ones_like(weight).unsqueeze(-1)], dim=-1) * weight.unsqueeze(-1)
    grid = reference.bilinear_scatter(values, pos, (height, width), pad=radius)
    h, w = grid.shape[-2:]
    x = torch.nn.functional.pad(grid, (radius, radius))
    out = sum(taps[i] * x[..., i : i + w] for i in range(2 * radius + 1))
    y = torch.nn.functional.pad(out, (0, 0, radius, radius))
    grid = sum(taps[i] * y[..., i : i + h, :] for i in range(2 * radius + 1))
    acc = grid[..., radius : radius + height, radius : radius + width]
    return reference.normalize(acc, eps)


@torch.library.custom_op("obssplat::source_fusion", mutates_args=())
def source_fusion(
    payload: torch.Tensor,
    maps: list[torch.Tensor],
    ids: torch.Tensor,
    dt: torch.Tensor,
    valid: torch.Tensor,
    basis: torch.Tensor,
    vb: torch.Tensor,
    clamp: float,
    taps: torch.Tensor,
    eps: float,
    params: list[torch.Tensor],
    rgb_start: int,
    log_lo: float,
    log_hi: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 spline evaluation, splatting and SetFusion of two indexed sources per target.

    ``maps`` holds flow, trajectory coefficients, visibility coefficients, importance,
    consistency and error for each direction. ``ids, dt, valid`` are ``[targets, 2]``.
    ``params`` holds the three weight/bias pairs from :func:`pack_set_fusion`.
    Returns decoder features and an RGB base as in :func:`source_fusion_reference`.
    """
    out, base = ext.load().source_fusion(
        payload, maps, ids, dt, valid, basis, vb, clamp, taps, eps, params, rgb_start, log_lo, log_hi
    )
    return out.permute(0, 3, 1, 2), base


@source_fusion.register_fake
def _(payload, maps, ids, dt, valid, basis, vb, clamp, taps, eps, params, rgb_start, log_lo, log_hi):
    _, _, h, w = payload.shape
    n = ids.shape[0]
    out = payload.new_empty(n, h, w, 4 * params[1].shape[0]).permute(0, 3, 1, 2)
    return out, payload.new_empty(n, 3, 4 * h, 4 * w)


def source_fusion_reference(
    payload, maps, ids, dt, valid, basis, vb, clamp, taps, eps, params, rgb_start, log_lo, log_hi
):
    """:func:`source_fusion` with explicit source selection and unpacked fusion weights."""
    from obssplat.models.motion.trajectory import pixel_grid
    from obssplat.models.splat.reference import lr_to_hr

    _, _, h, w = payload.shape
    grid = pixel_grid(len(ids), h, w, payload.dtype, payload.device)
    features, positions, weights = [], [], []
    for d in range(2):
        index = ids[:, d]
        flow, coeff, vis, z, consistency, err = (x.index_select(0, index) for x in maps[6 * d : 6 * d + 6])
        residual = torch.zeros_like(flow)
        for j in range(basis.shape[-1]):
            residual += basis[:, d, j, None, None, None] * coeff[..., j]
        disp = dt[:, d, None, None, None] * flow + residual
        positions.append(lr_to_hr(grid + disp).flatten(2).transpose(1, 2))
        logit = torch.zeros_like(z)
        for j in range(vb.shape[-1]):
            logit += vb[:, d, j, None, None] * vis[..., j]
        weight = logit.sigmoid() * z.clamp(-clamp, clamp).exp() * consistency
        weights.append((weight * valid[:, d, None, None]).flatten(1))
        features.append(torch.cat([payload.index_select(0, index), err], 1).flatten(2).transpose(1, 2))
    inputs = [torch.stack(items, 1).flatten(0, 1) for items in (features, positions, weights)]
    splatted, logs = splat_fwd_reference(*inputs, 4 * h, 4 * w, taps, eps)
    return set_fusion_reference(splatted, logs, dt.flatten(), 2, *params, rgb_start, log_lo, log_hi)


CONV_BF16_KERNELS = ((1, 1), (3, 3), (1, 5), (5, 1))


def conv_bf16_blocks(c_out: int) -> list[int]:
    """Output-channel block widths of :func:`pack_conv_bf16`: 12 each, then a last block of 8 (≤ 8 left) or
    12 (zero-padded)."""
    n12, rem = divmod(c_out, 12)
    return [12] * n12 + ([] if rem == 0 else [8 if rem <= 8 else 12])


def pack_conv_bf16(weight: torch.Tensor) -> torch.Tensor:
    """``[C_out, C_in, kh, kw]`` conv weights → the BF16 layout of :func:`conv2d_bf16` (round to nearest
    even): per block of output channels (:func:`conv_bf16_blocks`, zero-padded) and group of 4 reduction
    indices (tap-major, then input channel) the block's 4 × 2 BFMMLA operands, ``[kh·kw·C_in / 4, width / 2, 2,
    4]`` per block. The x86 pointwise and separable paths use the packed linear layout instead."""
    c_out, c_in, kh, kw = weight.shape
    if ext.x86_isa() and (kh, kw) in ((1, 1), (1, 5), (5, 1)) and c_out % 32 == 0:
        return pack_linear_bf16(weight.permute(0, 2, 3, 1).reshape(c_out, -1))
    k = kh * kw * c_in
    b = weight.detach().permute(2, 3, 1, 0).reshape(k, c_out)  # [k = (ky, kx, c), o]
    widths = conv_bf16_blocks(c_out)
    b = torch.nn.functional.pad(b, (0, sum(widths) - c_out))
    blocks, o = [], 0
    for w in widths:
        blocks.append(b[:, o : o + w].reshape(k // 4, 4, w // 2, 2).permute(0, 2, 3, 1).reshape(-1))
        o += w
    return torch.cat(blocks).contiguous().to(torch.bfloat16)


def _pack_bf16_blocks8(weight: torch.Tensor) -> torch.Tensor:
    """``[C_out, C_in, kh, kw]`` → ``[⌈C_out / 8⌉, kh·kw·C_in / 4, 4, 2, 4]`` BF16: per block of 8 output channels
    (zero-padded) and group of 4 reduction indices the four 4 × 2 BFMMLA operands (the linear kernels)."""
    c_out, c_in, kh, kw = weight.shape
    k = kh * kw * c_in
    b = weight.detach().permute(2, 3, 1, 0).reshape(k, c_out)  # [k = (ky, kx, c), o]
    c_pad = -c_out % 8
    if c_pad:
        b = torch.nn.functional.pad(b, (0, c_pad))
    b = b.reshape(k // 4, 4, (c_out + c_pad) // 8, 4, 2).permute(2, 0, 3, 4, 1)
    return b.contiguous().to(torch.bfloat16)


@torch.library.custom_op("obssplat::conv2d_bf16", mutates_args=())
def conv2d_bf16(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    kernel_h: int,
    kernel_w: int,
    out_channels: int,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """``kernel_h`` × ``kernel_w`` (one of ``CONV_BF16_KERNELS``) stride-1 convolution with "same" zero
    padding, BF16 operands and FP32 accumulation: ``x [N, C_in, H, W]`` FP32 (C_in a multiple of 4),
    ``packed_weight`` from :func:`pack_conv_bf16` (even C_out) → FP32 ``[N, C_out, H, W]`` (channels-last
    memory). Fused into the store, in order: ``· scale + shift`` (per image and channel, ``[N, C_out]``),
    ``act`` (``ACT_GELU_TANH`` / ``ACT_RELU`` / ``ACT_LEAKY_RELU`` (slope 0.1) / ``ACT_TANH``, the latter
    without residual), ``+ residual`` (``[N, C_out, H, W]``). Same function as
    :func:`conv2d_bf16_reference` (``ACT_TANH`` to ~2 ulp)."""
    res = None if residual is None else residual.permute(0, 2, 3, 1)  # NHWC for the store
    out = ext.load().conv2d_bf16(
        x, packed_weight, bias, kernel_h, kernel_w, out_channels, scale, shift, res, act
    )
    return out.permute(0, 3, 1, 2)


@conv2d_bf16.register_fake
def _(x, packed_weight, bias, kernel_h, kernel_w, out_channels, scale=None, shift=None, residual=None, act=0):
    n, _, h, w = x.shape
    return x.new_empty(n, out_channels, h, w).contiguous(memory_format=torch.channels_last)


@torch.library.custom_op("obssplat::conv2d_bf16_multi", mutates_args=())
def conv2d_bf16_multi(
    xs: list[torch.Tensor],
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    kernel_h: int,
    kernel_w: int,
    out_channels: int,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """:func:`conv2d_bf16` of ``torch.cat(xs, 1)`` (``xs``: ``[N, C_i, H, W]`` FP32, any strides) without
    materialising the concatenation: the channels are gathered in the kernel's BF16 conversion (the same
    values and arithmetic). Reference :func:`conv2d_bf16_multi_reference`."""
    res = None if residual is None else residual.permute(0, 2, 3, 1)  # NHWC for the store
    out = ext.load().conv2d_bf16_multi(
        xs, packed_weight, bias, kernel_h, kernel_w, out_channels, scale, shift, res, act, False
    )
    return out.permute(0, 3, 1, 2)


@conv2d_bf16_multi.register_fake
def _(
    xs, packed_weight, bias, kernel_h, kernel_w, out_channels, scale=None, shift=None, residual=None, act=0
):
    n, _, h, w = xs[0].shape
    return xs[0].new_empty(n, out_channels, h, w).contiguous(memory_format=torch.channels_last)


def conv2d_bf16_multi_reference(xs, weight, bias, scale=None, shift=None, residual=None, act=ACT_NONE):
    """:func:`conv2d_bf16_multi` in PyTorch."""
    return conv2d_bf16_reference(torch.cat(xs, 1), weight, bias, scale, shift, residual, act)


def padded_bf16_width(width: int) -> int:
    """The padded width of a 3 × 3 :func:`conv2d_bf16`'s BF16 pair-layout input (pixel pairs, 8-pixel slack)."""
    return (width + 2 + 8 + 1) // 2 * 2


@torch.library.custom_op("obssplat::conv2d_bf16_to_padded", mutates_args=())
def conv2d_bf16_to_padded(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    kernel_h: int,
    kernel_w: int,
    out_channels: int,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """:func:`conv2d_bf16` (no residual; act none / ReLU / LeakyReLU) delivered as the BF16 input of a following
    3 × 3 :func:`conv2d_bf16_padded`: ``[N, H + 2, 2, Wp, C_out]`` (zero-padded rows and pixels, the pixel-pair
    layouts of the convolution kernel; reference :func:`pad_to_pairs_reference`), the result rounded to BF16 as
    that convolution would round it."""
    return ext.load().conv2d_bf16_multi(
        [x], packed_weight, bias, kernel_h, kernel_w, out_channels, scale, shift, None, act, True
    )


@conv2d_bf16_to_padded.register_fake
def _(x, packed_weight, bias, kernel_h, kernel_w, out_channels, scale=None, shift=None, act=0):
    n, _, h, w = x.shape
    return x.new_empty(n, h + 2, 2, padded_bf16_width(w), out_channels, dtype=torch.bfloat16)


@torch.library.custom_op("obssplat::conv2d_bf16_multi_to_padded", mutates_args=())
def conv2d_bf16_multi_to_padded(
    xs: list[torch.Tensor],
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    kernel_h: int,
    kernel_w: int,
    out_channels: int,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """:func:`conv2d_bf16_multi` (no scale / shift / residual; act none / ReLU / LeakyReLU) delivered as the BF16
    padded input of a following 3 × 3 :func:`conv2d_bf16_padded`, as :func:`conv2d_bf16_to_padded` (the same values
    that convolution's padding pass would produce). Reference :func:`conv2d_bf16_multi_to_padded_reference`."""
    return ext.load().conv2d_bf16_multi(
        xs, packed_weight, bias, kernel_h, kernel_w, out_channels, None, None, None, act, True
    )


@conv2d_bf16_multi_to_padded.register_fake
def _(xs, packed_weight, bias, kernel_h, kernel_w, out_channels, act=0):
    n, _, h, w = xs[0].shape
    return xs[0].new_empty(n, h + 2, 2, padded_bf16_width(w), out_channels, dtype=torch.bfloat16)


def conv2d_bf16_multi_to_padded_reference(xs, weight, bias, act=ACT_NONE):
    """:func:`conv2d_bf16_multi_to_padded` in PyTorch."""
    return pad_to_pairs_reference(conv2d_bf16_multi_reference(xs, weight, bias, act=act))


@torch.library.custom_op("obssplat::conv2d_bf16_padded_to_padded", mutates_args=())
def conv2d_bf16_padded_to_padded(
    xpad: torch.Tensor,
    width: int,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_channels: int,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """:func:`conv2d_bf16_padded` (no scale / shift / residual; act none / ReLU / LeakyReLU) delivered as the BF16
    padded input of a following 3 × 3 :func:`conv2d_bf16_padded`: chains of 3 × 3 convolutions without FP32
    intermediates or padding passes (the same values). Reference :func:`conv2d_bf16_padded_to_padded_reference`."""
    return ext.load().conv2d_bf16_padded_to_padded(xpad, width, packed_weight, bias, out_channels, act)


@conv2d_bf16_padded_to_padded.register_fake
def _(xpad, width, packed_weight, bias, out_channels, act=0):
    n, hp, _, wp, _ = xpad.shape
    return xpad.new_empty(n, hp, 2, wp, out_channels)


def conv2d_bf16_padded_to_padded_reference(xpad, width, weight, bias, act=ACT_NONE):
    """:func:`conv2d_bf16_padded_to_padded` in PyTorch."""
    return pad_to_pairs_reference(conv2d_bf16_padded_reference(xpad, width, weight, bias, act=act))


_WINO_G = ((1.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5), (0.0, 0.0, 1.0))


def winograd_weights(weight: torch.Tensor) -> torch.Tensor:
    """``[C_out, C_in, 3, 3]`` → the transformed weights U = G g Gᵀ of Winograd F(2×2, 3×3) (FP32), ``[4, 4, C_in, C_out]``."""
    g = torch.tensor(_WINO_G, dtype=torch.float32)
    return torch.einsum("ai,ocij,bj->abco", g, weight.detach().float(), g)


def pack_winograd_bf16(weight: torch.Tensor) -> torch.Tensor:
    """The 16 transformed weight matrices of :func:`winograd_weights`, each packed by :func:`pack_linear_bf16` (BF16) and
    concatenated (the operand of :func:`winograd_conv3x3`)."""
    u = winograd_weights(weight)
    return torch.cat(
        [pack_linear_bf16(u[a, b].t().contiguous()).reshape(-1) for a in range(4) for b in range(4)]
    )


@torch.library.custom_op("obssplat::winograd_conv3x3", mutates_args=())
def winograd_conv3x3(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_channels: int,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """3 × 3 "same" convolution of ``x [N, C, H, W]`` (FP32, any strides) by Winograd F(2×2, 3×3): the input transform
    Bᵀ d B of every 4 × 4 patch rounded to BF16, 16 BF16 GEMMs (FP32 accumulation) against :func:`pack_winograd_bf16`
    weights, the output transform Aᵀ M A in FP32; epilogue as :func:`conv2d_bf16` (+ bias, · scale + shift, act none /
    ReLU / LeakyReLU, + residual) → ``[N, C_out, H, W]`` (channels-last memory). Reference
    :func:`winograd_conv3x3_reference` (the same function up to FP32 summation order)."""
    res = None if residual is None else residual.permute(0, 2, 3, 1)
    out = ext.load().winograd_conv3x3(x, packed_weight, bias, out_channels, scale, shift, res, act)
    return out.permute(0, 3, 1, 2)


@winograd_conv3x3.register_fake
def _(x, packed_weight, bias, out_channels, scale=None, shift=None, residual=None, act=0):
    n, _, h, w = x.shape
    return x.new_empty(n, out_channels, h, w).contiguous(memory_format=torch.channels_last)


def winograd_conv3x3_reference(x, weight, bias, scale=None, shift=None, residual=None, act=ACT_NONE):
    """:func:`winograd_conv3x3` in PyTorch (transforms in FP32, transformed operands rounded to BF16)."""
    x = x.float()
    n, c, h, w = x.shape
    hp, wp = h + h % 2, w + w % 2
    xp = torch.nn.functional.pad(x, (1, 1 + w % 2, 1, 1 + h % 2))
    bt = x.new_tensor([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
    at = x.new_tensor([[1, 1, 1, 0], [0, 1, -1, -1]])
    u = winograd_weights(weight).bfloat16().float()
    outs = []
    for i in range(n):
        tiles = xp[i].unfold(1, 4, 2).unfold(2, 4, 2)
        v = torch.einsum("ai,cxyij,bj->abxyc", bt, tiles, bt).bfloat16().float()
        m = torch.einsum("abxyc,abco->abxyo", v, u)
        y = torch.einsum("pa,abxyo,qb->oxpyq", at, m, at)
        outs.append(y.reshape(y.shape[0], hp, wp)[:, :h, :w])
    out = torch.stack(outs)
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    if scale is not None:
        out = out * scale[:, :, None, None] + shift[:, :, None, None]
    if act == ACT_RELU:
        out = torch.relu(out)
    elif act == ACT_LEAKY_RELU:
        out = torch.nn.functional.leaky_relu(out, 0.1)
    return out if residual is None else residual + out


@torch.library.custom_op("obssplat::winograd_conv3x3_multi", mutates_args=())
def winograd_conv3x3_multi(
    xs: list[torch.Tensor],
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_channels: int,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """:func:`winograd_conv3x3` of ``torch.cat(xs, 1)`` (``xs``: ``[N, C_i, H, W]`` FP32, any strides, each ``C_i`` a
    multiple of 4) without materialising the concatenation: the input transform reads the parts in place (the same
    values and arithmetic). Reference :func:`winograd_conv3x3_multi_reference`."""
    res = None if residual is None else residual.permute(0, 2, 3, 1)
    out = ext.load().winograd_conv3x3_multi(xs, packed_weight, bias, out_channels, scale, shift, res, act)
    return out.permute(0, 3, 1, 2)


@winograd_conv3x3_multi.register_fake
def _(xs, packed_weight, bias, out_channels, scale=None, shift=None, residual=None, act=0):
    n, _, h, w = xs[0].shape
    return xs[0].new_empty(n, out_channels, h, w).contiguous(memory_format=torch.channels_last)


def winograd_conv3x3_multi_reference(xs, weight, bias, scale=None, shift=None, residual=None, act=ACT_NONE):
    """:func:`winograd_conv3x3_multi` in PyTorch."""
    return winograd_conv3x3_reference(torch.cat(xs, 1), weight, bias, scale, shift, residual, act)


@torch.library.custom_op("obssplat::rvrt_clip_conv", mutates_args=())
def rvrt_clip_conv(
    xs: list[torch.Tensor],
    parts: int,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    reverse: bool,
) -> torch.Tensor:
    """Project RVRT clips without stacking branch tensors or copying reversed frames.

    Each group of ``parts`` tensors is one clip, each tensor ``[B, D, H, W, C]``.
    The output has the same shape with D summed over clips. ``reverse`` changes
    the frame order within each clip. See :func:`rvrt_clip_conv_reference`.
    """
    return ext.load().rvrt_clip_conv(xs, parts, packed_weight, bias, reverse)


@rvrt_clip_conv.register_fake
def _(xs, parts, packed_weight, bias, reverse):
    b, _, h, w, c = xs[0].shape
    return xs[0].new_empty(b, sum(x.shape[1] for x in xs[::parts]), h, w, c)


def rvrt_clip_conv_reference(xs, parts, weight, bias, reverse):
    """:func:`rvrt_clip_conv` with the unpacked 3x3 weight and explicit clip assembly."""
    clips = [torch.cat(xs[i : i + parts], -1) for i in range(0, len(xs), parts)]
    x = torch.cat([clip.flip(1) if reverse else clip for clip in clips], 1)
    b, d, h, w, _ = x.shape
    y = winograd_conv3x3_reference(x.flatten(0, 1).permute(0, 3, 1, 2), weight, bias)
    return y.permute(0, 2, 3, 1).reshape(b, d, h, w, -1)


@torch.library.custom_op("obssplat::conv2d_bf16_padded", mutates_args=())
def conv2d_bf16_padded(
    xpad: torch.Tensor,
    width: int,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_channels: int,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """The 3 × 3 :func:`conv2d_bf16` of an input given as :func:`conv2d_bf16_to_padded`'s BF16 padded layout
    (``width`` W): ``[N, C_out, H, W]`` (channels-last memory), the same function without the padding pass.
    Reference :func:`conv2d_bf16_padded_reference`."""
    res = None if residual is None else residual.permute(0, 2, 3, 1)
    out = ext.load().conv2d_bf16_padded(
        xpad, width, packed_weight, bias, out_channels, scale, shift, res, act
    )
    return out.permute(0, 3, 1, 2)


@conv2d_bf16_padded.register_fake
def _(xpad, width, packed_weight, bias, out_channels, scale=None, shift=None, residual=None, act=0):
    n, hp = xpad.shape[:2]
    return xpad.new_empty(n, out_channels, hp - 2, width, dtype=torch.float32).contiguous(
        memory_format=torch.channels_last
    )


def pad_to_pairs_reference(x: torch.Tensor) -> torch.Tensor:
    """``x [N, C, H, W]`` → the BF16 padded pair layout ``[N, H + 2, 2, Wp, C]`` of a 3 × 3 :func:`conv2d_bf16`:
    layer 0 holds pixel pairs (2p, 2p + 1), layer 1 pairs (2p + 1, 2p + 2) of the zero-padded rows, each pair
    as ``[C / 4][2 pixels][4 channels]``."""
    n, c, h, w = x.shape
    wp = padded_bf16_width(w)
    img = torch.zeros(n, h + 2, wp + 2, c, dtype=torch.bfloat16)
    img[:, 1 : h + 1, 1 : w + 1] = x.permute(0, 2, 3, 1).to(torch.bfloat16)
    layers = []
    for first in (0, 1):
        pix = img[:, :, first : first + wp].reshape(n, h + 2, wp // 2, 2, c // 4, 4)
        layers.append(pix.permute(0, 1, 2, 4, 3, 5).reshape(n, h + 2, wp, c))
    return torch.stack(layers, 2)


def conv2d_bf16_padded_reference(
    xpad, width, weight, bias, scale=None, shift=None, residual=None, act=ACT_NONE
):
    """:func:`conv2d_bf16_padded` in PyTorch (the input read back from the layer of even pairs)."""
    n, hp, _, wp, c = xpad.shape
    pix = xpad[:, :, 0].reshape(n, hp, wp // 2, c // 4, 2, 4).permute(0, 1, 2, 4, 3, 5).reshape(n, hp, wp, c)
    x = pix[:, 1 : hp - 1, 1 : width + 1].permute(0, 3, 1, 2).float()
    return conv2d_bf16_reference(x, weight, bias, scale, shift, residual, act)


@torch.library.custom_op("obssplat::bilinear_sample_border", mutates_args=())
def bilinear_sample_border(field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Bilinear sample (FP32) of ``field [B, C, H, W]`` at pixel positions ``coords [B, 2, H, W]`` (x, y), clamped
    to the frame (border padding) → ``[B, C, H, W]``: ``grid_sample(bilinear, border, align_corners=True)`` of
    the normalised grid, computed in pixel units (up to the normalisation's rounding). Reference
    :func:`bilinear_sample_border_reference`."""
    return ext.load().bilinear_sample_border(field, coords)


@bilinear_sample_border.register_fake
def _(field, coords):
    return torch.empty_like(field, memory_format=torch.contiguous_format)


def bilinear_sample_border_reference(field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """:func:`bilinear_sample_border` with ``grid_sample``."""
    h, w = field.shape[-2:]
    grid = torch.stack([2 * coords[:, 0] / (w - 1) - 1, 2 * coords[:, 1] / (h - 1) - 1], dim=-1)
    return torch.nn.functional.grid_sample(
        field, grid, mode="bilinear", padding_mode="border", align_corners=True
    )


@torch.library.custom_op("obssplat::corr_lookup", mutates_args=())
def corr_lookup(pyramid: list[torch.Tensor], coords: torch.Tensor, radius: int) -> torch.Tensor:
    """RAFT's correlation-pyramid lookup (``CorrBlock.index_pyramid``) in one pass (FP32): ``pyramid`` the levels
    ``[B·H·W, 1, H_l, W_l]``, ``coords [B, 2, H, W]`` (x, y) the level-0 centroids → ``[B, L·(2r+1)², H, W]``
    (channels-last memory): per level, the bilinear samples (zero outside) at centroid / 2^l + (dx, dy) for dx, dy
    in [−r, r], dx-major. Reference :func:`corr_lookup_reference`."""
    return ext.load().corr_lookup(pyramid, coords, radius).permute(0, 3, 1, 2)


@corr_lookup.register_fake
def _(pyramid, coords, radius):
    b, _, h, w = coords.shape
    return coords.new_empty(b, h, w, len(pyramid) * (2 * radius + 1) ** 2).permute(0, 3, 1, 2)


def corr_lookup_reference(pyramid: list[torch.Tensor], coords: torch.Tensor, radius: int) -> torch.Tensor:
    """:func:`corr_lookup` in PyTorch (torchvision's ``CorrBlock.index_pyramid``)."""
    from torchvision.models.optical_flow import raft as tv_raft

    side = 2 * radius + 1
    d = torch.linspace(-radius, radius, side, device=coords.device)
    delta = torch.stack(torch.meshgrid(d, d, indexing="ij"), dim=-1).view(1, side, side, 2)
    b, _, h, w = coords.shape
    centroids = coords.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1, 2)
    out = []
    for volume in pyramid:
        sampled = tv_raft.grid_sample(volume, centroids + delta, align_corners=True, mode="bilinear")
        out.append(sampled.view(b, h, w, -1))
        centroids = centroids / 2
    return torch.cat(out, dim=-1).permute(0, 3, 1, 2).contiguous()


def pack_conv_f32(weight: torch.Tensor) -> torch.Tensor:
    """``[C_out, C_in, kh, kw]`` conv weights → the FP32 layout of :func:`conv2d_f32`: blocks of 24 output channels
    (the last one zero-padded if more than 16 channels are left), then blocks of 8 (zero-padded), each ``[kh, kw,
    ⌈C_in / 4⌉·4, width]`` (input channels zero-padded to a multiple of 4), concatenated."""
    c_out, c_in, kh, kw = weight.shape
    n24, rem = divmod(c_out, 24)
    if rem > 16:
        n24, rem = n24 + 1, 0
    widths = [24] * n24 + [8] * (-(-rem // 8))
    w = torch.nn.functional.pad(weight.detach().float(), (0, 0, 0, 0, 0, -c_in % 4, 0, sum(widths) - c_out))
    blocks, o = [], 0
    for width in widths:
        blocks.append(w[o : o + width].permute(2, 3, 1, 0).reshape(-1))
        o += width
    return torch.cat(blocks).contiguous()


@torch.library.custom_op("obssplat::conv2d_f32", mutates_args=())
def conv2d_f32(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    kernel_h: int,
    kernel_w: int,
    out_channels: int,
) -> torch.Tensor:
    """``kernel_h`` × ``kernel_w`` (1 × 1 or 3 × 3) stride-1 convolution with "same" zero padding in FP32
    (fused multiply-adds; the same function as :func:`conv2d_f32_reference` up to summation order): ``x [N,
    C_in, H, W]`` (any strides), ``packed_weight`` from :func:`pack_conv_f32` → ``[N, C_out, H, W]``."""
    return ext.load().conv2d_f32(x, packed_weight, bias, kernel_h, kernel_w, out_channels)


@conv2d_f32.register_fake
def _(x, packed_weight, bias, kernel_h, kernel_w, out_channels):
    n, _, h, w = x.shape
    return x.new_empty(n, out_channels, h, w)


def conv2d_f32_reference(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """:func:`conv2d_f32` in PyTorch."""
    kh, kw = weight.shape[-2:]
    return torch.nn.functional.conv2d(x, weight, bias, padding=(kh // 2, kw // 2))


def conv2d_direct_supported(
    in_channels: int, out_channels: int, stride: tuple, groups: int, dilation: tuple
) -> bool:
    """Configurations of :func:`conv2d_direct_f32`: few input channels (≤ 4, where im2col + GEMM is inefficient),
    output channels a multiple of 16, square stride 1 or 2, no groups or dilation."""
    return (
        in_channels <= 4
        and out_channels % 16 == 0
        and stride[0] == stride[1]
        and stride[0] in (1, 2)
        and groups == 1
        and tuple(dilation) == (1, 1)
    )


@torch.library.custom_op("obssplat::conv2d_direct_f32", mutates_args=())
def conv2d_direct_f32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: int,
    pad_h: int,
    pad_w: int,
    act: int,
) -> torch.Tensor:
    """Direct FP32 convolution for few input channels: ``x [N, C_in, H, W]`` (any strides), ``weight [C_out, C_in, kh,
    kw]`` (C_out a multiple of 16), ``stride`` 1 or 2, zero padding ``(pad_h, pad_w)`` → ``[N, C_out, OH, OW]``
    (channels-last memory), then ``act`` (``ACT_NONE`` or ``ACT_RELU``). Fused multiply-adds; the same function as
    :func:`conv2d_direct_f32_reference` up to summation order."""
    return ext.load().conv2d_direct_f32(x, weight, bias, stride, pad_h, pad_w, act)


@conv2d_direct_f32.register_fake
def _(x, weight, bias, stride, pad_h, pad_w, act):
    n, _, h, w = x.shape
    kh, kw = weight.shape[-2:]
    oh, ow = (h + 2 * pad_h - kh) // stride + 1, (w + 2 * pad_w - kw) // stride + 1
    return x.new_empty(n, weight.shape[0], oh, ow).contiguous(memory_format=torch.channels_last)


def conv2d_direct_f32_reference(x, weight, bias, stride, pad_h, pad_w, act):
    """:func:`conv2d_direct_f32` in PyTorch."""
    out = torch.nn.functional.conv2d(x, weight, bias, stride, (pad_h, pad_w))
    return torch.relu(out) if act == ACT_RELU else out


@torch.library.custom_op("obssplat::implicit_warp_attn", mutates_args=())
def implicit_warp_attn(
    query: torch.Tensor,
    ky: torch.Tensor,
    vy: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    flow: torch.Tensor,
    offsets: torch.Tensor,
    heads: int,
    out_bf16: bool = False,
) -> torch.Tensor:
    """IART's implicit alignment attention with split projections (FP32): for every target pixel of
    ``flow [N, H, W, 2]`` (x, y) the taps are ``floor(u + flow) + offsets [T, 2]`` (dy, dx), clamped to the
    frame; key_t = ``ky[tap_t] + kc[t]``, value_t = ``vy[tap_t] + vc[t]`` (``ky, vy [N·H·W, C]`` the source
    features' projections, ``kc, vc [T, C]`` the per-tap encoding terms + biases); per head
    softmax_t(query · key_t / √d) and Σ_t a_t value_t → ``[N·H·W, C]``. Reference
    :func:`implicit_warp_attn_reference`. ``ky``, ``vy`` may both be BF16 (converted exactly to FP32 on load)."""
    return ext.load().implicit_warp_attn(query, ky, vy, kc, vc, flow, offsets, heads, out_bf16)


@implicit_warp_attn.register_fake
def _(query, ky, vy, kc, vc, flow, offsets, heads, out_bf16=False):
    n, h, w, _ = flow.shape
    return query.new_empty(n * h * w, query.shape[-1], dtype=torch.bfloat16 if out_bf16 else torch.float32)


def implicit_warp_attn_reference(query, ky, vy, kc, vc, flow, offsets, heads, out_bf16=False):
    """:func:`implicit_warp_attn` in PyTorch (the gather / attention of ``ImplicitWarp.forward``)."""
    ky, vy = ky.float(), vy.float()  # BF16 ky / vy: converted exactly
    n, h, w, _ = flow.shape
    c = query.shape[-1]
    taps = offsets.shape[0]
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=flow.dtype), torch.arange(w, dtype=flow.dtype), indexing="ij"
    )
    pos = torch.stack([ys + flow[..., 1], xs + flow[..., 0]], dim=-1)
    idx = pos.floor().long().unsqueeze(-2) + offsets
    iy, ix = idx[..., 0].clamp(0, h - 1), idx[..., 1].clamp(0, w - 1)
    flat = (iy * w + ix).reshape(n, h * w * taps, 1).expand(-1, -1, c)
    key = ky.reshape(n, h * w, c).gather(1, flat).view(n, h, w, taps, c) + kc
    value = vy.reshape(n, h * w, c).gather(1, flat).view(n, h, w, taps, c) + vc
    d = c // heads
    q = query.reshape(n, h, w, 1, heads, d)
    attn = ((q * key.view(n, h, w, taps, heads, d)).sum(-1) * d**-0.5).softmax(dim=3)
    out = (attn.unsqueeze(-1) * value.view(n, h, w, taps, heads, d)).sum(3)
    out = out.reshape(n * h * w, c)
    return out.to(torch.bfloat16) if out_bf16 else out


@torch.library.custom_op("obssplat::pixel_shuffle_f32", mutates_args=())
def pixel_shuffle_f32(x: torch.Tensor, r: int) -> torch.Tensor:
    """``pixel_shuffle(x, r)`` of an FP32 ``x [N, C·r², H, W]`` of any strides (channels-last memory read ``r`` channels
    at a time) in one pass → contiguous ``[N, C, H·r, W·r]``: the values of :func:`pixel_shuffle_f32_reference`."""
    return ext.load().pixel_shuffle_f32(x, r)


@pixel_shuffle_f32.register_fake
def _(x, r):
    n, c, h, w = x.shape
    return x.new_empty(n, c // (r * r), h * r, w * r)


def pixel_shuffle_f32_reference(x: torch.Tensor, r: int) -> torch.Tensor:
    """:func:`pixel_shuffle_f32` in PyTorch."""
    return torch.nn.functional.pixel_shuffle(x.contiguous(), r)


@torch.library.custom_op("obssplat::upsample_bicubic", mutates_args=())
def upsample_bicubic(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Bicubic resize of ``x [N, C, H, W]`` (FP32, any strides) to ``[N, C, out_h, out_w]``, ``align_corners=False``
    (cubic convolution A = −0.75, replicated borders): a horizontal pass per source row, then the vertical
    combination. FP32; :func:`upsample_bicubic_reference` up to rounding."""
    return ext.load().upsample_bicubic(x, out_h, out_w)


@upsample_bicubic.register_fake
def _(x, out_h, out_w):
    return x.new_empty(x.shape[0], x.shape[1], out_h, out_w)


def upsample_bicubic_reference(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """:func:`upsample_bicubic` in PyTorch."""
    return torch.nn.functional.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False)


@torch.library.custom_op("obssplat::gru_gates", mutates_args=())
def gru_gates(zr: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RAFT's ConvGRU gates in one pass: ``zr [N, 2n, H, W]`` (the z block, then the r block of the gate convolution)
    and the hidden state ``h [N, n, H, W]`` → (``z = sigmoid(zr[:, :n])``, ``sigmoid(zr[:, n:]) · h``), channels-last
    memory. FP32; :func:`gru_gates_reference` up to the rounding of exp (~1 ulp)."""
    z, rh = ext.load().gru_gates(zr, h)
    return z, rh


@gru_gates.register_fake
def _(zr, h):
    out = torch.empty_like(h, memory_format=torch.channels_last)
    return out, torch.empty_like(out)


def gru_gates_reference(zr: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`gru_gates` in PyTorch (the gates of ``NativeSepConvGRU.__call__``)."""
    n = h.shape[1]
    zr = torch.sigmoid(zr)
    return zr[:, :n], zr[:, n:] * h


@torch.library.custom_op("obssplat::gru_update", mutates_args=())
def gru_update(q: torch.Tensor, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """RAFT's ConvGRU update ``(1 − z) · h + tanh(q) · z`` of ``q, z, h [N, n, H, W]`` in one pass (channels-last
    memory). FP32; :func:`gru_update_reference` up to the rounding of tanh (~1-2 ulp)."""
    return ext.load().gru_update(q, z, h)


@gru_update.register_fake
def _(q, z, h):
    return torch.empty_like(h, memory_format=torch.channels_last)


def gru_update_reference(q: torch.Tensor, z: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """:func:`gru_update` in PyTorch."""
    return (1 - z) * h + torch.tanh(q) * z


@torch.library.custom_op("obssplat::flow_warp_nhwc", mutates_args=())
def flow_warp_nhwc(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp of ``x [N, H, W, C]`` (FP32, channels-last) by ``flow [N, H, W, 2]`` (x, y): bilinear, zero
    padding, the positions formed as ``grid_sample`` (align_corners) forms them → ``[N, H, W, C]`` (contiguous). The
    same function as :func:`flow_warp_nhwc_reference` up to FP32 rounding."""
    return ext.load().flow_warp_nhwc(x, flow)


@flow_warp_nhwc.register_fake
def _(x, flow):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def flow_warp_nhwc_reference(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """:func:`flow_warp_nhwc` in PyTorch (``grid_sample``, as ``obssplat.models.encoders.rvrt.layers.flow_warp``)."""
    h, w = x.shape[1:3]
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=flow.dtype), torch.arange(w, dtype=flow.dtype), indexing="ij"
    )
    gx = 2 * (xs + flow[..., 0]) / max(w - 1, 1) - 1
    gy = 2 * (ys + flow[..., 1]) / max(h - 1, 1) - 1
    out = torch.nn.functional.grid_sample(
        x.permute(0, 3, 1, 2),
        torch.stack([gx, gy], -1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return out.permute(0, 2, 3, 1)


@torch.library.custom_op("obssplat::quantize_rgb_nhwc", mutates_args=())
def quantize_rgb_nhwc(x: torch.Tensor) -> torch.Tensor:
    """Float RGB ``x [N, 3, H, W]`` (any strides, [0, 1]) → uint8 ``[N, H, W, 3]`` (contiguous), round half up: the values
    of :func:`quantize_rgb_nhwc_reference` (``obssplat.api.quantize``, then channels last) in one pass."""
    return ext.load().quantize_rgb_nhwc(x)


@quantize_rgb_nhwc.register_fake
def _(x):
    n, _, h, w = x.shape
    return x.new_empty(n, h, w, 3, dtype=torch.uint8)


def quantize_rgb_nhwc_reference(x: torch.Tensor) -> torch.Tensor:
    """:func:`quantize_rgb_nhwc` in PyTorch."""
    return x.clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


@torch.library.custom_op("obssplat::iart_frac_encoding", mutates_args=())
def iart_frac_encoding(flow: torch.Tensor, dim_t: torch.Tensor, scale: float) -> torch.Tensor:
    """IART's sine encoding of the fractional target positions in one pass: for every pixel of ``flow [N, H, W, 2]``
    (x, y) the fractional parts of ``(y + flow_y, x + flow_x)``, each encoded as ``[sin(v_0), cos(v_1), sin(v_2), …]``
    with ``v_k = (frac · scale) / dim_t[k]`` (``dim_t [F]``, F a multiple of 4) → ``[N, H, W, 2F]`` (y block, then x
    block). FP32: the positions, fractions and arguments as :func:`iart_frac_encoding_reference`, the sine and
    cosine to ~1 ulp."""
    return ext.load().iart_frac_encoding(flow, dim_t, scale)


@iart_frac_encoding.register_fake
def _(flow, dim_t, scale):
    n, h, w, _ = flow.shape
    return flow.new_empty(n, h, w, 2 * dim_t.shape[0])


def iart_frac_encoding_reference(flow: torch.Tensor, dim_t: torch.Tensor, scale: float) -> torch.Tensor:
    """:func:`iart_frac_encoding` in PyTorch (the positions and ``sine_encoding`` of ``ImplicitWarp``)."""
    _, h, w, _ = flow.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=flow.dtype), torch.arange(w, dtype=flow.dtype), indexing="ij"
    )
    pos = torch.stack([ys + flow[..., 1], xs + flow[..., 0]], dim=-1)  # (y, x)
    frac = pos - pos.floor()
    out = []
    for axis in (0, 1):
        v = frac[..., axis : axis + 1] * scale / dim_t
        out.append(torch.stack([v[..., 0::2].sin(), v[..., 1::2].cos()], dim=-1).flatten(-2))
    return torch.cat(out, dim=-1)


def window_attention_supported(tokens: int, head_dim: int) -> bool:
    return tokens % 16 == 0 and head_dim in (16, 32, 64)


@torch.library.custom_op("obssplat::window_attention", mutates_args=())
def window_attention(
    qkv: torch.Tensor, table: torch.Tensor, cls: torch.Tensor | None, heads: int
) -> torch.Tensor:
    """Multi-head attention within windows: ``qkv [BW, N, 3C]`` (the qkv projection of BW windows of N
    tokens), ``table [T, heads, N, N]`` the additive term per window class (relative position bias +
    shift mask), ``cls [BW]`` each window's class (None: class 0) → ``[BW, N, C]``, head-major
    channels. Q·Kᵀ and P·V with BF16 operands and FP32 accumulation (as under BF16 autocast), logits and
    softmax in FP32; reference
    :func:`window_attention_reference`."""
    empty = torch.empty(0, dtype=torch.long)
    return ext.load().window_attention(qkv, table, cls if cls is not None else empty, heads)


@window_attention.register_fake
def _(qkv, table, cls, heads):
    bw, n, c3 = qkv.shape
    return qkv.new_empty(bw, n, c3 // 3)


def window_attention_reference(
    qkv: torch.Tensor, table: torch.Tensor, cls: torch.Tensor | None, heads: int
) -> torch.Tensor:
    """:func:`window_attention` in PyTorch (FP32 throughout)."""
    bw, n, c3 = qkv.shape
    c = c3 // 3
    q, k, v = qkv.view(bw, n, 3, heads, c // heads).permute(2, 0, 3, 1, 4).unbind(0)
    mask = table[cls] if cls is not None else table[:1].expand(bw, -1, -1, -1)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).reshape(bw, n, c)


@torch.library.custom_op("obssplat::window_attention_grid", mutates_args=())
def window_attention_grid(
    qkv: torch.Tensor,
    table: torch.Tensor,
    pad_qkv: torch.Tensor,
    heads: int,
    window: list[int],
    shift: list[int],
    out_bf16: bool = False,
) -> torch.Tensor:
    """Swin window attention on the unpartitioned clip: ``qkv [B, D, H, W, 3C]`` the qkv projection of
    every position; the clip is zero-padded to whole ``window`` s and cyclically shifted by ``shift``
    (padded positions: ``pad_qkv [3C]``, the projection of a zero token); per window class (shifted:
    4·last_D + 2·last_H + last_W) the additive ``table [T, heads, N, N]``. Returns ``[B, D, H, W, C]``.
    The arithmetic of :func:`window_attention`; ``qkv`` / ``pad_qkv`` may be BF16 (the kernel rounds q, k, v
    to BF16 anyway) and with ``out_bf16`` the output is returned rounded to BF16. Reference
    :func:`window_attention_grid_reference`."""
    shifted = any(s > 0 for s in shift)
    return ext.load().window_attention_grid(qkv, table, pad_qkv, heads, *window, *shift, shifted, out_bf16)


@window_attention_grid.register_fake
def _(qkv, table, pad_qkv, heads, window, shift, out_bf16=False):
    dtype = torch.bfloat16 if out_bf16 else torch.float32
    return qkv.new_empty(*qkv.shape[:-1], qkv.shape[-1] // 3, dtype=dtype)


def window_attention_grid_reference(qkv, table, pad_qkv, heads, window, shift, out_bf16=False):
    """:func:`window_attention_grid` in PyTorch: pad → roll → partition → window attention → reverse."""
    if out_bf16:
        return window_attention_grid_reference(qkv, table, pad_qkv, heads, window, shift).to(torch.bfloat16)
    qkv, pad_qkv = qkv.float(), pad_qkv.float()
    from obssplat.models.encoders.rvrt.layers import _window_classes, window_partition, window_reverse

    b, d, h, w, c3 = qkv.shape
    pads = [(window[i] - s % window[i]) % window[i] for i, s in enumerate((d, h, w))]
    x = pad_qkv.expand(b, d + pads[0], h + pads[1], w + pads[2], c3).clone()
    x[:, :d, :h, :w] = qkv
    _, dp, hp, wp, _ = x.shape
    shifted = any(s > 0 for s in shift)
    if shifted:
        x = torch.roll(x, shifts=tuple(-s for s in shift), dims=(1, 2, 3))
    windows = window_partition(x, tuple(window))
    grid = (dp // window[0], hp // window[1], wp // window[2])
    cls = _window_classes(windows.shape[0], grid, qkv.device) if shifted else None
    out = window_attention_reference(windows, table, cls, heads)
    out = window_reverse(out.view(-1, *window, c3 // 3), tuple(window), b, dp, hp, wp)
    if shifted:
        out = torch.roll(out, shifts=tuple(shift), dims=(1, 2, 3))
    return out[:, :d, :h, :w].contiguous()


def pack_linear_bf16(weight: torch.Tensor) -> torch.Tensor:
    """``[N, K]`` linear weights → the BF16 layout of :func:`linear_bf16` (that of a 1 × 1 convolution)."""
    if ext.x86_isa() and weight.shape[0] % 32 == 0:
        n, k = weight.shape
        return weight.detach().bfloat16().reshape(n // 32, 32, k // 2, 2).transpose(1, 2).contiguous()
    return _pack_bf16_blocks8(weight[:, :, None, None])


@torch.library.custom_op("obssplat::linear_bf16", mutates_args=())
def linear_bf16(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_features: int,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
    ln_weight: torch.Tensor | None = None,
    ln_bias: torch.Tensor | None = None,
    ln_eps: float = 1e-5,
    out_bf16: bool = False,
) -> torch.Tensor:
    """``x [M, K] @ Wᵀ + b`` with BF16 operands and FP32 accumulation: ``x`` FP32 or BF16, ``packed_weight``
    from :func:`pack_linear_bf16` → FP32 ``[M, N]``; then ``act`` (``ACT_GELU_TANH``: :func:`gelu_tanh`) and
    ``+ residual [M, N]``, fused into the store. With ``ln_weight`` the rows of an FP32 ``x`` are
    layer-normalised first (``ln_weight``, ``ln_bias``, ``ln_eps``), fused into the BF16 conversion. With
    ``out_bf16`` (no ``act`` / ``residual``) the result is returned rounded to BF16, for consumers that
    round it anyway. Same function as :func:`linear_bf16_reference`."""
    return ext.load().linear_bf16(
        x, packed_weight, bias, out_features, residual, act, ln_weight, ln_bias, ln_eps, out_bf16
    )


@linear_bf16.register_fake
def _(
    x,
    packed_weight,
    bias,
    out_features,
    residual=None,
    act=ACT_NONE,
    ln_weight=None,
    ln_bias=None,
    ln_eps=1e-5,
    out_bf16=False,
):
    return x.new_empty(x.shape[0], out_features, dtype=torch.bfloat16 if out_bf16 else torch.float32)


@torch.library.custom_op("obssplat::linear_bf16_cat", mutates_args=())
def linear_bf16_cat(
    x1: torch.Tensor,
    x2: torch.Tensor,
    packed_weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_features: int,
) -> torch.Tensor:
    """:func:`linear_bf16` of ``torch.cat([x1, x2], -1)`` (``x1 [M, K1]``, ``x2 [M, K2]`` FP32; K1 a multiple of 4) without
    materialising the concatenation: the rows are gathered in the BF16 conversion (the same values and
    arithmetic). Reference :func:`linear_bf16_cat_reference`."""
    return ext.load().linear_bf16_cat(x1, x2, packed_weight, bias, out_features)


@linear_bf16_cat.register_fake
def _(x1, x2, packed_weight, bias, out_features):
    return x1.new_empty(x1.shape[0], out_features)


def linear_bf16_cat_reference(x1, x2, weight, bias):
    """:func:`linear_bf16_cat` in PyTorch (unpacked weights)."""
    return linear_bf16_reference(torch.cat([x1, x2], -1), weight, bias)


@torch.library.custom_op("obssplat::mlp_bf16", mutates_args=())
def mlp_bf16(
    x: torch.Tensor,
    ln_weight: torch.Tensor | None,
    ln_bias: torch.Tensor | None,
    ln_eps: float,
    packed_w1: torch.Tensor,
    b1: torch.Tensor | None,
    hidden: int,
    packed_w2: torch.Tensor,
    b2: torch.Tensor | None,
    out_features: int,
    residual: torch.Tensor | None,
) -> torch.Tensor:
    """``residual + fc2(gelu_tanh(fc1(LN(x))))`` (LN optional: ``ln_weight`` None) on ``x [M, K]`` FP32 with
    the packed BF16 weights of fc1 ``[hidden, K]`` and fc2 ``[N, hidden]`` (:func:`pack_linear_bf16`): the
    computation of two :func:`linear_bf16` calls, the hidden activation kept on chip. Reference
    :func:`mlp_bf16_reference`."""
    return ext.load().mlp_bf16(
        x, ln_weight, ln_bias, ln_eps, packed_w1, b1, hidden, packed_w2, b2, out_features, residual
    )


@mlp_bf16.register_fake
def _(x, ln_weight, ln_bias, ln_eps, packed_w1, b1, hidden, packed_w2, b2, out_features, residual):
    return x.new_empty(x.shape[0], out_features)


def mlp_bf16_reference(x, ln_weight, ln_bias, ln_eps, w1, b1, w2, b2, residual):
    """:func:`mlp_bf16` in PyTorch (unpacked weights)."""
    h = linear_bf16_reference(x, w1, b1, None, ACT_GELU_TANH, ln_weight, ln_bias, ln_eps)
    return linear_bf16_reference(h, w2, b2, residual)


def pack_set_fusion(
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    wl: torch.Tensor,
    bl: torch.Tensor,
) -> dict:
    """SetFusion's 1 × 1 MLP (``embed.0`` ``[E, K0, 1, 1]``, ``embed.2`` ``[E, E, 1, 1]``, ``logits`` ``[L, E, 1, 1]``)
    → the FP32 operands of :func:`set_fusion`: k-major ``[K, O]`` matrices, the token rows zero-padded to a multiple
    of 4 and the logits columns (and their bias) to a multiple of 4."""

    def kmajor(w: torch.Tensor, k_pad: int, o_pad: int) -> torch.Tensor:
        o, k = w.shape[:2]
        m = w.detach().reshape(o, k).t().float()
        return torch.nn.functional.pad(m, (0, o_pad - o, 0, k_pad - k)).contiguous()

    e, k0 = w0.shape[:2]
    n_logits = wl.shape[0]
    lp = -(-n_logits // 4) * 4
    return {
        "w0": kmajor(w0, -(-k0 // 4) * 4, e),
        "b0": b0.detach().float().contiguous(),
        "w1": kmajor(w1, e, e),
        "b1": b1.detach().float().contiguous(),
        "wl": kmajor(wl, e, lp),
        "bl": torch.nn.functional.pad(bl.detach().float(), (0, lp - n_logits)).contiguous(),
        "n_logits": n_logits,
    }


@torch.library.custom_op("obssplat::set_fusion", mutates_args=())
def set_fusion(
    maps: torch.Tensor,
    log_coverage: torch.Tensor,
    dt: torch.Tensor,
    sources: int,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    wl: torch.Tensor,
    bl: torch.Tensor,
    n_logits: int,
    rgb_start: int,
    log_lo: float,
    log_hi: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SetFusion (``obssplat.models.fusion.SetFusion`` with coverage, scale 4) in one FP32 pass: ``maps [B·N, C,
    4H, 4W]``, ``log_coverage [B·N, 1, 4H, 4W]``, ``dt [B·N]`` (``sources`` = N per target), the MLP packed by
    :func:`pack_set_fusion` → (fused tokens ``[B, 4·E, H, W]`` in channels-last memory, RGB base ``[B, 3, 4H, 4W]``).
    Per LR pixel and source the token, the MLP and the logits; the set reductions and the HR RGB base over the
    sources, all on chip. The function of :func:`set_fusion_reference` (FP32; summation order aside)."""
    fused, base = ext.load().set_fusion(
        maps, log_coverage, dt, sources, w0, b0, w1, b1, wl, bl, n_logits, rgb_start, log_lo, log_hi
    )
    return fused.permute(0, 3, 1, 2), base


@set_fusion.register_fake
def _(maps, log_coverage, dt, sources, w0, b0, w1, b1, wl, bl, n_logits, rgb_start, log_lo, log_hi):
    bn, _, hh, ww = maps.shape
    b, e = bn // sources, b0.shape[0]
    fused = maps.new_empty(b, hh // 4, ww // 4, 4 * e).permute(0, 3, 1, 2)
    return fused, maps.new_empty(b, 3, hh, ww)


def set_fusion_reference(maps, log_coverage, dt, sources, w0, b0, w1, b1, wl, bl, rgb_start, log_lo, log_hi):
    """:func:`set_fusion` in PyTorch (FP32, the unpacked ``nn.Conv2d`` weights): SetFusion's forward."""
    bn, c, hh, ww = maps.shape
    b, n, s = bn // sources, sources, 4
    x = torch.cat([maps, log_coverage.clamp(log_lo, log_hi)], 1)
    tokens = torch.nn.functional.pixel_unshuffle(x, s)
    tokens = torch.cat([tokens, dt.reshape(bn, 1, 1, 1).float().expand(-1, 1, *tokens.shape[2:])], 1)
    e = torch.nn.functional.conv2d(
        torch.nn.functional.leaky_relu(torch.nn.functional.conv2d(tokens, w0, b0), 0.1), w1, b1
    )
    logits = torch.nn.functional.conv2d(e, wl, bl)
    e = e.unflatten(0, (b, n))
    token_w = logits[:, :1].unflatten(0, (b, n)).softmax(dim=1)
    mean = e.mean(1)
    var = (e - mean.unsqueeze(1)).square().mean(1)
    fused = torch.cat([(token_w * e).sum(1), mean, var, e.amax(1)], dim=1)
    hr_w = torch.nn.functional.pixel_shuffle(logits[:, 1:], s).unflatten(0, (b, n)).softmax(dim=1)
    rgb = maps.unflatten(0, (b, n))[:, :, rgb_start : rgb_start + 3]
    return fused, (hr_w * rgb).sum(1)


@torch.library.custom_op("obssplat::stl_fused", mutates_args=())
def stl_fused(
    x: torch.Tensor,
    ln1_weight: torch.Tensor,
    ln1_bias: torch.Tensor,
    ln1_eps: float,
    qkv_weight: torch.Tensor,
    qkv_bias: torch.Tensor | None,
    table: torch.Tensor,
    heads: int,
    window: list[int],
    shift: list[int],
    proj_weight: torch.Tensor,
    proj_bias: torch.Tensor | None,
    ln2_weight: torch.Tensor,
    ln2_bias: torch.Tensor,
    ln2_eps: float,
    fc1_weight: torch.Tensor,
    fc1_bias: torch.Tensor | None,
    hidden: int,
    fc2_weight: torch.Tensor,
    fc2_bias: torch.Tensor | None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """RVRT's Swin transformer layer on ``x [B, D, H, W, C]`` FP32 in one pass per window:
    ``x' = x + proj(attn(qkv(LN1(x))))``, ``y = x' + fc2(gelu_tanh(fc1(LN2(x'))))``. The windows (zero padding
    after LN1, cyclic ``shift``, ``table [T, heads, N, N]``) are those of :func:`window_attention_grid`; the
    weights are packed by :func:`pack_linear_bf16`. Every step has the arithmetic of the op it fuses
    (:func:`linear_bf16` with LN1 and BF16 output, :func:`window_attention_grid` BF16 in / out,
    :func:`linear_bf16` + x, :func:`mlp_bf16` with LN2 + x'): the same values, without the round trips of
    q, k, v, the attention and x' through memory. With ``mask [T, N, N]`` the table is the bias ``[1, heads, N,
    N]`` and the classes' tables ``table + mask[t]`` are formed in the kernel. Reference
    :func:`stl_fused_reference`."""
    shifted = any(s > 0 for s in shift)
    return ext.load().stl_fused(
        x, ln1_weight, ln1_bias, ln1_eps, qkv_weight, qkv_bias, table, heads, *window, *shift, shifted,
        proj_weight, proj_bias, ln2_weight, ln2_bias, ln2_eps, fc1_weight, fc1_bias, hidden, fc2_weight, fc2_bias,
        mask,
    )  # fmt: skip


@stl_fused.register_fake
def _(
    x, ln1_weight, ln1_bias, ln1_eps, qkv_weight, qkv_bias, table, heads, window, shift, proj_weight, proj_bias,
    ln2_weight, ln2_bias, ln2_eps, fc1_weight, fc1_bias, hidden, fc2_weight, fc2_bias, mask=None,
):  # fmt: skip
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def stl_fused_reference(
    x, ln1_weight, ln1_bias, ln1_eps, qkv_weight, qkv_bias, table, heads, window, shift, proj_weight, proj_bias,
    ln2_weight, ln2_bias, ln2_eps, fc1_weight, fc1_bias, fc2_weight, fc2_bias, mask=None,
):  # fmt: skip
    """:func:`stl_fused` in PyTorch (unpacked weights): the composition of the references of the ops it fuses."""
    if mask is not None:
        table = table.float() + mask.float().unsqueeze(1)
    c = x.shape[-1]
    flat = x.reshape(-1, c)
    qkv = linear_bf16_reference(
        flat, qkv_weight, qkv_bias, ln_weight=ln1_weight, ln_bias=ln1_bias, ln_eps=ln1_eps, out_bf16=True
    )
    pad = (qkv_bias if qkv_bias is not None else qkv_weight.new_zeros(3 * c)).to(torch.bfloat16)
    attn = window_attention_grid_reference(
        qkv.view(*x.shape[:-1], 3 * c), table, pad, heads, window, shift, out_bf16=True
    )
    x1 = linear_bf16_reference(attn.reshape(-1, c), proj_weight, proj_bias, residual=flat)
    y = mlp_bf16_reference(x1, ln2_weight, ln2_bias, ln2_eps, fc1_weight, fc1_bias, fc2_weight, fc2_bias, x1)
    return y.view(x.shape)


def linear_bf16_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
    ln_weight: torch.Tensor | None = None,
    ln_bias: torch.Tensor | None = None,
    ln_eps: float = 1e-5,
    out_bf16: bool = False,
) -> torch.Tensor:
    """:func:`linear_bf16` in PyTorch: the FP32 linear of the BF16-rounded operands (+ act, + residual;
    rounded to BF16 with ``out_bf16``)."""
    if ln_weight is not None:
        x = torch.nn.functional.layer_norm(x, (x.shape[-1],), ln_weight, ln_bias, ln_eps)
    out = torch.nn.functional.linear(x.to(torch.bfloat16).float(), weight.to(torch.bfloat16).float(), bias)
    if act == ACT_GELU_TANH:
        out = gelu_tanh_reference(out)
    out = out if residual is None else residual + out
    return out.to(torch.bfloat16) if out_bf16 else out


def conv2d_bf16_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    act: int = ACT_NONE,
) -> torch.Tensor:
    """:func:`conv2d_bf16` in PyTorch: the FP32 convolution of the BF16-rounded operands (BF16 × BF16
    products are exact in FP32), then the epilogue."""
    kh, kw = weight.shape[-2:]
    out = torch.nn.functional.conv2d(
        x.to(torch.bfloat16).float(), weight.to(torch.bfloat16).float(), bias, padding=(kh // 2, kw // 2)
    )
    if scale is not None:
        out = out * scale[:, :, None, None] + shift[:, :, None, None]
    if act == ACT_GELU_TANH:
        out = gelu_tanh_reference(out)
    elif act == ACT_RELU:
        out = torch.relu(out)
    elif act == ACT_LEAKY_RELU:
        out = torch.nn.functional.leaky_relu(out, 0.1)
    elif act == ACT_TANH:
        out = torch.tanh(out)
    return out if residual is None else residual + out


def deform_attn_nhwc_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel_h: int,
    kernel_w: int,
    heads: int,
    groups: int,
    clip: int,
) -> torch.Tensor:
    """:func:`deform_attn_nhwc` in PyTorch (``deform_attn_reference`` in channels-last layout)."""
    from obssplat.models.encoders.rvrt.deform_attn import deform_attn_reference

    out = deform_attn_reference(
        q.permute(0, 3, 1, 2).unsqueeze(1).contiguous(),
        kv.permute(0, 1, 4, 2, 3).contiguous(),
        offset.permute(0, 3, 1, 2).contiguous(),
        (kernel_h, kernel_w),
        heads,
        groups,
        clip,
    )
    return out.squeeze(1).permute(0, 2, 3, 1).contiguous()


@torch.library.custom_op("obssplat::spline_at", mutates_args=())
def spline_at(coeffs: torch.Tensor, index: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """``out[n, a, p] = Σ_k basis[n, k] · coeffs[index[n], a, k, p]`` for coefficient maps ``coeffs [B, A, K, P]`` FP32 (any
    strides), ``index [N]``, ``basis [N, K]`` → ``[N, A, P]``: one spline sample per target, its coefficients read from
    its frame's maps (no gathered copy). Summed in k order from zero with every product rounded, as
    :func:`spline_at_reference` (the same values). FP32."""
    return ext.load().spline_at(coeffs, index, basis)


@spline_at.register_fake
def _(coeffs, index, basis):
    return coeffs.new_empty(index.shape[0], coeffs.shape[1], coeffs.shape[3])


def spline_at_reference(coeffs: torch.Tensor, index: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """:func:`spline_at` in PyTorch (the per-knot loop of ``ResidualBSpline.per_sample`` / ``Visibility.at``)."""
    c = coeffs.index_select(0, index)  # [N, A, K, P]
    out = c.new_zeros(c.shape[0], c.shape[1], c.shape[3])
    for k in range(c.shape[2]):
        out = out + basis[:, k].view(-1, 1, 1) * c[:, :, k]
    return out


@torch.library.custom_op("obssplat::scale_head_mlp_bf16", mutates_args=())
def scale_head_mlp_bf16(
    feat: torch.Tensor,
    iy: torch.Tensor,
    ix: torch.Tensor,
    dy: torch.Tensor,
    dx: torch.Tensor,
    cell: float,
    pos_w: torch.Tensor,
    pos_b: torch.Tensor,
    packed_w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor:
    """:func:`scale_head_mlp` with the 64 → 64 hidden layer in BF16 (its input and ``w1``, packed by
    :func:`pack_linear_bf16`, rounded to BF16; FP32 accumulation), as the learned scale head under BF16 autocast;
    the gather, position terms, ReLUs, output layer and bicubic base FP32. Reference
    :func:`scale_head_mlp_bf16_reference`."""
    return ext.load().scale_head_mlp_bf16(feat, iy, ix, dy, dx, cell, pos_w, pos_b, packed_w1, b1, w2, b2, up)


@scale_head_mlp_bf16.register_fake
def _(feat, iy, ix, dy, dx, cell, pos_w, pos_b, packed_w1, b1, w2, b2, up):
    return torch.empty_like(up, memory_format=torch.contiguous_format)


def scale_head_mlp_bf16_reference(feat, iy, ix, dy, dx, cell, pos_w, pos_b, w1, b1, w2, b2, up):
    """:func:`scale_head_mlp_bf16` in PyTorch (unpacked ``w1``)."""
    out_h, out_w = up.shape[-2:]
    rel = torch.stack(
        [
            dx[None, :].expand(out_h, -1),
            dy[:, None].expand(-1, out_w),
            torch.full((out_h, out_w), cell, dtype=feat.dtype, device=feat.device),
        ],
        dim=-1,
    )
    f = feat[:, iy.long()][:, :, ix.long()]  # [N, OH, OW, 64]
    hidden = torch.relu(f + torch.nn.functional.linear(rel.to(f.dtype), pos_w, pos_b))
    bf = torch.bfloat16
    h = torch.relu(torch.nn.functional.linear(hidden.to(bf).float(), w1.to(bf).float(), b1))
    return up + torch.nn.functional.linear(h, w2, b2).permute(0, 3, 1, 2)


@torch.library.custom_op("obssplat::layer_norm_f32", mutates_args=())
def layer_norm_f32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """``residual + layer_norm(x)`` over the last dimension (C a multiple of 4) of an FP32 ``x [..., C]`` (residual
    optional, of ``x``'s shape): one pass per row. FP32; :func:`layer_norm_f32_reference` up to the reduction
    order."""
    c = x.shape[-1]
    res = None if residual is None else residual.reshape(-1, c)
    return ext.load().layer_norm_f32(x.reshape(-1, c), weight, bias, eps, res).view(x.shape)


@layer_norm_f32.register_fake
def _(x, weight, bias, eps, residual=None):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def layer_norm_f32_reference(x, weight, bias, eps, residual=None):
    """:func:`layer_norm_f32` in PyTorch."""
    y = torch.nn.functional.layer_norm(x, x.shape[-1:], weight, bias, eps)
    return y if residual is None else residual + y


@torch.library.custom_op("obssplat::swin_stage", mutates_args=())
def swin_stage(
    x: torch.Tensor,
    wd: int,
    masks: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
    post: torch.Tensor | None,
) -> torch.Tensor:
    """RVRT stage on FP32 [B,D,H,W,128] with one persistent team of window workers.

    The stage norm pairs precede the groups. Each group has two sets of
    (two norm pairs, four packed linear/bias pairs, relative bias) followed by
    the packed group linear and its bias. See :func:`swin_stage_reference`.
    """
    return ext.load().swin_stage(x, wd, masks, params, eps, post)


@swin_stage.register_fake
def _(x, wd, masks, params, eps, post):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def swin_stage_reference(x, wd, masks, params, eps, post):
    """:func:`swin_stage` in PyTorch with unpacked linear weights."""
    y = layer_norm_f32_reference(x, params[0], params[1], eps)
    for i in range(4, len(params), 28):
        skip = y
        for j, shift in ((i, [0, 0, 0]), (i + 13, [0, 4, 4])):
            w1, b1, w2, b2, qw, qb, pw, pb, fw, fb, gw, gb, table = params[j : j + 13]
            y = stl_fused_reference(
                y, w1, b1, eps, qw, qb, table.unsqueeze(0), 4, [wd, 8, 8], shift,
                pw, pb, w2, b2, eps, fw, fb, gw, gb, masks if j != i else None,
            )  # fmt: skip
        y = linear_bf16_reference(
            y.reshape(-1, 128), params[i + 26], params[i + 27], skip.reshape(-1, 128)
        ).view_as(x)
    return layer_norm_f32_reference(y, params[2], params[3], eps, post)


@torch.library.custom_op("obssplat::rstb_output", mutates_args=())
def rstb_output(
    x: torch.Tensor,
    packed: torch.Tensor,
    bias: torch.Tensor | None,
    skip: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    post: torch.Tensor | None,
) -> torch.Tensor:
    """Final RVRT group projection, inner skip, stage LayerNorm and optional propagation skip.

    FP32 rows ``[M, 128]`` with BF16 projection operands, as :func:`rstb_output_reference`.
    """
    return ext.load().rstb_output(x, packed, bias, skip, weight, shift, eps, post)


@rstb_output.register_fake
def _(x, packed, bias, skip, weight, shift, eps, post):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def rstb_output_reference(x, projection, bias, skip, weight, shift, eps, post):
    """:func:`rstb_output` in PyTorch, with the unpacked projection weight."""
    y = linear_bf16_reference(x, projection, bias, skip)
    return layer_norm_f32_reference(y, weight, shift, eps, post)


@torch.library.custom_op("obssplat::motion_neighbors", mutates_args=())
def motion_neighbors(
    features: torch.Tensor, fwd: torch.Tensor, bwd: torch.Tensor, first: int, stop: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bidirectional FP32 motion samples from ``features [B,T,H,W,C]`` and planar flows.

    Return aligned features and next-flow samples for ``[first, stop)``, and
    zero-extended flows and forward-backward errors for all input frames.
    The leading axis is direction, forward first. See :func:`motion_neighbors_reference`.
    """
    aligned, pair, following, error = ext.load().motion_neighbors(features, fwd, bwd, first, stop)
    return aligned, pair, following, error


@motion_neighbors.register_fake
def _(features, fwd, bwd, first, stop):
    b, t, h, w, c = features.shape
    n = b * (stop - first)
    return (
        features.new_empty(2, n, h, w, c),
        fwd.new_empty(2, b * t, 2, h, w),
        fwd.new_empty(2, n, 2, h, w),
        fwd.new_empty(2, b * t, 1, h, w),
    )


def motion_neighbors_reference(features, fwd, bwd, first, stop):
    """:func:`motion_neighbors` via the motion head's forward and reversed clip inputs."""
    from obssplat.models.motion.trajectory_head import backward_inputs, direction_inputs

    b, t = features.shape[:2]
    feats = features.permute(0, 1, 4, 2, 3)
    dirs = (direction_inputs(feats, fwd, bwd), backward_inputs(feats, fwd, bwd))

    def select(x):
        return x.unflatten(0, (b, t))[:, first:stop].flatten(0, 1)

    return (
        torch.stack([select(d.aligned).permute(0, 2, 3, 1) for d in dirs]).contiguous(),
        torch.stack([d.flow for d in dirs]),
        torch.stack([select(d.flow_next) for d in dirs]),
        torch.stack([d.err for d in dirs]),
    )


def _eager_entry(op: CustomOpDef):
    """The entry point of ``op`` for callers: a plain eager call (no autograd, compilation, dispatch or function mode)
    runs the op's implementation directly, without the dispatcher round trip (~10-20 us per call); everything else
    (tracing, ``torch.compile``, fake tensors, autograd) calls the registered op. The same function either way: the
    registered op's CPU kernel is that implementation."""
    fn = op._init_fn

    @functools.wraps(fn)
    def entry(*args, **kwargs):
        if (
            torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or torch._C._len_torch_dispatch_stack()
            or torch._C._is_torch_function_mode_enabled()
        ):
            return op(*args, **kwargs)
        return fn(*args, **kwargs)

    entry.custom_op = op
    return entry


for _name, _obj in list(globals().items()):
    if isinstance(_obj, CustomOpDef):
        globals()[_name] = _eager_entry(_obj)
