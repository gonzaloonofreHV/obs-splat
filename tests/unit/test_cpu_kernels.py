"""The native CPU kernels (``obssplat.cpu.ops``) against their PyTorch references."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from obssplat.cpu import modules, ops
from obssplat.models.decoders import scale_head as sh
from obssplat.models.encoders.rvrt import deform_attn as da
from obssplat.models.splat import ops as splat_ops
from obssplat.models.splat import reference as splat_ref


@pytest.mark.parametrize(
    "case",
    [
        (2, 16, 24, 7, 13, 3, 3, False),
        (3, 8, 16, 5, 9, 3, 3, True),
        (2, 12, 8, 6, 11, 1, 1, False),
        (2, 8, 10, 6, 11, 1, 5, False),  # rectangular kernels, C_out not a multiple of 8
        (3, 12, 2, 9, 4, 5, 1, True),
        (1, 4, 126, 5, 7, 3, 3, False),
        # 12-channel blocks with the assembly tile (long reductions): tails of 8 and of 12 (padded), odd W
        (2, 64, 20, 5, 13, 3, 3, True),
        (1, 32, 22, 4, 9, 3, 3, False),
        (2, 128, 36, 3, 10, 1, 5, False),
        (1, 128, 24, 6, 7, 1, 1, True),
        (1, 320, 20, 4, 21, 3, 3, True),  # many input channels: kernel rows accumulated in turn
    ],
)
def test_conv2d_bf16_matches_reference(case):
    n, c_in, c_out, h, w, kh, kw, channels_last = case
    gen = torch.Generator().manual_seed(6)
    x = torch.randn(n, c_in, h, w, generator=gen)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    weight = torch.randn(c_out, c_in, kh, kw, generator=gen)
    bias = torch.randn(c_out, generator=gen)
    out = ops.conv2d_bf16(x, ops.pack_conv_bf16(weight), bias, kh, kw, c_out)
    torch.testing.assert_close(out, ops.conv2d_bf16_reference(x, weight, bias), rtol=1e-5, atol=1e-4)
    no_bias = ops.conv2d_bf16(x, ops.pack_conv_bf16(weight), None, kh, kw, c_out)
    torch.testing.assert_close(no_bias, ops.conv2d_bf16_reference(x, weight, None), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("shape", [(37, 16, 8), (64, 160, 128), (5, 8, 24)])
def test_linear_bf16_matches_reference(shape):
    m, k, n = shape
    gen = torch.Generator().manual_seed(8)
    x = torch.randn(m, k, generator=gen)
    weight, bias = torch.randn(n, k, generator=gen), torch.randn(n, generator=gen)
    out = ops.linear_bf16(x, ops.pack_linear_bf16(weight), bias, n)
    torch.testing.assert_close(out, ops.linear_bf16_reference(x, weight, bias), rtol=1e-5, atol=1e-4)
    no_bias = ops.linear_bf16(x, ops.pack_linear_bf16(weight), None, n)
    torch.testing.assert_close(no_bias, ops.linear_bf16_reference(x, weight, None), rtol=1e-5, atol=1e-4)


def test_linear_bf16_epilogue():
    gen = torch.Generator().manual_seed(15)
    x = torch.randn(45, 24, generator=gen)
    weight, bias = torch.randn(16, 24, generator=gen), torch.randn(16, generator=gen)
    residual = torch.randn(45, 16, generator=gen)
    packed = ops.pack_linear_bf16(weight)
    for act in (ops.ACT_NONE, ops.ACT_GELU_TANH):
        for res in (None, residual):
            out = ops.linear_bf16(x, packed, bias, 16, res, act)
            ref = ops.linear_bf16_reference(x, weight, bias, res, act)
            torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-4)


def test_linear_bf16_layer_norm():
    gen = torch.Generator().manual_seed(23)
    x = torch.randn(37, 32, generator=gen) * 3 + 1
    weight, bias = torch.randn(24, 32, generator=gen), torch.randn(24, generator=gen)
    ln_w, ln_b = torch.randn(32, generator=gen), torch.randn(32, generator=gen)
    packed = ops.pack_linear_bf16(weight)
    out = ops.linear_bf16(x, packed, bias, 24, None, ops.ACT_NONE, ln_w, ln_b, 1e-5)
    ref = ops.linear_bf16_reference(x, weight, bias, None, ops.ACT_NONE, ln_w, ln_b, 1e-5)
    # the normalised input is rounded to BF16: a different FP32 norm rounding can flip a BF16 rounding
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("m", [45, 64, 7])
def test_linear_bf16_bf16_input_and_output(m):
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(m, 32, generator=gen)
    weight, bias = torch.randn(24, 32, generator=gen), torch.randn(24, generator=gen)
    ln_w, ln_b = torch.randn(32, generator=gen), torch.randn(32, generator=gen)
    residual = torch.randn(m, 24, generator=gen)
    packed = ops.pack_linear_bf16(weight)
    # a BF16 x is the operand the FP32 path rounds to: identical results
    xb = x.to(torch.bfloat16)
    out = ops.linear_bf16(xb, packed, bias, 24, residual)
    assert torch.equal(out, ops.linear_bf16(x, packed, bias, 24, residual))
    torch.testing.assert_close(
        out, ops.linear_bf16_reference(xb, weight, bias, residual), rtol=1e-5, atol=1e-4
    )
    # BF16 output: the FP32 result rounded to nearest even
    for ln in (False, True):
        lw, lb = (ln_w, ln_b) if ln else (None, None)
        out = ops.linear_bf16(x, packed, bias, 24, None, ops.ACT_NONE, lw, lb, 1e-5, True)
        assert out.dtype == torch.bfloat16
        assert torch.equal(
            out, ops.linear_bf16(x, packed, bias, 24, None, ops.ACT_NONE, lw, lb, 1e-5).to(out.dtype)
        )
    ref = ops.linear_bf16_reference(x, weight, bias, out_bf16=True)
    out = ops.linear_bf16(x, packed, bias, 24, out_bf16=True)
    torch.testing.assert_close(out.float(), ref.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("m,ln", [(77, True), (64, False), (5, True)])
def test_mlp_bf16_matches_two_linears(m, ln):
    gen = torch.Generator().manual_seed(24)
    k, hidden, n = 32, 64, 32
    x = torch.randn(m, k, generator=gen)
    w1, b1 = torch.randn(hidden, k, generator=gen) * 0.2, torch.randn(hidden, generator=gen)
    w2, b2 = torch.randn(n, hidden, generator=gen) * 0.2, torch.randn(n, generator=gen)
    res = torch.randn(m, n, generator=gen)
    ln_w, ln_b = (torch.randn(k, generator=gen), torch.randn(k, generator=gen)) if ln else (None, None)
    p1, p2 = ops.pack_linear_bf16(w1), ops.pack_linear_bf16(w2)
    out = ops.mlp_bf16(x, ln_w, ln_b, 1e-5, p1, b1, hidden, p2, b2, n, res)
    # the same arithmetic as two fused linear_bf16 calls: identical
    h = ops.linear_bf16(x, p1, b1, hidden, None, ops.ACT_GELU_TANH, ln_w, ln_b, 1e-5)
    assert torch.equal(out, ops.linear_bf16(h, p2, b2, n, res))
    ref = ops.mlp_bf16_reference(x, ln_w, ln_b, 1e-5, w1, b1, w2, b2, res)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_fused_mlp():
    from obssplat.models.encoders.rvrt import layers

    torch.manual_seed(16)
    mlp = layers.Mlp(32, 64).eval()
    x, res = torch.randn(3, 5, 32), torch.randn(3, 5, 32)
    with torch.no_grad():
        ref_fp32 = res + mlp.fc2(mlp.act(mlp.fc1(x)))
        torch.testing.assert_close(mlp(x, residual=res), ref_fp32)
        modules.use_bf16_linears(mlp)
        fused = mlp(x, residual=res)
        # the same BF16 layers composed op by op
        unfused = res + mlp.fc2(torch.nn.functional.gelu(mlp.fc1(x), approximate="tanh"))
    torch.testing.assert_close(fused, unfused, rtol=1e-4, atol=1e-4)


def test_bf16_linear_module():
    torch.manual_seed(9)
    model = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 5))
    x = torch.randn(3, 7, 16)
    with torch.no_grad():
        modules.use_bf16_linears(model)
        out = model(x)
        assert type(model[0]) is modules.BF16Linear and type(model[2]) is nn.Linear  # 5 outputs: FP32
        ref = model[2](model[1](ops.linear_bf16_reference(x, model[0].weight, model[0].bias)))
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_bf16_conv_in_split():
    from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv

    torch.manual_seed(10)
    stage = RSTBWithInputConv(24, 8, 1, 1, 2, (1, 4, 4)).eval()
    x = torch.randn(1, 2, 6, 7, 24)
    with torch.no_grad():
        ref_full = stage.conv_in(x)
        ref_split = stage.conv_in(x[..., :16], 0, 16) + stage.conv_in(x[..., 16:], 16, 8, bias=False)
        modules.use_bf16_conv_in(stage, 8)
        assert set(stage.bf16_conv_in) == {(0, 24), (0, 16), (16, 8)}
        full = stage.conv_in(x)
        split = stage.conv_in(x[..., :16], 0, 16) + stage.conv_in(x[..., 16:], 16, 8, bias=False)
    torch.testing.assert_close(full, ref_full, rtol=0.05, atol=0.05)
    torch.testing.assert_close(split, ref_split, rtol=0.05, atol=0.05)
    bf16 = ops.conv2d_bf16_reference(x.flatten(0, 1).permute(0, 3, 1, 2), stage.conv.weight, stage.conv.bias)
    torch.testing.assert_close(full, bf16.permute(0, 2, 3, 1).reshape(full.shape), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("case", [(5, 16, 2, 16, 1), (7, 32, 4, 32, 8), (3, 64, 1, 64, 2)])
def test_window_attention_matches_reference(case):
    bw, n, heads, d, classes = case
    gen = torch.Generator().manual_seed(11)
    qkv = torch.randn(bw, n, 3 * heads * d, generator=gen)
    table = torch.randn(classes, heads, n, n, generator=gen)
    table[1:, :, : n // 2, n // 2 :] -= 100.0  # shift-mask style blocks
    cls = torch.randint(0, classes, (bw,), generator=gen) if classes > 1 else None
    out = ops.window_attention(qkv, table, cls, heads)
    # P and V are BF16 in the kernel: ~2^-8 relative
    torch.testing.assert_close(
        out, ops.window_attention_reference(qkv, table, cls, heads), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    "case",
    [
        ((1, 2, 16, 16), (2, 8, 8), (0, 0, 0)),
        ((1, 2, 20, 13), (2, 8, 8), (1, 4, 4)),  # padded H and W, shifted
        ((2, 1, 9, 24), (1, 8, 8), (0, 4, 4)),
    ],
)
def test_window_attention_grid_matches_reference(case):
    (b, d, h, w), window, shift = case
    gen = torch.Generator().manual_seed(17)
    heads, hd = 2, 16
    c = heads * hd
    qkv = torch.randn(b, d, h, w, 3 * c, generator=gen)
    pad_qkv = torch.randn(3 * c, generator=gen)
    n = window[0] * window[1] * window[2]
    classes = 8 if any(shift) else 1
    table = torch.randn(classes, heads, n, n, generator=gen)
    table[1:, :, : n // 2, n // 2 :] -= 100.0
    out = ops.window_attention_grid(qkv, table, pad_qkv, heads, list(window), list(shift))
    ref = ops.window_attention_grid_reference(qkv, table, pad_qkv, heads, list(window), list(shift))
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    # BF16 q, k, v (what the kernel rounds them to) and BF16 output (the FP32 output rounded): identical
    qb, pb = qkv.to(torch.bfloat16), pad_qkv.to(torch.bfloat16)
    assert torch.equal(ops.window_attention_grid(qb, table, pb, heads, list(window), list(shift)), out)
    out_b = ops.window_attention_grid(qb, table, pb, heads, list(window), list(shift), out_bf16=True)
    assert out_b.dtype == torch.bfloat16 and torch.equal(out_b, out.to(torch.bfloat16))
    ref_b = ops.window_attention_grid_reference(
        qb, table, pb, heads, list(window), list(shift), out_bf16=True
    )
    torch.testing.assert_close(out_b.float(), ref_b.float(), rtol=3e-2, atol=3e-2)


def test_window_attention_native_impl():
    from obssplat.models.encoders.rvrt import layers

    torch.manual_seed(12)
    stg = layers.STG(32, 2, 2, (2, 8, 8)).eval()
    x = torch.randn(1, 2, 16, 16, 32)
    with torch.no_grad():
        ref = stg(x)
        try:
            layers.set_attention_impl("native")
            out = stg(x)
        finally:
            layers.set_attention_impl("sdpa")
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


def test_implicit_warp_attn_matches_reference():
    gen = torch.Generator().manual_seed(13)
    n, h, w, c, heads = 2, 6, 9, 32, 4
    flow = torch.randn(n, h, w, 2, generator=gen) * 3  # taps beyond the frame are clamped
    query, ky, vy = (torch.randn(n * h * w, c, generator=gen) for _ in range(3))
    kc, vc = torch.randn(4, c, generator=gen), torch.randn(4, c, generator=gen)
    offsets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    args = (query, ky, vy, kc, vc, flow, offsets, heads)
    torch.testing.assert_close(ops.implicit_warp_attn(*args), ops.implicit_warp_attn_reference(*args))


@pytest.mark.parametrize("bf16", [False, True])
def test_implicit_warp_native(bf16):
    from obssplat.models.encoders.iart_align import ImplicitWarp

    torch.manual_seed(14)
    warp = ImplicitWarp(32, 4).eval()
    y, x = torch.randn(2, 7, 10, 32), torch.randn(2, 7, 10, 32)
    flow = torch.randn(2, 7, 10, 2) * 2
    with torch.no_grad():
        if bf16:
            modules.use_bf16_linears(warp)
        ref = warp(y, x, flow)
        modules.use_native_implicit_warp(warp)
        assert warp.native is not None
        out = warp(y, x, flow)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_conv2d_bf16_epilogue():
    gen = torch.Generator().manual_seed(18)
    n, c_in, c_out, h, w = 3, 16, 24, 6, 13
    x = torch.randn(n, c_in, h, w, generator=gen)
    weight, bias = torch.randn(c_out, c_in, 3, 3, generator=gen), torch.randn(c_out, generator=gen)
    scale, shift = torch.randn(n, c_out, generator=gen), torch.randn(n, c_out, generator=gen)
    residual = torch.randn(n, c_out, h, w, generator=gen).contiguous(memory_format=torch.channels_last)
    packed = ops.pack_conv_bf16(weight)
    for act in (ops.ACT_NONE, ops.ACT_RELU, ops.ACT_GELU_TANH):
        for s, t in ((None, None), (scale, shift)):
            for res in (None, residual):
                out = ops.conv2d_bf16(x, packed, bias, 3, 3, c_out, s, t, res, act)
                ref = ops.conv2d_bf16_reference(x, weight, bias, s, t, res, act)
                torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("k", [1, 3])
def test_conv2d_bf16_multi_matches_concatenation(k):
    gen = torch.Generator().manual_seed(38)
    n, h, w = 2, 6, 13
    parts = [
        torch.randn(n, 8, h, w, generator=gen).contiguous(memory_format=torch.channels_last),
        torch.randn(n, 2, h, w, generator=gen),  # NCHW part, odd channel count
        torch.randn(n, h, w, 6, generator=gen).permute(0, 3, 1, 2),
    ]
    weight, bias = torch.randn(20, 16, k, k, generator=gen) * 0.2, torch.randn(20, generator=gen)
    packed = ops.pack_conv_bf16(weight)
    out = ops.conv2d_bf16_multi(parts, packed, bias, k, k, 20, act=ops.ACT_LEAKY_RELU)
    # the concatenation's values, rounded and accumulated the same way
    assert torch.equal(
        out, ops.conv2d_bf16(torch.cat(parts, 1), packed, bias, k, k, 20, act=ops.ACT_LEAKY_RELU)
    )
    ref = ops.conv2d_bf16_multi_reference(parts, weight, bias, act=ops.ACT_LEAKY_RELU)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("w", [13, 16])
def test_conv2d_bf16_padded_hand_off(w):
    gen = torch.Generator().manual_seed(39)
    n, c, h = 2, 24, 7
    x = torch.randn(n, c, h, w, generator=gen).contiguous(memory_format=torch.channels_last)
    w1, b1 = torch.randn(c, c, 3, 3, generator=gen) * 0.2, torch.randn(c, generator=gen)
    w2, b2 = torch.randn(20, c, 3, 3, generator=gen) * 0.2, torch.randn(20, generator=gen)
    scale, shift = torch.randn(n, c, generator=gen), torch.randn(n, c, generator=gen)
    p1, p2 = ops.pack_conv_bf16(w1), ops.pack_conv_bf16(w2)
    h_ref = ops.conv2d_bf16(x, p1, b1, 3, 3, c, scale, shift, None, ops.ACT_RELU)
    hp = ops.conv2d_bf16_to_padded(x, p1, b1, 3, 3, c, scale, shift, ops.ACT_RELU)
    # the BF16 padded layout of the FP32 result: exactly what the next convolution's padding pass makes
    assert torch.equal(hp, ops.pad_to_pairs_reference(h_ref))
    out = ops.conv2d_bf16_padded(hp, w, p2, b2, 20, residual=x[:, :20])
    assert torch.equal(out, ops.conv2d_bf16(h_ref, p2, b2, 3, 3, 20, residual=x[:, :20]))
    ref = ops.conv2d_bf16_padded_reference(hp, w, w2, b2, residual=x[:, :20])
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_conv2d_bf16_leaky_relu_and_tanh():
    gen = torch.Generator().manual_seed(32)
    x = torch.randn(2, 16, 7, 21, generator=gen)
    weight, bias = torch.randn(24, 16, 3, 3, generator=gen) * 0.3, torch.randn(24, generator=gen)
    packed = ops.pack_conv_bf16(weight)
    plain = ops.conv2d_bf16(x, packed, bias, 3, 3, 24)
    leaky = ops.conv2d_bf16(x, packed, bias, 3, 3, 24, act=ops.ACT_LEAKY_RELU)
    assert torch.equal(leaky, F.leaky_relu(plain, 0.1))  # the same arithmetic
    out = ops.conv2d_bf16(x, packed, bias, 3, 3, 24, act=ops.ACT_TANH)
    torch.testing.assert_close(out, torch.tanh(plain), rtol=3e-7, atol=3e-7)
    ref = ops.conv2d_bf16_reference(x, weight, bias, act=ops.ACT_TANH)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    # the tanh itself over a wide range (BF16-exact inputs through an identity 1 x 1 conv)
    xs = torch.linspace(-12, 12, 40000).to(torch.bfloat16).float().reshape(1, 1, 100, 400).repeat(1, 4, 1, 1)
    eye = ops.pack_conv_bf16(torch.eye(4)[:, :, None, None])
    t = ops.conv2d_bf16(xs, eye, None, 1, 1, 4, act=ops.ACT_TANH).double()
    exact = torch.tanh(xs.double())
    assert ((t - exact).abs() / exact.abs().clamp_min(1e-30)).max() < 2.5e-7


@pytest.mark.parametrize(
    "shape,k,c_out,channels_last",
    [
        ((1, 136, 9, 13), 3, 64, False),
        ((2, 64, 7, 17), 3, 5, True),
        ((3, 6, 5, 8), 3, 17, False),
        ((2, 37, 6, 11), 1, 12, False),
    ],
)
def test_conv2d_f32_matches_reference(shape, k, c_out, channels_last):
    gen = torch.Generator().manual_seed(33)
    x = torch.randn(*shape, generator=gen)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    weight, bias = torch.randn(c_out, shape[1], k, k, generator=gen), torch.randn(c_out, generator=gen)
    out = ops.conv2d_f32(x, ops.pack_conv_f32(weight), bias, k, k, c_out)
    assert out.is_contiguous() and out.shape == (shape[0], c_out, *shape[2:])
    # FP32 throughout: only the summation order differs
    torch.testing.assert_close(out, ops.conv2d_f32_reference(x, weight, bias), rtol=1e-5, atol=1e-4)
    no_bias = ops.conv2d_f32(x, ops.pack_conv_f32(weight), None, k, k, c_out)
    torch.testing.assert_close(no_bias, ops.conv2d_f32_reference(x, weight, None), rtol=1e-5, atol=1e-4)


def test_native_fp32_conv_module():
    from obssplat.runtime import cpu_conv

    torch.manual_seed(34)
    net = nn.Sequential(
        nn.Conv2d(10, 16, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv2d(16, 5, 3, padding=1)
    ).eval()
    x = torch.randn(2, 10, 12, 19)
    with torch.no_grad():
        ref = net(x)
        cpu_conv.use_cpu_conv(net)
        modules.use_native_fp32_convs(net)
        assert all(m._f32_weight is not None for m in net if isinstance(m, nn.Conv2d))
        out = net(x)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_bilinear_sample_border_matches_reference():
    gen = torch.Generator().manual_seed(37)
    b, c, h, w = 2, 5, 9, 14
    field = torch.randn(b, c, h, w, generator=gen)
    ys, xs = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    # positions inside, on the border and outside (clamped)
    coords = (torch.stack([xs, ys]) + torch.randn(b, 2, h, w, generator=gen) * 5).contiguous()
    coords[0, 0, 0, :3] = torch.tensor([float(w - 1), -3.0, 100.0])
    out = ops.bilinear_sample_border(field, coords)
    torch.testing.assert_close(out, ops.bilinear_sample_border_reference(field, coords), rtol=1e-4, atol=1e-4)
    from obssplat.models.motion import trajectory

    flow5 = torch.randn(b, 2, h, w, 3, generator=gen)  # [B, 2, H, W, K] fields too
    ref = trajectory.sample(flow5, coords)
    try:
        trajectory.set_sample_impl("native")
        with torch.no_grad():
            native = trajectory.sample(flow5, coords)
    finally:
        trajectory.set_sample_impl("aten")
    torch.testing.assert_close(native, ref, rtol=1e-4, atol=1e-4)


def test_corr_lookup_matches_reference():
    gen = torch.Generator().manual_seed(35)
    b, h, w = 3, 16, 20
    pyramid = [torch.randn(b * h * w, 1, h, w, generator=gen)]
    for _ in range(3):
        pyramid.append(F.avg_pool2d(pyramid[-1], 2, 2))
    ys, xs = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    # centroids inside and beyond the borders (zero padding)
    coords = (torch.stack([xs, ys]) + torch.randn(b, 2, h, w, generator=gen) * 4).contiguous()
    out = ops.corr_lookup(pyramid, coords, 4)
    ref = ops.corr_lookup_reference(pyramid, coords, 4)
    assert out.shape == ref.shape == (b, 4 * 81, h, w)
    # FP32; grid_sample's normalised coordinates round the positions slightly differently
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_native_raft_gru_matches_update_block():
    from obssplat.models.flow import raft as fr

    torch.manual_seed(36)
    m = fr.load_raft().eval()
    for p in m.update_block.parameters():
        p.data.normal_(0, 0.03)
    modules.use_bf16_convs(m.update_block)
    modules.use_native_raft_gru(m)
    ub = m.update_block
    n, h, w = 2, 8, 12
    hidden, context = torch.tanh(torch.randn(n, 128, h, w)), torch.relu(torch.randn(n, 128, h, w))
    corr, flow = torch.randn(n, 324, h, w), torch.randn(n, 2, h, w)
    with torch.no_grad():
        ref_h, ref_d = ub(hidden, context, corr, flow)
        out_h = ub.native_gru(hidden, ub.motion_encoder(flow, corr), ub.native_gru.context_terms(context))
        out_d = ub.flow_head(out_h)
    # the same BF16 convolutions; only the FP32 summation order differs (occasional BF16 operand flips)
    torch.testing.assert_close(out_h, ref_h, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_d, ref_d, rtol=1e-2, atol=1e-2)


def test_film_block_fused():
    from obssplat.models.decoders.s2d import FiLMResBlock

    torch.manual_seed(19)
    block = FiLMResBlock(16, 8).eval()
    for p in block.film.parameters():
        p.data.normal_(0, 0.3)
    x = torch.randn(2, 16, 7, 9).contiguous(memory_format=torch.channels_last)
    cond = torch.randn(2, 8)
    with torch.no_grad():
        modules.use_bf16_convs(block)
        fused = block(x, cond)
        gamma, beta = block.film(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = torch.nn.Conv2d.forward(block.conv1, x)  # FP32 composition of the same block
        unfused = x + torch.nn.Conv2d.forward(block.conv2, torch.relu(h * (1 + gamma) + beta))
    torch.testing.assert_close(fused, unfused, rtol=0.05, atol=0.05)


def test_bf16_conv_module():
    torch.manual_seed(7)
    model = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.Conv2d(16, 8, 1), nn.Conv2d(8, 8, 3, stride=2))
    x = torch.randn(2, 8, 9, 10)
    with torch.no_grad():
        modules.use_bf16_convs(model)
        out = model(x)
    assert [type(m) for m in model] == [modules.BF16Conv2d, modules.BF16Conv2d, nn.Conv2d]
    with torch.no_grad():
        ref = ops.conv2d_bf16_reference(x, model[0].weight, model[0].bias)
        ref = ops.conv2d_bf16_reference(ref, model[1].weight, model[1].bias)
        ref = model[2](ref)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_scale_head_mlp_matches_reference():
    gen = torch.Generator().manual_seed(3)
    n, h, w, oh, ow = 2, 5, 7, 31, 45  # output width not a multiple of 4
    feat = torch.randn(n, h, w, 64, generator=gen)
    iy = torch.randint(0, h, (oh,), generator=gen)
    ix = torch.randint(0, w, (ow,), generator=gen)
    dy, dx = torch.rand(oh, generator=gen) - 0.5, torch.rand(ow, generator=gen) - 0.5
    pos_w, pos_b = torch.randn(64, 3, generator=gen), torch.randn(64, generator=gen)
    w1, b1 = torch.randn(64, 64, generator=gen) * 0.2, torch.randn(64, generator=gen)
    w2, b2 = torch.randn(3, 64, generator=gen) * 0.2, torch.randn(3, generator=gen)
    up = torch.rand(n, 3, oh, ow, generator=gen)
    args = (feat, iy, ix, dy, dx, 0.2, pos_w, pos_b, w1, b1, w2, b2, up)
    torch.testing.assert_close(
        ops.scale_head_mlp(*args), ops.scale_head_mlp_reference(*args), rtol=1e-5, atol=1e-5
    )


def test_scale_head_native_dispatch():
    torch.manual_seed(4)
    head = sh.ScaleHead(32).eval()
    for p in head.parameters():
        p.data.normal_(0, 0.2)
    feats, core = torch.randn(2, 32, 6, 9), torch.rand(2, 3, 24, 36)
    with torch.no_grad():
        ref = head(feats, core, (48, 72))
        try:
            sh.set_cpu_impl("native")
            out = head(feats, core, (48, 72))
        finally:
            sh.set_cpu_impl("reference")
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("lr_hw", [(6, 9), (11, 5)])
def test_splat_fwd_matches_reference(lr_hw):
    gen = torch.Generator().manual_seed(5)
    h, w = lr_hw
    b, c, n = 3, 5, h * w
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij"
    )
    # points moved by up to a few LR px, some beyond the border (their tails still reach the image)
    lr = torch.stack([xs, ys], -1).reshape(1, n, 2) + torch.randn(b, n, 2, generator=gen) * 2
    pos = splat_ref.lr_to_hr(lr)
    payload = torch.randn(b, n, c, generator=gen)
    weight = torch.rand(b, n, generator=gen)
    weight[:, ::3] = 0
    hw = (4 * h, 4 * w)
    ref = splat_ref.splat(payload, pos, weight, hw)
    taps = splat_ref.gaussian_taps(1.0, 3, torch.float32)
    out = ops.splat_fwd(payload, pos, weight, hw[0], hw[1], taps, 1e-6)
    for o, r in zip(out, ref, strict=True):
        torch.testing.assert_close(o, r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ops.splat_fwd_reference(payload, pos, weight, hw[0], hw[1], taps, 1e-6), ref)
    # empty blur windows stay exactly zero (the normalisation turns residues into payload-sized noise)
    far = torch.full_like(pos, -50.0)
    maps, _ = ops.splat_fwd(payload, far, weight, hw[0], hw[1], taps, 1e-6)
    assert bool((maps == 0).all())
    try:
        splat_ops.set_impl("native")
        with torch.no_grad():
            via_ops = splat_ops.splat(payload, pos, weight, hw)
    finally:
        splat_ops.set_impl("reference")
    torch.testing.assert_close(via_ops[0], ref[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("shape", [(2, 9, 13), (4, 6, 21)])
def test_deform_attn_nhwc_matches_reference(shape):
    gen = torch.Generator().manual_seed(0)
    n, h, w = shape
    heads, groups, clip, channels = 4, 8, 2, 128
    q = torch.randn(n, h, w, channels, generator=gen)
    kv = torch.randn(n // clip, clip, h, w, 2 * channels, generator=gen)
    # offsets reaching past the border (zero padding) as well as inside
    offset = torch.randn(n, h, w, clip * groups * 9 * 2, generator=gen) * 4
    ref = ops.deform_attn_nhwc_reference(q, kv, offset, 3, 3, heads, groups, clip)
    out = ops.deform_attn_nhwc(q, kv, offset, 3, 3, heads, groups, clip)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("want_means", [False, True])
def test_deform_attn_flow_matches_reference(want_means):
    gen = torch.Generator().manual_seed(21)
    n, h, w, heads, groups, clip, channels = 2, 9, 13, 4, 8, 2, 128
    q = torch.randn(n, h, w, channels, generator=gen)
    kv = torch.randn(n // clip, clip, h, w, 2 * channels, generator=gen)
    t = torch.tanh(torch.randn(n, h, w, clip * groups * 9 * 2, generator=gen))
    flow = torch.randn(n, h, w, clip, 2, generator=gen) * 3
    args = (q, kv, t, flow, 10.0, 3, 3, heads, groups, clip, want_means)
    out, means = ops.deform_attn_flow_nhwc(*args)
    ref, ref_means = ops.deform_attn_flow_nhwc_reference(*args)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
    if want_means:
        torch.testing.assert_close(means, ref_means, rtol=1e-5, atol=1e-5)
    # keys and values as two tensors: the same samples
    keys, values = kv[..., :channels].contiguous(), kv[..., channels:].contiguous()
    out2, means2 = ops.deform_attn_flow_nhwc(q, keys, *args[2:], values)
    assert torch.equal(out2, out) and torch.equal(means2, means)


def test_gda_native_matches_reference():
    from obssplat.models.encoders.rvrt import model as rm

    torch.manual_seed(22)
    cfg = rm.RVRTConfig(dim=32, heads=2, gda_heads=4, gda_groups=8, align="warp")
    gda = rm.GuidedDeformAttn(cfg).eval()
    for p in gda.conv_offset[-1].parameters():
        p.data.normal_(0, 0.1)
    q, k, v = (torch.randn(1, 2, 6, 8, 32) for _ in range(3))
    warped = [torch.randn(1, 2, 6, 8, 32) for _ in range(2)]
    flows = [torch.randn(1, 2, 6, 8, 2) * 2 for _ in range(2)]
    with torch.no_grad():
        ref = gda(q, k, v, warped, flows, True)
        try:
            da.set_cpu_impl("native")
            out = gda(q, k, v, warped, flows, True)
        finally:
            da.set_cpu_impl("reference")
    for o, r in zip(out, ref, strict=True):
        torch.testing.assert_close(o, r, rtol=1e-4, atol=1e-4)
    # BF16 offset convs: LeakyReLUs and tanh fused into their stores on the native path
    modules.use_bf16_convs(gda.conv_offset)
    with torch.no_grad():
        ref = gda(q, k, v, warped, flows, True)
        try:
            da.set_cpu_impl("native")
            assert gda._offset_tanh([torch.randn(2, 32 * 3, 6, 8), torch.randn(2, 4, 6, 8)]) is not None
            out = gda(q, k, v, warped, flows, True)
        finally:
            da.set_cpu_impl("reference")
    for o, r in zip(out, ref, strict=True):
        torch.testing.assert_close(o, r, rtol=1e-4, atol=1e-4)


def test_deform_attn_dispatch_native():
    gen = torch.Generator().manual_seed(1)
    n, h, w, c, heads, groups, clip = 2, 7, 11, 64, 2, 4, 2
    q = torch.randn(n, 1, c, h, w, generator=gen)
    kv = torch.randn(n // clip, clip, 2 * c, h, w, generator=gen)
    offset = torch.randn(n, clip * groups * 9 * 2, h, w, generator=gen)
    ref = da.deform_attn_reference(q, kv, offset, (3, 3), heads, groups, clip)
    try:
        da.set_cpu_impl("native")
        with torch.no_grad():
            out = da.deform_attn(q, kv, offset, (3, 3), heads, groups, clip)
    finally:
        da.set_cpu_impl("reference")
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_gelu_tanh_matches_reference():
    gen = torch.Generator().manual_seed(2)
    x = torch.cat([torch.randn(10007, generator=gen) * 4, torch.tensor([-200.0, -30.0, 0.0, 30.0, 200.0])])
    torch.testing.assert_close(ops.gelu_tanh(x), ops.gelu_tanh_reference(x), rtol=1e-5, atol=1e-6)


def test_native_gelu_module():
    model = nn.Sequential(nn.Linear(8, 16), nn.GELU(approximate="tanh"), nn.GELU())
    x = torch.randn(5, 8)
    with torch.no_grad():
        ref = model(x)
        modules.use_native_modules(model)
        out = model(x)
    assert type(model[1]) is modules.NativeGELU and type(model[2]) is nn.GELU
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(F.gelu(x, approximate="tanh"), model[1](x), rtol=1e-5, atol=1e-6)
