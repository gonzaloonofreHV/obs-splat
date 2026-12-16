from __future__ import annotations

import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.rvrt import model as rvrt_model


def test_conv2d_bf16_multi_bf16_parts():
    """BF16 sources: the values of their exact FP32 conversion."""
    gen = torch.Generator().manual_seed(171)
    a = torch.randn(2, 8, 7, 11, generator=gen)
    b = torch.randn(2, 7, 11, 12, generator=gen).bfloat16().permute(0, 3, 1, 2)  # channels-last BF16
    w = torch.randn(16, 20, 3, 3, generator=gen) * 0.2
    packed, bias = ops.pack_conv_bf16(w), torch.randn(16, generator=gen)
    out = ops.conv2d_bf16_multi([a, b], packed, bias, 3, 3, 16, act=ops.ACT_LEAKY_RELU)
    assert torch.equal(
        out, ops.conv2d_bf16_multi([a, b.float()], packed, bias, 3, 3, 16, act=ops.ACT_LEAKY_RELU)
    )
    pad = ops.conv2d_bf16_multi_to_padded([b], ops.pack_conv_bf16(w[:, :12]), bias, 3, 3, 16)
    assert torch.equal(
        pad, ops.conv2d_bf16_multi_to_padded([b.float()], ops.pack_conv_bf16(w[:, :12]), bias, 3, 3, 16)
    )


def test_implicit_warp_attn_bf16_output():
    gen = torch.Generator().manual_seed(172)
    n, h, w, c, heads = 2, 5, 6, 32, 4
    query = torch.randn(n * h * w, c, generator=gen)
    ky, vy = torch.randn(n * h * w, c, generator=gen), torch.randn(n * h * w, c, generator=gen)
    kc, vc = torch.randn(4, c, generator=gen), torch.randn(4, c, generator=gen)
    flow = torch.randn(n, h, w, 2, generator=gen) * 2
    offsets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    out = ops.implicit_warp_attn(query, ky, vy, kc, vc, flow, offsets, heads, True)
    ref = ops.implicit_warp_attn(query, ky, vy, kc, vc, flow, offsets, heads)
    assert out.dtype == torch.bfloat16 and torch.equal(out, ref.to(torch.bfloat16))


def test_raft_chain_matches_unchained():
    gen = torch.Generator().manual_seed(173)
    c1, c2 = torch.nn.Conv2d(12, 16, 1), torch.nn.Conv2d(16, 8, 3, padding=1)
    modules.use_bf16_convs(c1)
    modules.use_bf16_convs(c2)
    x = torch.randn(2, 12, 6, 9, generator=gen)
    with torch.no_grad():
        chained = modules._chain_3x3(c1, c2, x)
        plain = c2.fused(c1.fused(x, relu=True), relu=True)
    assert torch.equal(chained, plain)


def test_gda_bf16_warped_flag_default_off():
    cfg = rvrt_model.RVRTConfig(dim=32, heads=2, gda_heads=4, gda_groups=8, align="iart", iart_heads=2)
    assert not rvrt_model.GuidedDeformAttn(cfg).native_bf16_warped
