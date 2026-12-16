from __future__ import annotations

import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.rvrt import model as rvrt_model


def _packed(cout, cin, k, gen):
    w = torch.randn(cout, cin, k, k, generator=gen) * 0.2
    return w, ops.pack_conv_bf16(w), torch.randn(cout, generator=gen)


def test_padded_chain_ops_match_unchained():
    """Each padded output holds exactly the BF16 padded layout of the unchained convolution's FP32 output."""
    gen = torch.Generator().manual_seed(161)
    xs = [torch.randn(2, 8, 9, 13, generator=gen), torch.randn(2, 4, 9, 13, generator=gen)]
    w0, p0, b0 = _packed(16, 12, 1, gen)
    w1, p1, b1 = _packed(16, 16, 3, gen)
    xp = ops.conv2d_bf16_multi_to_padded(xs, p0, b0, 1, 1, 16, ops.ACT_LEAKY_RELU)
    x = ops.conv2d_bf16_multi(xs, p0, b0, 1, 1, 16, act=ops.ACT_LEAKY_RELU)
    assert torch.equal(xp, ops.pad_to_pairs_reference(x))
    yp = ops.conv2d_bf16_padded_to_padded(xp, 13, p1, b1, 16, ops.ACT_LEAKY_RELU)
    y = ops.conv2d_bf16(x, p1, b1, 3, 3, 16, act=ops.ACT_LEAKY_RELU)
    assert torch.equal(yp, ops.pad_to_pairs_reference(y))
    torch.testing.assert_close(
        yp.float(),
        ops.conv2d_bf16_padded_to_padded_reference(xp, 13, w1, b1, ops.ACT_LEAKY_RELU).float(),
        rtol=2e-2,
        atol=2e-2,
    )
    torch.testing.assert_close(
        xp.float(),
        ops.conv2d_bf16_multi_to_padded_reference(xs, w0, b0, ops.ACT_LEAKY_RELU).float(),
        rtol=2e-2,
        atol=2e-2,
    )


def test_offset_chain_matches_layer_by_layer():
    torch.manual_seed(162)
    cfg = rvrt_model.RVRTConfig(dim=32, heads=2, gda_heads=4, gda_groups=8, align="iart", iart_heads=2)
    gda = rvrt_model.GuidedDeformAttn(cfg).eval()
    for conv in gda.conv_offset:
        if isinstance(conv, torch.nn.Conv2d):
            torch.nn.init.normal_(conv.weight, 0, 0.1)
    modules.use_bf16_convs(gda.conv_offset)
    gen = torch.Generator().manual_seed(163)
    parts = [torch.randn(2, c, 10, 12, generator=gen) for c in (32, 32, 32, 2, 2)]
    with torch.no_grad():
        chained = gda._offset_tanh(parts)
        convs = list(gda.conv_offset)[0::2]
        x = ops.conv2d_bf16_multi(
            parts, convs[0]._bf16_weight, convs[0].bias, 1, 1, convs[0].out_channels, act=ops.ACT_LEAKY_RELU
        )
        for i, conv in enumerate(convs[1:], 1):
            x = conv.fused(x, act=ops.ACT_TANH if i == len(convs) - 1 else ops.ACT_LEAKY_RELU)
    assert torch.equal(chained, x)
