from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from obssplat.cpu import modules, ops
from obssplat.models.decoders.s2d import S2DDecoder


@pytest.mark.parametrize(("c", "h", "w"), [(16, 7, 9), (32, 12, 20), (8, 4, 4)])
def test_winograd_conv3x3_matches_reference(c, h, w):
    gen = torch.Generator().manual_seed(181)
    x = torch.randn(2, h, w, c, generator=gen).permute(
        0, 3, 1, 2
    )  # channels-last, as the decoder's activations
    wt = torch.randn(c, c, 3, 3, generator=gen) / (9 * c) ** 0.5
    b, scale, shift = (
        torch.randn(c, generator=gen),
        torch.randn(2, c, generator=gen),
        torch.randn(2, c, generator=gen),
    )
    res = torch.randn(2, c, h, w, generator=gen)
    packed = ops.pack_winograd_bf16(wt)
    for kw in ({}, {"scale": scale, "shift": shift, "act": ops.ACT_RELU}, {"residual": res}):
        out = ops.winograd_conv3x3(x, packed, b, c, **kw)
        torch.testing.assert_close(out, ops.winograd_conv3x3_reference(x, wt, b, **kw), rtol=1e-5, atol=1e-5)
    # the same function as the convolution, to BF16-operand accuracy
    torch.testing.assert_close(
        ops.winograd_conv3x3(x, packed, b, c), F.conv2d(x, wt, b, padding=1), rtol=0.05, atol=0.05
    )


def test_winograd_decoder_matches_direct():
    torch.manual_seed(182)
    dec = S2DDecoder(in_ch=32, width=32, blocks=2, scale=2, cond=16).eval()
    for p in dec.parameters():
        torch.nn.init.normal_(p, 0, 0.1)
    tokens, tau = torch.randn(2, 32, 6, 10), torch.rand(2)
    with torch.no_grad():
        modules.use_bf16_convs(dec)
        direct = dec(tokens, tau)
        modules.use_winograd_decoder(dec)
        assert dec.blocks[0].conv1._wino_weight is not None
        wino = dec(tokens, tau)
    # BF16-operand accuracy relative to the output scale (both paths round their operands to BF16)
    assert (wino - direct).abs().max() <= 0.02 * direct.abs().max()
