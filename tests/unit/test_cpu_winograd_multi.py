from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv


@pytest.mark.parametrize(
    ("channels", "h", "w"),
    [
        ((16, 16, 8), 7, 9),
        ((32,), 12, 131),  # one part: two chunks of register tiles
        ((8, 12, 4), 5, 26),
    ],
)
def test_winograd_conv3x3_multi_matches_reference(channels, h, w):
    gen = torch.Generator().manual_seed(185)
    c, cout = sum(channels), 16
    # channels-last parts as the encoder's (views of [N, H, W, C_i] memory), one of them a channel slice
    whole = torch.randn(2, h, w, c + 4, generator=gen)
    xs, c0 = [], 0
    for ci in channels:
        xs.append(whole[..., c0 : c0 + ci].permute(0, 3, 1, 2))
        c0 += ci
    wt = torch.randn(cout, c, 3, 3, generator=gen) / (9 * c) ** 0.5
    b = torch.randn(cout, generator=gen)
    res = torch.randn(2, cout, h, w, generator=gen)
    packed = ops.pack_winograd_bf16(wt)
    for kw in ({}, {"residual": res}):
        out = ops.winograd_conv3x3_multi(xs, packed, b, cout, **kw)
        torch.testing.assert_close(
            out, ops.winograd_conv3x3_multi_reference(xs, wt, b, **kw), rtol=1e-5, atol=1e-5
        )
        # the same values as the single-input op on the materialised concatenation
        assert torch.equal(out, ops.winograd_conv3x3(torch.cat(xs, 1), packed, b, cout, **kw))
    # NCHW parts (the gathered-patch path)
    xs_nchw = [x.contiguous() for x in xs]
    assert torch.equal(
        ops.winograd_conv3x3_multi(xs_nchw, packed, b, cout), ops.winograd_conv3x3_multi(xs, packed, b, cout)
    )


def test_conv_in_winograd_matches_direct():
    torch.manual_seed(186)
    stage = RSTBWithInputConv(48, 16, 1, 1, 2, (1, 4, 4)).eval()
    parts = [torch.randn(1, 2, 6, 10, 16), torch.randn(1, 2, 6, 10, 16), torch.randn(1, 2, 6, 10, 16)]
    res = torch.randn(1, 2, 6, 10, 16)
    with torch.no_grad():
        modules.use_bf16_conv_in(stage, 16)
        direct = stage.conv_in(parts, residual=res)
        direct_split = stage.conv_in(parts[2], 32, 16, bias=False, residual=res)
        modules.use_winograd_conv_in(stage)
        assert stage.wino_conv_in is not None
        wino = stage.conv_in(parts, residual=res)
        wino_split = stage.conv_in(parts[2], 32, 16, bias=False, residual=res)
    # BF16-operand accuracy relative to the output scale (both paths round their operands to BF16)
    for a, b in ((wino, direct), (wino_split, direct_split)):
        assert a.shape == b.shape
        assert (a - b).abs().max() <= 0.03 * b.abs().max()
