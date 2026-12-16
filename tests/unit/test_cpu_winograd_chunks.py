from __future__ import annotations

import pytest
import torch

from obssplat.cpu import ops


@pytest.mark.parametrize(
    ("c", "h", "w", "channels_last"),
    [
        (
            16,
            5,
            131,
            True,
        ),  # 66 tiles per row: two chunks of three 12-row register tiles, the last one partial
        (8, 3, 241, True),  # 121 tiles: three chunks, an odd last chunk (25 tiles)
        (16, 6, 27, False),  # NCHW input (the gathered patch path), odd width
        (24, 2, 2, True),  # a single tile
    ],
)
def test_winograd_conv3x3_chunks_match_reference(c, h, w, channels_last):
    gen = torch.Generator().manual_seed(183)
    x = torch.randn(2, c, h, w, generator=gen)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    wt = torch.randn(c, c, 3, 3, generator=gen) / (9 * c) ** 0.5
    b, scale, shift = (
        torch.randn(c, generator=gen),
        torch.randn(2, c, generator=gen),
        torch.randn(2, c, generator=gen),
    )
    res = torch.randn(2, c, h, w, generator=gen)
    packed = ops.pack_winograd_bf16(wt)
    for kw in (
        {},
        {"scale": scale, "shift": shift, "act": ops.ACT_RELU},
        {"residual": res, "act": ops.ACT_LEAKY_RELU},
    ):
        out = ops.winograd_conv3x3(x, packed, b, c, **kw)
        torch.testing.assert_close(out, ops.winograd_conv3x3_reference(x, wt, b, **kw), rtol=1e-5, atol=1e-5)


def test_winograd_conv3x3_is_deterministic():
    """Repeated calls on the same input give the same bits (decoder-like shape, many threads)."""
    gen = torch.Generator().manual_seed(184)
    c = 64
    x = torch.randn(4, c, 24, 40, generator=gen).contiguous(memory_format=torch.channels_last)
    packed = ops.pack_winograd_bf16(torch.randn(c, c, 3, 3, generator=gen) / (9 * c) ** 0.5)
    b, scale, shift = (
        torch.randn(c, generator=gen),
        torch.rand(4, c, generator=gen),
        torch.randn(4, c, generator=gen),
    )
    first = ops.winograd_conv3x3(x, packed, b, c, scale, shift, None, ops.ACT_RELU)
    for _ in range(50):
        assert torch.equal(ops.winograd_conv3x3(x, packed, b, c, scale, shift, None, ops.ACT_RELU), first)
