from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.iart_align import ImplicitWarp, sine_dim_t, sine_encoding, sine_scale


@pytest.mark.parametrize("feats", [16, 8])
def test_iart_frac_encoding_matches_reference(feats):
    gen = torch.Generator().manual_seed(91)
    flow = torch.randn(3, 9, 13, 2, generator=gen) * 7
    flow[0, 0, 0] = torch.tensor([-0.0, 3.0])  # integer positions: zero fractions
    dim_t, scale = sine_dim_t(feats), sine_scale(2)
    out = ops.iart_frac_encoding(flow, dim_t, scale)
    ref = ops.iart_frac_encoding_reference(flow, dim_t, scale)
    assert out.shape == (3, 9, 13, 2 * feats)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)


def test_iart_frac_encoding_matches_sine_encoding():
    """The reference is the module's own arithmetic: positions, fractions and sine_encoding."""
    gen = torch.Generator().manual_seed(92)
    flow = torch.randn(2, 5, 6, 2, generator=gen) * 3
    ys, xs = torch.meshgrid(torch.arange(5.0), torch.arange(6.0), indexing="ij")
    pos = torch.stack([ys + flow[..., 1], xs + flow[..., 0]], dim=-1)
    expected = sine_encoding(pos - pos.floor(), 16, 2)
    assert torch.equal(ops.iart_frac_encoding_reference(flow, sine_dim_t(16), sine_scale(2)), expected)
    torch.testing.assert_close(
        ops.iart_frac_encoding(flow, sine_dim_t(16), sine_scale(2)), expected, rtol=0, atol=1e-6
    )


def test_implicit_warp_native_encoding():
    torch.manual_seed(93)
    warp = ImplicitWarp(32, 4).eval()
    y, x = torch.randn(2, 7, 10, 32), torch.randn(2, 7, 10, 32)
    flow = torch.randn(2, 7, 10, 2) * 2
    with torch.no_grad():
        modules.use_bf16_linears(warp)
        modules.use_native_implicit_warp(warp)
        assert warp.native["dim_t"] is not None
        fused = warp(y, x, flow)
        warp.native["dim_t"] = None  # the encoding by sine_encoding
        composed = warp(y, x, flow)
        warp.native = None
        ref = warp(y, x, flow)
    torch.testing.assert_close(fused, composed, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(fused, ref, rtol=1e-4, atol=1e-4)
