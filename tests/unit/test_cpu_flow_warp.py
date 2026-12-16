from __future__ import annotations

import pytest
import torch

from obssplat.cpu import ops
from obssplat.models.encoders.rvrt import layers


@pytest.mark.parametrize("channels", [2, 5])
def test_flow_warp_nhwc_matches_reference(channels):
    gen = torch.Generator().manual_seed(103)
    x = torch.randn(2, 11, 17, channels, generator=gen)
    flow = torch.randn(2, 11, 17, 2, generator=gen) * 4  # some samples leave the frame (zero padding)
    flow[0, 0, 0] = torch.tensor([3.0, 2.0])  # integer positions
    out = ops.flow_warp_nhwc(x, flow)
    torch.testing.assert_close(out, ops.flow_warp_nhwc_reference(x, flow), rtol=1e-5, atol=1e-5)


def test_flow_warp_native_switch(monkeypatch):
    gen = torch.Generator().manual_seed(104)
    x = torch.randn(1, 9, 12, 2, generator=gen)
    flow = torch.randn(1, 9, 12, 2, generator=gen) * 2
    with torch.no_grad():
        monkeypatch.setattr(layers, "_native_flow_warp", False)
        ref = layers.flow_warp(x, flow)
        monkeypatch.setattr(layers, "_native_flow_warp", True)
        out = layers.flow_warp(x, flow)
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
