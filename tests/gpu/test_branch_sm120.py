# SPDX-License-Identifier: Apache-2.0
"""Check sm_120 branch-plane addressing and BF16 convolution against PyTorch."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires sm_120"
)


@pytest.mark.parametrize("count,flips", [(1, 0), (2, -6), (4, 5), (5, 5)])
@torch.inference_mode()
def test_plane_routes(count, flips):
    from obssplat.models.encoders.rvrt.branch_hopper import convolve, planes_reference

    use_ieee_fp32()
    torch.manual_seed(7)
    planes = torch.randn(count, 4, 13, 21, 128, device="cuda", dtype=torch.bfloat16)
    # Route one tap per output through all input planes and both directions.
    # Use a non-contiguous weight slice as in the propagation backbone.
    weight = torch.zeros(128, 128 * (count + 1), 3, 3, device="cuda")
    channels = torch.arange(128, device="cuda")
    weight[channels, (channels % count) * 128 + (17 * channels) % 128, channels % 3, channels // 3 % 3] = 1
    args = planes, weight[:, : count * 128], None, 2, flips
    actual = torch.compile(convolve, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(actual, planes_reference(*args), rtol=0, atol=0)


@torch.inference_mode()
def test_biased_plane_sum():
    from obssplat.models.encoders.rvrt.branch_hopper import convolve, planes_reference

    use_ieee_fp32()
    torch.manual_seed(32)
    x = torch.randn(3, 6, 9, 17, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, 384, 3, 3, device="cuda") * 0.01
    b = torch.randn(128, device="cuda") * 0.1
    args = x, w, b, 2, -6
    ref = planes_reference(*args)
    out = convolve(*args)
    err = (out.float() - ref.float()).abs()
    assert err.mean() < 1e-5 and err.max() < 0.032


@torch.inference_mode()
def test_plane_bank_reconstruction(monkeypatch):
    from obssplat.models.encoders.iart_triton import iart_pair
    from obssplat.models.encoders.rvrt import model as rvrt

    use_ieee_fp32()
    monkeypatch.setattr(rvrt, "_batched_inputs", True)
    monkeypatch.setattr(rvrt, "_iart_pair", iart_pair)
    cfg = replace(rvrt.RVRT128_IART, num_blocks=(1, 1, 1), depths=(1, 1, 1))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.autocast("cuda", torch.bfloat16):
        torch.manual_seed(37)
        encoder = rvrt.RVRT(cfg).cuda().to(memory_format=torch.channels_last).eval()
        x = torch.randn(2, 4, 9, 11, 3, device="cuda")
        flows = [torch.randn(2, 3, 9, 11, 2, device="cuda") for _ in range(2)]
        assert rvrt._use_planes(x, cfg)
        actual = encoder(x, *flows)
        partial = encoder(x, *flows, frames=(1, 3))
        # Compare both batch items with ordinary chronological feature lists.
        monkeypatch.setattr(rvrt, "_use_planes", lambda x, cfg: False)
        expected = encoder(x, *flows)
        err = (actual.float() - expected.float()).abs()
        assert err.mean() < 0.005 and err.max() < 0.06
        torch.testing.assert_close(partial, encoder(x, *flows, frames=(1, 3)), rtol=0, atol=0)
