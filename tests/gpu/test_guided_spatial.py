# SPDX-License-Identifier: Apache-2.0
"""Check the internal spatial position layout and the sm_120 guided sampler."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from obssplat.utils.precision import use_ieee_fp32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires sm_120"
)


@pytest.mark.parametrize("mean", [True, False])
@pytest.mark.parametrize("h,w", [(8, 32), (11, 21), (3, 7), (49, 83)])
@torch.inference_mode()
def test_spatial_sampling(mean, h, w):
    from obssplat.models.encoders.rvrt.guided_sample import (
        _position_inputs,
        _spatial_sample,
        _spatial_workspace,
        _write_positions,
        guided_positions,
        guided_sample,
        guided_sample_reference,
    )

    use_ieee_fp32()
    torch.manual_seed(128)
    shape = (2, 2, h, w)
    hidden = torch.randn(*shape, 64, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(576, 64, 1, 1, device="cuda") * 0.025
    bias = torch.randn(576, device="cuda") * 0.1
    flows = [torch.randn(*shape, 2, device="cuda") * 2 for _ in range(2)]
    args = hidden, weight, bias, *flows, 3.7, mean
    flat, f1, f2 = guided_positions(*args)
    nh, nw = (h + 3) // 4, (w + 15) // 16
    tiled = _spatial_workspace(hidden, nh * nw)
    inputs, m1, m2 = _position_inputs(hidden, weight.bfloat16(), bias, *flows, mean)
    _write_positions(inputs, tiled, m1, m2, 3.7, mean, 16, 0, nh * nw)

    # Decode both layouts independently, including the right and bottom tiles.
    dense = tiled.view(2, 2, 288, nh, nw, 2, 4, 16).permute(0, 1, 3, 6, 4, 7, 2, 5)
    dense = dense.reshape(2, 2, nh * 4, nw * 16, 576)[:, :, :h, :w]
    ref = flat.view(2, 2, -1, 576, 64).transpose(3, 4).flatten(2, 3)[:, :, : h * w]
    torch.testing.assert_close(dense.flatten(2, 3), ref, rtol=0, atol=0)

    q = torch.randn(*shape, 256, device="cuda", dtype=torch.bfloat16)
    k, v = [
        F.pad(torch.randn(2, 2, 8, h, w, 32, device="cuda", dtype=q.dtype), (0, 0, 1, 2, 1, 2))
        for _ in range(2)
    ]
    # The largest grid spans several launches, including a short final band.
    out, t1, t2 = _spatial_sample(q, k, v, *args)
    torch.testing.assert_close((t1, t2), (f1, f2), atol=0, rtol=0)
    torch.testing.assert_close(out, guided_sample(q, k, v, flat), atol=0, rtol=0)
    if h * w <= 1024:
        torch.testing.assert_close(out, guided_sample_reference(q, k, v, flat), atol=5e-6, rtol=0.008)
