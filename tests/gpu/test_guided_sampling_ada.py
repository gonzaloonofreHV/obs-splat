# SPDX-License-Identifier: Apache-2.0
"""Check Ada's projected flow sampling and head-local IART routing."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("mean", [True, False])
@torch.inference_mode()
def test_ada_spatial_sample(mean: bool) -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.rvrt.guided_sample import (
        _spatial_sample,
        guided_positions_reference,
        guided_sample_reference,
    )

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(73)
        shape = (2, 2, 11, 21)
        hidden = torch.randn(*shape, 64, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(576, 64, 1, 1, device="cuda") * 0.025
        bias = torch.randn(576, device="cuda") * 0.1
        flows = [torch.randn(*shape, 2, device="cuda") * 3 for _ in range(2)]
        args = hidden, weight, bias, *flows, 3.7, mean
        q = torch.randn(*shape, 256, device="cuda", dtype=hidden.dtype)
        k, v = [
            F.pad(torch.randn(2, 2, 8, 11, 21, 32, device="cuda", dtype=q.dtype), (0, 0, 1, 2, 1, 2))
            for _ in range(2)
        ]
        actual, a, b = _spatial_sample(q, k, v, *args)
        pos, first, second = guided_positions_reference(*args)
        torch.testing.assert_close((a, b), (first, second), rtol=1e-6, atol=2e-6)
        expected = guided_sample_reference(q, k, v, pos)
        torch.testing.assert_close(actual, expected, rtol=0.008, atol=5e-6)


@torch.inference_mode()
def test_ada_head_local_pair() -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.iart_triton import iart_pair
    from obssplat.models.encoders.rvrt.model import RVRT128_IART, GuidedDeformAttn

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(36)
        layer = GuidedDeformAttn(RVRT128_IART).cuda().eval()
        m = layer.implicit
        shape = (1, 2, 129, 161)
        x, y = [torch.randn(*shape, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        flows = [torch.randn(*shape, 2, device="cuda") * 1.5 for _ in range(2)]
        args = (
            y,
            x,
            *flows,
            m.patch_encoding,
            m.q.weight,
            m.q.bias,
            m.k.weight,
            m.k.bias,
            m.v.weight,
            m.v.bias,
            m.heads,
        )
        with torch.autocast("cuda", torch.bfloat16):
            actual = torch.compile(iart_pair, backend="eager", fullgraph=True)(*args, aligned=True)
            expected = layer.offset_inputs_reference(y, x, *flows).bfloat16()
        err = (actual.float() - expected.float()).abs()
        assert err.max() < 0.02 and err.mean() < 0.0001
