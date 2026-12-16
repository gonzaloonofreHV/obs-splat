# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.fusion import LOG_COVERAGE_RANGE, SetFusion
from obssplat.models.motion.bspline import ResidualBSpline
from obssplat.models.splat.reference import gaussian_taps


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("strided", [False, True])
@torch.no_grad()
def test_source_fusion(strided):
    rng = torch.Generator().manual_seed(561)
    n, h, w, k, v = 5, 9, 35, 16, 4
    payload = torch.randn(n, 19, h, w, generator=rng)
    maps = []
    for _ in range(2):
        flow = torch.randn(n, 2, h, w, generator=rng) * 2
        coeff = torch.randn(n, h, w, 2, k, generator=rng).permute(0, 3, 1, 2, 4)
        logits = torch.randn(n, h, w, v + 1, generator=rng)
        vis, z = logits[..., :v], logits[..., v]
        consistency = torch.rand(n, h, w, generator=rng)
        err = torch.rand(n, 1, h, w, generator=rng)
        for tensor in (flow, coeff, vis, z, consistency, err):
            maps.append(tensor if strided else tensor.contiguous())
    ids = torch.tensor([[0, 1], [0, 1], [3, 4], [4, 4]])
    dt = torch.tensor([[0.0, 1.0], [0.375, 0.625], [1.0, 0.0], [0.0, 1.0]])
    valid = torch.ones_like(dt)
    valid[-1, 1] = 0
    basis = ResidualBSpline(k).basis(dt.flatten()).reshape(4, 2, k)
    vb = ResidualBSpline(v).rho_basis(dt.flatten()).reshape(4, 2, v)
    args = payload, maps, ids, dt, valid, basis, vb, 8.0, gaussian_taps(), 1e-6
    torch.manual_seed(245)
    model = SetFusion(20, 64, rgb_slice=slice(16, 19))
    params = [
        p for layer in (model.embed[0], model.embed[2], model.logits) for p in (layer.weight, layer.bias)
    ]
    weights = ops.pack_set_fusion(*params)
    packed = [weights[key] for key in ("w0", "b0", "w1", "b1", "wl", "bl")]
    result = ops.source_fusion(*args, packed, 16, *LOG_COVERAGE_RANGE)
    expected = ops.source_fusion_reference(*args, params, 16, *LOG_COVERAGE_RANGE)
    assert result[0].is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
