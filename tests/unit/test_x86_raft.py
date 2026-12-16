# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext

pytestmark = pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")


@pytest.mark.parametrize("kh,kw", [(1, 5), (5, 1)])
@pytest.mark.parametrize("shape", [(13, 17), (2, 1)])
def test_separable_gru_projections(kh, kw, shape):
    rng = torch.Generator().manual_seed(150)
    x = torch.randn(2, 128, *shape, generator=rng)
    weight = torch.randn(256, 128, kh, kw, generator=rng) / 25
    bias = torch.randn(256, generator=rng)
    packed = ops.pack_conv_bf16(weight)
    ctx = ops.conv2d_bf16(x, packed, bias, kh, kw, 256)
    ref = ops.conv2d_bf16_reference(x, weight, bias)
    torch.testing.assert_close(ctx, ref, atol=1e-5, rtol=1e-5)
    parts = list(x.split([64, 62, 2], 1))
    y = ops.conv2d_bf16_multi(parts, packed, None, kh, kw, 256, residual=ctx)
    expected = ops.conv2d_bf16_multi_reference(parts, weight, None, residual=ctx)
    torch.testing.assert_close(y, expected, atol=1e-5, rtol=1e-5)


def test_gru_state():
    rng = torch.Generator().manual_seed(151)
    h, q = torch.randn(2, 3, 128, 7, 11, generator=rng)
    zr = torch.randn(3, 256, 7, 11, generator=rng)
    z, rh = ops.gru_gates(zr, h)
    torch.testing.assert_close((z, rh), ops.gru_gates_reference(zr, h), atol=1e-6, rtol=1e-6)
    updated = ops.gru_update(q, z, h)
    torch.testing.assert_close(updated, ops.gru_update_reference(q, z, h), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("radius", [1, 4])
def test_corr_lookup(radius):
    rng = torch.Generator().manual_seed(152)
    b, h, w = 2, 16, 28
    pyramid = [torch.randn(b * h * w, 1, h, w, generator=rng)]
    for _ in range(3):
        pyramid.append(torch.nn.functional.avg_pool2d(pyramid[-1], 2))
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    coords = torch.stack([x, y]) + torch.randn(b, 2, h, w, generator=rng) * 6
    out = ops.corr_lookup(pyramid, coords, radius)
    ref = ops.corr_lookup_reference(pyramid, coords, radius)
    assert out.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
