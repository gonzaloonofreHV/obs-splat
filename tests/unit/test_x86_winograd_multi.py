# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("widths", [(128,), (32, 64, 16), (128,) * 5])
def test_x86_branch_conv(widths):
    rng = torch.Generator().manual_seed(145)
    parts = [torch.randn(2, 13, 15, c, generator=rng).permute(0, 3, 1, 2) for c in widths]
    parts[0] = parts[0].contiguous()
    weight = torch.randn(128, sum(widths), 3, 3, generator=rng) / (9 * sum(widths)) ** 0.5
    packed = ops.pack_winograd_bf16(weight)
    bias = torch.randn(128, generator=rng) if len(parts) > 1 else None
    skip = torch.randn(2, 128, 13, 15, generator=rng) if bias is None else None
    y = ops.winograd_conv3x3_multi(parts, packed, bias, 128, residual=skip)
    ref = ops.winograd_conv3x3_multi_reference(parts, weight, bias, residual=skip)
    assert y.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
