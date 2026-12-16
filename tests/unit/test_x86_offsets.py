# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize(
    "widths,oc,act", [([128, 128, 128, 2, 2], 64, ops.ACT_LEAKY_RELU), ([64], 576, ops.ACT_TANH)]
)
def test_x86_offset_pointwise(widths, oc, act):
    gen = torch.Generator().manual_seed(127)
    parts = [torch.randn(2, c, 7, 11, generator=gen) for c in widths]
    if len(parts) > 1:
        parts[1] = parts[1].bfloat16()
        parts[2] = parts[2].bfloat16()
    weight = torch.randn(oc, sum(widths), 1, 1, generator=gen) / sum(widths) ** 0.5
    bias = torch.randn(oc, generator=gen)
    y = ops.conv2d_bf16_multi(parts, ops.pack_conv_bf16(weight), bias, 1, 1, oc, act=act)
    ref = ops.conv2d_bf16_multi_reference(parts, weight, bias, act=act)
    assert y.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
