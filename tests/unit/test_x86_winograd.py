# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("ic,oc,h,w", [(32, 32, 1, 3), (64, 96, 30, 14), (192, 192, 17, 23)])
def test_x86_winograd(ic, oc, h, w):
    gen = torch.Generator().manual_seed(147)
    x = torch.randn(2, ic, h, w, generator=gen)
    weight = torch.randn(oc, ic, 3, 3, generator=gen) / (9 * ic) ** 0.5
    packed = ops.pack_winograd_bf16(weight)
    bias = torch.randn(oc, generator=gen)
    scale, shift = torch.randn(2, 2 * oc, generator=gen).chunk(2, dim=1)
    residual = torch.randn(2, oc, h, w, generator=gen)
    for options in (
        {"scale": scale, "shift": shift, "act": ops.ACT_RELU},
        {"residual": residual},
        {"act": ops.ACT_LEAKY_RELU},
    ):
        y = ops.winograd_conv3x3(x, packed, bias, oc, **options)
        ref = ops.winograd_conv3x3_reference(x, weight, bias, **options)
        assert y.is_contiguous(memory_format=torch.channels_last)
        torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
