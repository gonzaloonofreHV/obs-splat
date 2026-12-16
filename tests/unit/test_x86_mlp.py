# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("m,k,h,n,norm", [(75, 128, 256, 128, False), (32, 64, 32, 96, True)])
def test_x86_mlp(m, k, h, n, norm):
    gen = torch.Generator().manual_seed(72)
    x = torch.randn(m, k, generator=gen)
    w1 = torch.randn(h, k, generator=gen) / k**0.5
    w2 = torch.randn(n, h, generator=gen) / h**0.5
    b1 = torch.randn(h, generator=gen) * 0.1
    b2 = torch.randn(n, generator=gen) * 0.1
    ln = (torch.ones(k), torch.zeros(k)) if norm else (None, None)
    skip = x if k == n else None
    packed1, packed2 = ops.pack_linear_bf16(w1), ops.pack_linear_bf16(w2)
    result = ops.mlp_bf16(x, *ln, 1e-5, packed1, b1, h, packed2, b2, n, skip)
    ref = ops.mlp_bf16_reference(x, *ln, 1e-5, w1, b1, w2, b2, skip)
    # FP32 summation order and GELU rounding can change a BF16 midpoint.
    torch.testing.assert_close(result, ref, atol=3e-3, rtol=3e-3)
