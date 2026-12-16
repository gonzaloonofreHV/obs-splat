# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext

pytestmark = pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")


@pytest.mark.parametrize("dim", [16, 32, 64])
@pytest.mark.parametrize("guided", [False, True])
def test_x86_deform(dim, guided):
    gen = torch.Generator().manual_seed(141)
    n, clip, h, w, heads = 4, 2, 7, 11, 4
    c, groups = dim * heads, 2 * heads
    q = torch.randn(n, h, w, c, generator=gen)
    kv = torch.randn(n // clip, clip, h, w, 2 * c, generator=gen)
    offsets = torch.randn(n, h, w, clip * groups * 18, generator=gen)
    if not guided:
        args = (q, kv, offsets, 3, 3, heads, groups, clip)
        expected = ops.deform_attn_nhwc_reference(*args)
        torch.testing.assert_close(ops.deform_attn_nhwc(*args), expected, atol=1e-5, rtol=1e-5)
        return
    k, v = kv.bfloat16().chunk(2, -1)
    flow = torch.randn(n, h, w, clip, 2, generator=gen) * 3
    args = (q.bfloat16(), k, offsets.tanh(), flow, 2.5, 3, 3, heads, groups, clip)
    out, means = ops.deform_attn_flow_nhwc(*args, True, v)
    ref, ref_means = ops.deform_attn_flow_nhwc_reference(*args, True, v)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(means, ref_means, atol=1e-5, rtol=1e-5)
    rounded, empty = ops.deform_attn_flow_nhwc(*args, False, v, True)
    assert empty.numel() == 0 and torch.equal(rounded, out.bfloat16())
