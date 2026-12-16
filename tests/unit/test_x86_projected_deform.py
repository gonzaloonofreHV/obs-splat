# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("width,bf16,means", [(5, False, False), (32, True, False), (43, True, True)])
def test_projected_deform(width, bf16, means):
    rng = torch.Generator().manual_seed(498)
    # Cross both tile boundaries and exercise a partial final tile.
    n, h, heads, clip = 2, 11, 8, 2
    dtype = torch.bfloat16 if bf16 else torch.float32
    q, k, v = torch.randn(3, n, h, width, 256, generator=rng).to(dtype)
    k, v = k.unsqueeze(0), v.unsqueeze(0)
    features = torch.randn(n, h, width, 64, generator=rng)
    weight = torch.randn(576, 64, 1, 1, generator=rng) / 8
    bias = torch.randn(576, generator=rng)
    flow = torch.randn(n, h, width, clip, 2, generator=rng)
    packed = ops.pack_conv_bf16(weight)
    args = (q, k, v, features)
    tail = (bias, flow, 2.0, 3, 3, heads, clip, means)
    actual = ops.projected_deform_attn(*args, packed, *tail, False)
    ref = ops.projected_deform_attn_reference(*args, weight, *tail, False)
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
    # The new execution order must not change even BF16 rounding at handoff.
    t = ops.conv2d_bf16_multi([features.permute(0, 3, 1, 2)], packed, bias, 1, 1, 576, act=ops.ACT_TANH)
    separate = ops.deform_attn_flow_nhwc(
        q, k, t.permute(0, 2, 3, 1), flow, 2.0, 3, 3, heads, 2 * heads, clip, means, v, bf16
    )
    fused = ops.projected_deform_attn(*args, packed, *tail, bf16)
    torch.testing.assert_close(fused, separate, rtol=0, atol=0)
