# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.encoders.iart_align import ImplicitWarp, sine_dim_t, sine_scale

pytestmark = pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")


def test_iart_query():
    rng = torch.Generator().manual_seed(123)
    flow = torch.randn(1, 7, 9, 2, generator=rng) * 3
    args = (flow, sine_dim_t(16), sine_scale(2))
    enc = ops.iart_frac_encoding(*args)
    torch.testing.assert_close(enc, ops.iart_frac_encoding_reference(*args), atol=2e-7, rtol=1e-6)
    weight = torch.randn(128, 160, generator=rng) / 12
    bias = torch.randn(128, generator=rng)
    x = torch.randn(63, 128, generator=rng)
    q = ops.linear_bf16_cat(x, enc.view(63, 32), ops.pack_linear_bf16(weight), bias, 128)
    ref = ops.linear_bf16_cat_reference(x, enc.view(63, 32), weight, bias)
    torch.testing.assert_close(q, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_iart_attn(dtype):
    rng = torch.Generator().manual_seed(132)
    flow = torch.randn(2, 11, 13, 2, generator=rng) * 5
    offsets = ImplicitWarp(128, 4).offsets
    q, k, v = torch.randn(3, 286, 128, generator=rng)
    kc, vc = torch.randn(2, 4, 128, generator=rng)
    args = (q, k.to(dtype), v.to(dtype), kc, vc, flow, offsets, 4)
    y = ops.implicit_warp_attn(*args)
    ref = ops.implicit_warp_attn_reference(*args)
    torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(ops.implicit_warp_attn(*args, True), y.bfloat16())
