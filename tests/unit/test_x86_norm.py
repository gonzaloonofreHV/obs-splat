# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("channels", [12, 64, 128])
@pytest.mark.parametrize("residual", [False, True])
def test_x86_layer_norm(channels, residual):
    rng = torch.Generator().manual_seed(219)
    x = torch.randn(2, 7, 13, channels, 2, generator=rng)[..., 0]
    x[0, 0, 0].fill_(0.5)
    w, b = torch.randn(2, channels, generator=rng)
    skip = torch.randn(x.shape, generator=rng) if residual else None
    args = x, w, b, 1e-5, skip
    result = ops.layer_norm_f32(*args)
    assert result.is_contiguous()
    torch.testing.assert_close(result, ops.layer_norm_f32_reference(*args), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("residual", [False, True])
def test_x86_rstb_output(residual):
    rng = torch.Generator().manual_seed(331)
    x, skip, post = torch.randn(3, 79, 128, generator=rng)
    weight = torch.randn(128, 128, generator=rng) * 0.1
    proj_bias, w, b = torch.randn(3, 128, generator=rng)
    tail = proj_bias, skip, w, b, 1e-5, post if residual else None
    ref = ops.rstb_output_reference(x, weight, *tail)
    out = ops.rstb_output(x, ops.pack_linear_bf16(weight), *tail)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
