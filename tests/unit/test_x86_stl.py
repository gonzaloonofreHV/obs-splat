# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math

import pytest
import torch

import obssplat.cpu.modules as cpu_modules
import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.encoders.rvrt import layers


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("depth,shifted", [(1, False), (1, True), (2, False), (2, True)])
@torch.no_grad()
def test_x86_swin(depth, shifted):
    torch.manual_seed(420)
    shape = (2, 3, 11, 13, 128)
    window = (depth, 8, 8)
    shift = tuple(w // 2 for w in window) if shifted else (0, 0, 0)
    layer = layers.STL(128, 4, window, shift).eval()
    a, m = layer.attn, layer.mlp
    a.relative_position_bias_table.normal_()
    cpu_modules.use_x86_stl(layer)
    n = math.prod(window)
    x = torch.randn(*shape, 2)[..., 0]
    padded = tuple(-(-s // w) * w for s, w in zip(shape[1:4], window, strict=True))
    mask = layers._shift_regions(*padded, window, shift, x.device) if shifted else None
    result = layer._fused_native(x, mask)
    assert result is not None
    reference = ops.stl_fused_reference(
        x, layer.norm1.weight, layer.norm1.bias, layer.norm1.eps, a.qkv.weight, a.qkv.bias,
        a.bias(n).unsqueeze(0), 4, list(window), list(shift), a.proj.weight, a.proj.bias,
        layer.norm2.weight, layer.norm2.bias, layer.norm2.eps, m.fc1.weight, m.fc1.bias,
        m.fc2.weight, m.fc2.bias, mask.masks.reshape(8, n, n) if shifted else None,
    )  # fmt: skip
    torch.testing.assert_close(result, reference, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("rows", [64, 77])
@torch.no_grad()
def test_x86_swin_projection(rows):
    torch.manual_seed(71)
    x = torch.randn(rows, 128)
    w = torch.randn(128, 128) * 0.1
    b = torch.randn(128)
    skip = torch.randn(128, rows).t()
    packed = ops.pack_linear_bf16(w)
    y = ops.linear_bf16(x, packed, b, 128, residual=skip)
    ref = ops.linear_bf16_reference(x, w, b, residual=skip)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
