# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.decoders.scale_head import ScaleHead


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("scale", [6, 8])
@torch.no_grad()
def test_x86_scale_head_mlp(scale):
    torch.manual_seed(183)
    head = ScaleHead(192)
    last = head.mlp[3]
    last.weight.normal_(0, 0.02)
    last.bias.normal_(0, 0.01)
    hidden = head.mlp[1]
    h, w = 5, 7
    feat = torch.randn(2, h, w, 64)
    up = torch.randn(2, h * scale, w * scale, 3).permute(0, 3, 1, 2)
    y, x = [(torch.arange(size * scale) + 0.5) / scale - 0.5 for size in (h, w)]
    args = (
        feat,
        y.round().long(),
        x.round().long(),
        y - y.round(),
        x - x.round(),
        1 / scale,
        head.pos.weight,
        head.pos.bias,
    )
    tail = (hidden.bias, last.weight, last.bias, up)
    ref = ops.scale_head_mlp_bf16_reference(*args, hidden.weight, *tail)
    y = ops.scale_head_mlp_bf16(*args, ops.pack_linear_bf16(hidden.weight), *tail)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
