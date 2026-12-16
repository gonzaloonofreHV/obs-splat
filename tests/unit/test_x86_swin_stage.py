# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.modules as cpu_modules
import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.encoders.rvrt import layers


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("wd,depth,h,w", [(1, 3, 13, 18), (2, 2, 16, 16), (2, 2, 11, 23)])
@torch.no_grad()
def test_swin_stage(wd, depth, h, w):
    torch.manual_seed(281)
    window = (wd, 8, 8)
    stage = layers.RSTBWithInputConv(64, 128, 2, 2, 4, window).eval()
    for block in stage.blocks:
        for layer in block.group.blocks:
            layer.attn.relative_position_bias_table.normal_()
    keys = list(stage.state_dict())
    cpu_modules.use_x86_stl(stage)
    assert list(stage.state_dict()) == keys
    x = torch.randn(2, depth, w, h, 128).transpose(2, 3)
    post = torch.randn_like(x) if wd == 2 else None
    mask = layers._shift_regions(depth, -(-h // 8) * 8, -(-w // 8) * 8, window, (0, 4, 4), x.device)
    masks = mask.masks.flatten(0, 2)
    eps = stage.norm_in.eps
    actual = ops.swin_stage(x, wd, masks, stage.x86_stage_params, eps, post)
    reference = ops.swin_stage_reference(
        x, wd, masks, cpu_modules._swin_stage_params(stage, packed=False), eps, post
    )
    torch.testing.assert_close(actual, reference, rtol=1e-2, atol=1e-2)

    # Check window ownership and residual reuse against separate native calls.
    ni, no = stage.norm_in, stage.norm_out
    y = ops.layer_norm_f32(x, ni.weight, ni.bias, eps)
    for block in stage.blocks:
        skip = y
        for layer in block.group.blocks:
            y = layer._fused_native(y, mask)
        y = block.linear.fused(y, residual=skip)
    expected = ops.layer_norm_f32(y, no.weight, no.bias, eps, post)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
