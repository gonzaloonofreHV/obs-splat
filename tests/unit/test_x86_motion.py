# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.modules as cpu_modules
import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.motion.trajectory_head import MotionHead


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@torch.no_grad()
def test_x86_motion_trunk():
    torch.manual_seed(317)
    head = MotionHead().eval()
    parts = [torch.randn(2, c, 11, 19) for c in (64, 64, 2, 2, 2, 1, 1)]
    parts[0] = parts[0].contiguous(memory_format=torch.channels_last)
    cpu_modules.use_x86_motion(head)
    result = head._trunk_native(parts)
    assert result is not None and result.is_contiguous(memory_format=torch.channels_last)
    expected = torch.cat(parts, dim=1)
    for layer in list(head.trunk)[::2]:
        expected = ops.winograd_conv3x3_reference(expected, layer.weight, layer.bias, act=ops.ACT_LEAKY_RELU)
    torch.testing.assert_close(result, expected, rtol=3e-3, atol=3e-3)
