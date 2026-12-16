# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.fusion import LOG_COVERAGE_RANGE, SetFusion


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("sources,c,e,w", [(1, 5, 32, 1), (2, 20, 64, 35), (3, 12, 64, 16)])
@torch.no_grad()
def test_x86_set_fusion(sources, c, e, w):
    torch.manual_seed(211)
    rgb = c - 4
    model = SetFusion(c, e, rgb_slice=slice(rgb, rgb + 3))
    weights = [
        p for layer in (model.embed[0], model.embed[2], model.logits) for p in (layer.weight, layer.bias)
    ]
    p = ops.pack_set_fusion(*weights)
    maps = torch.randn(2 * sources, 20, 4 * w, c).permute(0, 3, 1, 2)
    coverage = torch.randn(2 * sources, 1, 20, 4 * w) * 20
    args = maps, coverage, torch.randn(2 * sources), sources
    ref = ops.set_fusion_reference(*args, *weights, rgb, *LOG_COVERAGE_RANGE)
    packed = [p[k] for k in ("w0", "b0", "w1", "b1", "wl", "bl", "n_logits")]
    actual = ops.set_fusion(*args, *packed, rgb, *LOG_COVERAGE_RANGE)
    assert actual[0].is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
