# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("length,first,stop", [(2, 0, 2), (5, 1, 4), (6, 0, 6)])
def test_motion_neighbors(length, first, stop):
    rng = torch.Generator().manual_seed(218)
    b, h, w = 2, 13, 19
    feats = torch.randn(b, length, 64, h, w, generator=rng).permute(0, 1, 3, 4, 2)
    fwd, bwd = torch.randn(2, b, length - 1, h, w, 2, generator=rng).mul_(4).permute(0, 1, 2, 5, 3, 4)
    args = feats, fwd, bwd, first, stop
    actual = ops.motion_neighbors(*args)
    ref = ops.motion_neighbors_reference(*args)
    assert actual[0].is_contiguous()
    assert torch.equal(actual[1], ref[1])
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
