# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.splat import reference


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("height,width,c,radius", [(9, 7, 3, 1), (49, 139, 20, 3), (24, 256, 5, 3)])
def test_x86_splat(height, width, c, radius):
    gen = torch.Generator().manual_seed(123)
    n = height * width // 4
    payload = torch.randn(2, c, n, generator=gen).transpose(1, 2)
    weight = torch.rand(2, n, generator=gen)
    weight[:, ::7] = 0
    pos = torch.rand(2, n, 2, generator=gen) * torch.tensor([width + 8, height + 8]) - 4
    # Points near tile boundaries, coincident points, and a fully uncovered sample.
    pos[0, :5] = torch.tensor([[127.5, 23.5], [128, 24], [127.5, 23.5], [-1.25, 2], [width + 0.5, 1]])
    pos[1].fill_(-50)
    args = (payload, pos, weight, height, width, reference.gaussian_taps(radius=radius), 1e-6)
    maps, logs = ops.splat_fwd(*args)
    ref, log_ref = ops.splat_fwd_reference(*args)
    torch.testing.assert_close(maps, ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(logs, log_ref, atol=1e-6, rtol=1e-6)
    assert not torch.count_nonzero(maps[1])
