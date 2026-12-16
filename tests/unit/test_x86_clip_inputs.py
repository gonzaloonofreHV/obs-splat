# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.modules as cpu_modules
import obssplat.cpu.ops as ops
from obssplat.cpu import ext
from obssplat.models.encoders.rvrt import model as rvrt


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("batch,length,frames", [(1, 2, None), (1, 6, None), (2, 6, (1, 5))])
@torch.no_grad()
def test_rvrt_clip_inputs(monkeypatch, batch, length, frames):
    """Clip scheduling matches stacked reconstruction, including partial clip boundaries."""
    monkeypatch.setattr(rvrt, "_batched_inputs", True)
    monkeypatch.setattr(rvrt, "_per_clip_inputs", True)
    torch.manual_seed(30)
    encoder = rvrt.RVRT().eval()
    cpu_modules.use_x86_stl(encoder)
    cpu_modules.use_x86_winograd_inputs(encoder)
    shallow = torch.randn(batch, length, 9, 11, 128)
    backward, forward = torch.randn(2, batch, length - 1, 9, 11, 2)
    assert encoder.x86_clip_inputs
    actual = encoder._from_shallow(shallow, backward, forward, frames=frames)
    encoder.x86_clip_inputs = False
    expected = encoder._from_shallow(shallow, backward, forward, frames=frames)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
@pytest.mark.parametrize("reverse", [False, True])
@torch.no_grad()
def test_rvrt_clip_conv(reverse):
    """Unequal clip lengths, non-dense batch strides and independent batch reversal."""
    rng = torch.Generator().manual_seed(31)
    parts, c = 3, 32
    branches = [torch.randn(2, 6, 7, 9, c, generator=rng) for _ in range(parts)]
    xs = [x[:, lo:hi] for lo, hi in ((1, 2), (2, 4), (4, 6)) for x in branches]
    w = torch.randn(c, parts * c, 3, 3, generator=rng) / (9 * c * parts) ** 0.5
    b = torch.randn(c, generator=rng)
    actual = ops.rvrt_clip_conv(xs, parts, ops.pack_winograd_bf16(w), b, reverse)
    expected = ops.rvrt_clip_conv_reference(xs, parts, w, b, reverse)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
