from __future__ import annotations

import pytest
import torch

from obssplat.cpu import ops


@pytest.mark.parametrize("r", [4, 2, 3])
def test_pixel_shuffle_f32_matches_reference(r):
    gen = torch.Generator().manual_seed(131)
    x = torch.randn(2, 3 * r * r, 5, 7, generator=gen)
    assert torch.equal(ops.pixel_shuffle_f32(x, r), torch.nn.functional.pixel_shuffle(x, r))
    xc = x.contiguous(memory_format=torch.channels_last)  # as the BF16 convolutions return
    out = ops.pixel_shuffle_f32(xc, r)
    assert out.is_contiguous() and torch.equal(out, ops.pixel_shuffle_f32_reference(xc, r))
