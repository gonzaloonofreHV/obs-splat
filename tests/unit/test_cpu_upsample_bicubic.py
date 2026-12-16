from __future__ import annotations

import pytest
import torch

from obssplat.cpu import ops


@pytest.mark.parametrize(("hw", "out"), [((24, 40), (48, 80)), ((10, 13), (15, 19)), ((7, 9), (56, 72))])
def test_upsample_bicubic_matches_reference(hw, out):
    gen = torch.Generator().manual_seed(121)
    x = torch.rand(2, 3, *hw, generator=gen)
    got = ops.upsample_bicubic(x, *out)
    torch.testing.assert_close(got, ops.upsample_bicubic_reference(x, *out), rtol=0, atol=2e-6)
    xt = torch.rand(2, *hw, 3, generator=gen).permute(0, 3, 1, 2)  # channels-last input
    torch.testing.assert_close(
        ops.upsample_bicubic(xt, *out), ops.upsample_bicubic_reference(xt, *out), rtol=0, atol=2e-6
    )
