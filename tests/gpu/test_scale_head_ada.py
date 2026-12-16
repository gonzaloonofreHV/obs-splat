# SPDX-License-Identifier: Apache-2.0
"""Check Ada's half-cell affine and general tiled scale paths end to end."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.decoders.scale_head import ScaleHead
from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("size", [(88, 136), (66, 102), (73, 119)])
def test_ada_scale_head(size: tuple[int, int]) -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(82)
        head = ScaleHead(192).cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
        # Exercise the residual rather than the default zero-initialized output.
        head.mlp[-1].weight.normal_(std=0.1)
        features = torch.randn(3, 11, 17, 192, device="cuda").permute(0, 3, 1, 2)
        core = torch.randn(3, 3, 44, 68, device="cuda")
        with torch.enable_grad():  # PyTorch reference
            expected = head(features, core, size)
        with torch.no_grad():
            actual = head(features, core, size)
        torch.testing.assert_close(actual, expected, rtol=3e-6, atol=3e-6)
