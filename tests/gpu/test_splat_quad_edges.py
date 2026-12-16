# SPDX-License-Identifier: Apache-2.0
"""Partial horizontal tiles and the final padded input columns of the splat."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.splat.token_blur import splat_source_tokens, tokens_reference
from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("width", [1, 9, 23])
def test_quad_edges(width):
    use_ieee_fp32()
    h, c = 3, 20
    torch.manual_seed(25)
    p = torch.tensor([[-2.5, 1.25], [4 * width + 1.5, 5.0]], device="cuda").expand(2, -1, -1)
    f = torch.randn(2, 2, c, device="cuda")
    w = torch.rand(2, 2, device="cuda")
    dt = torch.tensor([[0.2, 0.8]], device="cuda")
    args = f, p, w, dt, h, width, c - 4, True
    tokens, rgb = splat_source_tokens(*args)
    expected, base = tokens_reference(*args)
    torch.testing.assert_close(tokens, expected, rtol=0.008, atol=1e-5)
    torch.testing.assert_close(rgb, base, rtol=2e-5, atol=2e-6)
