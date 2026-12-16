# SPDX-License-Identifier: Apache-2.0
"""The inference splat produces the same normalized tokens and RGB as the PyTorch pipeline."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.splat.token_blur import splat_source_tokens, tokens_reference
from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("channels", [7, 20])
def test_blur_tokens(channels):
    use_ieee_fp32()
    g = torch.Generator(device="cuda").manual_seed(19)
    h, w = 11, 29
    dt = torch.rand(3, 2, device="cuda", generator=g)
    b = dt.numel()
    pay = torch.randn(b, channels, h * w, device="cuda", generator=g).transpose(1, 2)
    pos = torch.rand(b, h * w, 2, device="cuda", generator=g) * dt.new_tensor([4 * w + 6, 4 * h + 6]) - 3
    weight = torch.rand(b, h * w, device="cuda", generator=g)
    weight[-1].zero_()  # empty coverage
    args = (pay, pos, weight, dt, h, w, channels - 4)
    tokens, rgb = splat_source_tokens(*args)
    ref_tokens, ref_rgb = tokens_reference(*args)
    assert tokens.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(tokens, ref_tokens, rtol=0.008, atol=1e-5)
    torch.testing.assert_close(rgb, ref_rgb, rtol=2e-5, atol=2e-6)
