# SPDX-License-Identifier: Apache-2.0
"""Check FiLM filter addressing across warpgroup and partial CTA boundaries."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.parametrize("modulate", [False, True])
@torch.inference_mode()
def test_channel_routes(modulate):
    from obssplat.models.decoders.film import film_conv

    if film_conv is None or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper TMA im2col")
    from obssplat.models.decoders.film_hopper import conv_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(42)
    x = torch.randn(2, 7, 37, 192, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
    # Exactly one nonzero tap per output: even the low bits are comparable.
    w = torch.zeros(192, 192, 3, 3, device="cuda")
    c = torch.arange(192, device=x.device)
    w[c, (17 * c + 1) % 192, c % 3, c // 3 % 3] = 1.0
    b = torch.randn(192, device=x.device)
    op = torch.randn(2, 384, device=x.device, dtype=x.dtype) if modulate else torch.randn_like(x)
    args = (x, w, b, op, modulate)
    torch.testing.assert_close(film_conv(*args), conv_reference(*args), atol=0, rtol=0)
