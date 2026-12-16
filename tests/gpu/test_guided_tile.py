# SPDX-License-Identifier: Apache-2.0
"""Check inter-frame sampling near the end of a pixel tile."""

from __future__ import annotations

import torch


def test_sampler_partial_tile():
    from obssplat.models.encoders.rvrt.guided_sample import guided_sample, guided_sample_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(13)
    b, t, h, w = 2, 2, 7, 19
    q = torch.randn(b, t, h, w, 256, device="cuda", dtype=torch.bfloat16)
    k, v = [
        torch.nn.functional.pad(
            torch.randn(b, t, 8, h, w, 32, device=q.device, dtype=q.dtype), (0, 0, 1, 2, 1, 2)
        )
        for _ in range(2)
    ]
    pos = torch.rand(b, t, (h * w + 63) // 64, 2, 16, 9, 2, 64, device=q.device)
    pos[..., 0, :].mul_(w + 1).sub_(1)
    pos[..., 1, :].mul_(h + 1).sub_(1)
    args = q, k, v, pos
    torch.testing.assert_close(guided_sample(*args), guided_sample_reference(*args), rtol=0.008, atol=5e-6)
