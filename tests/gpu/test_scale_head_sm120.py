# SPDX-License-Identifier: Apache-2.0
"""Complete regular and fractional scale heads against the PyTorch expression."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("size", [(72, 104), (54, 78), (61, 99)])
def test_scale_head_sm120(size):
    from obssplat.models.decoders.scale_head import ScaleHead

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("tests sm_120 scale head paths")
    use_ieee_fp32()
    torch.manual_seed(123)
    head = ScaleHead(192).cuda().eval().requires_grad_(False).to(memory_format=torch.channels_last)
    head.mlp[-1].weight.normal_(std=0.12)
    head.mlp[-1].bias.normal_(std=0.08)
    features = torch.randn(2, 9, 13, 192, device="cuda").permute(0, 3, 1, 2)
    core = torch.randn(2, 3, 36, 52, device="cuda")
    # Enabling grad bypasses both inference-only operators.
    with torch.enable_grad():
        reference = head(features, core, size)
    with torch.no_grad():
        actual = head(features, core, size)
    torch.testing.assert_close(actual, reference, rtol=3e-6, atol=3e-6)
