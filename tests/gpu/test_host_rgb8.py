# SPDX-License-Identifier: Apache-2.0
"""Check host byte layout, rounding boundaries and stream readiness."""

from __future__ import annotations

import pytest
import torch


@pytest.mark.parametrize("layout", ["nchw", "nhwc", "crop", "expanded"])
def test_host_rgb8(layout):
    from obssplat.runtime.quantize import host_rgb8, rgb8_reference

    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(37)
        x = torch.randn(3, 3, 73, 41, device="cuda")
        if layout == "nhwc":
            x = x.contiguous(memory_format=torch.channels_last)
        elif layout == "crop":
            x = x[1:, :, 1:70:2, 4:35].transpose(2, 3)
        elif layout == "expanded":
            x = x[:, :1].expand_as(x)
        y = host_rgb8(x)
        assert y.device.type == "cpu" and y.is_contiguous()
        actual = y.clone()  # the host may access the result immediately
        torch.testing.assert_close(actual, rgb8_reference(x), atol=0, rtol=0)


def test_half_steps():
    from obssplat.runtime.quantize import host_rgb8, rgb8_reference

    cuts = (torch.arange(255, device="cuda", dtype=torch.float32) + 0.5) / 255.0
    edges = torch.tensor([float("nan"), float("inf"), -float("inf")], device="cuda")
    x = torch.cat([cuts, torch.nextafter(cuts, cuts - 1.0), torch.nextafter(cuts, cuts + 1.0), edges])
    x = x.reshape(1, 3, 1, -1)
    y = torch.compile(host_rgb8, backend="eager", fullgraph=True)(x)
    torch.testing.assert_close(y, rgb8_reference(x), rtol=0, atol=0)
