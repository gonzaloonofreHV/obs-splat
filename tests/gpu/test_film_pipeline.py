# SPDX-License-Identifier: Apache-2.0
"""Lagged deep FiLM convolution pipelines reproduce the two-stage kernel exactly."""

from __future__ import annotations

import pytest
import torch
import triton

from obssplat.utils.precision import use_ieee_fp32


def _hopper() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@pytest.mark.skipif(not _hopper(), reason="Hopper FiLM convolution")
@pytest.mark.parametrize("modulate", [True, False])
@pytest.mark.parametrize("shape", [(2, 9, 23), (3, 20, 70)])
@pytest.mark.parametrize("stages", [3, 4])
def test_lagged_pipeline_matches_two_stage(modulate, shape, stages):
    from obssplat.models.decoders.film_hopper import _conv, _filter, _image

    use_ieee_fp32()
    torch.manual_seed(4)
    n, h, w = shape
    x = (
        (torch.randn(n, 192, h, w, device="cuda") * 0.5)
        .bfloat16()
        .contiguous(memory_format=torch.channels_last)
    )
    weight = torch.randn(192, 192, 3, 3, device="cuda") * 0.03
    bias = torch.randn(192, device="cuda") * 0.1
    operand = torch.randn(n, 384, device="cuda").bfloat16() if modulate else torch.randn_like(x)
    image, rhs = _image(x), _filter(weight)
    grid = (triton.cdiv(h * w, 128), n)
    configs = [(2, False), (stages, True)]
    outputs = []
    for config in configs:
        out = torch.empty_like(x)
        _conv[grid](image, rhs, bias, operand, out, h, w, modulate, *config, num_warps=8)
        outputs.append(out)
    for out in outputs[1:]:
        torch.testing.assert_close(out, outputs[0], rtol=0, atol=0)
