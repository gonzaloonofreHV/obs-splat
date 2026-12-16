# SPDX-License-Identifier: Apache-2.0
"""Hopper offset convolutions and tap-major positions reproduce the generic kernels exactly."""

from __future__ import annotations

import pytest
import torch
import triton

from obssplat.utils.precision import use_ieee_fp32


def _hopper() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


@pytest.mark.skipif(not _hopper(), reason="Hopper im2col convolution")
@pytest.mark.parametrize("shape", [(2, 13, 17), (2, 64, 72), (1, 3, 130)])
def test_offset_conv3x3_matches_generic(shape):
    from obssplat.models.encoders.rvrt.guided_offset import _conv_act_kernel, _hopper_conv3x3

    use_ieee_fp32()
    torch.manual_seed(3)
    n, h, w = shape
    x = (torch.randn(n, h, w, 64, device="cuda") * 0.7).bfloat16()
    weight = torch.randn(64, 64, 3, 3, device="cuda") * (2 / 576) ** 0.5
    bias = torch.randn(64, device="cuda") * 0.1
    generic = torch.empty(n, h, w, 64, device="cuda", dtype=torch.bfloat16)
    _conv_act_kernel[(triton.cdiv(h * w, 128), n)](
        x, weight.contiguous(memory_format=torch.channels_last), bias, generic, h, w, 3, 128
    )
    hopper = torch.empty_like(generic)
    assert _hopper_conv3x3(x, weight, bias, hopper)
    torch.testing.assert_close(hopper, generic, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(1, 2, 7, 13), (1, 2, 20, 33)])
def test_tap_positions_match_pair_kernel(shape):
    from obssplat.models.encoders.rvrt.guided_sample import (
        _positions_kernel,
        _positions_output,
        guided_positions,
        guided_positions_reference,
    )

    use_ieee_fp32()
    torch.manual_seed(8)
    b, t, h, w = shape
    hidden = torch.randn(b, t, h, w, 64, device="cuda", dtype=torch.bfloat16)
    flows = [torch.randn(b, t, h, w, 2, device="cuda") * 3 for _ in range(2)]
    weight = torch.randn(576, 64, 1, 1, device="cuda") / 16
    bias = torch.randn(576, device="cuda")
    positions, _, _ = guided_positions(hidden, weight, bias, *flows, 3.7, False)
    pairwise = _positions_output(hidden)
    empty = flows[0].new_empty(0)
    _positions_kernel[(triton.cdiv(h * w, 64), 16, b * t)](
        hidden, weight, bias, *flows, pairwise, empty, empty, h, w, 3.7, False, enable_fp_fusion=False
    )
    torch.testing.assert_close(positions, pairwise, rtol=0, atol=0)
    reference, _, _ = guided_positions_reference(hidden, weight, bias, *flows, 3.7, False)
    torch.testing.assert_close(positions, reference, atol=2e-6, rtol=1e-6)
