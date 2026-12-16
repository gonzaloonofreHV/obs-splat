# SPDX-License-Identifier: Apache-2.0
"""Paired source/position-factorized IART versus separate PyTorch warps."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.encoders.rvrt.model import RVRT128_IART, GuidedDeformAttn, set_paired_warps
from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_iart_pair(dtype):
    use_ieee_fp32()
    torch.manual_seed(17)
    module = GuidedDeformAttn(RVRT128_IART).eval().cuda()
    # Strided inputs, reversed source order within each clip, and out-of-bounds neighbors.
    shape = (2, 2, 9, 13, 128)
    feat, target = (torch.randn(shape, device="cuda", dtype=dtype).transpose(2, 3) for _ in range(2))
    f1, f2 = (5 * torch.randn((*shape[:-1], 2), device="cuda").transpose(2, 3) for _ in range(2))
    set_paired_warps(True)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        reference = module.offset_inputs_reference(feat, target, f1, f2).bfloat16()
        actual = module.offset_inputs(feat, target, f1, f2)
    # Same BF16 linears, with different ordering of the FP32 projection sums.
    assert actual.dtype == reference.dtype == torch.bfloat16
    assert (actual - reference).abs().max() < 0.02
    assert (actual - reference).abs().mean() < 0.0001
