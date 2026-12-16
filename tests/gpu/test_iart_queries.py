# SPDX-License-Identifier: Apache-2.0
"""Paired IART packing and positional projections against unfactored PyTorch warps."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.encoders.rvrt.model import RVRT128_IART, GuidedDeformAttn, set_paired_warps
from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("shape", [(1, 1, 1, 23), (2, 3, 6, 8), (1, 2, 23, 31), (1, 2, 197, 257)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_paired_positional_queries(shape, dtype):
    use_ieee_fp32()
    torch.manual_seed(73)
    set_paired_warps(True)
    model = GuidedDeformAttn(RVRT128_IART).cuda().eval()
    y, x = [torch.randn(*shape, 128, dtype=dtype, device="cuda") for _ in range(2)]
    # Integer, near-integer, non-dyadic, and out-of-bounds coordinates in both directions.
    offsets = torch.tensor([0.0, -0.01, 0.7, -2.001, 1.0, 20.3], device="cuda")
    flows = [offsets[torch.randint(6, (*shape, 2), device="cuda")] for _ in range(2)]
    prev_reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            actual = model.offset_inputs(y, x, *flows)
            ref = model.offset_inputs_reference(y, x, *flows).bfloat16()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_reduced
    torch.testing.assert_close(actual[..., :128], ref[..., :128], rtol=0, atol=0)
    torch.testing.assert_close(actual[..., 384:], ref[..., 384:], rtol=0, atol=0)
    error = (actual[..., 128:384].float() - ref[..., 128:384].float()).abs()
    assert error.max() < 0.02 and error.mean() < 0.0001

    if torch.cuda.get_device_capability(x.device) == (12, 0):
        from obssplat.models.encoders.rvrt.guided_offset import offset_features, offset_features_reference

        packed = actual.flatten(0, 1)
        assert packed.stride(-2) == 400
        layer = model.conv_offset[0]
        with torch.no_grad():
            projected = offset_features(packed, [layer.weight], [layer.bias])
            dense = offset_features(packed.contiguous(), [layer.weight], [layer.bias])
            expected = offset_features_reference(packed.contiguous(), [layer.weight], [layer.bias])
        torch.testing.assert_close(projected, dense, rtol=0, atol=0)
        assert (projected.float() - expected.float()).abs().mean() < 0.0004
