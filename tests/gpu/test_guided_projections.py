# SPDX-License-Identifier: Apache-2.0
"""Compare the guided aligner's input projections and fused output MLP to PyTorch."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("shape", [(1, 2, 4, 8), (2, 2, 5, 17), (1, 2, 31, 67)])
def test_guided_residual_mlp(shape):
    from obssplat.models.encoders.rvrt.guided_sample import guided_output, guided_output_reference

    use_ieee_fp32()
    torch.manual_seed(126)
    x = torch.randn(*shape, 256, device="cuda", dtype=torch.bfloat16).transpose(2, 3)
    matrices = [(256, 128), (128, 256), (256, 128)]
    weights = [(torch.randn(i, o, device="cuda") / i**0.5).T for i, o in matrices]
    biases = [torch.randn(o, 2, device="cuda")[:, 0] * 0.1 for _, o in matrices]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        y = guided_output(x, weights, biases)
        # Match the projection's contiguous row packing. A strided F.linear
        # can round the matmul to BF16 before, rather than after, adding bias.
        ref = guided_output_reference(x.contiguous(), weights, biases)
    assert y.shape == ref.shape and y.dtype == ref.dtype == torch.bfloat16
    diff = (y.float() - ref.float()).abs()
    assert diff.mean() < 0.0001 and diff.max() < 0.04


@pytest.mark.parametrize("shape", [(1, 2, 17, 32), (1, 1, 392, 397)])
def test_guided_qkv_padded_heads(shape):
    from obssplat.models.encoders.rvrt.guided_sample import project_qkv, project_qkv_reference

    use_ieee_fp32()
    torch.manual_seed(32)
    x = [torch.randn(*shape, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    weights = [(torch.randn(128, 256, device="cuda") / 12).T for _ in x]
    biases = [torch.randn(256, device="cuda") for _ in x]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        outputs = project_qkv(*x, weights, biases)
        refs = project_qkv_reference(*x, weights, biases)
    for actual, ref in zip(outputs, refs, strict=True):
        torch.testing.assert_close(actual, ref, atol=4e-6, rtol=0.008)
