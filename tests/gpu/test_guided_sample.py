# SPDX-License-Identifier: Apache-2.0
"""Native-layout flow-guided sampler and its optional refined-flow outputs."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("mean", [False, True])
def test_guided_sample(mean):
    from obssplat.models.encoders.rvrt.guided_sample import (
        guided_positions,
        guided_positions_reference,
        guided_sample,
        guided_sample_reference,
    )

    use_ieee_fp32()
    torch.manual_seed(21)
    shape = (2, 2, 7, 13)
    q, k, v, hidden = [
        torch.randn(*shape, d, device="cuda", dtype=torch.bfloat16).transpose(2, 3)
        for d in (256, 256, 256, 64)
    ]
    flows = [torch.randn(*shape, 2, device="cuda").transpose(2, 3) * 2 for _ in range(2)]
    k, v = (
        torch.nn.functional.pad(
            x.unflatten(-1, (8, 32)).permute(0, 1, 4, 2, 3, 5), (0, 0, 1, 2, 1, 2)
        ).contiguous()
        for x in (k, v)
    )
    weight = torch.randn(576, 64, 1, 1, device="cuda") / 16
    bias = torch.randn(576, device="cuda")
    args = (hidden, weight, bias, *flows, 3.7, mean)
    positions, m1, m2 = guided_positions(*args)
    ref_pos, r1, r2 = guided_positions_reference(*args)
    for a, r in ((positions, ref_pos), (m1, r1), (m2, r2)):
        torch.testing.assert_close(a, r, atol=2e-6, rtol=1e-6)
    # FP32 accumulation order can move a result across a BF16 rounding boundary.
    actual = guided_sample(q, k, v, positions)
    ref = guided_sample_reference(q, k, v, ref_pos)
    torch.testing.assert_close(actual, ref, atol=4e-6, rtol=0.008)


def test_project_qkv():
    from obssplat.models.encoders.rvrt.guided_sample import project_qkv, project_qkv_reference

    use_ieee_fp32()
    torch.manual_seed(12)
    x = [
        torch.randn(2, 2, 21, 9, 128, device="cuda", dtype=dtype)
        for dtype in (torch.float32, torch.float32, torch.bfloat16)
    ]
    weights = [torch.randn(256, 128, device="cuda") / 12 for _ in x]
    biases = [torch.randn(256, device="cuda") for _ in x]
    for a, r in zip(
        project_qkv(*x, weights, biases), project_qkv_reference(*x, weights, biases), strict=True
    ):
        torch.testing.assert_close(a, r, atol=4e-6, rtol=0.008)


@pytest.mark.parametrize("depth", [1, 5])
def test_offset_features(depth):
    from obssplat.models.encoders.rvrt.guided_offset import offset_features, offset_features_reference

    use_ieee_fp32()
    torch.manual_seed(52)
    x = torch.randn(4, 13, 17, 388, device="cuda", dtype=torch.bfloat16)
    shape = [(64, 388, 1, 1)] + [(64, 64, 3, 3)] * (depth - 1)
    weights = [torch.randn(s, device="cuda") * (2 / (s[1] * s[2] * s[3])) ** 0.5 for s in shape]
    biases = [torch.randn(64, device="cuda") * 0.1 for s in shape]
    y = offset_features(x, weights, biases)
    r = offset_features_reference(x, weights, biases)
    assert y.dtype == r.dtype == torch.bfloat16
    # The neighborhood taps may enter the FP32 accumulator in a different order.
    # Rare BF16 halfway cases in early layers can reach neighboring pixels.
    error = (y.float() - r.float()).abs()
    assert error.mean() < 0.0004
    assert error.max() < 0.04


def test_guided_output():
    from obssplat.models.encoders.rvrt.guided_sample import guided_output, guided_output_reference

    use_ieee_fp32()
    torch.manual_seed(20)
    x = torch.randn(1, 2, 7, 13, 256, device="cuda", dtype=torch.bfloat16)
    sizes = (256, 128, 256, 128)
    w = [torch.randn(o, i, device="cuda") / i**0.5 for i, o in zip(sizes[:-1], sizes[1:], strict=True)]
    b = [torch.randn(o, device="cuda") for o in sizes[1:]]
    actual = guided_output(x, w, b)
    original = guided_output_reference(x, w, b)
    diff = (actual.float() - original.float()).abs()
    assert diff.mean() < 0.0001 and diff.max() < 0.04


def test_guided_alignment_fullgraph():
    from obssplat.models.encoders.rvrt.guided_sample import guided_alignment, guided_alignment_reference
    from obssplat.models.encoders.rvrt.model import RVRT128_IART, GuidedDeformAttn

    use_ieee_fp32()
    torch.manual_seed(9)
    module = GuidedDeformAttn(RVRT128_IART).eval().cuda().requires_grad_(False)
    convs = [module.conv_offset[i] for i in range(0, len(module.conv_offset), 2)]
    convs[-1].weight.normal_(0, 0.03)
    stages = (
        *convs,
        module.proj_q,
        module.proj_k,
        module.proj_v,
        module.proj,
        module.mlp.fc1,
        module.mlp.fc2,
    )
    q, k, v = (torch.randn(1, 2, 9, 13, 128, device="cuda") for _ in range(3))
    x = torch.randn(2, 9, 13, 388, device="cuda", dtype=torch.bfloat16)
    flows = [torch.randn(1, 2, 9, 13, 2, device="cuda") for _ in range(2)]
    args = (x, q, k, v, *flows, [m.weight for m in stages], [m.bias for m in stages], 10.0, True)

    def run(*args):
        return guided_alignment(*args)

    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        actual = torch.compile(run, fullgraph=True, backend="eager")(*args)
        expected = guided_alignment_reference(*args)
    for a, r in zip(actual, expected, strict=True):
        error = (a.float() - r.float()).abs()
        assert error.mean() < 0.0003 and error.max() < 0.02
