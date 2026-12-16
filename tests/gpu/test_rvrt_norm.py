# SPDX-License-Identifier: Apache-2.0
"""RVRT add/norm/cast versus the individual PyTorch operations."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.encoders.rvrt.norm_triton import (
    boundary_norm,
    boundary_reference,
    start_mlp,
    start_reference,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["dual", "single", "final"])
def test_rvrt_boundary(dtype, mode):
    g = torch.Generator(device="cuda").manual_seed(31)
    x = torch.randn(2, 3, 5, 7, 128, generator=g, device="cuda").to(dtype)
    delta = torch.randn(x.shape, device="cuda", generator=g).bfloat16()
    w1, b1, w2, b2 = (torch.randn(128, device="cuda", generator=g) for _ in range(4))
    dual, final = mode == "dual", mode == "final"
    args = (
        x,
        delta,
        w1,
        b1,
        1e-5,
        w2 if dual else None,
        b2 if dual else None,
        1e-5,
        final,
        torch.randn_like(x) if final else None,
    )
    actual, summed = boundary_norm(*args)
    ref, expected_sum = boundary_reference(*args)
    torch.testing.assert_close(summed, expected_sum, rtol=1e-6 if dual else 0, atol=2e-6 if dual else 0)
    torch.testing.assert_close(actual, ref, rtol=1e-6 if final else 0.008, atol=2e-6)


def test_normalized_mlp_prologue():
    g = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(71, 128, device="cuda", generator=g)
    d = torch.randn(x.shape, device="cuda", generator=g).bfloat16()
    weight, bias = (torch.randn(128, device="cuda", generator=g) for _ in range(2))
    lw = torch.randn(256, 128, device="cuda", generator=g) / 128**0.5
    lb = torch.randn(256, device="cuda", generator=g)
    args = (x, d, weight, bias, 1e-5, lw, lb)
    out, summed = start_mlp(*args)
    ref, expected_sum = start_reference(*args)
    torch.testing.assert_close(summed, expected_sum, rtol=0, atol=0)
    assert out.dtype == ref.dtype == torch.bfloat16
    assert (out.float() - ref.float()).abs().mean() < 1e-4
    torch.testing.assert_close(out, ref, rtol=0.01, atol=0.004)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("dyadic", [True, False])
def test_finish_mlp(normalize, dyadic):
    from obssplat.models.encoders.rvrt.norm_triton import finish_mlp, finish_reference

    g = torch.Generator(device="cuda").manual_seed(37)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=g)

    base, hidden = rand(291, 128), rand(291, 256).bfloat16()
    w, b = rand(128, 256) / 16, rand(128)
    w2, b2 = rand(128) if normalize else rand(128, 128) / 128**0.5, rand(128)
    if dyadic:
        # FC2's dot sums are exactly representable in FP32 regardless of reduction order.
        hidden = (hidden * 8).round() / 8
        w = (w * 128).round() / 128
        b = (b * 16).round() / 16
    args = (hidden, base, w, b, w2, b2, normalize, 1e-5)
    got, r = finish_mlp(*args)
    want, r0 = finish_reference(*args)
    if dyadic:
        torch.testing.assert_close(r, r0, rtol=0, atol=0)
        torch.testing.assert_close(got, want, rtol=0.008, atol=1e-5)
    else:
        # FP32 GEMMs of random BF16 values can round differently at a BF16 midpoint.
        # Verify both the overall error and the worst propagated error after the second operation.
        if normalize:
            diff = (r - r0).abs()
            assert diff.mean() < 1e-5 and diff.max() < 0.016
        diff = (got.float() - want.float()).abs()
        assert diff.mean() < 1e-4
        # One BF16 step scales with the output magnitude; allow a small absolute
        # error as well for cancellation in the second projection.
        torch.testing.assert_close(got, want, rtol=0.008, atol=0.004)
