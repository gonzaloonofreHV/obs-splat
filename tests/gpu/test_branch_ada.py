# SPDX-License-Identifier: Apache-2.0
"""Compare Ada's RVRT plane projection and within-clip indexing against PyTorch."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("planes,flips", [(1, 0), (2, -6), (3, 5), (5, 5)])
@torch.inference_mode()
def test_ada_plane_conv(planes: int, flips: int) -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.rvrt.branch_hopper import convolve, planes_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(91)
        x = torch.randn(planes, 4, 13, 19, 128, device="cuda", dtype=torch.bfloat16)
        # The fixed path excludes the last (recurrent) filter plane.
        w = torch.randn(128, 3, 3, 128 * (planes + 1), device="cuda") * 0.01
        w = w.permute(0, 3, 1, 2)[:, : planes * 128]
        b = torch.randn(128, device="cuda") * 0.12 if planes > 1 else None
        args = x, w, b, 2, flips
        expected = planes_reference(*args)
        got = torch.compile(convolve, backend="eager", fullgraph=True)(*args)
        err = (got.float() - expected.float()).abs()
        assert got.dtype == expected.dtype and err.mean() < 1e-5 and err.max() < 0.032


@torch.inference_mode()
def test_ada_recurrent_projection() -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.rvrt.guided_sample import guided_output, guided_output_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(13)
        x = torch.randn(1, 2, 11, 27, 256, device="cuda", dtype=torch.bfloat16)
        shapes = [(128, 256), (256, 128), (128, 256)]
        weights = [torch.randn(*shape, device="cuda") * 0.05 for shape in shapes]
        biases = [torch.randn(shape[0], device="cuda") * 0.1 for shape in shapes]
        actual = torch.compile(guided_output, backend="eager", fullgraph=True)(x, weights, biases)
        expected = guided_output_reference(x, weights, biases)
        diff = (actual.float() - expected.float()).abs()
        assert actual.dtype == expected.dtype and diff.mean() < 0.0001 and diff.max() < 0.04


@torch.inference_mode()
def test_ada_guided_bands() -> None:
    """Exercise the pitched 388-channel input and a partial final position band."""
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.rvrt.guided_sample import guided_alignment, guided_alignment_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(18)
        h, w = 61, 113
        x = torch.randn(2, h, w, 400, device="cuda", dtype=torch.bfloat16)[..., :388]
        qkv = [torch.randn(1, 2, h, w, 128, device="cuda", dtype=x.dtype) for _ in range(3)]
        flows = [torch.randn(1, 2, h, w, 2, device="cuda") for _ in range(2)]
        shapes = [(64, 388, 1, 1)] + [(64, 64, 3, 3)] * 4 + [(576, 64, 1, 1)]
        shapes += [(256, 128)] * 3 + [(128, 256), (256, 128), (128, 256)]
        weights = [torch.randn(*shape, device="cuda") * 0.02 for shape in shapes]
        biases = [torch.randn(shape[0], device="cuda") * 0.05 for shape in shapes]
        for mean in (True, False):
            args = (x, *qkv, *flows, weights, biases, 4.0, mean)
            actual = guided_alignment(*args)
            expected = guided_alignment_reference(*args)
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.003)
