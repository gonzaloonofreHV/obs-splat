# SPDX-License-Identifier: Apache-2.0
"""Two-source packed fusion on sm_120, including partial projection tiles."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0), reason="requires sm_120"
)


def _parameters():
    shapes = ((64, 337), (64, 64), (17, 64), (192, 256))
    weights = [torch.randn(o, i, 1, 1, device="cuda") * i**-0.5 for o, i in shapes]
    return weights, [torch.randn(o, device="cuda") * 0.1 for o, _ in shapes]


@pytest.mark.parametrize("h,w", [(5, 7), (13, 31)])
@torch.inference_mode()
def test_packed_projection(h, w):
    from obssplat.models.fusion_pair import fusion_pair, pair_reference

    use_ieee_fp32()
    torch.manual_seed(19)
    tokens = torch.randn(4, h, w, 344, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
    rgb = torch.rand(2, 2, h, w, 3, 16, device="cuda")
    args = tokens, rgb, *_parameters()
    out = torch.compile(fusion_pair, fullgraph=True, backend="eager")(*args)
    expected = pair_reference(*args)
    for actual, ref in zip(out, expected, strict=True):
        assert actual.dtype == ref.dtype
        err = (actual.float() - ref.float()).abs()
        assert err.mean() < 1e-5 and err.max() < 0.02


@torch.inference_mode()
def test_splat_pair_reference():
    from obssplat.models.fusion_pair import splat_pair, splat_pair_reference

    use_ieee_fp32()
    torch.manual_seed(23)
    h, w = 9, 17
    dt = torch.rand(2, 2, device="cuda")
    payload = torch.randn(4, h * w, 20, device="cuda")
    pos = torch.rand(4, h * w, 2, device="cuda") * dt.new_tensor([4 * w + 6, 4 * h + 6]) - 3
    weight = torch.rand(4, h * w, device="cuda")
    weight[-1].zero_()
    args = payload, pos, weight, dt, h, w, 16, *_parameters()
    out = torch.compile(splat_pair, fullgraph=True, backend="eager")(*args)
    expected = splat_pair_reference(*args)
    assert out[0].is_contiguous(memory_format=torch.channels_last)
    assert out[1].is_contiguous()
    for actual, ref in zip(out, expected, strict=True):
        assert actual.dtype == ref.dtype
        err = (actual.float() - ref.float()).abs()
        assert err.mean() < 2e-5 and err.max() < 0.02


@torch.inference_mode()
def test_splat_band_boundaries():
    from obssplat.models.fusion_pair import _band_rows, fusion_pair, splat_pair
    from obssplat.models.splat.token_blur import splat_source_tokens

    use_ieee_fp32()
    torch.manual_seed(48)
    h, w = 119, 117
    assert h % _band_rows(h, w, 20) != 0  # short final band
    dt = torch.rand(2, 2, device="cuda")
    payload = torch.randn(4, h * w, 20, device="cuda")
    # No shared scatter corners: compare every value exactly, including
    # Gaussian contributions across the band boundary in both directions.
    p = torch.arange(h * w, device="cuda")
    pos = torch.stack((4 * (p % w), 4 * (p // w)), -1).float()[None, :, :]
    pos = pos + dt.new_tensor([[-1.5, -3.25], [1.5, 1.5], [4.5, 4.5], [0.25, 2.75]])[:, None, :]
    # Points may move across the entire image, including to the row whose
    # second bilinear corner just enters the six-row overlap.
    pos[0] = pos[0].flip(0)
    weight = torch.rand(4, h * w, device="cuda")
    args = payload, pos, weight, dt, h, w, 16
    params = _parameters()
    expected = fusion_pair(*splat_source_tokens(*args, True), *params)
    actual = splat_pair(*args, *params)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
