# SPDX-License-Identifier: Apache-2.0
"""Two-source fusion statistics and per-subpixel RGB weighting."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("project", [False, True])
@torch.inference_mode()
def test_fusion_pair(project):
    from obssplat.models.fusion_pair import fusion_pair, pair_reference

    use_ieee_fp32()
    torch.manual_seed(28)
    e = torch.randn(6, 344, 7, 19, device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last
    )
    rgb = torch.rand(3, 2, 3, 28, 76, device="cuda")
    if project:
        rgb = torch.rand(3, 2, 7, 19, 3, 16, device="cuda")
    w = [torch.randn(o, i, 1, 1, device="cuda") * i**-0.5 for o, i in ((64, 337), (64, 64), (17, 64))]
    if project:
        w.append(torch.randn(192, 256, 1, 1, device="cuda") / 16)
    b = [torch.randn(t.shape[0], device="cuda") * 0.1 for t in w]
    actual = torch.compile(fusion_pair, backend="eager", fullgraph=True)(e, rgb, w, b)
    ref = pair_reference(e, rgb, w, b)
    for a, r in zip(actual, ref, strict=True):
        assert a.dtype == r.dtype
        d = (a.float() - r.float()).abs()
        assert d.mean() < 1e-5 and d.max() < 0.02


@pytest.mark.parametrize("packed", [False, True])
def test_rgb_finish(packed):
    from obssplat.models.decoders.rgb_output import finish_reference, finish_rgb

    head = torch.randn(2, 9, 17, 48, device="cuda", dtype=torch.bfloat16).permute(0, 3, 1, 2)
    bias = torch.randn(48, device="cuda")
    base = torch.rand(2, 3, 36, 68, device="cuda")
    if packed:
        base = torch.rand(2, 9, 17, 3, 16, device="cuda")
    torch.testing.assert_close(
        finish_rgb(head, bias, base), finish_reference(head, bias, base), atol=0, rtol=0
    )


def test_packed_splat_rgb():
    from obssplat.models.splat.token_blur import splat_source_tokens, tokens_reference

    torch.manual_seed(14)
    h, w = 9, 11
    payload = torch.randn(6, h * w, 20, device="cuda")
    pos = torch.rand(6, h * w, 2, device="cuda") * 36 - 1.5
    weight = torch.rand(6, h * w, device="cuda")
    dt = torch.rand(3, 2, device="cuda")
    args = (payload, pos, weight, dt, h, w, 16, True)
    tok, rgb = splat_source_tokens(*args)
    expected, ref = tokens_reference(*args)
    torch.testing.assert_close(tok, expected, atol=0.008, rtol=0.008)
    torch.testing.assert_close(rgb, ref, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("packed,ic", [(True, 337), (False, 127)])
def test_pack_weights(packed, ic):
    from obssplat.models.fusion_pair import _packed_weights, packed_weights_reference

    w = torch.randn(64, ic, 1, 1, device="cuda")
    out = torch.randn(192, 256, 1, 1, device="cuda") if packed else None
    args = (w, out, packed)
    for a, r in zip(_packed_weights(*args), packed_weights_reference(*args), strict=True):
        torch.testing.assert_close(a, r, atol=0, rtol=0)
