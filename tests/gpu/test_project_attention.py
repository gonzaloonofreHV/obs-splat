# SPDX-License-Identifier: Apache-2.0
"""RVRT projection + window attention on aligned and padded spatial grids."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize(
    "wd,shift,shared", [(1, (0, 0), False), (1, (0, 4), True), (2, (4, 4), False), (2, (4, 0), True)]
)
def test_project_attention(wd, shift, shared):
    from obssplat.models.encoders.rvrt.layers import relative_position_index
    from obssplat.models.encoders.rvrt.project_attention import (
        pack_projection_reference,
        project_attention,
        project_attention_reference,
        window_bias_reference,
        window_parameters,
    )

    use_ieee_fp32()
    torch.manual_seed(23)
    x = torch.randn(2, 3, 13, 17, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(384, 128, device="cuda") / 13
    bias = torch.randn(384, device="cuda") / 3
    index = relative_position_index((wd, 8, 8)).cuda()
    table = torch.randn((2 * wd - 1) * 15 * 15, 4, device="cuda")
    args = (table, index, *shift, shared)
    from obssplat.models.encoders.rvrt.window_tail import TAIL_SHAPES

    tail = [torch.randn(s, device="cuda") for s in TAIL_SHAPES]
    additive, pw, pb, params = window_parameters(table, index, weight, bias, tail, *shift, shared)
    torch.testing.assert_close(params, torch.cat([t.flatten() for t in tail]).bfloat16(), atol=0, rtol=0)
    refw, refb = pack_projection_reference(weight, bias)
    torch.testing.assert_close(pw, refw, atol=0, rtol=0)
    torch.testing.assert_close(pb, refb, atol=0, rtol=0)
    expected = window_bias_reference(*args)
    torch.testing.assert_close(additive, expected, atol=0, rtol=0)
    out = project_attention(x, pw, pb, additive, wd, *shift)
    ref = project_attention_reference(x, refw, refb, expected, wd, *shift)
    error = (out.float() - ref.float()).abs()
    assert error.mean() < 0.00002 and error.max() < 0.009


@pytest.mark.parametrize("mode", ["inner", "linear", "outer", "final", "post"])
def test_window_tail(mode):
    normalize = mode == "inner"
    from obssplat.models.encoders.rvrt.window_tail import TAIL_SHAPES, window_tail, window_tail_reference

    use_ieee_fp32()
    torch.manual_seed(71)
    x = torch.randn(1, 2, 11, 17, 128, device="cuda", dtype=torch.bfloat16)
    base = torch.randn_like(x, dtype=torch.float32)
    params = torch.cat(
        [(torch.randn(s, device="cuda") * (s[-1] ** -0.5)).flatten() for s in TAIL_SHAPES]
    ).bfloat16()
    nw, nb, cb = (torch.randn(128, device="cuda") for _ in range(3))
    cw = nw / 2 if normalize else torch.randn(128, 128, device="cuda") / 12
    args = (x, base, params, nw, nb, 1e-5, cw, cb, normalize, 1e-6)
    if mode in ("outer", "final", "post"):
        args += (
            torch.randn_like(base),
            nw * 0.7,
            nb * 0.6,
            1.0e-5,
            mode != "outer",
            x if mode == "post" else None,
        )
    for a, r in zip(window_tail(*args), window_tail_reference(*args), strict=True):
        if r.numel():
            err = (a.float() - r.float()).abs()
            assert err.mean() < 0.00012 and err.max() < 0.032
        else:
            assert a.shape == r.shape


@torch.inference_mode()
def test_prepared_stack():
    from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv
    from obssplat.models.encoders.rvrt.norm_triton import prepare_windows
    from obssplat.models.encoders.rvrt.window_stack import window_stack, window_stack_reference

    use_ieee_fp32()
    torch.manual_seed(29)
    shape = (1, 2, 15, 11, 128)
    module = RSTBWithInputConv(3, 128, 2, 3, 4, (2, 8, 8)).eval().cuda()
    plan = prepare_windows(module, shape[1:4])
    run = torch.compile(window_stack, fullgraph=True, backend="eager")
    for _ in range(2):
        x, delta, post = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        saved = [t.clone() for t in (x, delta, post)]
        ref = window_stack_reference(x, delta, post, *plan)
        out = run(x, delta, post, *plan)
        for a, b in zip(saved, (x, delta, post), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert ref.dtype == out.dtype == torch.float32
        err = (ref - out).abs()
        # Six BF16 transformer layers; individual kernel roundings accumulate.
        assert err.mean() < 0.002 and err.max() < 0.025


@torch.inference_mode()
def test_project_attention_large_window_count():
    """Regression test: 20-frame 464x464 tiled stream exceeds CUDA's 65,535 gridDim.y limit."""
    from obssplat.models.encoders.rvrt.layers import relative_position_index
    from obssplat.models.encoders.rvrt.project_attention import (
        pack_projection_reference,
        project_attention,
        project_attention_reference,
        window_bias_reference,
    )

    use_ieee_fp32()
    torch.manual_seed(31)
    # 20 * 58 * 58 = 67,280 windows (> 65,535)
    x = torch.randn(1, 20, 464, 464, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(384, 128, device="cuda") / 13
    bias = torch.randn(384, device="cuda") / 3
    index = relative_position_index((1, 8, 8)).cuda()
    table = torch.randn(15 * 15, 4, device="cuda")
    pw, pb = pack_projection_reference(weight, bias)
    add = window_bias_reference(table, index, 0, 0, False)

    out = project_attention(x, pw, pb, add, 1, 0, 0)
    # Spot-check the final frame (window indices > 65,535) against the reference.
    ref_last = project_attention_reference(x[:, -1:], pw, pb, add, 1, 0, 0)
    err = (out[:, -1:].float() - ref_last.float()).abs()
    assert err.mean() < 0.00002 and err.max() < 0.009
