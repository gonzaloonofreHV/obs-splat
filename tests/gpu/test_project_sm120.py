# SPDX-License-Identifier: Apache-2.0
"""Fused sm_120 QKV projection and attention, including padding and cyclic shifts."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize(
    "wd,t,h,w,sh,sw", [(1, 2, 16, 24, 0, 0), (1, 3, 17, 19, 4, 4), (2, 2, 24, 16, 4, 4), (2, 3, 11, 21, 0, 4)]
)
@torch.inference_mode()
def test_sm120_projected_windows(wd, t, h, w, sh, sw):
    from obssplat.models.encoders.rvrt.project_attention import (
        pack_projection_reference,
        project_attention,
        project_attention_reference,
    )

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("tests sm_120 window layouts")
    use_ieee_fp32()
    torch.manual_seed(18)
    x = torch.randn(2, t, h, w, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(384, 128, device="cuda") / 14
    bias = torch.randn(384, device="cuda") / 4
    regions = (1 + bool(sh)) * (1 + bool(sw))
    add = torch.randn(regions, 4, wd * 64, wd * 64, device="cuda", dtype=x.dtype)
    args = (x, *pack_projection_reference(weight, bias), add, wd, sh, sw)
    out = torch.compile(project_attention, backend="eager", fullgraph=True)(*args)
    ref = project_attention_reference(*args)
    assert out.dtype == ref.dtype and out.is_contiguous()
    err = (out.float() - ref.float()).abs()
    assert err.mean() < 2e-5 and err.max() < 0.009
