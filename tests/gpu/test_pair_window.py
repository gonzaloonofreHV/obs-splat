# SPDX-License-Identifier: Apache-2.0
"""Comparison for a two-frame attention window with only one valid time slice."""

from __future__ import annotations

import torch


def test_partial_temporal_window():
    from obssplat.models.encoders.rvrt.project_attention import project_attention, project_attention_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(41)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    x = rand(2, 1, 16, 9, 128)
    args = (x, rand(4, 96, 128) * 0.08, rand(4, 96) * 0.2, rand(4, 4, 128, 128) * 0.1, 2, 3, 4)
    got = torch.compile(project_attention, backend="eager", fullgraph=True)(*args)
    err = (got.float() - project_attention_reference(*args).float()).abs()
    assert err.mean() < 2e-5 and err.max() < 0.009


def test_spatial_bias_tiles():
    from obssplat.models.encoders.rvrt.project_attention import project_attention, project_attention_reference
    from obssplat.utils.precision import use_ieee_fp32

    use_ieee_fp32()
    torch.manual_seed(51)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    # Enough spatial windows to stream the projection matrices with TMA.
    args = (
        rand(1, 1, 129, 127, 128),
        rand(4, 96, 128) * 0.07,
        rand(4, 96) * 0.1,
        rand(4, 4, 64, 64) * 0.1,
        1,
        4,
        4,
    )
    err = (project_attention(*args).float() - project_attention_reference(*args).float()).abs()
    assert err.mean() < 2e-5 and err.max() < 0.009
