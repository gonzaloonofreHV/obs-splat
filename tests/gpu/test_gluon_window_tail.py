# SPDX-License-Identifier: Apache-2.0
"""Compare pipelined packed RVRT tails, including aliased scratch, to the PyTorch stack."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("depth,frames", [(1, 1), (3, 2)])
@pytest.mark.parametrize("bf16_output", [False, True])
@torch.inference_mode()
def test_window_stack_tail(depth, frames, bf16_output):
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires sm_120")
    from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv
    from obssplat.models.encoders.rvrt.norm_triton import prepare_windows
    from obssplat.models.encoders.rvrt.window_stack import window_stack, window_stack_reference

    use_ieee_fp32()
    torch.manual_seed(35)
    shape = (1, frames, 17, 19, 128)
    module = RSTBWithInputConv(128, 128, 2, depth, 4, (frames, 8, 8)).cuda().eval()
    plan = prepare_windows(module, shape[1:4])
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    post = torch.randn(shape, device="cuda") if frames == 2 else None
    args = (x, None, post, *plan, bf16_output)
    actual = window_stack(*args)
    ref = window_stack_reference(*args)
    assert actual.dtype == ref.dtype
    diff = (actual.float() - ref.float()).abs()
    assert diff.mean() < 0.002 and diff.max() < 0.05
