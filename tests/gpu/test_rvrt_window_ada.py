# SPDX-License-Identifier: Apache-2.0
"""Compare Ada's fused RVRT window stacks with their PyTorch expression."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("depth,bf16_output", [(1, False), (2, True), (2, False)])
@torch.inference_mode()
def test_ada_windows(depth: int, bf16_output: bool) -> None:
    from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv
    from obssplat.models.encoders.rvrt.norm_triton import prepare_windows
    from obssplat.models.encoders.rvrt.window_stack import window_stack, window_stack_reference

    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(47)
        shape = (1, depth, 19, 13, 128)  # partial spatial and row tiles
        module = RSTBWithInputConv(128, 128, 2, 2, 4, (depth, 8, 8)).cuda().eval()
        plan = prepare_windows(module, shape[1:4])
        inputs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        args = (*inputs, *plan, bf16_output)
        actual = torch.compile(window_stack, backend="eager", fullgraph=True)(*args)
        expected = window_stack_reference(*args)
        assert actual.dtype == expected.dtype
        err = (actual.float() - expected.float()).abs()
        assert err.mean() < 0.002 and err.max() < 0.05
