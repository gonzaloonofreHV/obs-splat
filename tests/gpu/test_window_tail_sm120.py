# SPDX-License-Identifier: Apache-2.0
"""TMA weight layout and 64-channel MLP strips in the sm_120 window stack."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("group_end", [False, True])
@torch.inference_mode()
def test_slab_packing(group_end):
    from obssplat.models.encoders.rvrt.layers import relative_position_index
    from obssplat.models.encoders.rvrt.project_attention import window_parameters, window_parameters_reference
    from obssplat.models.encoders.rvrt.window_tail import TAIL_SHAPES

    torch.manual_seed(33)

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    args = (
        rand(225, 4),
        relative_position_index((1, 8, 8)).cuda(),
        rand(384, 128),
        rand(384),
        [rand(*s) for s in TAIL_SHAPES],
        0,
        4,
        False,
        rand(128, 128) if group_end else None,
        True,
    )
    packed = torch.compile(window_parameters, backend="eager", fullgraph=True)(*args)
    torch.testing.assert_close(packed, window_parameters_reference(*args), atol=0, rtol=0)


@pytest.mark.parametrize("bf16_output", [False, True])
@torch.inference_mode()
def test_sm120_window_tail(bf16_output):
    from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv
    from obssplat.models.encoders.rvrt.norm_triton import prepare_windows
    from obssplat.models.encoders.rvrt.window_stack import window_stack, window_stack_reference

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("tests sm_120 tail staging")
    use_ieee_fp32()
    torch.manual_seed(27)
    shape = (1, 2, 13, 17, 128)  # partial row tile and shifted windows
    block = RSTBWithInputConv(128, 128, 2, 2, 4, (2, 8, 8)).cuda().eval()
    plan = prepare_windows(block, shape[1:4])
    _, params, _, _ = plan
    assert params[7].shape == (644, 128)  # inner
    assert params[17].shape == (772, 128)  # group linear included
    inputs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    args = (*inputs, *plan, bf16_output)
    actual = torch.compile(window_stack, backend="eager", fullgraph=True)(*args)
    expected = window_stack_reference(*args)
    assert actual.dtype == expected.dtype
    err = (actual.float() - expected.float()).abs()
    assert err.mean() < 0.002 and err.max() < 0.05
