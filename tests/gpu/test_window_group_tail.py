# SPDX-License-Identifier: Apache-2.0
"""Group-to-group projections in the prepared RVRT window stack."""

from __future__ import annotations

import pytest
import torch


@torch.inference_mode()
def test_group_tail_on_partial_tiles():
    from obssplat.models.encoders.rvrt.layers import RSTBWithInputConv
    from obssplat.models.encoders.rvrt.norm_triton import prepare_windows
    from obssplat.models.encoders.rvrt.window_stack import window_stack, window_stack_reference
    from obssplat.utils.precision import use_ieee_fp32

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("tests Hopper weight descriptors")
    use_ieee_fp32()
    torch.manual_seed(17)
    shape = (1, 2, 9, 19, 128)
    block = RSTBWithInputConv(128, 128, 2, 2, 4, (2, 8, 8)).cuda().eval()
    plan = prepare_windows(block, shape[1:4])
    inputs = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    args = (*inputs, *plan)
    actual = window_stack(*args)
    ref = window_stack_reference(*args)
    assert actual.dtype == ref.dtype == torch.float32
    err = (actual - ref).abs()
    assert err.mean() < 0.002 and err.max() < 0.05


@torch.inference_mode()
def test_group_filter_slabs():
    from obssplat.models.encoders.rvrt.layers import relative_position_index
    from obssplat.models.encoders.rvrt.project_attention import window_parameters, window_parameters_reference
    from obssplat.models.encoders.rvrt.window_tail import TAIL_SHAPES

    torch.manual_seed(7)

    def rand(*shape):
        return torch.randn(*shape, device="cuda")

    args = (
        rand(225, 4),
        relative_position_index((1, 8, 8)).cuda(),
        rand(384, 128),
        rand(384),
        [rand(*shape) for shape in TAIL_SHAPES],
        4,
        4,
        False,
        rand(128, 128),
    )
    packed = torch.compile(window_parameters, backend="eager", fullgraph=True)(*args)[-1]
    torch.testing.assert_close(packed, window_parameters_reference(*args)[-1], atol=0, rtol=0)
