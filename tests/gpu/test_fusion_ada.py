# SPDX-License-Identifier: Apache-2.0
"""Ada's packed splat-to-decoder path including halo overlap and scratch reuse."""

from __future__ import annotations

import pytest
import torch

from obssplat.utils.precision import use_ieee_fp32


@pytest.mark.parametrize("h,w", [(1, 1), (73, 201)])
@torch.inference_mode()
def test_ada_banded_fusion(h: int, w: int) -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.fusion_pair import splat_pair, splat_pair_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(56)
        dt = torch.rand(2, 2, device="cuda")
        payload = torch.randn(4, h * w, 20, device="cuda")
        ids = torch.arange(h * w, device="cuda")
        grid = 4 * torch.stack((ids % w, ids // w), -1).float()
        pos = grid[None] + dt.new_tensor([[0.25, -1.25], [1.5, 2.25], [1.0, 0.0], [0.0, 0.0]])[:, None]
        pos[0] = pos[0].flip(0)  # Displacements may cross the entire image.
        weight = torch.rand(4, h * w, device="cuda")
        weight[2:].zero_()  # A short final band must not leak into the next pair.
        shapes = [(64, 337), (64, 64), (17, 64), (192, 256)]
        weights = [torch.randn(o, i, 1, 1, device="cuda") * i**-0.5 for o, i in shapes]
        biases = [torch.randn(o, device="cuda") * 0.1 for o, _ in shapes]
        args = payload, pos, weight, dt, h, w, 16, weights, biases
        actual = torch.compile(splat_pair, backend="eager", fullgraph=True)(*args)
        expected = splat_pair_reference(*args)
        assert torch.count_nonzero(actual[1][1]) == 0
        for got, ref in zip(actual, expected, strict=True):
            diff = (got.float() - ref.float()).abs()
            assert got.dtype == ref.dtype and diff.max() < 0.032 and diff.mean() < 0.002
