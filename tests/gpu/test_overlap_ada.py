# SPDX-License-Identifier: Apache-2.0
"""Overlap inputs must be refreshed on every graph replay, including clamped tails."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.clip_model import ClipModel
from obssplat.runtime.graphs import EncodeGraphs
from obssplat.utils.precision import use_ieee_fp32


class _WindowModel(ClipModel):
    uses_exposure = True
    encode_window = 8
    encode_halo = (2, 2)
    pad_render_chunks = False
    render_chunk = 3

    def unknown_exposure(self, frames):
        return frames.new_zeros(1, frames.shape[1], 2)

    def _encode_overlap(self, frames, exposure, prefix, owned):
        start = 0 if prefix is None else prefix.shape[1]
        new = frames[:, start:] + exposure[:, start:, :1, None, None]
        features = new if prefix is None else torch.cat((prefix, new), 1)
        # Include both ends of the context in each output, even when the
        # local state starts at the first owned frame.
        state = (features + features[:, :1] + features[:, -1:])[:, owned[0] :]
        return state, features, owned[0]

    def encode(self, frames, exposure=None):
        features = frames if exposure is None else frames + exposure[:, :, :1, None, None]
        return features + features[:, :1] + features[:, -1:]

    def render(self, state, interval, tau):
        return state[0, interval] + tau[:, None, None, None]


@pytest.mark.parametrize("length", [9, 13, 24])
@torch.no_grad()
def test_overlap_replay(length: int) -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    model = _WindowModel().eval()
    graphs = EncodeGraphs()
    for step in range(3):
        frames = torch.arange(length, device="cuda", dtype=torch.float32)[:, None, None, None] + step * 10
        exposure = None if step == 1 else torch.ones(length, 2, device="cuda") * (step + 1)
        model._encode_graphs = None
        expected = list(model.video(frames, 4, 2, exposure))
        model._encode_graphs = graphs
        actual = list(model.video(frames, 4, 2, exposure))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(graphs) >= 2


@torch.inference_mode()
def test_temporal_plane_slice() -> None:
    if torch.cuda.get_device_capability() not in ((8, 0), (8, 6), (8, 9)):
        pytest.skip("requires Ampere or Ada")
    from obssplat.models.encoders.rvrt.branch_hopper import convolve, planes_reference

    use_ieee_fp32()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(13)
        bank = torch.randn(5, 10, 11, 17, 128, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn(128, 640, 3, 3, device="cuda") * 0.01
        bias = torch.randn(128, device="cuda") * 0.1
        args = bank[:, 2:8], weight, bias, 2, 5
        projected = torch.compile(convolve, backend="eager", fullgraph=True)(*args)
        error = (projected.float() - planes_reference(*args).float()).abs()
        assert error.mean() < 1e-5 and error.max() < 0.032
        torch.testing.assert_close(
            projected, convolve(bank[:, 2:8].contiguous(), weight, bias, 2, 5), atol=0, rtol=0
        )
