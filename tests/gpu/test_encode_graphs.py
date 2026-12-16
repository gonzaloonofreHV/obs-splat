# SPDX-License-Identifier: Apache-2.0
"""Recorded window encodes recompute every window from its own inputs, exactly like eager encode."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from obssplat.models.clip_model import ClipModel
from obssplat.runtime.graphs import EncodeGraphs


class _ConvModel(ClipModel):
    uses_exposure = True

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.calls = 0

    def encode(self, frames, exposure=None):
        self.calls += 1
        x = self.conv(frames.flatten(0, 1)).relu()
        if exposure is not None:
            x = x * exposure[0, :, :1, None, None]
        return {"feats": x.cumsum(-1), "mean": x.mean((-2, -1))}


def _eager(model, frames, exposure):
    graphs, model._encode_graphs = model._encode_graphs, None
    try:
        out = model.stream_encode(frames, exposure)
        return {k: v.clone() for k, v in out.items()}
    finally:
        model._encode_graphs = graphs


@pytest.mark.parametrize("cropped", [False, True])
def test_replay_matches_eager(cropped):
    torch.manual_seed(5)
    model = _ConvModel().cuda().eval()
    model._encode_graphs = EncodeGraphs()
    clips = torch.rand(4, 6, 3, 21, 37, device="cuda")
    exposures = torch.rand(4, 1, 6, 2, device="cuda")
    with torch.no_grad():
        for clip, exposure in zip(clips, exposures, strict=True):
            frames = clip[:, :, 2:19, 3:30] if cropped else clip
            frames = frames.unsqueeze(0)
            expected = _eager(model, frames, exposure)
            out = model.stream_encode(frames, exposure)
            for key, value in expected.items():
                torch.testing.assert_close(out[key], value, rtol=0, atol=0)
    assert len(model._encode_graphs) == 1


def test_signatures_and_bounds():
    model = _ConvModel().cuda().eval()
    graphs = EncodeGraphs(max_graphs=2)
    model._encode_graphs = graphs
    frames = torch.rand(1, 3, 3, 8, 8, device="cuda")
    exposure = torch.rand(1, 3, 2, device="cuda")
    with torch.no_grad():
        model.stream_encode(frames, exposure)
        model.stream_encode(frames, None)  # unknown exposure: its own recording
        assert len(graphs) == 2
        model.stream_encode(frames[:, :2].contiguous(), exposure[:, :2].contiguous())
        assert len(graphs) == 2  # least recently used dropped
        # Gradients, training and large frames stay eager.
        calls = model.calls
        with torch.enable_grad():
            model.stream_encode(frames, exposure)
        model.train()
        model.stream_encode(frames, exposure)
        model.eval()
        big = torch.zeros(1, 2, 3, 512, 512, device="cuda")
        assert not EncodeGraphs.eligible(model, big)
        assert model.calls == calls + 2
        # Moving the parameters invalidates every recording.
        model.to(memory_format=torch.channels_last)
        assert len(graphs) == 0
