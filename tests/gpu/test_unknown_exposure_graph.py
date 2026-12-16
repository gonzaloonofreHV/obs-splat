# SPDX-License-Identifier: Apache-2.0
"""Unknown exposure replays the recording made for known exposures, with eager results."""

from __future__ import annotations

import torch
from torch import nn

from obssplat.models.clip_model import ClipModel
from obssplat.runtime.graphs import EncodeGraphs


class _ExposureModel(ClipModel):
    uses_exposure = True

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def unknown_exposure(self, frames):
        return frames.new_zeros(*frames.shape[:2], 2)

    def encode(self, frames, exposure=None):
        if exposure is None:
            exposure = self.unknown_exposure(frames)
        x = self.conv(frames.flatten(0, 1))
        return x * (1 + exposure[0, :, :1, None, None]) + exposure[0, :, 1:, None, None]


def test_unknown_exposure_shares_recording():
    torch.manual_seed(2)
    model = _ExposureModel().cuda().eval()
    graphs = EncodeGraphs()
    model._encode_graphs = graphs
    frames = [torch.rand(1, 3, 3, 9, 11, device="cuda") for _ in range(3)]
    known = torch.rand(1, 3, 2, device="cuda")
    with torch.no_grad():
        model.stream_encode(frames[0], known)  # eager first sighting, then recorded
        assert len(graphs) == 1
        for x in frames[1:]:
            expected = model.encode(x, exposure=None)
            actual = model.stream_encode(x, None)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(graphs) == 1
