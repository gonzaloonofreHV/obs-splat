# SPDX-License-Identifier: Apache-2.0
"""Eager render grouping changes neither window ownership nor the public output sequence."""

from __future__ import annotations

import pytest
import torch

from obssplat.models.clip_model import ClipModel
from obssplat.runtime.tiled import tiled_video


class _IndexModel(ClipModel):
    encode_window = 5
    encode_halo = (1, 1)
    render_chunk = 6
    render_byte_budget = 4 << 20

    def encode(self, frames):
        return frames.squeeze(0)

    def render(self, state, interval, tau):
        x = state[interval] + tau[:, None, None, None]
        return x.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)


@pytest.mark.parametrize("tile", [11, 32])
def test_render_batching_preserves_outputs(tile):
    model = _IndexModel()
    frames = torch.arange(7 * 3 * 13 * 23).reshape(7, 3, 13, 23).remainder(255).byte()

    def collect(padded):
        model.pad_render_chunks = padded
        return torch.cat(list(tiled_video(model, frames, 4, 3, tile=tile, overlap=2, halo=1)))

    static = collect(True)
    eager = collect(False)
    assert len(eager) == (len(frames) - 1) * 3 + 1
    torch.testing.assert_close(eager, static, atol=0, rtol=0)


def test_eager_batch_bound():
    model = _IndexModel()
    model.pad_render_chunks = False
    # Eight valid targets under a six-target maximum: two batches of four, not six and two.
    assert model.render_batch_size(2, 2, 4, 8) == 4
    # No room for two large targets; still render one. Downscaling pays for the core grid.
    assert model.render_batch_size(20, 20, 2, 8) == 1
    assert model.render_batch_size(2, 2, 4, 0) > 0  # a valid loop step for an empty selection
    model.pad_render_chunks = True
    assert model.render_batch_size(20, 20, 4, 8) == model.render_chunk
