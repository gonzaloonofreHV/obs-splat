from __future__ import annotations

import numpy as np
import pytest
import torch

from obssplat import api
from obssplat.models.config import OBSSPLAT
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import save_weights


def _model(tmp_path):
    torch.manual_seed(0)
    model = ObsSplat(OBSSPLAT)
    with torch.no_grad():  # non-trivial outputs of every zero-initialised head
        model.decoder.head.weight.normal_(0, 1e-2)
        for conv in (model.motion.coeff, model.motion.vis):
            conv.weight.normal_(0, 1e-2)
            conv.bias.normal_(0, 1e-1)
        for gda in model.encoder.rvrt.deform_align.values():
            gda.conv_offset[-1].weight.normal_(0, 1e-2)
    path = tmp_path / "w.safetensors"
    save_weights(path, model.state_dict(), OBSSPLAT)
    return api.load_model(path, "cpu")


@pytest.mark.parametrize("intervals", [(0, 2), (2, 3), (4, 5), (5, 5)])
def test_encode_for_intervals_renders_the_same(tmp_path, intervals):
    """``encode(..., intervals=[i0, i1])`` (the per-frame tails on frames i0 .. i1 + 1 only) renders the targets of
    those intervals exactly as the full encode."""
    model = _model(tmp_path)
    frames = torch.from_numpy(np.random.default_rng(4).random((1, 7, 3, 24, 40)).astype(np.float32))
    exposure = torch.tensor([[[0.5, 1.0]] * 7])
    with torch.no_grad():
        full = model.encode(frames, exposure=exposure)
        part = model.encode(frames, exposure=exposure, intervals=intervals)
        i0, i1 = intervals
        interval = torch.arange(i0, i1 + 1).repeat_interleave(2)
        tau = torch.tensor([0.0, 0.5]).repeat(i1 - i0 + 1)
        for scale in (4, 8):
            a = model.render(full, interval, tau, scale=scale)
            b = model.render(part, interval, tau, scale=scale)
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_streaming_windows_with_trained_heads_match_independent_windows(tmp_path):
    """Streaming windows (shared flows / shallow features, per-frame tails on the rendered frames only) match
    independently and fully encoded windows with non-zero motion heads (within 2 LSB from ATen / BF16
    reduction order across batch sizes)."""
    model = _model(tmp_path)
    model.encode_window = 6
    frames = (np.random.default_rng(5).random((10, 24, 40, 3)) * 255).astype(np.uint8)
    shared = np.concatenate(list(api.upscale(model, frames, scale=4, time_scale=2, exposure=0.5)))
    model.share_windows = False
    independent = np.concatenate(list(api.upscale(model, frames, scale=4, time_scale=2, exposure=0.5)))
    assert shared.shape == independent.shape == (19, 96, 160, 3)
    diff = np.abs(shared.astype(np.int16) - independent.astype(np.int16))
    assert int(diff.max()) <= 2 and float(diff.mean()) < 1e-2
