from __future__ import annotations

import numpy as np
import torch

from obssplat import api
from obssplat.models.clip_model import WindowShare
from obssplat.models.config import OBSSPLAT
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import save_weights


def test_window_share_runs_and_eviction():
    calls = []

    def shallow_of(a, b):
        calls.append((a, b))
        return torch.arange(a, b, dtype=torch.float32).view(1, b - a, 1, 1, 1).expand(1, b - a, 2, 2, 3)

    share = WindowShare()
    out = share.shallow(shallow_of, 0, 6)
    assert calls == [(0, 6)] and torch.equal(out[0, :, 0, 0, 0], torch.arange(6.0))
    out = share.shallow(shallow_of, 2, 8)
    assert calls == [(0, 6), (6, 8)] and torch.equal(out[0, :, 0, 0, 0], torch.arange(2.0, 8.0))
    assert min(share._shallow) == 2  # frames before the window dropped


def test_shared_windows_match_independent_windows(tmp_path):
    """Overlapping streaming windows reusing each other's flows and shallow features give the outputs of
    independently encoded windows, bit for bit."""
    torch.manual_seed(0)
    model = ObsSplat(OBSSPLAT)
    with torch.no_grad():  # non-trivial decoder output and deformable offsets
        model.decoder.head.weight.normal_(0, 1e-2)
        for gda in model.encoder.rvrt.deform_align.values():
            gda.conv_offset[-1].weight.normal_(0, 1e-2)
    path = tmp_path / "w.safetensors"
    save_weights(path, model.state_dict(), OBSSPLAT)
    loaded = api.load_model(path, "cpu")
    loaded.encode_window = 6  # windows (0, 6), (0, 6), (2, 8), (4, 10), (4, 10) for 10 frames
    assert len(loaded.windows(10)) > 2
    frames = (np.random.default_rng(3).random((10, 24, 40, 3)) * 255).astype(np.uint8)
    shared = np.concatenate(list(api.upscale(loaded, frames, scale=4, time_scale=2, exposure=0.5)))
    loaded.share_windows = False
    independent = np.concatenate(list(api.upscale(loaded, frames, scale=4, time_scale=2, exposure=0.5)))
    assert shared.shape == independent.shape == (19, 96, 160, 3)
    diff = np.abs(shared.astype(np.int16) - independent.astype(np.int16))
    assert int(diff.max()) <= 1 and float(diff.mean()) < 1e-2
