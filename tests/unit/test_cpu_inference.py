from __future__ import annotations

import numpy as np
import torch

from obssplat import api
from obssplat.models.config import OBSSPLAT
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import save_weights


def test_cpu_tiled_and_exposure(tmp_path):
    torch.manual_seed(0)
    model = ObsSplat(OBSSPLAT)
    path = tmp_path / "w.safetensors"
    save_weights(path, model.state_dict(), OBSSPLAT)
    loaded = api.load_model(path, "cpu")
    frames = (np.random.default_rng(1).random((2, 48, 64, 3)) * 255).astype(np.uint8)
    out = np.concatenate(
        list(api.upscale(loaded, frames, scale=2, time_scale=1, exposure=0.5, tile=32, overlap=8, halo=4))
    )
    assert out.shape == (2, 96, 128, 3)
    assert out.dtype == np.uint8


def test_cpu_portable_fallback_without_native_ext(tmp_path, monkeypatch):
    """Hosts without a native CPU backend run CPU inference cleanly without compiling a C++ extension."""
    from obssplat.cpu import ext as cpu_ext

    monkeypatch.setattr(cpu_ext, "is_available", lambda: False)
    monkeypatch.setattr(cpu_ext, "x86_isa", lambda: None)
    torch.manual_seed(0)
    model = ObsSplat(OBSSPLAT)
    path = tmp_path / "w.safetensors"
    save_weights(path, model.state_dict(), OBSSPLAT)
    loaded = api.load_model(path, "cpu")
    frames = (np.random.default_rng(2).random((2, 24, 32, 3)) * 255).astype(np.uint8)
    out = np.concatenate(list(api.upscale(loaded, frames, scale=4, time_scale=2, exposure=0.5)))
    assert out.shape == (3, 96, 128, 3)
    assert out.dtype == np.uint8
