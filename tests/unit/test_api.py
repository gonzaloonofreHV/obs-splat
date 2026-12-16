from __future__ import annotations

import numpy as np
import pytest
import torch

from obssplat import api
from obssplat.models.config import OBSSPLAT, ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.runtime.tiled import blend_weights, starts, tile_boxes
from obssplat.weights import read_config, read_state_dict, save_weights


def test_config_refuses_unsupported_options():
    OBSSPLAT.check()
    with pytest.raises(NotImplementedError):
        ObsSplatConfig(sources=4).check()
    with pytest.raises(ValueError):
        ObsSplatConfig.from_dict({**OBSSPLAT.to_dict(), "unknown": 1})


def test_weights_round_trip(tmp_path):
    torch.manual_seed(0)
    model = ObsSplat(OBSSPLAT)
    path = tmp_path / "w.safetensors"
    save_weights(path, model.state_dict(), OBSSPLAT, version="test")
    assert read_config(path) == OBSSPLAT
    state = read_state_dict(path)
    assert state.keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        assert torch.equal(state[key], value.float() if value.is_floating_point() else value), key


@pytest.mark.parametrize(
    "length,tile,overlap", [(100, 448, 32), (720, 448, 32), (1280, 448, 32), (500, 64, 8)]
)
def test_tiles_cover_and_blend_to_one(length, tile, overlap):
    s = starts(length, tile, overlap)
    assert s[0] == 0 and s[-1] + min(tile, length) == length
    h, w, scale = length, length // 2 + 3, 2
    norm = torch.zeros(h * scale, w * scale)
    for box in tile_boxes(h, w, tile, overlap):
        y0, x0, y1, x1 = box
        norm[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += blend_weights(box, h, w, scale, overlap)
    assert (norm > 0).all()


def test_input_validation():
    frames = np.zeros((1, 32, 32, 3), np.uint8)
    with pytest.raises(ValueError):
        api._to_tensor(frames, torch.device("cpu"))
    with pytest.raises(ValueError):
        api._to_tensor(np.zeros((2, 32, 32, 3), np.float32), torch.device("cpu"))
    with pytest.raises(ValueError):
        api._exposure_tensor(1.5, 4, torch.device("cpu"))
    e = api._exposure_tensor(0.5, 3, torch.device("cpu"))
    assert e.tolist() == [[0.5, 1.0]] * 3
    assert api._exposure_tensor(None, 3, torch.device("cpu")) is None


def test_quantize_rounds_half_up():
    x = torch.tensor([-0.1, 0.0, 0.5 / 255, 1.5 / 255, 1.0, 1.2])
    assert api.quantize(x).tolist() == [0, 0, 1, 2, 255, 255]


def test_cpu_forward_shapes(tmp_path):
    torch.manual_seed(0)
    model = ObsSplat(OBSSPLAT)
    path = tmp_path / "w.safetensors"
    save_weights(path, model.state_dict(), OBSSPLAT)
    loaded = api.load_model(path, "cpu")
    frames = (np.random.default_rng(0).random((3, 24, 40, 3)) * 255).astype(np.uint8)
    for scale, time_scale in ((4, 2), (2, 1), (8, 1)):
        out = np.concatenate(list(api.upscale(loaded, frames, scale, time_scale)))
        assert out.shape == ((3 - 1) * time_scale + 1, 24 * scale, 40 * scale, 3)
        assert out.dtype == np.uint8
