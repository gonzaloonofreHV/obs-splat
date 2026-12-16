"""Unit tests for on-the-fly fine-tuning degradation (bicubic, exposure, camera ISP, codec)."""

from __future__ import annotations

import numpy as np
import pytest

from obssplat.finetune.config import DegradeConfig
from obssplat.finetune.degrade import (
    CodecParams,
    available_codecs,
    degrade_clip,
    demosaic,
    downsample_uint8,
    draw_plan,
    effective_n,
    encode_decode,
    expose,
    exposure_windows,
    linear_to_srgb_u8,
    mosaic,
    raw_input_bytes,
    sample_camera,
    simulate_camera,
)


def test_downsample_uint8_constant_and_shape():
    const = np.full((64, 96, 3), 137, dtype=np.uint8)
    out = downsample_uint8(const, (16, 24))
    assert out.shape == (16, 24, 3) and out.dtype == np.uint8
    assert np.all(out == 137)


def test_expose_and_effective_n():
    assert effective_n(0, 7, 20) == 1
    assert effective_n(1, 7, 20) == 3
    assert effective_n(5, 7, 20) == 7
    assert effective_n(19, 7, 20) == 1

    f = np.full((3, 16, 16, 3), 180, dtype=np.uint8)
    out = expose(f)
    assert out.shape == (16, 16, 3) and out.dtype == np.uint8
    assert np.all(out == 180)
    assert linear_to_srgb_u8(np.array([0.0, 1.0], dtype=np.float32)).tolist() == [0, 255]


def test_bayer_mosaic_demosaic_and_camera_sim_determinism():
    const = np.full((3, 16, 16, 3), 0.4, dtype=np.float32)
    recon = demosaic(mosaic(const))
    np.testing.assert_allclose(recon, const, atol=1e-6)

    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    p1 = sample_camera(rng1, "medium", 0.5)
    p2 = sample_camera(rng2, "medium", 0.5)
    assert p1 == p2
    sim1 = simulate_camera(const, p1, rng1)
    sim2 = simulate_camera(const, p2, rng2)
    assert sim1.dtype == np.uint8 and sim1.shape == const.shape
    np.testing.assert_array_equal(sim1, sim2)


def test_raw_input_bytes_protects_id3_header():
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    frames[0, 0, 0] = [73, 68, 51]  # ASCII "ID3"
    guarded = raw_input_bytes(frames)
    assert guarded[:3] == b"HD3"
    frames[0, 0, 0, 0] = 72
    assert raw_input_bytes(frames) == guarded


def test_codec_roundtrip_if_available():
    codecs = available_codecs()
    if "h264" not in codecs:
        pytest.skip("libx264 not available in FFmpeg")
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 256, size=(6, 32, 32, 3), dtype=np.uint8)
    frames[0, 0, 0] = [73, 68, 51]  # verify ID3-starting clip decodes cleanly
    out = encode_decode(frames, CodecParams("h264", crf=24, keyint=15, bframes=0, preset="superfast", lead=2))
    assert out.shape == frames.shape and out.dtype == np.uint8


@pytest.mark.parametrize("preset", ("clean", "camera", "mild", "real", "heavy"))
def test_degrade_clip_presets(preset: str):
    cfg = DegradeConfig.from_preset(preset, codec=False)
    rng = np.random.default_rng(123)
    hr = {i: rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8) for i in range(16)}
    keys = np.array([2, 6, 10, 14], dtype=np.int64)
    plan = draw_plan(rng, cfg, every=4, frames=4)
    wins = exposure_windows(keys, plan.n, 16)
    lr = degrade_clip(hr, wins, plan, scale=2, rng=rng)
    assert lr.shape == (4, 32, 32, 3) and lr.dtype == np.uint8
