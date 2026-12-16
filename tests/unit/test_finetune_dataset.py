"""Unit tests for deterministic fine-tuning datasets, samplers, and DDP sharding."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from obssplat.finetune.config import DegradeConfig, ScaleSpec
from obssplat.finetune.dataset import (
    PairedFinetuneDataset,
    SamplerConfig,
    StepBatchSampler,
    SyntheticFinetuneDataset,
    WindowSampler,
    symmetric_strata,
)
from obssplat.finetune.sources import open_clip_source, open_paired_source


def _make_clip_dir(root: Path, name: str, t: int, h: int, w: int, seed: int = 0) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(t):
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(d / f"{i:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def test_symmetric_strata_every_values():
    assert symmetric_strata(1, 3) == []
    assert [s.tolist() for s in symmetric_strata(8, 3)] == [[1, 2], [3, 4, 5], [6, 7]]
    assert [s.tolist() for s in symmetric_strata(4, 3)] == [[1], [2], [3]]
    assert [s.tolist() for s in symmetric_strata(2, 3)] == [[1]]


def test_window_sampler_every_1_and_every_8():
    shapes = {"a": (40, 32, 32), "b": (50, 32, 32)}
    cfg1 = SamplerConfig(frames=6, every=1, crop=16, scale=2, taus_per_interval=3)
    s1 = WindowSampler(shapes, cfg1, seed=9)
    a = s1.sample(5)
    b = s1.sample(5)
    assert a.video == b.video and a.start == b.start and np.array_equal(a.targets, b.targets)
    interval, tau = a.interval_tau(cfg1)
    assert len(interval) == 6
    assert interval.tolist() == [0, 1, 2, 3, 4, 4]
    assert tau.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    cfg8 = SamplerConfig(frames=4, every=8, crop=16, scale=2, taus_per_interval=3)
    s8 = WindowSampler(shapes, cfg8, seed=9)
    sample8 = s8.sample(3)
    iv8, tau8 = sample8.interval_tau(cfg8)
    assert len(iv8) == 4 + 3 * 3
    assert float(tau8.min()) == 0.0 and float(tau8.max()) == 1.0


def test_synthetic_dataset_multiscale_and_fps_modes(tmp_path: Path):
    _make_clip_dir(tmp_path / "hr", "clip0", t=20, h=128, w=128, seed=1)
    src = open_clip_source(tmp_path / "hr")
    specs = (ScaleSpec(2, 0.5, crop=16, margin=8), ScaleSpec(4, 0.5, crop=16, margin=8))
    ds = SyntheticFinetuneDataset(
        src,
        specs,
        DegradeConfig.from_preset("camera"),
        seed=11,
        batch=2,
        frames=4,
        everies=(1, 2),
        fps_mode="standard",
    )
    item0 = ds[0]
    item1 = ds[1]
    assert int(item0["scale"]) == int(item1["scale"])  # whole batch shares one scale
    assert item0["lr"].shape == (4, 3, 16, 16) and item0["lr"].dtype == torch.uint8
    assert item0["lr_ctx"].shape == (4, 3, 32, 32)
    # standard fps_mode always sets exposure unknown (0, 0)
    assert torch.equal(item0["exposure"], torch.zeros(4, 2))
    # exact determinism
    again = ds[0]
    for k in item0:
        assert torch.equal(item0[k], again[k])

    # HFR mode enables known exposure metadata when unknown=0
    ds_hfr = SyntheticFinetuneDataset(
        src,
        (ScaleSpec(2, 1.0, crop=16, margin=8),),
        DegradeConfig.from_preset("clean", unknown=0.0),
        seed=11,
        batch=2,
        frames=4,
        everies=(4,),
        fps_mode="hfr",
    )
    hfr_item = ds_hfr[0]
    assert torch.all(hfr_item["exposure"][:, 1] == 1.0)
    assert torch.all(hfr_item["exposure"][:, 0] > 0.0)


def test_paired_dataset_spatial_and_spacetime(tmp_path: Path):
    _make_clip_dir(tmp_path / "hr", "scene0", t=15, h=96, w=96, seed=2)
    _make_clip_dir(tmp_path / "lr", "scene0", t=8, h=48, w=48, seed=3)
    psrc = open_paired_source(tmp_path / "hr", tmp_path / "lr")
    assert psrc.scale == 2 and psrc.every == 2
    ds = PairedFinetuneDataset(psrc, seed=5, batch=2, frames=4, crop=16, margin=8, exposure=0.5)
    item = ds[0]
    assert item["lr"].shape == (4, 3, 16, 16)
    assert item["lr_ctx"].shape == (4, 3, 32, 32)
    assert item["gt"].shape == (7, 3, 32, 32)  # 4 keyframes + 3 midpoints
    assert torch.allclose(item["exposure"][:, 0], torch.full((4,), 0.5))
    assert torch.all(item["exposure"][:, 1] == 1.0)


def test_step_batch_sampler_ddp_sharding():
    full = list(StepBatchSampler(batch=8, start=2, stop=5))
    r0 = list(StepBatchSampler(batch=8, start=2, stop=5, rank=0, world_size=2))
    r1 = list(StepBatchSampler(batch=8, start=2, stop=5, rank=1, world_size=2))
    assert len(full) == len(r0) == len(r1) == 3
    for f, a, b in zip(full, r0, r1, strict=True):
        assert a + b == f
    with pytest.raises(ValueError, match="divisible"):
        StepBatchSampler(batch=3, start=0, stop=1, rank=0, world_size=2)
