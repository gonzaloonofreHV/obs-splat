"""CPU end-to-end tests for Finetuner: steps, freeze, exact resume, validation, and safetensors round-trip."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

import obssplat
from obssplat.finetune.config import DegradeConfig, FinetuneConfig
from obssplat.finetune.trainer import Finetuner
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import save_weights


def _tiny_config() -> ObsSplatConfig:
    return ObsSplatConfig(
        raft_iters=1,
        feat_ch=16,
        num_knots=4,
        vis_knots=4,
        motion_width=16,
        motion_depth=1,
        payload_ch=8,
        fusion_embed=16,
        decoder_width=32,
        decoder_blocks=1,
        scale_head="learned",
        exposure_cond="global",
        render_chunk=4,
    )


def _write_synthetic_dataset(root: Path, clips: int = 2, frames: int = 8, h: int = 64, w: int = 64) -> None:
    rng = np.random.default_rng(123)
    for c in range(clips):
        d = root / f"clip_{c}"
        d.mkdir(parents=True, exist_ok=True)
        for t in range(frames):
            img = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(d / f"{t:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _make_base_weights(path: Path) -> ObsSplatConfig:
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = ObsSplat(cfg)
    save_weights(path, model.state_dict(), cfg, version="0.1.0-test")
    return cfg


def test_finetune_freeze_resume_validate_and_roundtrip(tmp_path: Path):
    weights = tmp_path / "base.safetensors"
    _make_base_weights(weights)
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    _write_synthetic_dataset(train_dir, clips=2, frames=6, h=48, w=48)
    _write_synthetic_dataset(val_dir, clips=1, frames=4, h=32, w=32)

    base_kw = dict(
        weights=str(weights),
        data=str(train_dir),
        val_data=str(val_dir),
        scales=(2,),
        frames=2,
        every=(1,),
        crop=8,
        margin=4,
        degrade=DegradeConfig.from_preset("clean"),
        steps=4,
        batch=2,
        micro_batch=1,
        lr=1e-4,
        lr_min=1e-5,
        warmup=1,
        ema_decay=0.5,
        freeze=("encoder",),
        device="cpu",
        workers=0,
        log_every=2,
        val_every=2,
        save_every=2,
        export_every=2,
        preview_every=2,
        seed=7,
        validate_data=False,
    )

    # Full 4-step continuous run
    out_full = tmp_path / "run_full"
    cfg_full = FinetuneConfig(out_dir=str(out_full), **base_kw)
    t_full = Finetuner(cfg_full, log=lambda _: None)
    enc_before = {k: v.clone() for k, v in t_full.raw_model.state_dict().items() if k.startswith("encoder.")}
    flow_before = {k: v.clone() for k, v in t_full.raw_model.state_dict().items() if k.startswith("flow.")}
    dec_before = {k: v.clone() for k, v in t_full.raw_model.state_dict().items() if k.startswith("decoder.")}
    res_full = t_full.run()

    assert res_full.status == "finished" and res_full.step == 4
    assert res_full.final_weights and Path(res_full.final_weights).is_file()
    assert res_full.best_weights and Path(res_full.best_weights).is_file()
    assert (out_full / "step_2.safetensors").is_file()
    assert (out_full / "previews" / "step_000002.png").is_file()
    assert (out_full / "train.jsonl").is_file()
    assert (out_full / "valid.jsonl").is_file()

    # Frozen encoder and frozen flow must remain bit-identical; decoder must have updated.
    cur = t_full.raw_model.state_dict()
    for k, v in enc_before.items():
        assert torch.equal(cur[k], v), f"frozen parameter changed: {k}"
    for k, v in flow_before.items():
        assert torch.equal(cur[k], v), f"frozen flow changed: {k}"
    assert any(not torch.equal(cur[k], v) for k, v in dec_before.items())

    # Split 2 + 2 resumed run must match the continuous 4-step run bit for bit.
    out_res = tmp_path / "run_resumed"
    cfg_p1 = FinetuneConfig(out_dir=str(out_res), **base_kw)
    res_p1 = Finetuner(cfg_p1, log=lambda _: None).run(stop_at=2)
    assert res_p1.step == 2 and (out_res / "checkpoints" / "latest.pt").is_file()

    cfg_p2 = FinetuneConfig(out_dir=str(out_res), resume=True, **base_kw)
    t_p2 = Finetuner(cfg_p2, log=lambda _: None)
    assert t_p2.step == 2
    res_p2 = t_p2.run()
    assert res_p2.status == "finished" and res_p2.step == 4

    for k, v in t_full.ema.state_dict().items():
        torch.testing.assert_close(t_p2.ema.state_dict()[k], v, rtol=0, atol=0)

    # Exported safetensors must load cleanly via the public inference API and upscale frames.
    loaded = obssplat.load_model(res_full.final_weights, device="cpu")
    clip = np.full((2, 16, 16, 3), 120, dtype=np.uint8)
    chunks = list(obssplat.upscale(loaded, clip, scale=2, time_scale=1))
    out_frames = np.concatenate(chunks, axis=0)
    assert out_frames.shape == (2, 32, 32, 3) and out_frames.dtype == np.uint8

    # Check valid.jsonl entries parse cleanly
    vrows = [json.loads(line) for line in (out_full / "valid.jsonl").read_text().splitlines()]
    assert len(vrows) >= 2 and all("psnr_y" in r for r in vrows)


def test_finetune_paired_and_flow_unfreeze(tmp_path: Path):
    weights = tmp_path / "base.safetensors"
    _make_base_weights(weights)
    lr_dir = tmp_path / "lr"
    hr_dir = tmp_path / "hr"
    _write_synthetic_dataset(lr_dir, clips=1, frames=4, h=24, w=24)
    _write_synthetic_dataset(hr_dir, clips=1, frames=4, h=48, w=48)

    out_dir = tmp_path / "paired_run"
    cfg = FinetuneConfig(
        weights=str(weights),
        out_dir=str(out_dir),
        lr_data=str(lr_dir),
        hr_data=str(hr_dir),
        scales=(2,),
        frames=2,
        every=(1,),
        crop=8,
        margin=4,
        steps=2,
        batch=1,
        micro_batch=1,
        lr=1e-4,
        lr_min=1e-5,
        warmup=1,
        unfreeze_flow_at=1,
        flow_lr_scale=0.1,
        device="cpu",
        workers=0,
        log_every=1,
        val_every=0,
        save_every=2,
        validate_data=False,
    )
    trainer = Finetuner(cfg, log=lambda _: None)
    flow_before = {k: v.clone() for k, v in trainer.raw_model.state_dict().items() if k.startswith("flow.")}
    res = trainer.run()
    assert res.status == "finished" and res.step == 2
    assert trainer.flow_trainable
    cur = trainer.raw_model.state_dict()
    assert any(not torch.equal(cur[k], v) for k, v in flow_before.items())
    assert res.final_weights and Path(res.final_weights).is_file()
