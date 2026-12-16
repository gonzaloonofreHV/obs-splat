"""Unit tests for optional TensorBoard and Weights & Biases fine-tuning loggers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from obssplat.finetune.config import DegradeConfig, FinetuneConfig
from obssplat.finetune.loggers import (
    CompositeLogger,
    LoggerConfig,
    TensorBoardLogger,
    WandbLogger,
    build_logger,
)
from obssplat.finetune.trainer import Finetuner
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import save_weights

HAS_TB = importlib.util.find_spec("tensorboard") is not None
HAS_WANDB = importlib.util.find_spec("wandb") is not None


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


def _write_synthetic_dataset(root: Path, clips: int = 1, frames: int = 6, h: int = 48, w: int = 48) -> None:
    rng = np.random.default_rng(19)
    for c in range(clips):
        d = root / f"clip_{c}"
        d.mkdir(parents=True, exist_ok=True)
        for t in range(frames):
            img = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(d / f"{t:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def test_logger_config_roundtrip_and_disabled_rank(tmp_path: Path):
    cfg = LoggerConfig(
        tensorboard=True,
        tb_dir=str(tmp_path / "custom_tb"),
        wandb=True,
        wandb_project="proj",
        wandb_name="run1",
        wandb_tags=("lora", "x4"),
        wandb_mode="offline",
    )
    rebuilt = LoggerConfig.from_dict(cfg.to_dict())
    assert rebuilt == cfg

    with pytest.raises(ValueError, match="wandb_mode"):
        LoggerConfig(wandb_mode="invalid")

    # Non-main DDP rank (enabled=False) must create no backends and write no directories.
    noop = build_logger(cfg, out_dir=tmp_path, run_config={}, enabled=False)
    assert isinstance(noop, CompositeLogger)
    assert noop.backends == []
    assert noop.wandb_run_id is None
    assert not (tmp_path / "custom_tb").exists()


@pytest.mark.skipif(not HAS_TB, reason="tensorboard not installed")
def test_tensorboard_logger_writes_readable_events(tmp_path: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tb_dir = tmp_path / "tb"
    logger = TensorBoardLogger(tb_dir)
    logger.log_config({"lr": 1e-4}, summary={"trainable_params": 1234})
    logger.log_scalars({"train/loss": 0.42, "train/lr": 1e-4, "bad/nan": float("nan")}, step=1)
    logger.log_scalars({"train/loss": 0.31, "val/psnr_y": 32.5}, step=2)
    img = np.full((16, 48, 3), 180, dtype=np.uint8)
    logger.log_image("preview/compare", img, step=2, caption="step 2")
    logger.close()

    ea = EventAccumulator(str(tb_dir))
    ea.Reload()
    tags = ea.Tags()
    assert "train/loss" in tags["scalars"]
    assert "val/psnr_y" in tags["scalars"]
    assert "bad/nan" not in tags["scalars"]
    loss_vals = [(e.step, round(e.value, 4)) for e in ea.Scalars("train/loss")]
    assert loss_vals == [(1, 0.42), (2, 0.31)]
    assert "preview/compare" in tags["images"]


@pytest.mark.skipif(not HAS_WANDB, reason="wandb not installed")
def test_wandb_logger_offline_and_resume_id(tmp_path: Path):
    lcfg = LoggerConfig(
        wandb=True,
        wandb_project="obssplat-unit",
        wandb_name="offline-test",
        wandb_tags=("unit",),
        wandb_mode="offline",
    )
    wb = WandbLogger(lcfg, out_dir=tmp_path, run_config={"steps": 2})
    run_id = wb.run_id
    assert run_id is not None and len(run_id) > 0
    wb.log_config({"steps": 2}, summary={"trainable_params": 42})
    wb.log_scalars({"train/loss": 0.5, "train/lr": 1e-4}, step=1)
    wb.log_image("preview/compare", np.zeros((16, 48, 3), dtype=np.uint8), step=1, caption="s1")
    wb.close()

    wb2 = WandbLogger(lcfg, out_dir=tmp_path, run_config={"steps": 4}, run_id=run_id)
    assert wb2.run_id == run_id
    wb2.log_scalars({"train/loss": 0.4}, step=2)
    wb2.close()


@pytest.mark.skipif(not (HAS_TB and HAS_WANDB), reason="tensorboard and wandb required")
def test_finetuner_logs_tensorboard_and_resumes_offline_wandb(tmp_path: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    torch.manual_seed(0)
    cfg_m = _tiny_config()
    base_weights = tmp_path / "base.safetensors"
    save_weights(base_weights, ObsSplat(cfg_m).state_dict(), cfg_m, version="0.1.0-test")
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    _write_synthetic_dataset(train_dir, clips=1, frames=6, h=48, w=48)
    _write_synthetic_dataset(val_dir, clips=1, frames=4, h=32, w=32)

    out_dir = tmp_path / "logged_run"
    log_cfg = LoggerConfig(
        tensorboard=True,
        wandb=True,
        wandb_project="obssplat-unit",
        wandb_name="resume-check",
        wandb_mode="offline",
    )
    common = dict(
        weights=str(base_weights),
        out_dir=str(out_dir),
        data=str(train_dir),
        val_data=str(val_dir),
        scales=(2,),
        frames=2,
        every=(1,),
        crop=8,
        margin=4,
        degrade=DegradeConfig.from_preset("clean"),
        steps=4,
        batch=1,
        micro_batch=1,
        lr=1e-4,
        lr_min=1e-5,
        warmup=1,
        logging=log_cfg,
        device="cpu",
        workers=0,
        log_every=2,
        val_every=2,
        save_every=2,
        preview_every=2,
        seed=5,
        validate_data=False,
    )

    t1 = Finetuner(FinetuneConfig(**common), log=lambda _: None)
    run_id_1 = t1.metrics_logger.wandb_run_id
    assert run_id_1 is not None
    r1 = t1.run(stop_at=2)
    assert r1.step == 2

    ckpt = torch.load(out_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["wandb_run_id"] == run_id_1

    t2 = Finetuner(FinetuneConfig(resume=True, **common), log=lambda _: None)
    assert t2.metrics_logger.wandb_run_id == run_id_1
    r2 = t2.run()
    assert r2.status == "finished" and r2.step == 4

    ea = EventAccumulator(str(out_dir / "tb"))
    ea.Reload()
    scalars = set(ea.Tags()["scalars"])
    assert {"train/loss", "train/lr", "train/grad_norm", "val/psnr_y"}.issubset(scalars)
    assert "preview/compare" in ea.Tags()["images"]
