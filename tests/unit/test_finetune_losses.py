"""Unit tests for fine-tuning losses, optimizer schedule, EMA, and config serialization."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from obssplat.finetune.config import FinetuneConfig, load_config, save_config
from obssplat.finetune.losses import charbonnier, mse, reconstruction_loss
from obssplat.finetune.optim import EMA, CosineSchedule, build_optimizer, set_lr


def test_losses_fp32_and_uint8_equivalence():
    g = torch.Generator().manual_seed(0)
    pred = torch.rand(2, 3, 8, 8, generator=g, requires_grad=True)
    gt_u8 = torch.randint(0, 256, (2, 3, 8, 8), generator=g, dtype=torch.uint8)
    gt_f32 = gt_u8.float() / 255.0

    l_u8 = reconstruction_loss(pred, gt_u8, charb_weight=1.0, mse_weight=10.0, use_triton=False)
    l_f32 = charbonnier(pred, gt_f32) + 10.0 * mse(pred, gt_f32)
    assert l_u8.dtype == torch.float32
    torch.testing.assert_close(l_u8, l_f32, rtol=0, atol=1e-7)

    grad_u8 = torch.autograd.grad(l_u8, pred, retain_graph=True)[0]
    grad_f32 = torch.autograd.grad(l_f32, pred)[0]
    torch.testing.assert_close(grad_u8, grad_f32, rtol=0, atol=1e-7)


def test_charbonnier_and_mse_gradcheck():
    g = torch.Generator().manual_seed(1)
    pred = torch.rand(1, 3, 4, 4, generator=g, dtype=torch.float32, requires_grad=True)
    tgt = torch.rand(1, 3, 4, 4, generator=g, dtype=torch.float32)
    loss = charbonnier(pred, tgt) + 10.0 * mse(pred, tgt)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    # Finite-difference check on a single coordinate
    eps = 1e-4
    with torch.no_grad():
        p_plus = pred.detach().clone()
        p_minus = pred.detach().clone()
        p_plus[0, 0, 1, 2] += eps
        p_minus[0, 0, 1, 2] -= eps
        fd = (
            (charbonnier(p_plus, tgt) + 10.0 * mse(p_plus, tgt))
            - (charbonnier(p_minus, tgt) + 10.0 * mse(p_minus, tgt))
        ) / (2 * eps)
    torch.testing.assert_close(pred.grad[0, 0, 1, 2], fd, rtol=1e-3, atol=1e-4)


def test_cosine_schedule_and_ema():
    sched = CosineSchedule(steps=100, lr=1e-4, warmup=10, lr_min=1e-6)
    assert sched(0) == pytest.approx(1e-5)
    assert sched(9) == pytest.approx(1e-4)
    assert sched(99) == pytest.approx(1e-6)

    const = CosineSchedule(steps=10, lr=5e-5, warmup=0, lr_min=5e-5)
    assert all(const(i) == pytest.approx(5e-5) for i in range(10))

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.flow = nn.Linear(4, 4)
            self.head = nn.Linear(4, 4)

    m = Toy()
    ema = EMA(m, decay=0.5)
    opt = build_optimizer(m, lr=1e-3, fused=False)
    set_lr(opt, 2e-3, flow_lr_scale=0.1)
    assert {g["name"]: g["lr"] for g in opt.param_groups} == {"main": 2e-3, "flow": 2e-4}
    with torch.no_grad():
        orig = m.head.weight.clone()
        m.head.weight.add_(2.0)
    ema.update(m)
    torch.testing.assert_close(ema.model.head.weight, orig + 1.0)


def test_config_json_and_toml_roundtrip(tmp_path: Path):
    cfg = FinetuneConfig(
        weights="obssplat.safetensors",
        out_dir=str(tmp_path / "run"),
        data=str(tmp_path / "data"),
        scales=(2, 4),
        every=(1, 2),
        steps=20,
        warmup=2,
        freeze=("encoder",),
    )
    jpath = tmp_path / "cfg.json"
    save_config(cfg, jpath)
    loaded = load_config(jpath)
    assert loaded.scales == (2, 4)
    assert loaded.freeze == ("encoder.",)

    tpath = tmp_path / "cfg.toml"
    tpath.write_text(
        'weights = "obssplat.safetensors"\n'
        f'out_dir = "{tmp_path / "run"}"\n'
        f'data = "{tmp_path / "data"}"\n'
        "scales = [4]\n"
        "steps = 10\n"
        "warmup = 1\n"
        'freeze = ["encoder"]\n'
        '[degrade]\npreset = "mild"\ncodec = false\n'
    )
    tcfg = load_config(tpath, overrides={"steps": 15})
    assert tcfg.steps == 15
    assert tcfg.freeze == ("encoder.",)
    assert tcfg.degrade.preset == "mild" and not tcfg.degrade.codec
