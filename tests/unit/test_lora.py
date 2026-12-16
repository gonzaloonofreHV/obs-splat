"""Unit tests for native LoRA adapters: math parity, safetensors v1 I/O, merging, resume, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

import obssplat
from obssplat.cli import main as cli_main
from obssplat.diagnostics import format_system_info, system_info
from obssplat.finetune.config import DegradeConfig, FinetuneConfig, load_config
from obssplat.finetune.trainer import Finetuner
from obssplat.lora import (
    LORA_FORMAT,
    LORA_FORMAT_VERSION,
    LoraConfig,
    LoRAConv2d,
    LoRALinear,
    count_parameters,
    inject_lora,
    lora_state_dict,
    merge_lora_files,
    merge_lora_into_state_dict,
    merged_state_dict,
    parse_lora_spec,
    read_lora_metadata,
    read_lora_state_dict,
    resolve_lora_modules,
    save_lora,
)
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import read_config, read_state_dict, save_weights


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


def _make_base_weights(path: Path, cfg: ObsSplatConfig | None = None) -> ObsSplatConfig:
    torch.manual_seed(0)
    cfg = cfg or _tiny_config()
    model = ObsSplat(cfg)
    save_weights(path, model.state_dict(), cfg, version="0.1.0-test")
    return cfg


def _write_synthetic_dataset(root: Path, clips: int = 2, frames: int = 6, h: int = 48, w: int = 48) -> None:
    rng = np.random.default_rng(77)
    for c in range(clips):
        d = root / f"clip_{c}"
        d.mkdir(parents=True, exist_ok=True)
        for t in range(frames):
            img = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(d / f"{t:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def test_lora_linear_and_conv2d_exact_forward_backward_and_merge():
    torch.manual_seed(42)

    # 1. LoRALinear
    lin = nn.Linear(12, 8)
    lora_lin = LoRALinear(lin, rank=4, alpha=8.0, dropout=0.0)
    x = torch.randn(3, 12)
    # Zero-init B must match base bit-for-bit.
    torch.testing.assert_close(lora_lin(x), lin(x), rtol=0, atol=0)
    torch.testing.assert_close(lora_lin.weight, lin.weight, rtol=0, atol=0)

    # Non-zero B must match merged weight and direct .weight access exactly.
    with torch.no_grad():
        lora_lin.lora_B.normal_(std=0.2)
    y_lora = lora_lin(x)
    y_direct = torch.nn.functional.linear(x, lora_lin.weight, lora_lin.bias)
    merged_lin = nn.Linear(12, 8)
    with torch.no_grad():
        merged_lin.weight.copy_(lin.weight + lora_lin.delta_weight())
        merged_lin.bias.copy_(lin.bias)
    y_merged = merged_lin(x)
    torch.testing.assert_close(y_lora, y_merged, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(y_direct, y_merged, rtol=1e-6, atol=1e-6)

    # Gradients flow through both forward() and direct .weight access.
    y_lora.pow(2).mean().backward()
    gA1, gB1 = lora_lin.lora_A.grad.clone(), lora_lin.lora_B.grad.clone()
    assert lora_lin.base_weight.grad is None
    lora_lin.zero_grad()
    torch.nn.functional.linear(x, lora_lin.weight, lora_lin.bias).pow(2).mean().backward()
    torch.testing.assert_close(lora_lin.lora_A.grad, gA1, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(lora_lin.lora_B.grad, gB1, rtol=1e-5, atol=1e-6)

    # 2. LoRAConv2d (1x1 and 3x3)
    for ksize, pad in ((1, 0), (3, 1)):
        conv = nn.Conv2d(10, 14, kernel_size=ksize, padding=pad)
        lora_conv = LoRAConv2d(conv, rank=4, alpha=6.0, dropout=0.0)
        inp = torch.randn(2, 10, 9, 11)
        torch.testing.assert_close(lora_conv(inp), conv(inp), rtol=0, atol=0)

        with torch.no_grad():
            lora_conv.lora_B.normal_(std=0.15)
        y_c = lora_conv(inp)
        y_dir = torch.nn.functional.conv2d(inp, lora_conv.weight, lora_conv.bias, padding=pad)
        m_conv = nn.Conv2d(10, 14, kernel_size=ksize, padding=pad)
        with torch.no_grad():
            m_conv.weight.copy_(conv.weight + lora_conv.delta_weight())
            m_conv.bias.copy_(conv.bias)
        y_m = m_conv(inp)
        torch.testing.assert_close(y_c, y_m, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(y_dir, y_m, rtol=1e-5, atol=1e-5)

        y_c.pow(2).mean().backward()
        gA, gB = lora_conv.lora_A.grad.clone(), lora_conv.lora_B.grad.clone()
        assert lora_conv.base_weight.grad is None
        lora_conv.zero_grad()
        torch.nn.functional.conv2d(inp, lora_conv.weight, lora_conv.bias, padding=pad).pow(
            2
        ).mean().backward()
        torch.testing.assert_close(lora_conv.lora_A.grad, gA, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(lora_conv.lora_B.grad, gB, rtol=1e-5, atol=1e-5)


def test_lora_presets_and_config_mismatch(tmp_path: Path):
    cfg = _tiny_config()
    model = ObsSplat(cfg)

    dec_mods = resolve_lora_modules(model, ("decoder",))
    att_mods = resolve_lora_modules(model, ("attention",))
    def_mods = resolve_lora_modules(model, ("default",))
    all_mods = resolve_lora_modules(model, ("all",))

    assert dec_mods and all(
        m.startswith(("decoder.", "fusion.", "scale_head.", "payload.")) for m in dec_mods
    )
    assert att_mods and all(not m.startswith("flow.") for m in att_mods)
    assert set(dec_mods).issubset(set(def_mods))
    assert set(def_mods).issubset(set(all_mods))
    assert all(not m.startswith("flow.") for m in all_mods)

    lcfg = LoraConfig(enabled=True, rank=4, alpha=8.0, targets=("decoder",))
    injected = inject_lora(model, lcfg)
    assert injected == dec_mods
    trainable, total = count_parameters(model)
    assert 0 < trainable < total

    # Save and verify obssplat_lora v1 metadata
    lora_path = tmp_path / "adapter.lora.safetensors"
    save_lora(lora_path, lora_state_dict(model), lcfg, cfg, version="0.1.0+lora1")
    meta = read_lora_metadata(lora_path)
    assert meta["format"] == LORA_FORMAT
    assert meta["format_version"] == LORA_FORMAT_VERSION
    assert json.loads(meta["lora_config"])["rank"] == 4

    # Cross-format validation: base weights must be rejected by read_lora_metadata and vice versa.
    base_path = tmp_path / "base.safetensors"
    _make_base_weights(base_path, cfg)
    with pytest.raises(ValueError, match="not an ObsSplat LoRA file"):
        read_lora_metadata(base_path)
    with pytest.raises(ValueError, match="not an ObsSplat weights file"):
        read_config(lora_path)

    # Mismatched base model config must be rejected on merge.
    other_cfg = ObsSplatConfig(
        raft_iters=1,
        feat_ch=16,
        num_knots=4,
        vis_knots=4,
        motion_width=16,
        motion_depth=1,
        payload_ch=8,
        fusion_embed=16,
        decoder_width=64,
        decoder_blocks=1,
        scale_head="learned",
        exposure_cond="global",
    )
    lora_sd, lora_meta = read_lora_state_dict(lora_path)
    with pytest.raises(ValueError, match="different model config"):
        merge_lora_into_state_dict(read_state_dict(base_path), lora_sd, lora_meta, base_cfg=other_cfg)


def test_lora_unmerged_vs_load_model_vs_merge_files_and_stacking(tmp_path: Path):
    base_path = tmp_path / "base.safetensors"
    cfg = _make_base_weights(base_path)
    base_sd = read_state_dict(base_path)

    def _make_adapter(seed: int, targets: tuple[str, ...], fname: str) -> tuple[Path, ObsSplat]:
        torch.manual_seed(seed)
        m = ObsSplat(cfg)
        m.load_state_dict(base_sd)
        lcfg = LoraConfig(enabled=True, rank=4, alpha=8.0, targets=targets)
        inject_lora(m, lcfg)
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, (LoRALinear, LoRAConv2d)):
                    mod.lora_B.normal_(std=0.05)
        out = tmp_path / fname
        save_lora(out, lora_state_dict(m), lcfg, cfg, version=f"test-{seed}")
        return out, m

    path_a, model_a = _make_adapter(11, ("default",), "a.lora.safetensors")
    path_b, _model_b = _make_adapter(22, ("decoder",), "b.lora.safetensors")

    # merged_state_dict on in-memory LoRA model must match merge_lora_files on disk exactly.
    mem_merged = merged_state_dict(model_a)
    disk_merged_path = merge_lora_files(base_path, [path_a], tmp_path / "merged_a.safetensors")
    disk_merged = read_state_dict(disk_merged_path)
    assert set(mem_merged.keys()) == set(disk_merged.keys())
    for k in mem_merged:
        torch.testing.assert_close(mem_merged[k], disk_merged[k], rtol=0, atol=0)

    # Upscale output parity: load_model(base, lora=path_a) == load_model(merged_a)
    rng = np.random.default_rng(3)
    clip = rng.integers(20, 235, size=(2, 16, 16, 3), dtype=np.uint8)
    m_base = obssplat.load_model(base_path, device="cpu")
    m_zero = obssplat.load_model(base_path, device="cpu", lora=path_a, lora_scale=0.0)
    m_load_a = obssplat.load_model(base_path, device="cpu", lora=path_a)
    m_merged_a = obssplat.load_model(disk_merged_path, device="cpu")

    out_base = np.concatenate(list(obssplat.upscale(m_base, clip, scale=2, time_scale=1)), axis=0)
    out_zero = np.concatenate(list(obssplat.upscale(m_zero, clip, scale=2, time_scale=1)), axis=0)
    out_load_a = np.concatenate(list(obssplat.upscale(m_load_a, clip, scale=2, time_scale=1)), axis=0)
    out_merged_a = np.concatenate(list(obssplat.upscale(m_merged_a, clip, scale=2, time_scale=1)), axis=0)

    np.testing.assert_array_equal(out_zero, out_base)
    np.testing.assert_array_equal(out_load_a, out_merged_a)
    assert not np.array_equal(out_load_a, out_base)

    # Multi-LoRA stacking with PATH:SCALE syntax
    p_parsed, s_parsed = parse_lora_spec(f"{path_a}:0.6", default_scale=1.0)
    assert p_parsed == path_a and abs(s_parsed - 0.6) < 1e-12
    stacked_path = merge_lora_files(
        base_path, [f"{path_a}:0.6", f"{path_b}:0.4"], tmp_path / "stacked.safetensors"
    )
    m_stack_mem = obssplat.load_model(base_path, device="cpu", lora=[f"{path_a}:0.6", f"{path_b}:0.4"])
    m_stack_disk = obssplat.load_model(stacked_path, device="cpu")
    out_sm = np.concatenate(list(obssplat.upscale(m_stack_mem, clip, scale=2, time_scale=1)), axis=0)
    out_sd = np.concatenate(list(obssplat.upscale(m_stack_disk, clip, scale=2, time_scale=1)), axis=0)
    np.testing.assert_array_equal(out_sm, out_sd)


def test_lora_finetune_exact_resume_save_merged_and_cli(tmp_path: Path, capsys):
    base_path = tmp_path / "base.safetensors"
    _make_base_weights(base_path)
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    _write_synthetic_dataset(train_dir, clips=2, frames=6, h=48, w=48)
    _write_synthetic_dataset(val_dir, clips=1, frames=4, h=32, w=32)

    lora_cfg = LoraConfig(enabled=True, rank=4, alpha=4.0, targets=("default",), save_merged=True)
    common = dict(
        weights=str(base_path),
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
        lr=5e-4,
        lr_min=1e-5,
        warmup=1,
        ema_decay=0.5,
        lora=lora_cfg,
        device="cpu",
        workers=0,
        log_every=2,
        val_every=2,
        save_every=2,
        export_every=2,
        preview_every=2,
        seed=9,
        validate_data=False,
    )

    # 1. Continuous 4-step LoRA run
    out_full = tmp_path / "lora_full"
    t_full = Finetuner(FinetuneConfig(out_dir=str(out_full), **common), log=lambda _: None)
    base_before = {
        k: v.clone()
        for k, v in t_full.raw_model.state_dict().items()
        if not k.endswith((".lora_A", ".lora_B"))
    }
    res_full = t_full.run()
    assert res_full.status == "finished" and res_full.step == 4
    assert res_full.final_weights and res_full.final_weights.endswith("final.lora.safetensors")
    assert res_full.best_weights and res_full.best_weights.endswith("best.lora.safetensors")
    assert res_full.merged_weights and res_full.merged_weights.endswith("final.safetensors")
    assert Path(res_full.final_weights).is_file()
    assert Path(res_full.best_weights).is_file()
    assert Path(res_full.merged_weights).is_file()
    assert (out_full / "step_2.lora.safetensors").is_file()

    # All non-LoRA base tensors must stay bit-identical; LoRA B must have updated from zero.
    cur_sd = t_full.raw_model.state_dict()
    for k, v in base_before.items():
        assert torch.equal(cur_sd[k], v), f"base tensor mutated under LoRA: {k}"
    lora_sd_full = lora_state_dict(t_full.ema.model)
    assert any(v.abs().max().item() > 0 for k, v in lora_sd_full.items() if k.endswith(".lora_B"))

    # 2. Split 2 + 2 resumed run must match continuous 4-step EMA LoRA weights bit-for-bit.
    out_res = tmp_path / "lora_resumed"
    r1 = Finetuner(FinetuneConfig(out_dir=str(out_res), **common), log=lambda _: None).run(stop_at=2)
    assert r1.step == 2
    t2 = Finetuner(FinetuneConfig(out_dir=str(out_res), resume=True, **common), log=lambda _: None)
    assert t2.step == 2
    r2 = t2.run()
    assert r2.status == "finished" and r2.step == 4
    lora_sd_res = lora_state_dict(t2.ema.model)
    for k, v in lora_sd_full.items():
        torch.testing.assert_close(lora_sd_res[k], v, rtol=0, atol=0)

    # 3. Diagnostics & CLI commands: info --lora, merge-lora, evaluate --lora, finetune --lora default lr
    info = system_info(weights=base_path, lora=res_full.final_weights)
    assert info["lora"]["rank"] == 4 and info["lora"]["modules"] > 0
    assert "LoRA:" in format_system_info(info)

    assert cli_main(["info", "--lora", res_full.final_weights, "--json"]) == 0
    info_json = json.loads(capsys.readouterr().out)
    assert info_json["lora"]["rank"] == 4

    cli_merged = tmp_path / "cli_merged.safetensors"
    assert (
        cli_main(
            ["merge-lora", "-w", str(base_path), "--lora", res_full.final_weights, "-o", str(cli_merged)]
        )
        == 0
    )
    merge_json = json.loads(capsys.readouterr().out)
    assert Path(merge_json["out"]).is_file()

    assert (
        cli_main(
            [
                "evaluate",
                "-w",
                str(base_path),
                "--lora",
                res_full.final_weights,
                "--compare",
                str(base_path),
                "--data",
                str(val_dir),
                "--scale",
                "2",
                "--device",
                "cpu",
                "--json",
            ]
        )
        == 0
    )
    ev_json = json.loads(capsys.readouterr().out)
    assert ev_json["lora"] == [res_full.final_weights]
    assert "delta_vs_baseline" in ev_json["summary"]

    # CLI finetune --lora without explicit --lr must default to lr=1e-4
    cli_ft_out = tmp_path / "cli_lora_ft"
    assert (
        cli_main(
            [
                "finetune",
                "-w",
                str(base_path),
                "--data",
                str(train_dir),
                "-o",
                str(cli_ft_out),
                "--scales",
                "2",
                "--frames",
                "2",
                "--crop",
                "8",
                "--margin",
                "4",
                "--degrade",
                "clean",
                "--steps",
                "1",
                "--batch",
                "1",
                "--warmup",
                "0",
                "--val-every",
                "0",
                "--device",
                "cpu",
                "--workers",
                "0",
                "--no-validate-data",
                "--lora",
                "--lora-rank",
                "4",
                "--lora-targets",
                "decoder",
            ]
        )
        == 0
    )
    ft_json = json.loads(capsys.readouterr().out)
    assert ft_json["final_weights"].endswith("final.lora.safetensors")
    saved_cfg = json.loads((cli_ft_out / "finetune_config.json").read_text())
    assert saved_cfg["lr"] == pytest.approx(1e-4)
    assert saved_cfg["lora"]["enabled"] is True and saved_cfg["lora"]["targets"] == ["decoder"]


def test_lora_example_toml_loads():
    toml_path = Path(__file__).resolve().parents[2] / "examples" / "finetune_lora_domain.toml"
    cfg = load_config(toml_path)
    assert cfg.lora.enabled is True
    assert cfg.lora.rank == 16
    assert cfg.lora.targets == ("default",)
    assert cfg.logging.tensorboard is True
    assert cfg.lr == pytest.approx(1e-4)
