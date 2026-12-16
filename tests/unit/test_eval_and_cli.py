"""Unit tests for evaluation metrics, runner, diagnostics, and unified CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from obssplat.cli import main as cli_main
from obssplat.diagnostics import _gpu_backend_label, format_system_info, system_info
from obssplat.eval.metrics import psnr_rgb, psnr_y, ssim_rgb, ssim_y, tof
from obssplat.eval.runner import evaluate_weights, format_eval_report
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import save_weights


def _tiny_cfg() -> ObsSplatConfig:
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


def _textured(h: int, w: int, t: int, seed: int = 0) -> np.ndarray:
    ys = np.arange(h, dtype=np.int32)[:, None]
    xs = np.arange(w, dtype=np.int32)[None, :]
    pat = (((xs + 3 * t + 5 * seed) // 4 + (ys + 2 * t) // 4) % 2) * 90 + 80
    r = np.clip(pat + (xs * 30) // max(1, w), 0, 255).astype(np.uint8)
    g = np.clip(pat + (ys * 30) // max(1, h), 0, 255).astype(np.uint8)
    b = np.clip(pat + ((t * 7 + seed * 19) % 40), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _write_dir(d: Path, frames: list[np.ndarray]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i, rgb in enumerate(frames):
        cv2.imwrite(str(d / f"{i:04d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def test_metrics_identity_and_perturbation():
    img0 = _textured(48, 64, 0)
    img1 = _textured(48, 64, 1)
    assert psnr_y(img0, img0) == float("inf")
    assert psnr_rgb(img0, img0) == float("inf")
    assert ssim_y(img0, img0) == pytest.approx(1.0, abs=1e-6)
    assert ssim_rgb(img0, img0) == pytest.approx(1.0, abs=1e-6)
    assert tof(img0, img1, img0, img1) == pytest.approx(0.0, abs=1e-6)

    noisy = np.clip(img0.astype(np.int32) + 8, 0, 255).astype(np.uint8)
    assert 20.0 < psnr_y(noisy, img0) < 40.0
    assert 0.5 < ssim_y(noisy, img0) < 1.0


def test_diagnostics_info_and_cli(tmp_path: Path, capsys):
    cfg = _tiny_cfg()
    wpath = tmp_path / "model.safetensors"
    save_weights(wpath, ObsSplat(cfg).state_dict(), cfg, version="0.1.0-diag")
    info = system_info(weights=wpath)
    assert info["weights"]["version"] == "0.1.0-diag"
    text = format_system_info(info)
    assert "ObsSplat" in text and "Weights:" in text

    assert _gpu_backend_label(9, 0) == "hopper_sm90"
    assert _gpu_backend_label(12, 0) == "blackwell_sm120"
    assert _gpu_backend_label(8, 9) == "ada_sm89"
    assert _gpu_backend_label(8, 0) == "ampere_sm80"
    assert _gpu_backend_label(8, 6) == "ampere_sm86"
    assert _gpu_backend_label(7, 5) == "cuda_sm75"
    assert cli_main(["info", "--weights", str(wpath), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["weights"]["encoder"] == "rvrt128_iart"


def test_cli_prepare_inspect_finetune_evaluate_end_to_end(tmp_path: Path, capsys):
    # 1. Build 3 raw frame-dir clips and run `obssplat prepare`
    raw = tmp_path / "raw"
    for idx in range(3):
        _write_dir(raw / f"scene_{idx}", [_textured(64, 64, t, seed=idx) for t in range(18)])

    prepared = tmp_path / "dataset"
    rc = cli_main(
        [
            "prepare",
            "--input",
            str(raw),
            "--out",
            str(prepared),
            "--align",
            "16",
            "--format",
            "png",
            "--min-frames",
            "8",
            "--eval-frames",
            "8",
            "--segment-seconds",
            "0.6",
            "--stride-seconds",
            "0.5",
            "--val-fraction",
            "0.33",
            "--test-fraction",
            "0.0",
            "--split-by",
            "video",
            "--workers",
            "1",
            "--json",
        ]
    )
    assert rc == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["train_segments"] >= 2 and stats["val_segments"] >= 1

    # 2. Run `obssplat inspect --verify` on prepared dataset
    rc = cli_main(
        [
            "inspect",
            str(prepared),
            "--scales",
            "2",
            "--frames",
            "2",
            "--crop",
            "8",
            "--margin",
            "4",
            "--every",
            "1",
            "--verify",
            "--json",
        ]
    )
    assert rc == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["validation"]["ok"] is True

    # 3. Export tiny base weights and run `obssplat finetune` for 2 steps on CPU
    torch.manual_seed(0)
    base_w = tmp_path / "base.safetensors"
    cfg = _tiny_cfg()
    save_weights(base_w, ObsSplat(cfg).state_dict(), cfg, version="0.1.0")

    ft_out = tmp_path / "ft_run"
    rc = cli_main(
        [
            "finetune",
            "--weights",
            str(base_w),
            "--data",
            str(prepared),
            "--out",
            str(ft_out),
            "--scales",
            "2",
            "--frames",
            "2",
            "--every",
            "1",
            "--crop",
            "8",
            "--margin",
            "4",
            "--degrade",
            "clean",
            "--steps",
            "2",
            "--batch",
            "1",
            "--micro-batch",
            "1",
            "--lr",
            "1e-4",
            "--warmup",
            "1",
            "--freeze",
            "encoder",
            "--device",
            "cpu",
            "--workers",
            "0",
            "--log-every",
            "1",
            "--val-every",
            "2",
            "--save-every",
            "2",
        ]
    )
    assert rc == 0
    ft_json = json.loads(capsys.readouterr().out)
    assert ft_json["status"] == "finished"
    final_w = Path(ft_json["final_weights"])
    assert final_w.is_file()

    # 4. Run `obssplat evaluate` comparing fine-tuned weights against base weights + saving visual PNGs
    vis_dir = tmp_path / "visuals"
    eval_out = tmp_path / "eval.json"
    rc = cli_main(
        [
            "evaluate",
            "--weights",
            str(final_w),
            "--compare",
            str(base_w),
            "--data",
            str(prepared),
            "--split",
            "val",
            "--scale",
            "2",
            "--time-scale",
            "1",
            "--degrade",
            "clean",
            "--max-clips",
            "1",
            "--max-frames",
            "4",
            "--save-visuals",
            str(vis_dir),
            "--out",
            str(eval_out),
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    table = capsys.readouterr().out
    assert "ObsSplat Evaluation" in table and "Delta vs Baseline" in table
    report = json.loads(eval_out.read_text())
    assert "baseline" in report["summary"] and "delta_vs_baseline" in report["summary"]
    assert list(vis_dir.glob("*.png"))

    # Also test direct Python API `evaluate_weights` and `format_eval_report`
    direct = evaluate_weights(
        final_w, prepared, scale=2, time_scale=1, split="val", max_clips=1, max_frames=3, device="cpu"
    )
    assert "ObsSplat Evaluation" in format_eval_report(direct)
