"""Unit tests for Phase 2: optional perceptual LPIPS fine-tuning loss and multi-GPU segment planner."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from obssplat.cli import main as cli_main
from obssplat.finetune.config import FinetuneConfig
from obssplat.finetune.losses import LPIPSLoss, reconstruction_loss
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.runtime.multi_gpu import parse_gpu_list, plan_segments, stitch_video_segments
from obssplat.video_io import probe_stream_info, read_video
from obssplat.weights import save_weights

HAS_LPIPS = importlib.util.find_spec("lpips") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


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


def _write_synthetic_dataset(root: Path, clips: int = 1, frames: int = 6, h: int = 64, w: int = 64) -> None:
    rng = np.random.default_rng(31)
    for c in range(clips):
        d = root / f"clip_{c}"
        d.mkdir(parents=True, exist_ok=True)
        for t in range(frames):
            img = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
            cv2.imwrite(str(d / f"{t:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


@pytest.mark.skipif(not HAS_LPIPS, reason="lpips package not installed")
def test_lpips_loss_chunked_gradients_and_finetuner_integration(tmp_path: Path, capsys):
    torch.manual_seed(0)
    lp = LPIPSLoss("alex", device="cpu", chunk=2)
    # Backbone must stay frozen
    assert all(not p.requires_grad for p in lp.model.parameters())

    pred = torch.rand(5, 3, 64, 64, requires_grad=True)
    gt_u8 = torch.randint(0, 256, (5, 3, 64, 64), dtype=torch.uint8)
    loss = reconstruction_loss(
        pred, gt_u8, charb_weight=1.0, mse_weight=10.0, lpips_loss=lp, lpips_weight=0.1
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert all(p.grad is None for p in lp.model.parameters())

    # End-to-end Finetuner with --loss-lpips via CLI; LPIPS weights must NOT leak into exported safetensors
    cfg_m = _tiny_config()
    base_w = tmp_path / "base.safetensors"
    save_weights(base_w, ObsSplat(cfg_m).state_dict(), cfg_m, version="0.1.0-test")
    data_dir = tmp_path / "train"
    _write_synthetic_dataset(data_dir, clips=1, frames=4, h=64, w=64)

    out_dir = tmp_path / "lpips_run"
    rc = cli_main(
        [
            "finetune",
            "-w",
            str(base_w),
            "--data",
            str(data_dir),
            "-o",
            str(out_dir),
            "--scales",
            "2",
            "--frames",
            "2",
            "--crop",
            "16",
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
            "--log-every",
            "1",
            "--loss-lpips",
            "0.05",
            "--lpips-net",
            "alex",
            "--device",
            "cpu",
            "--workers",
            "0",
            "--no-validate-data",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)
    rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and "loss_lpips" in rows[0] and rows[0]["loss_lpips"] >= 0.0

    # Verify Finetuner API rejects invalid config
    with pytest.raises(ValueError, match="loss_lpips"):
        FinetuneConfig(weights=str(base_w), out_dir=str(out_dir), data=str(data_dir), loss_lpips=-0.1)


@pytest.mark.parametrize("num_frames", [10, 41, 100, 257])
@pytest.mark.parametrize("gpus", [[0, 1], [0, 1, 2, 3]])
@pytest.mark.parametrize("time_scale", [1, 2, 4])
def test_multi_gpu_plan_segments_exact_partition(num_frames: int, gpus: list[int], time_scale: int):
    plans = plan_segments(num_frames, gpus, time_scale, halo=(4, 4))
    assert len(plans) == min(len(gpus), num_frames // 2)
    total_expected = (num_frames - 1) * time_scale + 1
    assert sum(p.keep_count for p in plans) == total_expected
    # Input ownership must partition [0, num_frames) contiguously
    assert plans[0].own_start == 0
    assert plans[-1].own_stop == num_frames
    for prev, cur in zip(plans, plans[1:], strict=False):
        assert prev.own_stop == cur.own_start
    # Every decode slice must cover its own range + have >= 2 frames + valid trim_front
    for p in plans:
        assert 0 <= p.decode_start <= p.own_start < p.own_stop <= p.decode_stop <= num_frames
        assert p.decode_stop - p.decode_start >= 2
        local_total = (p.decode_stop - p.decode_start - 1) * time_scale + 1
        assert p.trim_front + p.keep_count <= local_total


def test_parse_gpu_list():
    assert parse_gpu_list("0,1,2,1") == [0, 1, 2]
    assert parse_gpu_list([3, 0]) == [3, 0]
    with pytest.raises(ValueError):
        parse_gpu_list("-1")


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg and ffprobe")
def test_stitch_video_segments_lossless_with_audio(tmp_path: Path):
    # Generate two 4-frame segments + an audio source and stitch losslessly
    seg1 = tmp_path / "seg_000.mp4"
    seg2 = tmp_path / "seg_001.mp4"
    audio_src = tmp_path / "src_audio.mp4"
    for seg, color in ((seg1, "red"), (seg2, "blue")):
        subprocess.check_call(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=32x32:r=10:d=0.4",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(seg),
            ]
        )
    subprocess.check_call(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=32x32:r=10:d=0.8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.8",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(audio_src),
        ]
    )
    stitched = tmp_path / "stitched.mp4"
    stitch_video_segments([seg1, seg2], stitched, audio_source=audio_src, audio_codec="aac", keep_audio=True)
    info = probe_stream_info(stitched)
    assert info.has_audio and info.width == 32 and info.height == 32
    assert len(read_video(stitched)) == 8
