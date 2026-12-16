"""Unit tests for Phase 1: constant-memory streaming parity, scene-cut splitting, audio mux, and codecs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import obssplat
from obssplat.cli import main as cli_main
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.runtime.streaming import iter_shots_online, upscale_stream
from obssplat.video_io import probe_stream_info, read_video
from obssplat.weights import save_weights

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _tiny_model(encode_window: int = 6) -> tuple[ObsSplat, ObsSplatConfig]:
    torch.manual_seed(0)
    cfg = ObsSplatConfig(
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
    model = ObsSplat(cfg).eval().requires_grad_(False)
    model.encode_window = encode_window
    return model, cfg


@pytest.mark.parametrize("num_frames", [3, 6, 7, 13])
@pytest.mark.parametrize("scale,time_scale", [(2, 1), (4, 2)])
def test_streaming_matches_full_upscale_bit_exact(num_frames: int, scale: int, time_scale: int):
    model, _ = _tiny_model(encode_window=6)
    rng = np.random.default_rng(100 + num_frames + scale * 10 + time_scale)
    clip = rng.integers(15, 240, size=(num_frames, 16, 16, 3), dtype=np.uint8)
    exp = np.linspace(0.2, 0.9, num_frames, dtype=np.float32)

    ref = np.concatenate(
        list(obssplat.upscale(model, clip, scale=scale, time_scale=time_scale, exposure=exp))
    )
    seen_progress: list[int] = []
    streamed = np.concatenate(
        list(
            upscale_stream(
                model,
                (clip[i] for i in range(num_frames)),
                scale=scale,
                time_scale=time_scale,
                exposure=exp,
                scene_cut=False,
                on_progress=seen_progress.append,
            )
        )
    )
    np.testing.assert_array_equal(streamed, ref)
    assert seen_progress and seen_progress[-1] == (num_frames - 1) * time_scale + 1


def test_streaming_tiled_and_roi_match_full_upscale_bit_exact():
    model, _ = _tiny_model(encode_window=6)
    rng = np.random.default_rng(7)
    clip = rng.integers(20, 235, size=(8, 24, 24, 3), dtype=np.uint8)

    # Tiled path (tile=16 < 24)
    ref_tiled = np.concatenate(
        list(obssplat.upscale(model, clip, scale=2, time_scale=1, tile=16, overlap=4, halo=4))
    )
    str_tiled = np.concatenate(
        list(
            upscale_stream(
                model,
                iter(clip),
                scale=2,
                time_scale=1,
                tile=16,
                overlap=4,
                halo=4,
                scene_cut=False,
            )
        )
    )
    np.testing.assert_array_equal(str_tiled, ref_tiled)

    # ROI path
    roi = (4, 4, 16, 20)
    ref_roi = np.concatenate(
        list(obssplat.upscale(model, clip, scale=2, time_scale=2, roi=roi, tile=16, overlap=4, halo=4))
    )
    str_roi = np.concatenate(
        list(
            upscale_stream(
                model,
                iter(clip),
                scale=2,
                time_scale=2,
                roi=roi,
                tile=16,
                overlap=4,
                halo=4,
                scene_cut=False,
            )
        )
    )
    np.testing.assert_array_equal(str_roi, ref_roi)


def test_scene_cut_online_splitting_eliminates_ghosting_and_preserves_frame_count():
    # Two sharply contrasting shots: dark shot (A) -> bright shot (B), 6 frames each
    shot_a = np.full((6, 16, 16, 3), [25, 25, 220], dtype=np.uint8)
    shot_b = np.full((6, 16, 16, 3), [235, 230, 30], dtype=np.uint8)
    clip = np.concatenate([shot_a, shot_b], axis=0)

    shots = [list(s) for s in iter_shots_online(iter(clip), cut_min=18.0)]
    assert [len(s) for s in shots] == [6, 6]

    model, _ = _tiny_model(encode_window=6)
    out = np.concatenate(
        list(
            upscale_stream(model, iter(clip), scale=2, time_scale=4, scene_cut=True, scene_cut_threshold=18.0)
        )
    )
    # Exact frame count preserved: (12 - 1) * 4 + 1 = 45
    assert out.shape == (45, 32, 32, 3)

    # Zero cross-shot encoder contamination: Shot A (0..20) and Shot B (24..44) match isolated upscales bit-for-bit.
    ref_a = np.concatenate(list(obssplat.upscale(model, shot_a, scale=2, time_scale=4)))
    ref_b = np.concatenate(list(obssplat.upscale(model, shot_b, scale=2, time_scale=4)))
    np.testing.assert_array_equal(out[:21], ref_a)
    np.testing.assert_array_equal(out[24:], ref_b)
    # Bridge frames across the cut interval (21, 22, 23) are crisp boundary holds, never blended ghosts.
    np.testing.assert_array_equal(out[21], ref_a[-1])
    np.testing.assert_array_equal(out[22], ref_b[0])
    np.testing.assert_array_equal(out[23], ref_b[0])


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg and ffprobe")
def test_video_upscale_audio_codecs_png_and_batch_cli(tmp_path: Path, capsys):
    model, cfg = _tiny_model(encode_window=6)
    weights_path = tmp_path / "tiny.safetensors"
    save_weights(weights_path, model.state_dict(), cfg, version="0.1.0-test")

    # Create a real MP4 with synthetic AAC audio using FFmpeg
    in_vid = tmp_path / "in_with_audio.mp4"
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
            "testsrc2=size=32x32:rate=10:duration=0.6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(in_vid),
        ]
    )
    info = probe_stream_info(in_vid)
    assert info.has_audio and info.audio_codec == "aac"
    assert info.width == 32 and info.height == 32

    # 1. Upscale with default --keep-audio + HEVC codec + scene-cut auto
    out_hevc = tmp_path / "out_hevc.mp4"
    rc = cli_main(
        [
            "upscale",
            "-i",
            str(in_vid),
            "-o",
            str(out_hevc),
            "-w",
            str(weights_path),
            "--scale",
            "2",
            "--time-scale",
            "2",
            "--codec",
            "hevc",
            "--device",
            "cpu",
            "--no-progress",
        ]
    )
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["audio_preserved"] is True and rep["codec"] == "hevc"
    assert rep["output_size"] == [64, 64]
    out_info = probe_stream_info(out_hevc)
    assert out_info.has_audio and out_info.width == 64 and out_info.height == 64

    # 2. Upscale with --no-audio + PNG output format -> frame directory
    png_out = tmp_path / "out_pngs"
    rc = cli_main(
        [
            "upscale",
            "-i",
            str(in_vid),
            "-o",
            str(png_out),
            "-w",
            str(weights_path),
            "--scale",
            "2",
            "--output-format",
            "png",
            "--device",
            "cpu",
            "--no-progress",
        ]
    )
    assert rc == 0
    rep_png = json.loads(capsys.readouterr().out)
    assert rep_png["codec"] == "png"
    assert len(list(png_out.glob("*.png"))) == rep_png["output_frames"]

    # 3. Read back from PNG directory -> write ProRes MOV
    prores_out = tmp_path / "out_prores.mov"
    rc = cli_main(
        [
            "upscale",
            "-i",
            str(png_out),
            "-o",
            str(prores_out),
            "-w",
            str(weights_path),
            "--scale",
            "2",
            "--codec",
            "prores",
            "--fps",
            "24",
            "--max-frames",
            "3",
            "--device",
            "cpu",
            "--no-progress",
        ]
    )
    assert rc == 0
    rep_pr = json.loads(capsys.readouterr().out)
    assert rep_pr["codec"] == "prores" and rep_pr["output_frames"] == 3
    assert len(read_video(prores_out)) == 3

    # 4. Batch folder upscale
    batch_in = tmp_path / "batch_in"
    batch_in.mkdir()
    shutil.copy2(in_vid, batch_in / "clip_a.mp4")
    shutil.copy2(in_vid, batch_in / "clip_b.mp4")
    batch_out = tmp_path / "batch_out"
    rc = cli_main(
        [
            "upscale",
            "-i",
            str(batch_in),
            "-o",
            str(batch_out),
            "-w",
            str(weights_path),
            "--scale",
            "2",
            "--max-frames",
            "3",
            "--device",
            "cpu",
            "--no-progress",
        ]
    )
    assert rc == 0
    rep_b = json.loads(capsys.readouterr().out)
    assert rep_b["batch"] is True and rep_b["count"] == 2
    assert (batch_out / "clip_a_x2t1.mp4").is_file()
    assert (batch_out / "clip_b_x2t1.mp4").is_file()
