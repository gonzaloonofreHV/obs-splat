"""Unit tests for media probing, dataset preparation, and pre-flight validation."""

from __future__ import annotations

import json
import shutil
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from obssplat.data.prepare import (
    PrepareConfig,
    classify_fps,
    detect_duplicates,
    detect_shots,
    prepare_dataset,
    resize_and_align,
    target_dimensions,
)
from obssplat.data.probe import inspect_path, natural_key, probe_video
from obssplat.data.validate_dataset import validate_dataset
from obssplat.video_io import VideoWriter


def _textured_frame(h: int, w: int, t: int, *, bright: int = 128, seed: int = 0) -> np.ndarray:
    """High-frequency moving checkerboard/gradient frame that passes sharpness and brightness checks."""
    ys = np.arange(h, dtype=np.int32)[:, None]
    xs = np.arange(w, dtype=np.int32)[None, :]
    pat = (((xs + 3 * t + 7 * seed) // 4 + (ys + 2 * t) // 4) % 2) * 90 + (bright - 45)
    r = np.clip(pat + (xs * 40) // max(1, w), 0, 255).astype(np.uint8)
    g = np.clip(pat + (ys * 40) // max(1, h), 0, 255).astype(np.uint8)
    b = np.clip(pat + ((t * 9 + seed * 23) % 50), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def _write_frame_dir(directory: Path, frames: list[np.ndarray], ext: str = "png") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i, rgb in enumerate(frames):
        cv2.imwrite(str(directory / f"{i:05d}.{ext}"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def test_natural_key_and_fps_class():
    names = ["clip_10.mp4", "clip_2.mp4", "clip_1.mp4"]
    assert sorted(names, key=natural_key) == ["clip_1.mp4", "clip_2.mp4", "clip_10.mp4"]
    assert classify_fps(240.0) == "hfr"
    assert classify_fps(59.94) == "hi"
    assert classify_fps(29.97) == "lo"


def test_detect_duplicates_recovers_30_in_60():
    # Alternating real motion (diff ~ 10) and repeated frames (diff ~ 0.01)
    diff = np.array([np.nan] + [0.01 if i % 2 == 1 else 10.0 for i in range(1, 40)], dtype=np.float32)
    mask = detect_duplicates(diff)
    assert not mask[0]
    assert int(mask.sum()) == 20
    assert np.all(mask[1::2])
    assert not np.any(mask[2::2])


def test_detect_shots_splits_at_cut():
    diffs = np.full(60, 2.5, dtype=np.float32)
    diffs[20] = 65.0
    diffs[42] = 52.0
    shots = detect_shots(diffs, cut_min=18.0, cut_k=6.0)
    assert shots == [(0, 20), (20, 42), (42, 60)]


def test_target_dimensions_and_resize_align():
    assert target_dimensions(2160, 3840, max_height=720, align=16) == (720, 1280)
    assert target_dimensions(1080, 1920, max_height=0, align=16) == (1072, 1920)
    frame = _textured_frame(140, 200, 0)
    out = resize_and_align(frame, 128, 192)
    assert out.shape == (128, 192, 3) and out.dtype == np.uint8


def test_prepare_hr_frame_dirs_and_validate(tmp_path: Path):
    raw = tmp_path / "raw"
    for idx in range(4):
        frames = [_textured_frame(160, 192, t, seed=idx) for t in range(40)]
        _write_frame_dir(raw / f"clip_{idx}", frames)

    out_dir = tmp_path / "prepared"
    cfg = PrepareConfig(
        input_path=raw,
        out_dir=out_dir,
        max_height=128,
        align=16,
        format="jpg",
        segment_seconds=1.5,
        stride_seconds=0.8,
        min_frames=20,
        eval_frames=20,
        val_fraction=0.25,
        test_fraction=0.25,
        split_by="video",
        contact_sheet=True,
        workers=1,
    )
    manifest = prepare_dataset(cfg, log=None)
    assert manifest["format"] == "obssplat_dataset"
    assert manifest["stats"]["train_segments"] >= 2
    assert manifest["stats"]["val_segments"] >= 1
    assert manifest["stats"]["test_segments"] >= 1
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "preview_train.png").is_file()

    # Check inspection and pre-flight validation on the prepared dataset
    report = inspect_path(out_dir, scales=(2,), frames=14, crop=32, margin=8, every=1)
    assert report.kind == "manifest"
    assert report.num_items >= 4
    assert "Resolutions:" in report.format_text()

    val_rep = validate_dataset(out_dir, scales=(2,), frames=14, crop=32, margin=8, every=1)
    assert val_rep.ok, val_rep.format_text()

    # Inject a corrupt frame and verify validator catches it
    first_train = out_dir / manifest["splits"]["train"][0]["path"]
    (first_train / "000000.jpg").write_bytes(b"not-a-valid-jpeg")
    bad_rep = validate_dataset(out_dir, scales=(2,), frames=14, crop=32, margin=8, every=1)
    assert not bad_rep.ok
    assert any(err.code == "corrupt_frame" for err in bad_rep.errors)


def test_prepare_segment_split_with_guard(tmp_path: Path):
    raw = tmp_path / "single"
    # 180 frames (~6 seconds at 30 fps)
    frames = [_textured_frame(128, 128, t, seed=3) for t in range(180)]
    _write_frame_dir(raw / "long_clip", frames)

    out_dir = tmp_path / "prepared_seg"
    cfg = PrepareConfig(
        input_path=raw,
        out_dir=out_dir,
        align=16,
        format="png",
        segment_seconds=1.0,
        stride_seconds=1.0,
        min_frames=20,
        eval_frames=20,
        val_fraction=0.2,
        test_fraction=0.0,
        split_by="segment",
        guard_seconds=0.5,
        workers=1,
    )
    manifest = prepare_dataset(cfg, log=None)
    assert manifest["split_by"] == "segment"
    assert manifest["stats"]["train_segments"] >= 1
    assert manifest["stats"]["val_segments"] >= 1
    val_rep = validate_dataset(out_dir, scales=(2,), frames=14, crop=32, margin=8, every=1)
    assert val_rep.ok, val_rep.format_text()


def test_prepare_paired_dataset_and_validate(tmp_path: Path):
    lr_root = tmp_path / "lr"
    hr_root = tmp_path / "hr"
    for idx in range(3):
        hr_frames = [_textured_frame(128, 128, t, seed=idx) for t in range(39)]
        # every = 2 -> 20 LR frames (39 = (20 - 1) * 2 + 1), scale = 2 -> 64x64 LR
        lr_frames = [cv2.resize(hr_frames[2 * k], (64, 64), interpolation=cv2.INTER_AREA) for k in range(20)]
        _write_frame_dir(hr_root / f"scene_{idx}", hr_frames)
        _write_frame_dir(lr_root / f"scene_{idx}", lr_frames)

    out_dir = tmp_path / "paired_out"
    cfg = PrepareConfig(
        input_path=hr_root,
        lr_input_path=lr_root,
        out_dir=out_dir,
        mode="paired",
        align=16,
        format="png",
        val_fraction=0.33,
        test_fraction=0.0,
        workers=1,
    )
    manifest = prepare_dataset(cfg, log=None)
    assert manifest["mode"] == "paired"
    assert manifest["scale"] == 2
    assert manifest["every"] == 2
    assert manifest["stats"]["train_segments"] == 2
    assert manifest["stats"]["val_segments"] == 1

    val_rep = validate_dataset(out_dir, scales=(2,), frames=14, crop=32, margin=8, every=2)
    assert val_rep.ok, val_rep.format_text()


def test_probe_and_prepare_mp4_videos(tmp_path: Path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("FFmpeg / ffprobe not installed")
    raw = tmp_path / "videos"
    raw.mkdir()
    for idx in range(3):
        path = raw / f"vid_{idx}.mp4"
        with VideoWriter(path, 160, 128, Fraction(30, 1), crf=18) as writer:
            for t in range(36):
                writer.write(_textured_frame(128, 160, t, seed=idx))
    info = probe_video(raw / "vid_0.mp4")
    assert info.display_width == 160 and info.display_height == 128
    assert info.frames == 36
    assert abs(info.avg_fps - 30.0) < 0.5

    insp = inspect_path(raw, scales=(2,), frames=14, crop=32, margin=8, every=1)
    assert insp.kind == "videos" and insp.num_items == 3 and insp.total_frames == 108

    out_dir = tmp_path / "prep_mp4"
    manifest = prepare_dataset(
        PrepareConfig(
            input_path=raw,
            out_dir=out_dir,
            align=16,
            min_frames=20,
            eval_frames=20,
            segment_seconds=1.2,
            stride_seconds=1.0,
            val_fraction=0.33,
            test_fraction=0.0,
            workers=2,
        ),
        log=None,
    )
    assert manifest["stats"]["train_segments"] >= 2
    assert manifest["stats"]["val_segments"] >= 1
    assert validate_dataset(out_dir, scales=(2,), frames=14, crop=32, margin=8, every=1).ok


def test_validate_catches_split_leakage(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_frame_dir(raw / "a", [_textured_frame(128, 128, t) for t in range(24)])
    manifest = {
        "format": "obssplat_dataset",
        "format_version": 1,
        "mode": "hr",
        "splits": {
            "train": [
                {"name": "dup", "path": "raw/a", "frames": 24, "height": 128, "width": 128, "fps": 30.0}
            ],
            "val": [{"name": "dup", "path": "raw/a", "frames": 24, "height": 128, "width": 128, "fps": 30.0}],
            "test": [],
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rep = validate_dataset(tmp_path, scales=(2,), frames=14, crop=32, margin=8, every=1)
    assert not rep.ok
    assert any(err.code == "split_leakage" for err in rep.errors)
