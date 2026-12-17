"""Segment-parallel multi-GPU video upscaling with halo-padded boundaries and lossless FFmpeg concat."""

from __future__ import annotations

import itertools
import multiprocessing
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import torch

from obssplat.api import HALO, OVERLAP, load_model, upscale_stream, upscale_video
from obssplat.video_io import (
    _MP4_COPY_AUDIO_CODECS,
    VideoWriter,
    iter_frames_auto,
    probe_stream_info,
)


@dataclass(frozen=True)
class SegmentPlan:
    """One GPU worker's input decode slice and disjoint owned output frame interval."""

    index: int
    gpu_id: int
    decode_start: int
    decode_stop: int
    own_start: int
    own_stop: int
    trim_front: int  # output frames to skip at the start of local upscale_stream
    keep_count: int  # exact output frames owned by this segment


def parse_gpu_list(spec: str | Sequence[int]) -> list[int]:
    """Parses ``"0,1,2"``, ``"all"``, or ``[0, 1]`` into a deduplicated list of CUDA device indices."""
    if isinstance(spec, str):
        raw = spec.strip().lower()
        if raw == "all":
            n = torch.cuda.device_count()
            if n < 1:
                raise RuntimeError("--gpus all requested, but no CUDA devices are available")
            return list(range(n))
        ids = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    else:
        ids = [int(x) for x in spec]
    if not ids:
        raise ValueError("gpu list cannot be empty")
    dedup = list(dict.fromkeys(ids))
    if any(i < 0 for i in dedup):
        raise ValueError(f"GPU indices must be >= 0, got {dedup}")
    return dedup


def plan_segments(
    num_frames: int,
    gpu_ids: Sequence[int],
    time_scale: int,
    *,
    halo: tuple[int, int] = (4, 4),
) -> list[SegmentPlan]:
    """Divides ``num_frames`` across ``gpu_ids`` with halo overlap and disjoint owned output frames.

    Every output frame in ``[0, (num_frames - 1) * time_scale + 1)`` is owned by exactly one
    segment, in strict ascending order.
    """
    if num_frames < 2:
        raise ValueError("at least 2 input frames are required")
    g_count = min(len(gpu_ids), max(1, num_frames // 2))
    total_out = (num_frames - 1) * time_scale + 1
    left, right = halo

    plans: list[SegmentPlan] = []
    for idx in range(g_count):
        own_start = (idx * num_frames) // g_count
        own_stop = ((idx + 1) * num_frames) // g_count
        if own_stop <= own_start:
            continue
        out_start = own_start * time_scale
        out_stop = min(own_stop * time_scale, total_out)
        keep_count = out_stop - out_start

        decode_start = max(0, own_start - left)
        decode_stop = min(num_frames, own_stop + right)
        # Ensure at least 2 decoded frames for valid interval rendering.
        if decode_stop - decode_start < 2:
            if decode_stop < num_frames:
                decode_stop = min(num_frames, decode_start + 2)
            else:
                decode_start = max(0, decode_stop - 2)
        trim_front = (own_start - decode_start) * time_scale
        plans.append(
            SegmentPlan(
                index=len(plans),
                gpu_id=int(gpu_ids[idx]),
                decode_start=decode_start,
                decode_stop=decode_stop,
                own_start=own_start,
                own_stop=own_stop,
                trim_front=trim_front,
                keep_count=keep_count,
            )
        )
    return plans


def stitch_video_segments(
    segment_paths: Sequence[Path],
    out_path: Path,
    *,
    audio_source: Path | None = None,
    audio_codec: str | None = None,
    keep_audio: bool = False,
) -> None:
    """Losslessly concatenates identically encoded video segments via FFmpeg concat demuxer + optional audio."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to stitch multi-GPU video segments")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = segment_paths[0].parent / "concat_list.txt"
    lines = [
        f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
        for p in segment_paths
    ]
    list_file.write_text("\n".join(lines) + "\n")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
    ]
    mux_audio = bool(keep_audio and audio_source is not None)
    if mux_audio:
        cmd.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy"])
        is_mp4 = out_path.suffix.lower() in (".mp4", ".m4v", ".mov")
        if (not is_mp4) or (audio_codec in _MP4_COPY_AUDIO_CODECS):
            cmd.extend(["-c:a", "copy"])
        else:
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        cmd.append("-shortest")
    else:
        cmd.extend(["-c:v", "copy"])
    if out_path.suffix.lower() in (".mp4", ".m4v", ".mov"):
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(out_path))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed writing {out_path}: {proc.stderr.strip()}")


def _segment_worker(task: dict) -> dict:
    plan: SegmentPlan = task["plan"]
    device = f"cuda:{plan.gpu_id}"
    model = load_model(
        task["weights"],
        device=device,
        lora=task["lora"],
        lora_scale=task["lora_scale"],
        backend=task.get("backend", "auto"),
    )

    in_path = Path(task["input_path"])
    seg_out = Path(task["seg_out"])
    info = probe_stream_info(in_path)
    fps = Fraction(task["fps"]) if task["fps"] is not None else info.fps
    h, w = info.height, info.width
    roi = task["roi"]
    if roi is not None:
        h, w = roi[2] - roi[0], roi[3] - roi[1]

    raw_iter = iter_frames_auto(
        in_path, max_frames=plan.decode_stop, hdr_tonemap=task["hdr_tonemap"], stream_info=info
    )
    sliced_iter = itertools.islice(raw_iter, plan.decode_start, plan.decode_stop)

    scale = task["scale"]
    time_scale = task["time_scale"]
    written = 0
    seen = 0
    with VideoWriter(
        seg_out,
        w * scale,
        h * scale,
        fps * time_scale,
        crf=task["crf"],
        codec=task["codec"],
        preset=task["preset"],
        pix_fmt=task["pix_fmt"],
        keep_audio=False,
    ) as writer:
        for chunk in upscale_stream(
            model,
            sliced_iter,
            scale=scale,
            time_scale=time_scale,
            exposure=task["exposure"],
            roi=roi,
            tile=task["tile"],
            overlap=task["overlap"],
            halo=task["halo"],
            scene_cut=task["scene_cut"],
            scene_cut_threshold=task["scene_cut_threshold"],
        ):
            for fr in chunk:
                if seen >= plan.trim_front and written < plan.keep_count:
                    writer.write(fr)
                    written += 1
                seen += 1
                if written >= plan.keep_count:
                    break
            if written >= plan.keep_count:
                break
    return {"index": plan.index, "gpu_id": plan.gpu_id, "frames": written, "path": str(seg_out)}


def upscale_video_multi_gpu(
    weights: str | Path | None,
    input_path: str | Path,
    out_path: str | Path,
    gpu_ids: Sequence[int],
    *,
    lora=None,
    lora_scale: float = 1.0,
    scale: int = 4,
    time_scale: int = 1,
    exposure: float | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int | str = "auto",
    overlap: int = OVERLAP,
    halo: int = HALO,
    backend: str = "auto",
    max_frames: int | None = None,
    crf: int = 14,
    codec: str = "h264",
    preset: str | None = None,
    pix_fmt: str | None = None,
    keep_audio: bool = True,
    scene_cut: bool | str = "auto",
    scene_cut_threshold: float = 18.0,
    hdr_tonemap: str = "auto",
    fps: float | Fraction | None = None,
    output_format: str = "auto",
) -> dict:
    """Runs segment-parallel multi-GPU video upscaling with lossless FFmpeg stitching & audio mux."""
    in_p = Path(input_path)
    out_p = Path(out_path)
    info = probe_stream_info(in_p)
    num_in = info.frame_count
    if num_in is not None and max_frames is not None:
        num_in = min(num_in, max_frames)

    write_dir = output_format == "png" or (output_format == "auto" and (out_p.is_dir() or out_p.suffix == ""))
    # Fall back cleanly to single-GPU streaming when clip is short, unknown length, PNG dir, or 1 GPU.
    if len(gpu_ids) <= 1 or write_dir or num_in is None or num_in <= 40:
        model = load_model(weights, f"cuda:{gpu_ids[0]}", lora=lora, lora_scale=lora_scale, backend=backend)
        rep = upscale_video(
            model,
            in_p,
            out_p,
            scale=scale,
            time_scale=time_scale,
            exposure=exposure,
            roi=roi,
            tile=tile,
            overlap=overlap,
            halo=halo,
            max_frames=max_frames,
            crf=crf,
            codec=codec,
            preset=preset,
            pix_fmt=pix_fmt,
            keep_audio=keep_audio,
            scene_cut=scene_cut,
            scene_cut_threshold=scene_cut_threshold,
            hdr_tonemap=hdr_tonemap,
            fps=fps,
            output_format=output_format,
        )
        rep["gpus"] = [gpu_ids[0]]
        return rep

    plans = plan_segments(num_in, gpu_ids, time_scale)
    ext = out_p.suffix or (".mov" if codec == "prores" else ".mp4")
    start = time.perf_counter()
    in_fps = Fraction(fps).limit_denominator(10000) if fps is not None else info.fps
    h, w = info.height, info.width
    if roi is not None:
        h, w = roi[2] - roi[0], roi[3] - roi[1]

    with tempfile.TemporaryDirectory(prefix="obssplat_mgpu_") as tmpdir:
        tmp = Path(tmpdir)
        tasks = [
            {
                "plan": p,
                "weights": str(weights) if weights is not None else None,
                "lora": lora,
                "lora_scale": lora_scale,
                "input_path": str(in_p),
                "seg_out": str(tmp / f"seg_{p.index:03d}{ext}"),
                "scale": scale,
                "time_scale": time_scale,
                "exposure": exposure,
                "roi": roi,
                "tile": tile,
                "overlap": overlap,
                "halo": halo,
                "backend": backend,
                "crf": crf,
                "codec": codec,
                "preset": preset,
                "pix_fmt": pix_fmt,
                "scene_cut": scene_cut,
                "scene_cut_threshold": scene_cut_threshold,
                "hdr_tonemap": hdr_tonemap,
                "fps": str(in_fps),
            }
            for p in plans
        ]
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=len(tasks)) as pool:
            results = pool.map(_segment_worker, tasks)
        results.sort(key=lambda r: r["index"])
        seg_paths = [Path(r["path"]) for r in results]
        use_audio = bool(keep_audio and info.has_audio and not in_p.is_dir())
        stitch_video_segments(
            seg_paths,
            out_p,
            audio_source=in_p if use_audio else None,
            audio_codec=info.audio_codec,
            keep_audio=use_audio,
        )

    seconds = time.perf_counter() - start
    total_out = sum(r["frames"] for r in results)
    return {
        "input": str(in_p),
        "input_frames": num_in,
        "output": str(out_p),
        "output_frames": total_out,
        "output_size": [w * scale, h * scale],
        "output_fps": str(in_fps * time_scale),
        "codec": codec,
        "audio_preserved": bool(keep_audio and info.has_audio and not in_p.is_dir()),
        "gpus": list(gpu_ids),
        "segments": len(plans),
        "seconds": round(seconds, 3),
        "frames_per_second": round(total_out / max(seconds, 1e-9), 3),
    }
