"""Command-line interface for ObsSplat: upscale, inspect, prepare, finetune, evaluate, merge-lora, ui, info, download."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from obssplat.api import HALO, OVERLAP, SCALES, load_model, upscale_video
from obssplat.video_io import CODEC_PROFILES


def _parse_tile_args(raw: list[str] | None) -> tuple[int | str, int, int]:
    """Parse ``--tile auto`` or ``--tile SIZE [OVERLAP [HALO]]``."""
    if not raw:
        return ("auto", OVERLAP, HALO)
    if len(raw) > 3:
        raise SystemExit(f"--tile accepts 1 to 3 values (auto or SIZE [OVERLAP HALO]), got {raw}")
    first = raw[0].strip().lower()
    tile_val: int | str = "auto" if first in ("auto", "0") else int(raw[0])
    overlap_val = int(raw[1]) if len(raw) >= 2 else OVERLAP
    halo_val = int(raw[2]) if len(raw) >= 3 else HALO
    return (tile_val, overlap_val, halo_val)


def _parse_int_list(raw: str) -> tuple[int, ...]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {raw!r}")
    return tuple(vals)


def _progress_printer(label: str, enabled: bool):
    if not enabled:
        return None
    t0 = time.perf_counter()

    def _cb(done: int, total: int | None) -> None:
        dt = max(time.perf_counter() - t0, 1e-6)
        fps = done / dt
        if total and total > 0:
            pct = min(100.0, 100.0 * done / total)
            eta = max(0.0, (total - done) / max(fps, 1e-6))
            mm, ss = divmod(int(eta), 60)
            msg = f"\r[{label}] {done}/{total} ({pct:5.1f}%) | {fps:5.1f} FPS | ETA {mm:02d}:{ss:02d}"
        else:
            msg = f"\r[{label}] {done} frames | {fps:5.1f} FPS"
        print(msg, end="", file=sys.stderr, flush=True)

    return _cb


def _upscale(args: argparse.Namespace) -> int:
    from obssplat.data.probe import VIDEO_EXTENSIONS, list_frame_files

    in_path: Path = args.input
    out_path: Path = args.out
    scene_cut: bool | str = "auto"
    if args.scene_cut:
        scene_cut = True
    elif args.no_scene_cut:
        scene_cut = False
    keep_audio = not args.no_audio

    # Determine whether input is a batch directory of videos vs a single video or frame directory.
    batch_videos: list[Path] | None = None
    if in_path.is_dir():
        direct_frames = list_frame_files(in_path)
        if not direct_frames:
            vids = sorted(
                p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            if not vids:
                raise SystemExit(f"no videos or image frames found in {in_path}")
            batch_videos = vids

    tile_sz, tile_ov, tile_halo = _parse_tile_args(args.tile)

    if args.gpus:
        from obssplat.runtime.multi_gpu import parse_gpu_list, upscale_video_multi_gpu

        gpu_ids = parse_gpu_list(args.gpus)
        if batch_videos is not None:
            out_path.mkdir(parents=True, exist_ok=True)
            ext = ".mov" if args.codec == "prores" else ".mp4"
            results = []
            for vid in batch_videos:
                dst = (
                    out_path / vid.stem
                    if args.output_format == "png"
                    else out_path / f"{vid.stem}_x{args.scale}t{args.time_scale}{ext}"
                )
                rep = upscale_video_multi_gpu(
                    args.weights,
                    vid,
                    dst,
                    gpu_ids,
                    lora=args.lora,
                    lora_scale=args.lora_scale,
                    scale=args.scale,
                    time_scale=args.time_scale,
                    exposure=args.exposure,
                    roi=tuple(args.roi) if args.roi else None,
                    tile=tile_sz,
                    overlap=tile_ov,
                    halo=tile_halo,
                    backend=args.backend,
                    max_frames=args.max_frames,
                    crf=args.crf,
                    codec=args.codec,
                    preset=args.preset,
                    pix_fmt=args.pix_fmt,
                    keep_audio=keep_audio,
                    scene_cut=scene_cut,
                    scene_cut_threshold=args.scene_cut_threshold,
                    hdr_tonemap=args.hdr_tonemap,
                    fps=args.fps,
                    output_format=args.output_format,
                )
                if args.lora:
                    rep["lora"] = args.lora
                results.append(rep)
            print(json.dumps({"batch": True, "count": len(results), "videos": results}, indent=2))
            return 0
        report = upscale_video_multi_gpu(
            args.weights,
            in_path,
            out_path,
            gpu_ids,
            lora=args.lora,
            lora_scale=args.lora_scale,
            scale=args.scale,
            time_scale=args.time_scale,
            exposure=args.exposure,
            roi=tuple(args.roi) if args.roi else None,
            tile=tile_sz,
            overlap=tile_ov,
            halo=tile_halo,
            backend=args.backend,
            max_frames=args.max_frames,
            crf=args.crf,
            codec=args.codec,
            preset=args.preset,
            pix_fmt=args.pix_fmt,
            keep_audio=keep_audio,
            scene_cut=scene_cut,
            scene_cut_threshold=args.scene_cut_threshold,
            hdr_tonemap=args.hdr_tonemap,
            fps=args.fps,
            output_format=args.output_format,
        )
        if args.lora:
            report["lora"] = args.lora
        print(json.dumps(report, indent=2))
        return 0

    model = load_model(
        args.weights, args.device, lora=args.lora, lora_scale=args.lora_scale, backend=args.backend
    )

    def _run_one(src: Path, dst: Path) -> dict:
        cb = _progress_printer(src.name, enabled=not args.no_progress)
        rep = upscale_video(
            model,
            src,
            dst,
            scale=args.scale,
            time_scale=args.time_scale,
            exposure=args.exposure,
            roi=tuple(args.roi) if args.roi else None,
            tile=tile_sz,
            overlap=tile_ov,
            halo=tile_halo,
            max_frames=args.max_frames,
            crf=args.crf,
            codec=args.codec,
            preset=args.preset,
            pix_fmt=args.pix_fmt,
            keep_audio=keep_audio,
            scene_cut=scene_cut,
            scene_cut_threshold=args.scene_cut_threshold,
            hdr_tonemap=args.hdr_tonemap,
            fps=args.fps,
            output_format=args.output_format,
            on_progress=cb,
        )
        if cb is not None:
            print(file=sys.stderr, flush=True)
        if args.lora:
            rep["lora"] = args.lora
        return rep

    if batch_videos is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        ext = ".mov" if args.codec == "prores" else ".mp4"
        results = []
        for vid in batch_videos:
            dst = (
                out_path / vid.stem
                if args.output_format == "png"
                else out_path / f"{vid.stem}_x{args.scale}t{args.time_scale}{ext}"
            )
            results.append(_run_one(vid, dst))
        print(json.dumps({"batch": True, "count": len(results), "videos": results}, indent=2))
        return 0

    report = _run_one(in_path, out_path)
    print(json.dumps(report, indent=2))
    return 0


def _inspect(args: argparse.Namespace) -> int:
    from obssplat.data.probe import inspect_path
    from obssplat.data.validate_dataset import validate_dataset

    report = inspect_path(
        args.path,
        scales=args.scales,
        frames=args.frames,
        crop=args.crop,
        margin=args.margin,
        every=args.every,
    )
    if args.verify:
        val = validate_dataset(
            args.path,
            scales=args.scales,
            frames=args.frames,
            crop=args.crop,
            margin=args.margin,
            every=args.every,
            lr_path=args.lr_path,
        )
        if args.json:
            print(json.dumps({"inspect": report.to_dict(), "validation": val.to_dict()}, indent=2))
        else:
            print(report.format_text())
            print()
            print(val.format_text())
        return 0 if val.ok else 1
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from obssplat.data.prepare import PrepareConfig, prepare_dataset

    mode = "paired" if args.lr_input is not None else args.mode
    cfg = PrepareConfig(
        input_path=args.input,
        out_dir=args.out,
        lr_input_path=args.lr_input,
        mode=mode,
        max_height=args.max_height,
        align=args.align,
        scale=args.scale,
        every=args.every,
        format=args.format,
        jpeg_quality=args.jpeg_quality,
        segment_seconds=args.segment_seconds,
        stride_seconds=args.stride_seconds,
        min_frames=args.min_frames,
        eval_frames=args.eval_frames,
        deduplicate=not args.no_deduplicate,
        cut_detect=not args.no_cut_detect,
        quality_filter=not args.no_quality_filter,
        dark_threshold=args.dark_threshold,
        sharp_min=args.sharp_min,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        split_by=args.split_by,
        guard_seconds=args.guard_seconds,
        contact_sheet=args.contact_sheet,
        workers=args.workers,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    manifest = prepare_dataset(cfg, log=None if args.json else print)
    if args.json:
        print(json.dumps(manifest["stats"], indent=2))
    return 0


def _merge_lora_cli_config(base, args: argparse.Namespace):
    updates: dict = {}
    if args.lora:
        updates["enabled"] = True
    if args.lora_rank is not None:
        updates["rank"] = args.lora_rank
    if args.lora_alpha is not None:
        updates["alpha"] = args.lora_alpha
    if args.lora_dropout is not None:
        updates["dropout"] = args.lora_dropout
    if args.lora_targets is not None:
        targets = tuple(x.strip() for x in args.lora_targets.split(",") if x.strip())
        if not targets:
            raise SystemExit("--lora-targets cannot be empty")
        updates["targets"] = targets
    if args.lora_save_merged:
        updates["save_merged"] = True
    return replace(base, **updates) if updates else base


def _merge_logging_cli_config(base, args: argparse.Namespace):
    updates: dict = {}
    if args.tensorboard:
        updates["tensorboard"] = True
    if args.tb_dir is not None:
        updates["tb_dir"] = args.tb_dir
    if args.wandb:
        updates["wandb"] = True
    if args.wandb_project is not None:
        updates["wandb_project"] = args.wandb_project
    if args.wandb_name is not None:
        updates["wandb_name"] = args.wandb_name
    if args.wandb_entity is not None:
        updates["wandb_entity"] = args.wandb_entity
    if args.wandb_tags is not None:
        updates["wandb_tags"] = tuple(x.strip() for x in args.wandb_tags.split(",") if x.strip())
    if args.wandb_mode is not None:
        updates["wandb_mode"] = args.wandb_mode
    return replace(base, **updates) if updates else base


def _finetune(args: argparse.Namespace) -> int:
    from obssplat.finetune.config import (
        DegradeConfig,
        FinetuneConfig,
        load_config,
        normalize_freeze_prefixes,
    )
    from obssplat.finetune.loggers import LoggerConfig
    from obssplat.finetune.trainer import finetune
    from obssplat.lora import LoraConfig

    if args.config is not None:
        overrides: dict = {}
        for attr in (
            "weights",
            "out_dir",
            "data",
            "lr_data",
            "hr_data",
            "val_data",
            "val_lr_data",
            "scales",
            "frames",
            "every",
            "crop",
            "margin",
            "fps_mode",
            "steps",
            "batch",
            "micro_batch",
            "lr",
            "lr_min",
            "warmup",
            "ema_decay",
            "loss_mse",
            "loss_lpips",
            "lpips_net",
            "vram_preset",
            "render_chunk",
            "device",
            "workers",
            "seed",
            "log_every",
            "val_every",
            "save_every",
            "export_every",
            "preview_every",
            "unfreeze_flow_at",
            "freeze_until",
        ):
            val = getattr(args, attr, None)
            if val is not None:
                overrides[attr] = val
        if args.freeze is not None:
            overrides["freeze"] = normalize_freeze_prefixes(args.freeze.split(","))
        if args.degrade is not None:
            overrides["degrade"] = DegradeConfig.from_preset(args.degrade, codec=not args.no_codec)
        if args.render_checkpoint:
            overrides["render_checkpoint"] = True
        if args.encoder_checkpoint:
            overrides["encoder_checkpoint"] = True
        if args.compile:
            overrides["compile"] = True
        if args.resume:
            overrides["resume"] = True
        if args.no_validate_data:
            overrides["validate_data"] = False
        cfg = load_config(args.config, overrides=overrides)
        cfg = replace(
            cfg,
            lora=_merge_lora_cli_config(cfg.lora, args),
            logging=_merge_logging_cli_config(cfg.logging, args),
        )
    else:
        if args.weights is None or args.out_dir is None:
            raise SystemExit("obssplat finetune requires --weights and --out (or --config)")
        degrade_cfg = DegradeConfig.from_preset(args.degrade or "real", codec=not args.no_codec)
        freeze = normalize_freeze_prefixes(args.freeze.split(",")) if args.freeze else ()
        lora_cfg = _merge_lora_cli_config(LoraConfig(), args)
        log_cfg = _merge_logging_cli_config(LoggerConfig(), args)
        default_lr = 1e-4 if lora_cfg.enabled else 3e-5
        cfg = FinetuneConfig(
            weights=args.weights,
            out_dir=args.out_dir,
            data=args.data,
            lr_data=args.lr_data,
            hr_data=args.hr_data,
            val_data=args.val_data,
            val_lr_data=args.val_lr_data,
            scales=args.scales or (4,),
            frames=args.frames if args.frames is not None else 14,
            every=args.every or (1,),
            crop=args.crop,
            margin=args.margin,
            fps_mode=args.fps_mode or "auto",
            degrade=degrade_cfg,
            steps=args.steps if args.steps is not None else 5000,
            batch=args.batch if args.batch is not None else 8,
            micro_batch=args.micro_batch,
            lr=args.lr if args.lr is not None else default_lr,
            lr_min=args.lr_min if args.lr_min is not None else 1e-6,
            warmup=args.warmup if args.warmup is not None else 500,
            ema_decay=args.ema_decay if args.ema_decay is not None else 0.999,
            loss_mse=args.loss_mse if args.loss_mse is not None else 10.0,
            loss_lpips=args.loss_lpips if args.loss_lpips is not None else 0.0,
            lpips_net=args.lpips_net or "alex",
            freeze=freeze,
            freeze_until=args.freeze_until,
            unfreeze_flow_at=args.unfreeze_flow_at,
            device=args.device or "cuda",
            vram_preset=args.vram_preset or "auto",
            render_chunk=args.render_chunk,
            render_checkpoint=True if args.render_checkpoint else None,
            encoder_checkpoint=True if args.encoder_checkpoint else None,
            compile=args.compile,
            seed=args.seed if args.seed is not None else 1,
            workers=args.workers if args.workers is not None else 4,
            log_every=args.log_every if args.log_every is not None else 50,
            val_every=args.val_every if args.val_every is not None else 1000,
            save_every=args.save_every if args.save_every is not None else 1000,
            export_every=args.export_every if args.export_every is not None else 0,
            preview_every=args.preview_every if args.preview_every is not None else 0,
            resume=args.resume,
            validate_data=not args.no_validate_data,
            lora=lora_cfg,
            logging=log_cfg,
        )

    result = finetune(cfg, log=lambda msg: print(msg, file=sys.stderr, flush=True))
    out_payload = {
        "status": result.status,
        "step": result.step,
        "out_dir": result.out_dir,
        "final_weights": result.final_weights,
        "best_weights": result.best_weights,
        "best_psnr_y": result.best_psnr_y,
        "elapsed_s": result.elapsed_s,
    }
    if result.merged_weights is not None:
        out_payload["merged_weights"] = result.merged_weights
    print(json.dumps(out_payload, indent=2))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from obssplat.eval.runner import evaluate_weights, format_eval_report, write_eval_report

    report = evaluate_weights(
        args.weights,
        args.data,
        lora=args.lora,
        lora_scale=args.lora_scale,
        scale=args.scale,
        time_scale=args.time_scale,
        split=args.split,
        degrade=args.degrade,
        lr_data=args.lr_data,
        exposure=args.exposure,
        compare_weights=args.compare,
        device=args.device,
        max_clips=args.max_clips,
        max_frames=args.max_frames,
        compute_lpips=args.lpips,
        save_visuals=args.save_visuals,
    )
    if args.out is not None:
        write_eval_report(report, args.out)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_eval_report(report))
    return 0


def _info(args: argparse.Namespace) -> int:
    from obssplat.diagnostics import format_system_info, system_info

    info = system_info(weights=args.weights, lora=args.lora)
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(format_system_info(info))
    return 0


def _merge_lora(args: argparse.Namespace) -> int:
    from obssplat.lora import merge_lora_files
    from obssplat.weights import resolve_weights

    base_path = resolve_weights(args.weights)
    out = merge_lora_files(
        base_path,
        args.lora,
        args.out,
        default_scale=args.scale,
        version=args.version,
    )
    print(
        json.dumps(
            {
                "base_weights": str(base_path),
                "adapters": list(args.lora),
                "scale": args.scale,
                "out": str(out),
                "size_mb": round(out.stat().st_size / (1024**2), 2),
            },
            indent=2,
        )
    )
    return 0


def _ui(args: argparse.Namespace) -> int:
    from obssplat.ui.app import launch_ui

    launch_ui(
        weights=args.weights,
        device=args.device,
        backend=args.backend,
        lora=args.lora,
        host=args.host,
        port=args.port,
        share=args.share,
    )
    return 0


def _download(args: argparse.Namespace) -> int:
    from obssplat.weights import download_weights, sha256_file

    path = download_weights(
        dest=args.out,
        url=args.url,
        repo_id=args.repo_id,
        filename=args.filename,
        revision=args.revision,
        sha256=args.sha256,
        verify_default=not args.no_verify,
        force=args.force,
    )
    print(
        json.dumps({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}, indent=2)
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="obssplat", description="ObsSplat video super-resolution")
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------ upscale
    up = sub.add_parser("upscale", help="upscale a video, frame directory, or batch folder in space and time")
    up.add_argument("--input", "-i", type=Path, required=True, help="input video, frame dir, or video folder")
    up.add_argument("--out", "-o", type=Path, required=True, help="output video path or output directory")
    up.add_argument("--weights", "-w", help="ObsSplat weights file (default: $OBSSPLAT_WEIGHTS)")
    up.add_argument(
        "--lora",
        action="append",
        help="LoRA adapter file (PATH or PATH:SCALE) merged before inference; repeatable",
    )
    up.add_argument("--lora-scale", type=float, default=1.0, help="default scale for --lora adapters")
    up.add_argument("--scale", "-s", type=int, default=4, choices=SCALES, help="spatial factor")
    up.add_argument("--time-scale", "-t", type=int, default=1, help="output frames per input frame interval")
    up.add_argument(
        "--exposure", type=float, help="shutter time / frame interval, in (0, 1]; unknown if omitted"
    )
    up.add_argument(
        "--roi", type=int, nargs=4, metavar=("Y0", "X0", "Y1", "X1"), help="render only this input region"
    )
    up.add_argument(
        "--tile",
        nargs="+",
        default=None,
        metavar="TILE",
        help="spatial tiling: 'auto' (default, VRAM-aware) or SIZE [OVERLAP [HALO]] in input pixels",
    )
    up.add_argument("--max-frames", type=int, help="only the first N input frames")
    up.add_argument(
        "--codec",
        default="h264",
        choices=sorted(CODEC_PROFILES),
        help="output video codec (default: h264)",
    )
    up.add_argument("--preset", help="encoder speed preset (e.g. fast, medium, p4)")
    up.add_argument("--pix-fmt", help="output pixel format (e.g. yuv420p, yuv420p10le)")
    up.add_argument("--crf", type=int, default=14, help="codec quality factor CRF/CQ (lower is better)")
    up.add_argument("--no-audio", action="store_true", help="do not preserve audio stream from input video")
    sc = up.add_mutually_exclusive_group()
    sc.add_argument(
        "--scene-cut",
        action="store_true",
        help="split inference at hard scene cuts (default: automatic when --time-scale > 1)",
    )
    sc.add_argument("--no-scene-cut", action="store_true", help="disable scene-cut splitting")
    up.add_argument(
        "--scene-cut-threshold",
        type=float,
        default=18.0,
        help="minimum luma MAE threshold for scene-cut detection (default: 18.0)",
    )
    up.add_argument(
        "--hdr-tonemap",
        choices=("auto", "on", "off"),
        default="auto",
        help="HDR10/HLG tone-mapping & auto-rotation decode mode (default: auto)",
    )
    up.add_argument("--fps", type=float, help="input frame rate when reading from an image directory")
    up.add_argument(
        "--output-format",
        choices=("auto", "video", "png"),
        default="auto",
        help="output format (default: auto from --out path)",
    )
    up.add_argument("--no-progress", action="store_true", help="disable stderr progress bar")
    up.add_argument(
        "--gpus", help="comma-separated CUDA GPU indices (e.g. 0,1) or 'all' for parallel upscale"
    )
    up.add_argument(
        "--backend",
        choices=("auto", "triton", "pytorch"),
        default="auto",
        help="CUDA kernel backend: auto (default), triton, or pytorch (zero Triton dependency)",
    )
    up.add_argument("--device", default="cuda")

    # ------------------------------------------------------------------ inspect
    insp = sub.add_parser(
        "inspect", help="inspect raw videos or a prepared dataset for fine-tuning readiness"
    )
    insp.add_argument("path", type=Path, help="video file, directory, or prepared dataset directory")
    insp.add_argument(
        "--lr-path", type=Path, help="optional paired LR directory to validate alongside HR path"
    )
    insp.add_argument("--scales", type=_parse_int_list, default=(4,), help="target scales, e.g. 4 or 2,4,6,8")
    insp.add_argument("--frames", type=int, default=14, help="clip window length in LR frames")
    insp.add_argument("--crop", type=int, default=None, help="LR crop size (default: per-scale preset)")
    insp.add_argument(
        "--margin", type=int, default=None, help="LR context margin (default: per-scale preset)"
    )
    insp.add_argument("--every", type=int, default=1, help="temporal frame step")
    insp.add_argument("--verify", action="store_true", help="also run full pre-flight dataset validation")
    insp.add_argument("--json", action="store_true", help="emit JSON output")

    # ------------------------------------------------------------------ prepare
    prep = sub.add_parser("prepare", help="prepare clean train/val/test datasets from raw videos or frames")
    prep.add_argument("--input", "-i", type=Path, required=True, help="raw HR video file or directory")
    prep.add_argument("--out", "-o", type=Path, required=True, help="output dataset directory")
    prep.add_argument("--lr-input", type=Path, help="optional LR directory for paired LR/HR preparation")
    prep.add_argument("--mode", choices=("hr", "paired"), default="hr", help="dataset preparation mode")
    prep.add_argument(
        "--max-height", type=int, default=0, help="downscale taller footage to this height (0=keep)"
    )
    prep.add_argument(
        "--align", type=int, default=16, help="align spatial dimensions down to a multiple of N"
    )
    prep.add_argument("--scale", type=int, help="paired mode: expected integer scale factor")
    prep.add_argument("--every", type=int, help="paired mode: expected HR/LR temporal step")
    prep.add_argument(
        "--format", choices=("jpg", "png"), default="jpg", help="train frame format (val/test PNG)"
    )
    prep.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality when --format jpg")
    prep.add_argument(
        "--segment-seconds", type=float, default=3.0, help="target duration of training segments"
    )
    prep.add_argument("--stride-seconds", type=float, default=10.0, help="sampling stride along each shot")
    prep.add_argument("--min-frames", type=int, default=32, help="minimum unique frames per segment")
    prep.add_argument("--eval-frames", type=int, default=32, help="frames per val/test evaluation sequence")
    prep.add_argument("--no-deduplicate", action="store_true", help="keep repeated frames")
    prep.add_argument("--no-cut-detect", action="store_true", help="disable shot-cut splitting")
    prep.add_argument(
        "--no-quality-filter", action="store_true", help="disable dark/blurry segment filtering"
    )
    prep.add_argument("--dark-threshold", type=float, default=12.0, help="minimum mean luma threshold")
    prep.add_argument("--sharp-min", type=float, default=40.0, help="minimum median Laplacian variance")
    prep.add_argument("--val-fraction", type=float, default=0.10, help="validation split fraction")
    prep.add_argument("--test-fraction", type=float, default=0.05, help="test split fraction")
    prep.add_argument("--split-by", choices=("auto", "video", "segment"), default="auto")
    prep.add_argument(
        "--guard-seconds", type=float, default=10.0, help="temporal guard around val/test segments"
    )
    prep.add_argument(
        "--contact-sheet", action="store_true", help="render preview_<split>.png contact sheets"
    )
    prep.add_argument("--workers", type=int, default=4, help="parallel rendering workers")
    prep.add_argument("--seed", type=int, default=1, help="deterministic split seed")
    prep.add_argument("--overwrite", action="store_true", help="replace an existing output directory")
    prep.add_argument("--json", action="store_true", help="print stats JSON")

    # ------------------------------------------------------------------ finetune
    ft = sub.add_parser("finetune", help="fine-tune ObsSplat from safetensors weights")
    ft.add_argument("--config", type=Path, help="optional TOML or JSON fine-tuning config file")
    ft.add_argument("--weights", "-w", help="base obssplat.safetensors weights")
    ft.add_argument("--out", "-o", dest="out_dir", help="output run directory")
    ft.add_argument("--data", help="prepared dataset dir/manifest.json or raw HR videos/frames")
    ft.add_argument("--lr-data", help="paired mode: LR videos/frames directory")
    ft.add_argument("--hr-data", help="paired mode: HR videos/frames directory")
    ft.add_argument("--val-data", help="optional held-out validation dataset")
    ft.add_argument("--val-lr-data", help="optional paired validation LR directory")
    ft.add_argument("--scales", type=_parse_int_list, help="spatial scales, e.g. 4 or 2,4,6,8")
    ft.add_argument("--frames", type=int, help="clip length in LR frames (default: 14)")
    ft.add_argument("--every", type=_parse_int_list, help="temporal step(s), e.g. 1 or 4,8")
    ft.add_argument("--crop", type=int, help="LR crop size (multiple of 8)")
    ft.add_argument("--margin", type=int, help="LR context margin for live optical flow")
    ft.add_argument("--fps-mode", choices=("auto", "standard", "hfr"), help="exposure synthesis mode")
    ft.add_argument(
        "--degrade", choices=("real", "clean", "camera", "mild", "heavy"), help="degradation preset"
    )
    ft.add_argument("--no-codec", action="store_true", help="disable FFmpeg codec simulation in degradation")
    ft.add_argument("--steps", type=int, help="optimizer steps (default: 5000)")
    ft.add_argument("--batch", type=int, help="global batch size (default: 8)")
    ft.add_argument("--micro-batch", type=int, help="micro-batch size for gradient accumulation")
    ft.add_argument("--lr", type=float, help="peak learning rate (default: 3e-5, or 1e-4 with --lora)")
    ft.add_argument("--lr-min", type=float, help="minimum cosine learning rate (default: 1e-6)")
    ft.add_argument("--warmup", type=int, help="linear warmup steps (default: 500)")
    ft.add_argument("--ema-decay", type=float, help="EMA decay (default: 0.999)")
    ft.add_argument("--loss-mse", type=float, help="MSE weight alongside Charbonnier (default: 10.0)")
    ft.add_argument(
        "--loss-lpips",
        type=float,
        help="optional perceptual LPIPS weight in IEEE FP32 (default: 0.0; requires lpips)",
    )
    ft.add_argument(
        "--lpips-net",
        choices=("alex", "vgg"),
        help="LPIPS backbone when --loss-lpips > 0 (default: alex)",
    )
    ft.add_argument("--freeze", help="comma-separated modules/prefixes to freeze, e.g. encoder,motion")
    ft.add_argument(
        "--freeze-until", type=int, help="step to unfreeze --freeze modules (default: entire run)"
    )
    ft.add_argument("--unfreeze-flow-at", type=int, help="step to start fine-tuning RAFT flow")
    ft.add_argument(
        "--preset",
        dest="vram_preset",
        choices=("auto", "gh200", "32gb", "24gb", "16gb", "12gb", "8gb"),
        help="VRAM preset for micro-batch and activation checkpointing",
    )
    ft.add_argument("--render-chunk", type=int, help="targets rendered per chunk")
    ft.add_argument("--render-checkpoint", action="store_true", help="checkpoint render chunks")
    ft.add_argument("--encoder-checkpoint", action="store_true", help="checkpoint encoder RSTB blocks")
    ft.add_argument("--compile", action="store_true", help="enable torch.compile for heavy modules")
    ft.add_argument("--device", help="training device (default: cuda)")
    ft.add_argument("--workers", type=int, help="DataLoader worker processes (default: 4)")
    ft.add_argument("--seed", type=int, help="random seed (default: 1)")
    ft.add_argument("--log-every", type=int, help="logging interval in steps")
    ft.add_argument("--val-every", type=int, help="validation interval in steps (0=off)")
    ft.add_argument("--save-every", type=int, help="checkpoint interval in steps")
    ft.add_argument("--export-every", type=int, help="periodic safetensors export interval (0=off)")
    ft.add_argument("--preview-every", type=int, help="visual preview PNG interval (0=off)")
    ft.add_argument("--resume", action="store_true", help="resume from <out>/checkpoints/latest.pt")
    ft.add_argument("--no-validate-data", action="store_true", help="skip pre-flight dataset validation")
    ft.add_argument("--lora", action="store_true", help="enable LoRA adapter fine-tuning (.lora.safetensors)")
    ft.add_argument("--lora-rank", type=int, help="LoRA adapter rank r (default: 16)")
    ft.add_argument("--lora-alpha", type=float, help="LoRA adapter scaling alpha (default: 16.0)")
    ft.add_argument("--lora-dropout", type=float, help="LoRA input dropout in [0, 1) (default: 0.0)")
    ft.add_argument(
        "--lora-targets",
        help="comma-separated LoRA preset/targets: default, decoder, attention, all, or module prefixes",
    )
    ft.add_argument(
        "--lora-save-merged",
        action="store_true",
        help="also export a merged standalone final.safetensors at run completion",
    )
    ft.add_argument("--tensorboard", action="store_true", help="log metrics and previews to TensorBoard")
    ft.add_argument("--tb-dir", help="TensorBoard log directory (default: <out>/tb)")
    ft.add_argument("--wandb", action="store_true", help="log metrics and previews to Weights & Biases")
    ft.add_argument("--wandb-project", help="Weights & Biases project name (default: obssplat)")
    ft.add_argument("--wandb-name", help="Weights & Biases run name")
    ft.add_argument("--wandb-entity", help="Weights & Biases team/entity")
    ft.add_argument("--wandb-tags", help="comma-separated Weights & Biases tags")
    ft.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        help="Weights & Biases mode (default: online)",
    )

    # ------------------------------------------------------------------ evaluate
    ev = sub.add_parser("evaluate", help="evaluate ObsSplat weights against ground truth and baseline")
    ev.add_argument("--weights", "-w", required=True, help="ObsSplat weights file to evaluate")
    ev.add_argument(
        "--lora",
        action="append",
        help="LoRA adapter file (PATH or PATH:SCALE) merged onto --weights; repeatable",
    )
    ev.add_argument("--lora-scale", type=float, default=1.0, help="default scale for --lora adapters")
    ev.add_argument("--data", required=True, help="prepared dataset dir, raw HR dir, or video")
    ev.add_argument("--lr-data", help="optional paired LR directory")
    ev.add_argument("--split", default="val", help="manifest split to evaluate (default: val)")
    ev.add_argument("--compare", help="optional baseline weights for side-by-side delta comparison")
    ev.add_argument("--scale", "-s", type=int, default=4, choices=SCALES, help="spatial scale")
    ev.add_argument("--time-scale", "-t", type=int, default=1, help="temporal factor")
    ev.add_argument("--degrade", choices=("clean", "camera", "h264"), default="clean")
    ev.add_argument("--exposure", type=float, help="known exposure metadata in (0, 1]")
    ev.add_argument("--max-clips", type=int, help="limit number of clips evaluated")
    ev.add_argument("--max-frames", type=int, help="limit frames per clip")
    ev.add_argument("--lpips", action="store_true", help="also compute AlexNet LPIPS (requires lpips)")
    ev.add_argument("--save-visuals", type=Path, help="directory for side-by-side comparison PNGs")
    ev.add_argument("--out", "-o", type=Path, help="optional JSON report output path")
    ev.add_argument("--device", default="cuda")
    ev.add_argument("--json", action="store_true", help="emit JSON instead of summary table")

    # ------------------------------------------------------------------ merge-lora
    ml = sub.add_parser("merge-lora", help="merge one or more LoRA adapters into standalone weights")
    ml.add_argument("--weights", "-w", help="base obssplat.safetensors weights (default: $OBSSPLAT_WEIGHTS)")
    ml.add_argument(
        "--lora",
        action="append",
        required=True,
        help="LoRA adapter file (PATH or PATH:SCALE); repeat to stack multiple adapters",
    )
    ml.add_argument("--scale", type=float, default=1.0, help="default scale when omitted in PATH:SCALE")
    ml.add_argument("--out", "-o", type=Path, required=True, help="output merged .safetensors path")
    ml.add_argument("--version", help="optional version metadata string for the merged weights")

    # ------------------------------------------------------------------ info
    inf = sub.add_parser("info", help="show hardware, backend, codec, and optional weights/LoRA diagnostics")
    inf.add_argument("--weights", "-w", type=Path, help="optional safetensors weights file to inspect")
    inf.add_argument("--lora", type=Path, help="optional LoRA adapter file (.lora.safetensors) to inspect")
    inf.add_argument("--json", action="store_true", help="emit JSON output")

    # ------------------------------------------------------------------ ui
    ui = sub.add_parser("ui", help="launch the interactive Gradio Web Studio (requires obs-splat[ui])")
    ui.add_argument("--weights", "-w", help="ObsSplat weights file (default: $OBSSPLAT_WEIGHTS)")
    ui.add_argument("--lora", help="optional default LoRA adapter file")
    ui.add_argument("--device", default="cuda")
    ui.add_argument(
        "--backend",
        choices=("auto", "triton", "pytorch"),
        default="auto",
        help="CUDA kernel backend: auto (default), triton, or pytorch",
    )
    ui.add_argument("--host", default="0.0.0.0", help="bind address (default: 0.0.0.0)")
    ui.add_argument("--port", type=int, default=7860, help="HTTP port (default: 7860)")
    ui.add_argument("--share", action="store_true", help="create a public Gradio share link")

    # ------------------------------------------------------------------ download
    dl = sub.add_parser("download", help="download and verify ObsSplat safetensors weights")
    dl.add_argument(
        "--out", "-o", type=Path, help="destination file (default: ~/.cache/obssplat/obssplat.safetensors)"
    )
    dl.add_argument("--url", help="direct download URL (or set $OBSSPLAT_WEIGHTS_URL)")
    dl.add_argument("--repo-id", help="Hugging Face repo id (default: latrixlabs/obs-splat)")
    dl.add_argument("--filename", default="obssplat.safetensors", help="weights filename inside repo")
    dl.add_argument("--revision", default="main", help="repository revision / tag")
    dl.add_argument("--sha256", help="optional expected SHA-256 hex digest (default: built-in v0.1.0 digest)")
    dl.add_argument(
        "--no-verify", action="store_true", help="skip default SHA-256 check for custom revisions"
    )
    dl.add_argument("--force", action="store_true", help="re-download even if cached")

    args = parser.parse_args(argv)
    dispatch = {
        "upscale": _upscale,
        "inspect": _inspect,
        "prepare": _prepare,
        "finetune": _finetune,
        "evaluate": _evaluate,
        "merge-lora": _merge_lora,
        "ui": _ui,
        "info": _info,
        "download": _download,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
