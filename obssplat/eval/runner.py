"""End-to-end model evaluation and base-vs-finetuned comparison runner."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from obssplat.api import load_model, upscale
from obssplat.eval.metrics import LPIPSMetric, psnr_y, ssim_y, tof
from obssplat.finetune.degrade import (
    SRGB_TO_LINEAR,
    CodecParams,
    available_codecs,
    downsample_uint8,
    encode_decode,
    sample_camera,
    simulate_camera,
)
from obssplat.finetune.sources import is_paired_manifest, open_clip_source, open_paired_source


def _bicubic_upscale_clip(lr: np.ndarray, scale: int, time_scale: int) -> np.ndarray:
    """Bicubic spatial resize + linear temporal frame blend baseline for comparison."""
    t, h, w, _ = lr.shape
    th, tw = h * scale, w * scale
    up = np.stack([cv2.resize(f, (tw, th), interpolation=cv2.INTER_CUBIC) for f in lr])
    if time_scale == 1:
        return up
    out = []
    for i in range(t - 1):
        a = up[i].astype(np.float32)
        b = up[i + 1].astype(np.float32)
        for k in range(time_scale):
            alpha = k / float(time_scale)
            frame = a * (1.0 - alpha) + b * alpha
            out.append(np.floor(np.clip(frame, 0.0, 255.0) + 0.5).astype(np.uint8))
    out.append(up[-1])
    return np.stack(out)


def _degrade_eval_lr(hr_keys: np.ndarray, scale: int, profile: str, seed: int) -> np.ndarray:
    h, w = hr_keys.shape[1:3]
    size = (h // scale, w // scale)
    if profile == "clean":
        return np.stack([downsample_uint8(f, size) for f in hr_keys])
    if profile == "h264":
        lr = np.stack([downsample_uint8(f, size) for f in hr_keys])
        if "h264" not in available_codecs():
            raise RuntimeError("h264 evaluation profile requires FFmpeg with libx264")
        return encode_decode(lr, CodecParams("h264", crf=28, keyint=30, bframes=0, preset="medium", lead=0))
    if profile == "camera":
        rng = np.random.default_rng(seed)
        lin = np.stack(
            [
                cv2.resize(
                    cv2.GaussianBlur(SRGB_TO_LINEAR[f], (0, 0), 1.2, borderType=cv2.BORDER_REFLECT_101),
                    size[::-1],
                    interpolation=cv2.INTER_AREA,
                )
                for f in hr_keys
            ]
        )
        params = sample_camera(rng, "medium", exposure=0.5, night=False)
        return simulate_camera(np.clip(lin, 0.0, 1.0), params, rng)
    raise ValueError(f"unknown eval degrade profile {profile!r}; expected 'clean', 'camera', or 'h264'")


def _score_clip(pred: np.ndarray, gt: np.ndarray, lpips_fn: LPIPSMetric | None = None) -> dict[str, float]:
    psnrs = [psnr_y(p, g) for p, g in zip(pred, gt, strict=True)]
    ssims = [ssim_y(p, g) for p, g in zip(pred, gt, strict=True)]
    tofs = (
        [tof(gt[i], gt[i + 1], pred[i], pred[i + 1]) for i in range(len(pred) - 1)] if len(pred) >= 2 else []
    )
    res = {
        "psnr_y": float(np.mean(psnrs)),
        "ssim_y": float(np.mean(ssims)),
        "tof": float(np.mean(tofs)) if tofs else 0.0,
    }
    if lpips_fn is not None:
        res["lpips"] = float(np.mean([lpips_fn(p, g) for p, g in zip(pred, gt, strict=True)]))
    return res


def _write_comparison_visual(path: Path, panels: list[tuple[str, np.ndarray]]) -> None:
    labeled = []
    for title, rgb in panels:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bar = np.full((28, bgr.shape[1], 3), 20, dtype=np.uint8)
        cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        labeled.append(np.concatenate([bar, bgr], axis=0))
    canvas = np.concatenate(labeled, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def evaluate_weights(
    weights: str | Path,
    data: str | Path,
    *,
    lora: str | Path | Sequence[str | Path] | None = None,
    lora_scale: float = 1.0,
    scale: int = 4,
    time_scale: int = 1,
    split: str = "val",
    degrade: str = "clean",
    lr_data: str | Path | None = None,
    exposure: float | None = None,
    compare_weights: str | Path | None = None,
    device: str = "cuda",
    max_clips: int | None = None,
    max_frames: int | None = None,
    compute_lpips: bool = False,
    save_visuals: str | Path | None = None,
    seed: int = 1,
) -> dict:
    """Evaluates an ObsSplat model (with optional LoRA adapter(s) and comparison baseline) against ground truth."""
    t0 = time.perf_counter()
    paired = lr_data is not None or is_paired_manifest(data)
    if paired:
        src = open_paired_source(data, lr_data, split=split)
        scale = src.scale
        time_scale = src.every
        clip_names = src.names[:max_clips] if max_clips else src.names
    else:
        src = open_clip_source(data, split=split)
        clip_names = sorted(src.shapes)
        if max_clips:
            clip_names = clip_names[:max_clips]

    if not clip_names:
        raise ValueError(f"no evaluation clips found at {data} (split={split!r})")

    model = load_model(weights, device=device, lora=lora, lora_scale=lora_scale)
    base_model = load_model(compare_weights, device=device) if compare_weights is not None else None
    lpips_fn = LPIPSMetric("alex", device=device) if compute_lpips else None
    visual_dir = Path(save_visuals) if save_visuals is not None else None

    clip_results = []
    for idx, name in enumerate(clip_names):
        if paired:
            lr_frames = src.lr.read_full(name, max_frames=max_frames)
            need_hr = (len(lr_frames) - 1) * time_scale + 1
            gt_frames = src.hr.read_full(name, max_frames=need_hr)
            if len(lr_frames) < 2 or len(gt_frames) < need_hr:
                continue
        else:
            hr_full = src.read_full(name, max_frames=max_frames)
            if len(hr_full) < time_scale + 1:
                continue
            n_lr = (len(hr_full) - 1) // time_scale + 1
            usable = (n_lr - 1) * time_scale + 1
            gt_frames = hr_full[:usable]
            h, w = (gt_frames.shape[1] // scale) * scale, (gt_frames.shape[2] // scale) * scale
            gt_frames = gt_frames[:, :h, :w]
            hr_keys = gt_frames[::time_scale]
            lr_frames = _degrade_eval_lr(hr_keys, scale, degrade, seed=seed + idx)

        pred = np.concatenate(
            list(upscale(model, lr_frames, scale=scale, time_scale=time_scale, exposure=exposure))
        )
        bic = _bicubic_upscale_clip(lr_frames, scale, time_scale)
        rec: dict = {
            "clip": name,
            "frames": int(len(gt_frames)),
            "model": _score_clip(pred, gt_frames, lpips_fn),
            "bicubic": _score_clip(bic, gt_frames, lpips_fn),
        }
        base_pred = None
        if base_model is not None:
            base_pred = np.concatenate(
                list(upscale(base_model, lr_frames, scale=scale, time_scale=time_scale, exposure=exposure))
            )
            rec["baseline"] = _score_clip(base_pred, gt_frames, lpips_fn)
            rec["delta_vs_baseline"] = {
                "psnr_y": round(rec["model"]["psnr_y"] - rec["baseline"]["psnr_y"], 4),
                "ssim_y": round(rec["model"]["ssim_y"] - rec["baseline"]["ssim_y"], 5),
                "tof": round(rec["model"]["tof"] - rec["baseline"]["tof"], 5),
            }
        rec["delta_vs_bicubic"] = {
            "psnr_y": round(rec["model"]["psnr_y"] - rec["bicubic"]["psnr_y"], 4),
            "ssim_y": round(rec["model"]["ssim_y"] - rec["bicubic"]["ssim_y"], 5),
        }
        clip_results.append(rec)

        if visual_dir is not None:
            mid = len(gt_frames) // 2
            panels = [("Bicubic", bic[mid])]
            if base_pred is not None:
                panels.append(("Baseline", base_pred[mid]))
            panels.append(("Model", pred[mid]))
            panels.append(("GT", gt_frames[mid]))
            safe = name.replace("/", "__")
            _write_comparison_visual(visual_dir / f"{safe}_f{mid:04d}.png", panels)

    if not clip_results:
        raise RuntimeError(f"no clips had enough frames to evaluate for time_scale={time_scale}")

    def _agg(key: str) -> dict[str, float]:
        metrics = clip_results[0][key].keys()
        return {m: round(float(np.mean([c[key][m] for c in clip_results])), 5) for m in metrics}

    summary: dict = {
        "model": _agg("model"),
        "bicubic": _agg("bicubic"),
    }
    if base_model is not None:
        summary["baseline"] = _agg("baseline")
        summary["delta_vs_baseline"] = {
            "psnr_y": round(summary["model"]["psnr_y"] - summary["baseline"]["psnr_y"], 4),
            "ssim_y": round(summary["model"]["ssim_y"] - summary["baseline"]["ssim_y"], 5),
            "tof": round(summary["model"]["tof"] - summary["baseline"]["tof"], 5),
        }
    summary["delta_vs_bicubic"] = {
        "psnr_y": round(summary["model"]["psnr_y"] - summary["bicubic"]["psnr_y"], 4),
        "ssim_y": round(summary["model"]["ssim_y"] - summary["bicubic"]["ssim_y"], 5),
    }

    lora_list = [str(lora)] if isinstance(lora, (str, Path)) else ([str(x) for x in lora] if lora else [])
    return {
        "weights": str(weights),
        "lora": lora_list,
        "lora_scale": lora_scale if lora_list else None,
        "compare_weights": str(compare_weights) if compare_weights is not None else None,
        "data": str(data),
        "split": split,
        "scale": scale,
        "time_scale": time_scale,
        "degrade": "paired" if paired else degrade,
        "clips_evaluated": len(clip_results),
        "total_frames": sum(c["frames"] for c in clip_results),
        "seconds": round(time.perf_counter() - t0, 3),
        "summary": summary,
        "clips": clip_results,
    }


def format_eval_report(report: dict) -> str:
    """Formats an evaluation report dict as a readable summary table."""
    s = report["summary"]
    lines = [
        f"ObsSplat Evaluation ({report['clips_evaluated']} clips, {report['total_frames']} frames, "
        f"x{report['scale']} spatial / x{report['time_scale']} temporal, profile={report['degrade']})",
        f"{'Method':<14} {'PSNR-Y (dB)':>12} {'SSIM-Y':>10} {'tOF':>10}",
        "-" * 50,
    ]
    for label, key in (("Bicubic", "bicubic"), ("Baseline", "baseline"), ("Model", "model")):
        if key not in s:
            continue
        m = s[key]
        lines.append(f"{label:<14} {m['psnr_y']:>12.3f} {m['ssim_y']:>10.5f} {m['tof']:>10.5f}")
    d_bic = s["delta_vs_bicubic"]
    lines.append(f"Delta vs Bicubic:  PSNR-Y {d_bic['psnr_y']:+.3f} dB, SSIM-Y {d_bic['ssim_y']:+.5f}")
    if "delta_vs_baseline" in s:
        d_base = s["delta_vs_baseline"]
        lines.append(
            f"Delta vs Baseline: PSNR-Y {d_base['psnr_y']:+.3f} dB, "
            f"SSIM-Y {d_base['ssim_y']:+.5f}, tOF {d_base['tof']:+.5f}"
        )
    return "\n".join(lines)


def write_eval_report(report: dict, out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
