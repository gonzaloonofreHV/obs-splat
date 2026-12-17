"""Hardware, runtime backend, codec, and weights diagnostics for ``obssplat info``."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import torch

from obssplat.finetune.degrade import available_codecs
from obssplat.lora import read_lora_metadata
from obssplat.weights import read_config, read_metadata


def _gpu_backend_label(major: int, minor: int) -> str:
    if (major, minor) == (12, 0):
        return "blackwell_sm120"
    if (major, minor) == (9, 0):
        return "hopper_sm90"
    if (major, minor) == (8, 9):
        return "ada_sm89"
    if (major, minor) == (8, 0):
        return "ampere_sm80"
    if (major, minor) == (8, 6):
        return "ampere_sm86"
    return f"cuda_sm{major}{minor}"


def system_info(weights: str | Path | None = None, *, lora: str | Path | None = None) -> dict:
    """Collects non-mutating runtime, hardware, ISA, codec, and optional weights/LoRA metadata."""
    from obssplat import __version__
    from obssplat.cpu import ext as cpu_ext
    from obssplat.utils import triton_compat

    triton_avail = triton_compat.triton_installed()
    triton_version = triton_compat.triton_version_str()
    gluon_available, gluon_reason = triton_compat.gluon_status()
    tma_available = triton_compat.tma_descriptor_supported()
    cuda_graphs_available = triton_compat.cuda_graphs_supported()

    info: dict = {
        "obssplat_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_backend": triton_compat.active_cuda_backend(),
        "triton_available": triton_avail,
        "triton_version": triton_version,
        "gluon_available": gluon_available,
        "gluon_reason": gluon_reason,
        "tma_available": tma_available,
        "cuda_graphs_available": cuda_graphs_available,
        "tensorboard_available": importlib.util.find_spec("tensorboard") is not None,
        "wandb_available": importlib.util.find_spec("wandb") is not None,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "ffprobe_available": shutil.which("ffprobe") is not None,
        "ffmpeg_encoders": list(available_codecs()),
    }

    if torch.cuda.is_available():
        gpus = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            major, minor = torch.cuda.get_device_capability(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "capability": f"{major}.{minor}",
                    "backend": _gpu_backend_label(major, minor),
                    "vram_gib": round(props.total_memory / (1024**3), 2),
                }
            )
        info["gpus"] = gpus
    else:
        info["gpus"] = []

    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        info["cpu_backend"] = "grace_arm64_sve_neon" if cpu_ext.is_available() else "portable_pytorch"
    elif machine in ("x86_64", "amd64"):
        isa = cpu_ext.x86_isa()
        info["cpu_backend"] = f"x86_64_{isa}" if isa else "portable_pytorch"
    else:
        info["cpu_backend"] = "portable_pytorch"

    if weights is not None:
        wpath = Path(weights)
        meta = read_metadata(wpath)
        cfg = read_config(wpath)
        info["weights"] = {
            "path": str(wpath),
            "size_mb": round(wpath.stat().st_size / (1024**2), 2),
            "name": meta.get("name", ""),
            "version": meta.get("version", ""),
            "format_version": meta.get("format_version", ""),
            "encoder": cfg.encoder,
            "scale_head": cfg.scale_head,
            "exposure_cond": cfg.exposure_cond,
            "decoder": f"{cfg.decoder_width}x{cfg.decoder_blocks}",
        }
    if lora is not None:
        lpath = Path(lora)
        lmeta = read_lora_metadata(lpath)
        lcfg = json.loads(lmeta["lora_config"])
        bcfg = json.loads(lmeta.get("base_model_config", "{}"))
        info["lora"] = {
            "path": str(lpath),
            "size_mb": round(lpath.stat().st_size / (1024**2), 2),
            "name": lmeta.get("name", ""),
            "version": lmeta.get("version", ""),
            "format_version": lmeta.get("format_version", ""),
            "rank": int(lcfg["rank"]),
            "alpha": float(lcfg["alpha"]),
            "targets": list(lcfg.get("targets", [])),
            "modules": len(lcfg.get("modules", [])),
            "base_encoder": bcfg.get("encoder", ""),
        }
    return info


def format_system_info(info: dict) -> str:
    triton_desc = "not installed (Pure PyTorch CUDA fallback)"
    if info["triton_available"]:
        ver = info.get("triton_version") or "installed"
        reason = info.get("gluon_reason") or (
            "available" if info.get("gluon_available") else "unavailable (standard fallback)"
        )
        triton_desc = f"{ver} (gluon={reason}, backend={info.get('cuda_backend', 'triton')})"
    lines = [
        f"ObsSplat {info['obssplat_version']} | Python {info['python']} | PyTorch {info['torch']}",
        f"CPU:     {info['machine']} ({info['cpu_count']} logical cores) | backend={info['cpu_backend']}",
        f"Triton:  {triton_desc}",
        f"Logging: tensorboard={'available' if info.get('tensorboard_available') else 'not installed'}, "
        f"wandb={'available' if info.get('wandb_available') else 'not installed'}",
        f"FFmpeg:  {'available' if info['ffmpeg_available'] else 'missing'} "
        f"(encoders: {', '.join(info['ffmpeg_encoders']) or 'none'})",
    ]
    if info["gpus"]:
        for gpu in info["gpus"]:
            lines.append(
                f"GPU[{gpu['index']}]:  {gpu['name']} (sm_{gpu['capability'].replace('.', '')}, "
                f"{gpu['vram_gib']:.1f} GiB, backend={gpu['backend']})"
            )
    else:
        lines.append("GPU:     none (CPU inference mode)")
    if "weights" in info:
        w = info["weights"]
        lines.append(
            f"Weights: {w['path']} ({w['size_mb']:.1f} MB, v{w['version'] or 'unknown'}, "
            f"encoder={w['encoder']}, scale_head={w['scale_head']}, exposure={w['exposure_cond']})"
        )
    if "lora" in info:
        lo = info["lora"]
        lines.append(
            f"LoRA:    {lo['path']} ({lo['size_mb']:.2f} MB, r={lo['rank']}, alpha={lo['alpha']:g}, "
            f"modules={lo['modules']}, targets={','.join(lo['targets'])}, base={lo['base_encoder']})"
        )
    return "\n".join(lines)
