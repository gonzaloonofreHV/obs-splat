"""End-to-end ObsSplat fine-tuning loop with IEEE FP32 geometry, EMA, DDP, and exact resume."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from obssplat.data.validate_dataset import validate_dataset
from obssplat.eval.metrics import psnr_y as _psnr_y_u8
from obssplat.finetune.config import (
    FinetuneConfig,
    build_scale_specs,
    normalize_freeze_prefixes,
    save_config,
)
from obssplat.finetune.dataset import PairedFinetuneDataset, SyntheticFinetuneDataset, make_loader
from obssplat.finetune.degrade import downsample_uint8
from obssplat.finetune.loggers import CompositeLogger, build_logger
from obssplat.finetune.losses import LPIPSLoss, reconstruction_loss
from obssplat.finetune.optim import EMA, CosineSchedule, build_optimizer, set_lr
from obssplat.finetune.render import render_targets
from obssplat.finetune.sources import (
    has_manifest_split,
    is_paired_manifest,
    open_clip_source,
    open_paired_source,
)
from obssplat.lora import (
    count_parameters,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    merged_state_dict,
    save_lora,
)
from obssplat.models.flow.raft import ClipFlows
from obssplat.models.obssplat import ObsSplat
from obssplat.utils import precision
from obssplat.weights import read_config, read_metadata, read_state_dict, resolve_weights, save_weights

_KEPT_TRITON_MODULES: list = []


@dataclass(frozen=True)
class FinetuneResult:
    status: str  # "finished" | "interrupted"
    step: int
    out_dir: str
    final_weights: str | None
    best_weights: str | None
    best_psnr_y: float | None
    elapsed_s: float
    merged_weights: str | None = None


def _inductor_workarounds() -> None:
    """Applies safe TorchInductor workarounds for RVRT backward compilation."""
    import torch._inductor.config as inductor

    inductor.triton.mix_order_reduction = False
    try:
        from triton.compiler import compiler as triton_compiler

        cls = triton_compiler.CompiledKernel
        if not getattr(cls, "_obssplat_capture_safe", False):
            orig_del = cls.__del__

            def _safe_del(self):
                if getattr(self, "module", None) is not None and torch.cuda.is_current_stream_capturing():
                    _KEPT_TRITON_MODULES.append(self.module)
                    self.module = None
                    return
                orig_del(self)

            cls.__del__ = _safe_del
            cls._obssplat_capture_safe = True
    except ImportError:
        pass


def configure_train_runtime(
    model: ObsSplat, device: torch.device, *, encoder_checkpoint: bool = False
) -> None:
    """Configures differentiable kernels and IEEE FP32 precision for training (process-wide)."""
    from obssplat.models import fusion
    from obssplat.models.decoders import scale_head
    from obssplat.models.encoders.rvrt import deform_attn, layers
    from obssplat.models.encoders.rvrt import model as rvrt_model
    from obssplat.models.flow import raft
    from obssplat.models.motion import trajectory
    from obssplat.models.splat import ops as splat_ops

    precision.use_ieee_fp32()
    if device.type == "cuda":
        precision.check_fp32(device)
        model.to(memory_format=torch.channels_last)
        for mod in model.modules():
            if hasattr(mod, "out_memory_format"):
                mod.out_memory_format = torch.channels_last
        layers.set_attention_impl("triton")
        layers.set_fused_norm(False)
        layers.set_native_norms(False)
        layers.set_native_flow_warp(False)
        splat_ops.set_impl("triton")
        trajectory.set_sample_impl("aten")
        fusion.set_tokens_impl("triton")
        rvrt_model.set_batched_inputs(True)
        rvrt_model.set_paired_warps(False)
        rvrt_model.set_bf16_attention_operands(False)
        raft.set_precision("bf16")
        raft.set_lookup_impl("aten")
        deform_attn.set_cpu_impl("reference")
        scale_head.set_cpu_impl("reference")
    else:
        layers.set_attention_impl("sdpa")
        layers.set_fused_norm(False)
        layers.set_native_norms(False)
        layers.set_native_flow_warp(False)
        splat_ops.set_impl("reference")
        trajectory.set_sample_impl("aten")
        fusion.set_tokens_impl("aten")
        rvrt_model.set_batched_inputs(True)
        rvrt_model.set_paired_warps(False)
        rvrt_model.set_bf16_attention_operands(False)
        raft.set_precision("fp32")
        raft.set_lookup_impl("aten")
        deform_attn.set_cpu_impl("reference")
        scale_head.set_cpu_impl("reference")

    model._encode_graphs = None
    model.encoder.set_grad_checkpoint(encoder_checkpoint)


def compile_train_parts(model: ObsSplat, mode: str, *, static_shapes: bool = True) -> list[str]:
    """Compiles heavy submodules in-place (parameter names and state-dict keys remain unchanged).

    Compiles each RVRT stage (``feat_extract``, ``backbone[*]``, ``reconstruction``) individually rather
    than unrolling the entire recurrent loop into one graph, reducing initial compile time by ~10x while
    preserving kernel fusion across transformer blocks, motion, fusion, decoder, and scale head.
    """
    _inductor_workarounds()
    if static_shapes:
        import torch._dynamo.config as dynamo_config

        dynamo_config.automatic_dynamic_shapes = False
        dynamo_config.recompile_limit = 64
    kw = {"mode": None if mode == "default" else mode}
    compiled = []
    rvrt = getattr(getattr(model, "encoder", None), "rvrt", None)
    if rvrt is not None:
        # RVRT.propagate calls stage.body(...) directly rather than stage.forward(...),
        # so compile each stage's body in-place (keeps state_dict keys unchanged and avoids
        # unrolling all recurrent propagation steps into one giant compile graph).
        rvrt.feat_extract.body = torch.compile(rvrt.feat_extract.body, **kw)
        compiled.append("encoder.feat_extract.body")
        for bname, stage in rvrt.backbone.items():
            stage.body = torch.compile(stage.body, **kw)
            compiled.append(f"encoder.backbone.{bname}.body")
        rvrt.reconstruction.body = torch.compile(rvrt.reconstruction.body, **kw)
        compiled.append("encoder.reconstruction.body")
    for name in ("motion", "fusion", "decoder", "scale_head"):
        mod = getattr(model, name, None)
        if mod is not None:
            mod.compile(**kw)
            compiled.append(name)
    return compiled


def _atomic_save_pt(obj: dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_save_weights(
    path: Path,
    state_dict: dict[str, torch.Tensor],
    model_cfg,
    *,
    version: str,
    extra_metadata: dict[str, str] | None = None,
) -> None:
    tmp = path.with_name(path.name + ".tmp")
    save_weights(tmp, state_dict, model_cfg, name="ObsSplat", version=version, extra_metadata=extra_metadata)
    os.replace(tmp, path)


def _atomic_save_lora(
    path: Path,
    state_dict: dict[str, torch.Tensor],
    lora_cfg,
    model_cfg,
    *,
    version: str,
    extra_metadata: dict[str, str] | None = None,
) -> None:
    tmp = path.with_name(path.name + ".tmp")
    save_lora(tmp, state_dict, lora_cfg, model_cfg, version=version, extra_metadata=extra_metadata)
    os.replace(tmp, path)


def _rng_state() -> dict:
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ddp_context(device_str: str) -> tuple[torch.device, int, int, bool]:
    """Detects ``torchrun`` DDP environment variables; returns ``(device, rank, world_size, is_ddp)``."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if not dist.is_initialized():
            backend = "nccl" if device_str.startswith("cuda") and torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend)
        if device_str.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            return torch.device(f"cuda:{local_rank}"), rank, world_size, True
        return torch.device("cpu"), rank, world_size, True
    return torch.device(device_str), 0, 1, False


def _default_validator(cfg: FinetuneConfig, device: torch.device) -> Callable[[ObsSplat], dict] | None:
    """Builds an EMA PSNR-Y validator when held-out val data or a manifest val split is available."""
    val_path = cfg.val_data
    val_lr = cfg.val_lr_data
    if val_path is None:
        if cfg.data is not None and has_manifest_split(cfg.data, "val"):
            val_path = cfg.data
        else:
            return None

    scale = cfg.scales[0]
    paired = val_lr is not None or is_paired_manifest(val_path)
    if paired:
        src = open_paired_source(val_path, val_lr, split="val")
        scale = src.scale
        time_scale = src.every
        clip_names = src.names[: cfg.val_max_clips]
    else:
        src = open_clip_source(val_path, split="val")
        time_scale = cfg.every[0]
        clip_names = sorted(src.shapes)[: cfg.val_max_clips]

    if not clip_names:
        return None

    @torch.no_grad()
    def run_val(ema_model: ObsSplat) -> dict:
        t0 = time.perf_counter()
        ema_model.eval()
        psnrs: list[float] = []
        total_frames = 0
        for name in clip_names:
            if paired:
                lr_frames = src.lr.read_full(name, max_frames=cfg.val_max_frames)
                need_hr = (len(lr_frames) - 1) * time_scale + 1
                hr_frames = src.hr.read_full(name, max_frames=need_hr)
                if len(lr_frames) < 2 or len(hr_frames) < need_hr:
                    continue
            else:
                hr_full = src.read_full(name, max_frames=cfg.val_max_frames)
                if len(hr_full) < time_scale + 1:
                    continue
                n_lr = (len(hr_full) - 1) // time_scale + 1
                usable_hr = (n_lr - 1) * time_scale + 1
                hr_frames = hr_full[:usable_hr]
                # Align spatial size cleanly to scale
                h, w = (hr_frames.shape[1] // scale) * scale, (hr_frames.shape[2] // scale) * scale
                hr_frames = hr_frames[:, :h, :w]
                lr_frames = np.stack(
                    [
                        downsample_uint8(hr_frames[k * time_scale], (h // scale, w // scale))
                        for k in range(n_lr)
                    ]
                )
            lr_t = torch.from_numpy(np.ascontiguousarray(lr_frames)).to(device).permute(0, 3, 1, 2)
            chunks = list(ema_model.video(lr_t, scale, time_scale))
            pred_f = torch.cat(chunks, dim=0)
            pred_u8 = (
                pred_f.clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            )
            for p_img, g_img in zip(pred_u8, hr_frames, strict=True):
                psnrs.append(_psnr_y_u8(p_img, g_img))
                total_frames += 1
        return {
            "psnr_y": float(np.mean(psnrs)) if psnrs else math.nan,
            "clips": len(clip_names),
            "frames": total_frames,
            "scale": scale,
            "time_scale": time_scale,
            "seconds": round(time.perf_counter() - t0, 3),
        }

    return run_val


def _save_preview_png(path: Path, lr_t: torch.Tensor, pred_t: torch.Tensor, gt_t: torch.Tensor) -> np.ndarray:
    """Writes a side-by-side ``LR(bicubic) | Pred | GT`` PNG for the first target of a batch and returns the RGB panel."""
    pred_u8 = pred_t[0].detach().float().clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8)
    gt_u8 = gt_t[0].detach()
    if gt_u8.dtype != torch.uint8:
        gt_u8 = gt_u8.float().clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8)
    pred_np = pred_u8.permute(1, 2, 0).cpu().numpy()
    gt_np = gt_u8.permute(1, 2, 0).cpu().numpy()
    lr_np = lr_t[0, 0].detach().permute(1, 2, 0).cpu().numpy()
    if lr_np.dtype != np.uint8:
        lr_np = np.floor(np.clip(lr_np, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    lr_up = cv2.resize(lr_np, (gt_np.shape[1], gt_np.shape[0]), interpolation=cv2.INTER_CUBIC)
    panel = np.concatenate([lr_up, pred_np, gt_np], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    return panel


class Finetuner:
    """Orchestrates ObsSplat fine-tuning, EMA tracking, validation, atomic resume, and safetensors export."""

    def __init__(
        self,
        cfg: FinetuneConfig,
        *,
        model: ObsSplat | None = None,
        dataset=None,
        validate_fn: Callable[[ObsSplat], dict] | None = None,
        log: Callable[[str], None] = print,
    ):
        self.device, self.rank, self.world_size, self.is_ddp = _ddp_context(cfg.device)
        self.is_main = self.rank == 0
        self.cfg = cfg.with_resolved_vram(self.device)
        self.log = log if self.is_main else (lambda _msg: None)
        self.out_dir = Path(self.cfg.out_dir)
        self.ckpt_dir = self.out_dir / "checkpoints"
        if self.is_main:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if self.is_ddp:
            dist.barrier()

        _seed_everything(self.cfg.seed + self.rank)

        if model is None:
            weights_path = resolve_weights(self.cfg.weights)
            self.base_meta = read_metadata(weights_path)
            self.model_cfg = read_config(weights_path)
            model = ObsSplat(self.model_cfg)
            model.load_state_dict(read_state_dict(weights_path))
        else:
            self.base_meta = {"name": "ObsSplat", "version": "custom"}
            self.model_cfg = model.cfg

        self.raw_model = model.to(self.device).train()
        if self.cfg.lora.enabled:
            self.lora_modules = inject_lora(self.raw_model, self.cfg.lora)
            self.flow_trainable = any(p.requires_grad for p in self.raw_model.flow.parameters())
            trainable_p, total_p = count_parameters(self.raw_model)
            self.log(
                f"LoRA enabled: rank={self.cfg.lora.rank}, alpha={self.cfg.lora.alpha:g}, "
                f"targets={','.join(self.cfg.lora.targets)}, modules={len(self.lora_modules)}, "
                f"trainable={trainable_p:,}/{total_p:,} ({100.0 * trainable_p / max(1, total_p):.2f}%)"
            )
        else:
            self.lora_modules = []
            self.flow_trainable = False
            self.raw_model.set_flow_trainable(False)
            trainable_p, total_p = count_parameters(self.raw_model)

        configure_train_runtime(
            self.raw_model, self.device, encoder_checkpoint=bool(self.cfg.encoder_checkpoint)
        )

        self.ema = EMA(self.raw_model, self.cfg.ema_decay, only_trainable=self.cfg.lora.enabled)
        self.optimizer = build_optimizer(
            self.raw_model,
            self.cfg.lr,
            self.cfg.betas,
            self.cfg.weight_decay,
            only_trainable=self.cfg.lora.enabled,
        )
        self.schedule = CosineSchedule(self.cfg.steps, self.cfg.lr, self.cfg.warmup, self.cfg.lr_min)

        prefixes = normalize_freeze_prefixes(self.cfg.freeze)
        self.frozen_params = [
            p
            for name, p in self.raw_model.named_parameters()
            if prefixes
            and name.startswith(prefixes)
            and not name.startswith("flow.")
            and (not self.cfg.lora.enabled or p.requires_grad)
        ]
        if prefixes and not self.frozen_params:
            raise ValueError(f"freeze prefixes {prefixes} matched zero parameters")
        self.freeze_active = False
        self.params = (
            [p for p in self.raw_model.parameters() if p.requires_grad]
            if self.cfg.lora.enabled
            else list(self.raw_model.parameters())
        )

        if self.cfg.compile and self.device.type == "cuda":
            parts = compile_train_parts(
                self.raw_model, self.cfg.compile_mode, static_shapes=self.cfg.static_shapes
            )
            self.log(f"compiled training parts ({self.cfg.compile_mode}): {', '.join(parts)}")

        self.model: torch.nn.Module = (
            DDP(self.raw_model, device_ids=[self.device.index] if self.device.type == "cuda" else None)
            if self.is_ddp
            else self.raw_model
        )

        self.dataset = dataset if dataset is not None else self._build_dataset()
        self.validate_fn = (
            validate_fn if validate_fn is not None else _default_validator(self.cfg, self.device)
        )
        self.lpips_loss = (
            LPIPSLoss(self.cfg.lpips_net, device=self.device) if self.cfg.loss_lpips > 0.0 else None
        )
        if self.lpips_loss is not None:
            self.log(
                f"perceptual LPIPS loss enabled: net={self.cfg.lpips_net}, weight={self.cfg.loss_lpips:g}"
            )

        self.step = 0
        self.bad_steps = 0
        self.skipped = 0
        self.elapsed = 0.0
        self.best_psnr_y: float | None = None
        self._stop = False
        self._base_version = self.base_meta.get("version") or "0.1.0"
        self.metrics_logger: CompositeLogger = CompositeLogger([])

        if self.is_main:
            save_config(self.cfg, self.out_dir / "finetune_config.json")

        resumed_wandb_id: str | None = None
        latest = self.ckpt_dir / "latest.pt"
        if self.cfg.resume and latest.is_file():
            resumed_wandb_id = self.load_checkpoint(latest)

        self.metrics_logger = build_logger(
            self.cfg.logging,
            out_dir=self.out_dir,
            run_config=self.cfg.to_dict(),
            wandb_run_id=resumed_wandb_id,
            enabled=self.is_main,
        )
        self.metrics_logger.log_config(
            self.cfg.to_dict(),
            summary={
                "trainable_params": trainable_p,
                "total_params": total_p,
                "trainable_pct": round(100.0 * trainable_p / max(1, total_p), 4),
                "lora_enabled": self.cfg.lora.enabled,
                "lora_modules": len(self.lora_modules),
            },
        )

    def _build_dataset(self):
        cfg = self.cfg
        paired = cfg.lr_data is not None or is_paired_manifest(cfg.data)
        if paired:
            src = open_paired_source(cfg.hr_data or cfg.data, cfg.lr_data, split="train")
            spec = build_scale_specs((src.scale,), crop=cfg.crop, margin=cfg.margin)[0]
            return PairedFinetuneDataset(
                src,
                seed=cfg.seed,
                batch=cfg.batch,
                frames=cfg.frames,
                crop=spec.crop,
                margin=spec.margin,
                taus_per_interval=cfg.taus_per_interval,
                exposure=cfg.paired_exposure,
            )
        assert cfg.data is not None
        specs = build_scale_specs(cfg.scales, crop=cfg.crop, margin=cfg.margin)
        if cfg.validate_data and self.is_main:
            max_spec = max(specs, key=lambda s: s.scale * (s.crop + 2 * s.margin))
            rep = validate_dataset(
                cfg.data,
                scales=cfg.scales,
                frames=cfg.frames,
                crop=max_spec.crop,
                margin=max_spec.margin,
                every=max(cfg.every),
                check_decode=False,
            )
            for warn in rep.warnings:
                self.log(f"data warning ({warn.code}): {warn.message}")
            if not rep.ok:
                raise ValueError(f"dataset validation failed:\n{rep.format_text()}")
        src = open_clip_source(cfg.data, split="train")
        return SyntheticFinetuneDataset(
            src,
            specs,
            cfg.degrade,
            seed=cfg.seed,
            batch=cfg.batch,
            frames=cfg.frames,
            everies=cfg.every,
            taus_per_interval=cfg.taus_per_interval,
            fps_mode=cfg.fps_mode,
        )

    # ------------------------------------------------------------------ checkpoints & export
    def _weight_filename(self, stem: str) -> str:
        return f"{stem}.lora.safetensors" if self.cfg.lora.enabled else f"{stem}.safetensors"

    def close(self) -> None:
        self.metrics_logger.close()

    def state_dict(self) -> dict:
        if self.cfg.lora.enabled:
            model_sd = lora_state_dict(self.raw_model)
            ema_sd = lora_state_dict(self.ema.model)
        else:
            model_sd = self.raw_model.state_dict()
            ema_sd = self.ema.state_dict()
        return {
            "step": self.step,
            "lora_only": self.cfg.lora.enabled,
            "model": model_sd,
            "ema": ema_sd,
            "optimizer": self.optimizer.state_dict(),
            "rng": _rng_state(),
            "skipped": self.skipped,
            "bad_steps": self.bad_steps,
            "best_psnr_y": self.best_psnr_y,
            "elapsed": self.elapsed,
            "seed": self.cfg.seed,
            "wandb_run_id": self.metrics_logger.wandb_run_id,
            "config": self.cfg.to_dict(),
        }

    def save_checkpoint(self, name: str = "latest.pt") -> Path:
        path = self.ckpt_dir / name
        if self.is_main:
            _atomic_save_pt(self.state_dict(), path)
        return path

    def load_checkpoint(self, path: str | Path) -> str | None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt["seed"] != self.cfg.seed:
            raise ValueError(f"checkpoint seed {ckpt['seed']} != configured seed {self.cfg.seed}")
        ckpt_lora = bool(ckpt.get("lora_only", False))
        if ckpt_lora != self.cfg.lora.enabled:
            raise ValueError(
                f"checkpoint lora_only={ckpt_lora} != configured lora.enabled={self.cfg.lora.enabled}"
            )
        if ckpt_lora:
            load_lora_state_dict(self.raw_model, ckpt["model"])
            load_lora_state_dict(self.ema.model, ckpt["ema"])
        else:
            self.raw_model.load_state_dict(ckpt["model"])
            self.ema.load_state_dict(ckpt["ema"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        _set_rng_state(ckpt["rng"])
        self.step = int(ckpt["step"])
        self.skipped = int(ckpt["skipped"])
        self.bad_steps = int(ckpt.get("bad_steps", 0))
        self.best_psnr_y = ckpt.get("best_psnr_y")
        self.elapsed = float(ckpt.get("elapsed", 0.0))
        self.log(f"resumed from {path} at step {self.step}")
        return ckpt.get("wandb_run_id")

    def export_ema_weights(self, filename: str) -> Path:
        out_path = self.out_dir / filename
        if self.is_main:
            extra = {
                "finetuned_steps": str(self.step),
                "finetuned_scales": ",".join(str(s) for s in self.cfg.scales),
            }
            if self.cfg.lora.enabled:
                version = f"{self._base_version}+lora{self.step}"
                _atomic_save_lora(
                    out_path,
                    lora_state_dict(self.ema.model),
                    self.cfg.lora,
                    self.model_cfg,
                    version=version,
                    extra_metadata=extra,
                )
            else:
                version = f"{self._base_version}+ft{self.step}"
                _atomic_save_weights(
                    out_path, self.ema.state_dict(), self.model_cfg, version=version, extra_metadata=extra
                )
        return out_path

    def export_merged_weights(self, filename: str = "final.safetensors") -> Path:
        """Merges the EMA LoRA adapter into a standalone base-format ``.safetensors`` file."""
        out_path = self.out_dir / filename
        if self.is_main:
            version = f"{self._base_version}+lora{self.step}"
            extra = {
                "finetuned_steps": str(self.step),
                "finetuned_scales": ",".join(str(s) for s in self.cfg.scales),
                "lora_merged": "true",
            }
            _atomic_save_weights(
                out_path,
                merged_state_dict(self.ema.model),
                self.model_cfg,
                version=version,
                extra_metadata=extra,
            )
        return out_path

    # ------------------------------------------------------------------ training step
    def _update_flow_trainable(self) -> None:
        if self.cfg.lora.enabled:
            return
        at = self.cfg.unfreeze_flow_at
        want = at is not None and self.step >= at
        if want != self.flow_trainable:
            self.raw_model.set_flow_trainable(want)
            self.flow_trainable = want
            self.log(f"step {self.step}: RAFT {'unfrozen' if want else 'frozen'}")

    def _update_frozen_params(self) -> None:
        if not self.frozen_params:
            return
        want_frozen = self.cfg.freeze_until is None or self.step < self.cfg.freeze_until
        if want_frozen != self.freeze_active:
            for p in self.frozen_params:
                p.requires_grad_(not want_frozen)
            self.freeze_active = want_frozen
            self.log(f"step {self.step}: frozen modules {'locked' if want_frozen else 'unfrozen'}")

    def _live_flows(self, batch: dict, sl: slice) -> ClipFlows:
        ctx = batch["lr_ctx"][sl].to(self.device, non_blocking=True).float().div_(255.0)
        with torch.no_grad():
            return self.raw_model.flow(ctx)

    def _take_grads(self, stash: list | None) -> list:
        grads = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        if stash is None:
            return grads
        both = [i for i, g in enumerate(grads) if g is not None and stash[i] is not None]
        if both:
            torch._foreach_add_([stash[i] for i in both], [grads[i] for i in both])
        return [s if s is not None else g for s, g in zip(stash, grads, strict=True)]

    def _add_grads(self, stash: list) -> None:
        late, early = [], []
        for p, s in zip(self.params, stash, strict=True):
            if s is None:
                continue
            if p.grad is None:
                p.grad = s
            else:
                late.append(p.grad)
                early.append(s)
        if late:
            torch._foreach_add_(late, early)

    def _micro_forward(
        self, batch: dict, sl: slice, live: ClipFlows | None, *, return_preview: bool = False
    ) -> tuple[torch.Tensor, float | None, torch.Tensor | None]:
        cfg, dev = self.cfg, self.device
        frames = batch["lr"][sl].to(dev, non_blocking=True).float().div_(255.0)
        gt = batch["gt"][sl].to(dev, non_blocking=True)
        interval = batch["interval"][sl].to(dev, non_blocking=True)
        tau = batch["tau"][sl].to(dev, non_blocking=True)
        scale = int(batch["scale"][0]) if "scale" in batch else 4
        exposure = (
            batch["exposure"][sl].to(dev, non_blocking=True)
            if self.raw_model.uses_exposure and "exposure" in batch
            else None
        )
        flows = None
        if not self.flow_trainable and "lr_ctx" in batch:
            src_flows = self._live_flows(batch, sl) if live is None else ClipFlows(live.fwd[sl], live.bwd[sl])
            c = frames.shape[-1]
            offsets = batch["ctx_offset"][sl].tolist()
            flows = ClipFlows(
                *(
                    torch.stack([f[i, ..., y : y + c, x : x + c] for i, (y, x) in enumerate(offsets)])
                    for f in (src_flows.fwd, src_flows.bwd)
                )
            )
        use_triton_loss = (cfg.loss_impl == "triton" or cfg.loss_impl == "auto") and dev.type == "cuda"
        with self.raw_model.autocast(dev):
            state = self.raw_model.encode(frames, flows=flows, exposure=exposure)
            out = render_targets(
                self.raw_model,
                state,
                interval,
                tau,
                scale=scale,
                chunk=cfg.render_chunk,
                use_checkpoint=bool(cfg.render_checkpoint),
            )
        out_flat = out.flatten(0, 1)
        gt_flat = gt.flatten(0, 1)
        loss = reconstruction_loss(
            out_flat,
            gt_flat,
            charb_weight=cfg.loss_charbonnier,
            mse_weight=cfg.loss_mse,
            use_triton=use_triton_loss,
        )
        lpips_val: float | None = None
        if self.lpips_loss is not None and cfg.loss_lpips > 0.0:
            lp = self.lpips_loss(out_flat, gt_flat)
            loss = loss + cfg.loss_lpips * lp
            lpips_val = float(lp.detach().item())
        return loss, lpips_val, (out_flat.detach() if return_preview else None)

    def train_step(self, batch: dict) -> dict:
        cfg = self.cfg
        lr = self.schedule(self.step)
        set_lr(self.optimizer, lr, cfg.flow_lr_scale)
        self._update_flow_trainable()
        self._update_frozen_params()

        local_b = batch["lr"].shape[0]
        micro = min(local_b, cfg.micro_batch or local_b)
        total = torch.zeros((), device=self.device)
        live = (
            self._live_flows(batch, slice(0, local_b))
            if (not self.flow_trainable and "lr_ctx" in batch and micro < local_b)
            else None
        )
        want_preview = bool(self.is_main and cfg.preview_every and (self.step + 1) % cfg.preview_every == 0)
        preview_out = None
        stash = None
        use_foreach = micro < local_b and not self.is_ddp

        lpips_acc = 0.0
        has_lpips = self.lpips_loss is not None and cfg.loss_lpips > 0.0
        for a in range(0, local_b, micro):
            if use_foreach and a > 0:
                stash = self._take_grads(stash)
            sl = slice(a, min(a + micro, local_b))
            weight = (sl.stop - sl.start) / float(local_b)
            loss, lp_val, pred = self._micro_forward(
                batch, sl, live, return_preview=(want_preview and a == 0)
            )
            if pred is not None:
                preview_out = pred
            if lp_val is not None:
                lpips_acc += lp_val * weight
            (loss * weight).backward()
            total += loss.detach() * weight

        if stash is not None:
            self._add_grads(stash)

        if self.is_ddp:
            # Synchronize gradients across DDP ranks explicitly because encode/render run on raw_model.
            for p in self.params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            dist.all_reduce(total, op=dist.ReduceOp.AVG)

        if self.freeze_active:
            grads = [p.grad for p in self.frozen_params if p.grad is not None]
            if grads:
                torch._foreach_zero_(grads)

        grad_params = [p for p in self.params if p.grad is not None]
        grad_norm = (
            torch.nn.utils.clip_grad_norm_(grad_params, cfg.grad_clip)
            if grad_params
            else torch.zeros((), device=self.device)
        )
        loss_val = float(total.item())
        norm_val = float(grad_norm.item())
        finite = math.isfinite(loss_val) and math.isfinite(norm_val)
        if finite:
            self.optimizer.step()
            self.ema.update(self.raw_model)
            self.bad_steps = 0
        else:
            self.bad_steps += 1
            self.skipped += 1
            self.log(f"step {self.step}: non-finite loss/grad skipped ({self.bad_steps} in a row)")
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1

        if preview_out is not None:
            panel = _save_preview_png(
                self.out_dir / "previews" / f"step_{self.step:06d}.png",
                batch["lr"],
                preview_out,
                batch["gt"].flatten(0, 1),
            )
            self.metrics_logger.log_image("preview/compare", panel, self.step, caption=f"step {self.step}")
        if self.bad_steps >= cfg.max_bad_steps:
            raise RuntimeError(f"{self.bad_steps} consecutive non-finite steps at step {self.step}")

        return {
            "loss": loss_val,
            "loss_lpips": lpips_acc if has_lpips else None,
            "grad_norm": norm_val,
            "lr": lr,
            "finite": finite,
            "scale": int(batch["scale"][0]) if "scale" in batch else 4,
            "targets": int(batch["gt"].shape[1]),
        }

    # ------------------------------------------------------------------ validation & main loop
    def _validate(self) -> None:
        if self.validate_fn is None or not self.is_main:
            return
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        metrics = self.validate_fn(self.ema.model)
        record = {"step": self.step, **metrics, "time": time.time()}
        with open(self.out_dir / "valid.jsonl", "a") as fh:
            fh.write(json.dumps(record) + "\n")
        psnr = float(metrics.get("psnr_y", math.nan))
        best_name = self._weight_filename("best")
        if math.isfinite(psnr) and (self.best_psnr_y is None or psnr > self.best_psnr_y):
            self.best_psnr_y = psnr
            self.export_ema_weights(best_name)
            self.log(f"valid @ {self.step}: NEW BEST PSNR-Y {psnr:.3f} dB -> {best_name}")
        else:
            self.log(
                f"valid @ {self.step}: PSNR-Y {psnr:.3f} dB "
                f"({metrics.get('frames', 0)} frames, {metrics.get('seconds', 0):.1f}s)"
            )
        val_scalars = {
            f"val/{k}": float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        if self.best_psnr_y is not None and math.isfinite(self.best_psnr_y):
            val_scalars["val/best_psnr_y"] = self.best_psnr_y
        self.metrics_logger.log_scalars(val_scalars, self.step)

    def _on_signal(self, signum: int, _frame) -> None:
        self.log(f"signal {signum}: stopping cleanly after current step")
        self._stop = True

    def run(self, stop_at: int | None = None) -> FinetuneResult:
        cfg = self.cfg
        target_step = cfg.steps if stop_at is None else stop_at
        if not self.step <= target_step <= cfg.steps:
            raise ValueError(f"invalid stop_at={stop_at} for step={self.step}, steps={cfg.steps}")
        prev_handlers = {s: signal.signal(s, self._on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            if self.step == 0 and cfg.val_at_start:
                self._validate()
            loader = make_loader(
                self.dataset,
                cfg.batch,
                self.step,
                target_step,
                workers=cfg.workers,
                prefetch=cfg.prefetch,
                rank=self.rank,
                world_size=self.world_size,
            )
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            win_loss: list[float] = []
            win_lpips: list[float] = []
            win_grad: list[float] = []
            win_step: list[float] = []
            win_data: list[float] = []
            t_data = time.perf_counter()

            for session_i, batch in enumerate(loader, 1):
                data_s = time.perf_counter() - t_data
                t0 = time.perf_counter()
                out = self.train_step(batch)
                step_s = time.perf_counter() - t0
                if session_i == 10 and self.device.type == "cuda":
                    gc.collect()
                self.elapsed += step_s + data_s
                if out["finite"]:
                    win_loss.append(out["loss"])
                    win_grad.append(out["grad_norm"])
                    if out.get("loss_lpips") is not None:
                        win_lpips.append(out["loss_lpips"])
                win_step.append(step_s)
                win_data.append(data_s)

                done = self.step == target_step
                if self.step % cfg.log_every == 0 or done or self._stop:
                    self._log_window(win_loss, win_grad, win_step, win_data, out, lpips_losses=win_lpips)
                    win_loss.clear()
                    win_lpips.clear()
                    win_grad.clear()
                    win_step.clear()
                    win_data.clear()

                if cfg.val_every and self.step != target_step and self.step % cfg.val_every == 0:
                    self._validate()
                if cfg.export_every and self.step % cfg.export_every == 0:
                    self.export_ema_weights(self._weight_filename(f"step_{self.step}"))
                if self.step % cfg.save_every == 0 or done or self._stop:
                    self.save_checkpoint("latest.pt")

                if self._stop:
                    best_path = self.out_dir / self._weight_filename("best")
                    return FinetuneResult(
                        status="interrupted",
                        step=self.step,
                        out_dir=str(self.out_dir),
                        final_weights=None,
                        best_weights=str(best_path) if best_path.is_file() else None,
                        best_psnr_y=self.best_psnr_y,
                        elapsed_s=round(self.elapsed, 3),
                    )
                t_data = time.perf_counter()

            if cfg.val_every or cfg.val_at_start:
                self._validate()
            self.save_checkpoint("latest.pt")
            best_path = self.out_dir / self._weight_filename("best")
            if self.step < cfg.steps:
                return FinetuneResult(
                    status="interrupted",
                    step=self.step,
                    out_dir=str(self.out_dir),
                    final_weights=None,
                    best_weights=str(best_path) if best_path.is_file() else None,
                    best_psnr_y=self.best_psnr_y,
                    elapsed_s=round(self.elapsed, 3),
                )
            final_path = self.export_ema_weights(self._weight_filename("final"))
            merged_path: str | None = None
            if cfg.lora.enabled and cfg.lora.save_merged:
                merged_path = str(self.export_merged_weights("final.safetensors"))
            return FinetuneResult(
                status="finished",
                step=self.step,
                out_dir=str(self.out_dir),
                final_weights=str(final_path),
                best_weights=str(best_path) if best_path.is_file() else None,
                best_psnr_y=self.best_psnr_y,
                elapsed_s=round(self.elapsed, 3),
                merged_weights=merged_path,
            )
        finally:
            self.metrics_logger.close()
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)

    def _log_window(
        self,
        losses: list[float],
        grads: list[float],
        step_times: list[float],
        data_times: list[float],
        out: dict,
        *,
        lpips_losses: list[float] | None = None,
    ) -> None:
        if not self.is_main:
            return
        n = max(1, len(step_times))
        step_s = sum(step_times) / n
        data_s = sum(data_times) / n
        rec = {
            "step": self.step,
            "loss": float(np.mean(losses)) if losses else math.nan,
            "lr": out["lr"],
            "grad_norm": float(np.mean(grads)) if grads else math.nan,
            "step_s": round(step_s, 4),
            "data_s": round(data_s, 4),
            "scale": out["scale"],
            "targets": out["targets"],
            "skipped": self.skipped,
            "elapsed_s": round(self.elapsed, 2),
            "time": time.time(),
        }
        if lpips_losses:
            rec["loss_lpips"] = float(np.mean(lpips_losses))
        if self.device.type == "cuda":
            rec["peak_mem_gib"] = round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 3)
            torch.cuda.reset_peak_memory_stats(self.device)
        with open(self.out_dir / "train.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        eta_min = (self.cfg.steps - self.step) * (step_s + data_s) / 60.0
        mem_str = f", {rec['peak_mem_gib']:.2f} GiB" if "peak_mem_gib" in rec else ""
        lp_str = f", lpips={rec['loss_lpips']:.4f}" if "loss_lpips" in rec else ""
        self.log(
            f"step {self.step}/{self.cfg.steps}: loss={rec['loss']:.5f}{lp_str}, lr={rec['lr']:.2e}, "
            f"|g|={rec['grad_norm']:.3f}, {step_s:.2f}s (+{data_s:.2f}s data){mem_str}, ETA {eta_min:.1f}m"
        )
        train_scalars = {
            "train/loss": rec["loss"],
            "train/lr": rec["lr"],
            "train/grad_norm": rec["grad_norm"],
            "train/step_s": rec["step_s"],
            "train/data_s": rec["data_s"],
        }
        if "loss_lpips" in rec:
            train_scalars["train/loss_lpips"] = rec["loss_lpips"]
        if "peak_mem_gib" in rec:
            train_scalars["train/peak_mem_gib"] = rec["peak_mem_gib"]
        self.metrics_logger.log_scalars(train_scalars, self.step)


def finetune(
    config: FinetuneConfig,
    *,
    stop_at: int | None = None,
    log: Callable[[str], None] = print,
) -> FinetuneResult:
    """High-level entry point to fine-tune ObsSplat from a ``FinetuneConfig``."""
    trainer = Finetuner(config, log=log)
    return trainer.run(stop_at=stop_at)
