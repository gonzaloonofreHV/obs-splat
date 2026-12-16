"""Optional TensorBoard and Weights & Biases experiment loggers for ObsSplat fine-tuning.

Both backends are optional: base ``obs-splat`` requires neither ``tensorboard`` nor ``wandb``.
Loggers run only on rank 0 in DDP, flush cleanly on exit, and persist ``wandb_run_id`` so
``--resume`` continues the same Weights & Biases run seamlessly.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LoggerConfig:
    """Optional experiment tracking configuration (TensorBoard and/or Weights & Biases)."""

    tensorboard: bool = False
    tb_dir: str | None = None  # defaults to <out_dir>/tb
    wandb: bool = False
    wandb_project: str = "obssplat"
    wandb_name: str | None = None
    wandb_entity: str | None = None
    wandb_tags: tuple[str, ...] = ()
    wandb_mode: str = "online"  # "online" | "offline" | "disabled"

    def __post_init__(self) -> None:
        if self.wandb_mode not in ("online", "offline", "disabled"):
            raise ValueError(
                f"wandb_mode must be 'online', 'offline', or 'disabled', got {self.wandb_mode!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["wandb_tags"] = list(d["wandb_tags"])
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> LoggerConfig:
        if raw is None:
            return cls()
        d = dict(raw)
        if "wandb_tags" in d:
            t = d["wandb_tags"]
            d["wandb_tags"] = (str(t),) if isinstance(t, str) else tuple(str(x) for x in t if str(x))
        return cls(**d)


class MetricsLogger:
    """Base protocol for fine-tuning metric & preview loggers."""

    def log_config(self, config: dict[str, Any], summary: dict[str, Any] | None = None) -> None:
        pass

    def log_scalars(self, metrics: dict[str, float], step: int) -> None:
        pass

    def log_image(self, tag: str, rgb_hwc_u8: np.ndarray, step: int, caption: str | None = None) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class TensorBoardLogger(MetricsLogger):
    """Logs scalars, preview images, and run config to TensorBoard."""

    def __init__(self, log_dir: str | Path):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise RuntimeError(
                "TensorBoard logging requires `tensorboard` (install with `pip install 'obs-splat[logging]'`)"
            ) from exc
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

    def log_config(self, config: dict[str, Any], summary: dict[str, Any] | None = None) -> None:
        payload = {"config": config, **({"summary": summary} if summary else {})}
        self.writer.add_text("run/config", f"```json\n{json.dumps(payload, indent=2)}\n```", 0)

    def log_scalars(self, metrics: dict[str, float], step: int) -> None:
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                self.writer.add_scalar(key, float(value), step)

    def log_image(self, tag: str, rgb_hwc_u8: np.ndarray, step: int, caption: str | None = None) -> None:
        # SummaryWriter expects CHW uint8/float or dataformats="HWC"
        self.writer.add_image(tag, rgb_hwc_u8, global_step=step, dataformats="HWC")

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()


class WandbLogger(MetricsLogger):
    """Logs scalars, preview images, and run config to Weights & Biases (supports exact resume)."""

    def __init__(
        self,
        cfg: LoggerConfig,
        *,
        out_dir: str | Path,
        run_config: dict[str, Any],
        run_id: str | None = None,
    ):
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "Weights & Biases logging requires `wandb` (install with `pip install 'obs-splat[logging]'`)"
            ) from exc
        self._wandb = wandb
        kwargs: dict[str, Any] = {
            "project": cfg.wandb_project,
            "name": cfg.wandb_name,
            "entity": cfg.wandb_entity,
            "tags": list(cfg.wandb_tags) if cfg.wandb_tags else None,
            "mode": cfg.wandb_mode,
            "dir": str(out_dir),
            "config": run_config,
            "resume": "allow",
        }
        if run_id:
            kwargs["id"] = run_id
        self.run = wandb.init(**kwargs)
        self.run_id: str | None = getattr(self.run, "id", run_id)

    def log_config(self, config: dict[str, Any], summary: dict[str, Any] | None = None) -> None:
        if summary and self.run is not None:
            for k, v in summary.items():
                self.run.summary[k] = v

    def log_scalars(self, metrics: dict[str, float], step: int) -> None:
        clean = {
            k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        if clean and self.run is not None:
            self.run.log(clean, step=step)

    def log_image(self, tag: str, rgb_hwc_u8: np.ndarray, step: int, caption: str | None = None) -> None:
        if self.run is not None:
            self.run.log({tag: self._wandb.Image(rgb_hwc_u8, caption=caption)}, step=step)

    def close(self) -> None:
        if self.run is not None:
            self.run.finish()
            self.run = None


class CompositeLogger(MetricsLogger):
    """Dispatches logging calls to zero or more enabled backends (TensorBoard, W&B)."""

    def __init__(self, backends: list[MetricsLogger] | None = None):
        self.backends = list(backends or [])

    @property
    def wandb_run_id(self) -> str | None:
        for b in self.backends:
            if isinstance(b, WandbLogger):
                return b.run_id
        return None

    def log_config(self, config: dict[str, Any], summary: dict[str, Any] | None = None) -> None:
        for b in self.backends:
            b.log_config(config, summary)

    def log_scalars(self, metrics: dict[str, float], step: int) -> None:
        for b in self.backends:
            b.log_scalars(metrics, step)

    def log_image(self, tag: str, rgb_hwc_u8: np.ndarray, step: int, caption: str | None = None) -> None:
        for b in self.backends:
            b.log_image(tag, rgb_hwc_u8, step, caption)

    def flush(self) -> None:
        for b in self.backends:
            b.flush()

    def close(self) -> None:
        for b in self.backends:
            b.close()


def build_logger(
    cfg: LoggerConfig,
    *,
    out_dir: str | Path,
    run_config: dict[str, Any],
    wandb_run_id: str | None = None,
    enabled: bool = True,
) -> CompositeLogger:
    """Instantiates enabled experiment loggers (pass ``enabled=False`` on non-zero DDP ranks)."""
    if not enabled:
        return CompositeLogger([])
    backends: list[MetricsLogger] = []
    if cfg.tensorboard:
        tb_path = Path(cfg.tb_dir) if cfg.tb_dir else Path(out_dir) / "tb"
        backends.append(TensorBoardLogger(tb_path))
    if cfg.wandb:
        backends.append(WandbLogger(cfg, out_dir=out_dir, run_config=run_config, run_id=wandb_run_id))
    return CompositeLogger(backends)
