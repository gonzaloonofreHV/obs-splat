"""Configuration schema, presets, and TOML/JSON serialization for ObsSplat fine-tuning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from obssplat.finetune.loggers import LoggerConfig
from obssplat.lora import LoraConfig

FREEZE_ALIASES: dict[str, str] = {
    "encoder": "encoder.",
    "motion": "motion.",
    "payload": "payload.",
    "fusion": "fusion.",
    "decoder": "decoder.",
    "scale_head": "scale_head.",
    "visibility": "visibility.",
    "spline": "spline.",
}

DEFAULT_SCALE_SPECS: dict[int, tuple[int, int]] = {
    # scale -> (lr_crop, lr_context_margin) matching Real v2.1b receptive field and HR budget
    2: (64, 32),
    4: (64, 32),
    6: (40, 32),
    8: (32, 24),
}

VRAM_PRESETS: dict[str, dict[str, Any]] = {
    "gh200": {
        "micro_batch": 4,
        "render_chunk": None,
        "render_checkpoint": False,
        "encoder_checkpoint": False,
        "crop": None,
    },
    "32gb": {
        "micro_batch": 4,
        "render_chunk": 12,
        "render_checkpoint": True,
        "encoder_checkpoint": True,
        "crop": None,
    },
    "24gb": {
        "micro_batch": 2,
        "render_chunk": 24,
        "render_checkpoint": True,
        "encoder_checkpoint": True,
        "crop": None,
    },
    "16gb": {
        "micro_batch": 2,
        "render_chunk": 12,
        "render_checkpoint": True,
        "encoder_checkpoint": True,
        "crop": None,
    },
    "12gb": {
        "micro_batch": 1,
        "render_chunk": 12,
        "render_checkpoint": True,
        "encoder_checkpoint": True,
        "crop": None,
    },
    "8gb": {
        "micro_batch": 1,
        "render_chunk": 8,
        "render_checkpoint": True,
        "encoder_checkpoint": True,
        "crop": 48,
    },
}


@dataclass(frozen=True)
class ScaleSpec:
    """One output scale of a single- or multi-scale fine-tuning run."""

    scale: int
    p: float = 1.0
    crop: int = 64
    margin: int = 32

    def __post_init__(self) -> None:
        if self.scale not in (2, 4, 6, 8):
            raise ValueError(f"scale must be one of (2, 4, 6, 8), got {self.scale}")
        if self.p <= 0:
            raise ValueError(f"scale probability must be positive, got {self.p}")
        if self.crop < 8 or self.crop % 8 != 0:
            raise ValueError(f"crop must be a positive multiple of 8, got {self.crop}")
        if self.margin < 0:
            raise ValueError(f"margin must be >= 0, got {self.margin}")


@dataclass(frozen=True)
class DegradeConfig:
    """On-the-fly degradation settings for HR-only fine-tuning."""

    preset: str = "real"
    clean: float = 0.30
    exposure: float = 0.20
    tiers: dict[str, float] = field(default_factory=lambda: {"mild": 0.35, "medium": 0.45, "severe": 0.20})
    variable_exposure: float = 0.30
    night: float = 0.15
    unknown: float = 0.25
    exposure_factor: tuple[float, float] = (0.5, 1.2)
    codec: bool = True
    codec_on_clean: float = 0.0
    codec_tiers: dict[str, float] | None = None
    noise: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.clean + self.exposure <= 1.0 + 1e-6:
            raise ValueError("clean + exposure fractions must lie in [0, 1]")
        for name, tiers in (("tiers", self.tiers), ("codec_tiers", self.codec_tiers)):
            if tiers is not None:
                if set(tiers) - {"mild", "medium", "severe"} or abs(sum(tiers.values()) - 1.0) > 1e-5:
                    raise ValueError(f"{name} must sum to 1 over ('mild', 'medium', 'severe'), got {tiers}")
        if not (
            0.0 <= self.codec_on_clean <= 1.0 and 0.0 <= self.noise <= 1.0 and 0.0 <= self.unknown <= 1.0
        ):
            raise ValueError("codec_on_clean, noise, and unknown must lie in [0, 1]")
        if (
            len(self.exposure_factor) != 2
            or self.exposure_factor[0] <= 0
            or self.exposure_factor[0] > self.exposure_factor[1]
        ):
            raise ValueError(f"invalid exposure_factor: {self.exposure_factor}")

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> DegradeConfig:
        presets: dict[str, dict[str, Any]] = {
            "real": {},
            "clean": {
                "clean": 1.0,
                "exposure": 0.0,
                "codec": False,
                "unknown": 0.0,
                "exposure_factor": (1.0, 1.0),
                "night": 0.0,
                "variable_exposure": 0.0,
            },
            "camera": {
                "codec": False,
            },
            "mild": {
                "clean": 0.45,
                "exposure": 0.20,
                "tiers": {"mild": 0.70, "medium": 0.25, "severe": 0.05},
                "night": 0.05,
                "exposure_factor": (0.7, 1.15),
            },
            "heavy": {
                "clean": 0.10,
                "exposure": 0.15,
                "tiers": {"mild": 0.15, "medium": 0.40, "severe": 0.45},
                "night": 0.25,
                "codec_on_clean": 0.30,
            },
        }
        if name not in presets:
            raise ValueError(f"unknown degradation preset {name!r}; expected one of {sorted(presets)}")
        params: dict[str, Any] = {"preset": name, **presets[name], **overrides}
        if "exposure_factor" in params:
            params["exposure_factor"] = tuple(float(v) for v in params["exposure_factor"])
        return cls(**params)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | str | None) -> DegradeConfig:
        if data is None:
            return cls.from_preset("real")
        if isinstance(data, str):
            return cls.from_preset(data)
        d = dict(data)
        preset = str(d.pop("preset", "real"))
        return cls.from_preset(preset, **d)


def normalize_freeze_prefixes(items: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    out: list[str] = []
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        out.append(FREEZE_ALIASES.get(item, item))
    return tuple(dict.fromkeys(out))


def build_scale_specs(
    scales: tuple[int, ...],
    *,
    crop: int | None = None,
    margin: int | None = None,
) -> tuple[ScaleSpec, ...]:
    if not scales:
        raise ValueError("at least one scale must be specified")
    specs = []
    for s in scales:
        if s not in DEFAULT_SCALE_SPECS:
            raise ValueError(f"unsupported scale {s}; expected subset of (2, 4, 6, 8)")
        default_crop, default_margin = DEFAULT_SCALE_SPECS[s]
        specs.append(
            ScaleSpec(
                scale=int(s),
                p=1.0 / len(scales),
                crop=default_crop if crop is None else int(crop),
                margin=default_margin if margin is None else int(margin),
            )
        )
    return tuple(specs)


def resolve_vram_preset(preset: str, device: torch.device) -> str:
    """Resolves ``"auto"`` to a concrete VRAM tier based on the CUDA device's total memory."""
    if preset != "auto":
        if preset not in VRAM_PRESETS:
            raise ValueError(f"vram_preset must be 'auto' or one of {sorted(VRAM_PRESETS)}, got {preset!r}")
        return preset
    if device.type != "cuda":
        return "16gb"
    gib = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    if gib >= 64:
        return "gh200"
    if gib >= 28:
        return "32gb"
    if gib >= 20:
        return "24gb"
    if gib >= 14:
        return "16gb"
    if gib >= 10:
        return "12gb"
    return "8gb"


@dataclass(frozen=True)
class FinetuneConfig:
    """Complete configuration of an ObsSplat fine-tuning run."""

    # Inputs & outputs
    weights: str
    out_dir: str
    data: str | None = None  # prepared manifest.json/dir or raw HR videos/frames
    lr_data: str | None = None  # paired mode: LR videos/frames
    hr_data: str | None = None  # paired mode: HR videos/frames
    val_data: str | None = (
        None  # optional held-out val set (manifest val split used automatically if omitted)
    )
    val_lr_data: str | None = None

    # Data sampling & degradation
    scales: tuple[int, ...] = (4,)
    frames: int = 14
    every: tuple[int, ...] = (1,)
    taus_per_interval: int = 3  # ignored (0) for every == 1
    crop: int | None = None
    margin: int | None = None
    fps_mode: str = "auto"  # "auto" | "standard" | "hfr"
    degrade: DegradeConfig = field(default_factory=DegradeConfig)
    paired_exposure: float | None = None  # optional known exposure e in (0, 1] for paired datasets

    # Optimization
    steps: int = 5000
    batch: int = 8
    micro_batch: int | None = None
    lr: float = 3e-5
    lr_min: float = 1e-6
    warmup: int = 500
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    loss_charbonnier: float = 1.0
    loss_mse: float = 10.0
    loss_lpips: float = 0.0
    lpips_net: str = "alex"  # "alex" | "vgg"
    loss_impl: str = "auto"  # "auto" | "triton" | "aten"

    # Selective freezing & flow fine-tuning
    freeze: tuple[str, ...] = ()
    freeze_until: int | None = None  # None = frozen for whole run
    unfreeze_flow_at: int | None = None  # None = RAFT frozen throughout
    flow_lr_scale: float = 0.1
    lora: LoraConfig = field(default_factory=LoraConfig)
    logging: LoggerConfig = field(default_factory=LoggerConfig)

    # Memory, hardware & compile
    device: str = "cuda"
    vram_preset: str = "auto"  # "auto" | "gh200" | "32gb" | "24gb" | "16gb" | "12gb" | "8gb"
    render_chunk: int | None = None
    render_checkpoint: bool | None = None
    encoder_checkpoint: bool | None = None
    compile: bool = False
    compile_mode: str = "default"
    static_shapes: bool = True

    # Runtime, logging, validation & checkpoints
    seed: int = 1
    workers: int = 4
    prefetch: int = 2
    log_every: int = 50
    val_every: int = 1000
    val_at_start: bool = False
    val_max_clips: int = 8
    val_max_frames: int = 32
    val_degrade: str = "clean"
    save_every: int = 1000
    export_every: int = 0  # >0 exports step_<N>.safetensors periodically
    preview_every: int = 0  # >0 writes side-by-side PNG previews
    resume: bool = False
    max_bad_steps: int = 5
    validate_data: bool = True

    def __post_init__(self) -> None:
        if not self.data and not (self.lr_data and self.hr_data):
            raise ValueError("provide either `data` (manifest or HR path) or both `lr_data` and `hr_data`")
        if bool(self.lr_data) != bool(self.hr_data):
            raise ValueError("paired mode requires both `lr_data` and `hr_data`")
        if self.steps < 1 or self.batch < 1 or self.frames < 2:
            raise ValueError("steps >= 1, batch >= 1, frames >= 2 required")
        if not self.every or any(e < 1 for e in self.every):
            raise ValueError(f"every values must be >= 1, got {self.every}")
        if self.lr <= 0 or self.lr_min < 0 or self.lr_min > self.lr:
            raise ValueError(f"invalid lr schedule: lr={self.lr}, lr_min={self.lr_min}")
        if not 0 <= self.warmup < self.steps:
            # Clamp logically only if caller explicitly passes 0; reject warmup >= steps.
            raise ValueError(f"warmup ({self.warmup}) must satisfy 0 <= warmup < steps ({self.steps})")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must lie in [0, 1), got {self.ema_decay}")
        if self.fps_mode not in ("auto", "standard", "hfr"):
            raise ValueError(f"fps_mode must be 'auto', 'standard', or 'hfr', got {self.fps_mode!r}")
        if self.loss_impl not in ("auto", "triton", "aten"):
            raise ValueError(f"loss_impl must be 'auto', 'triton', or 'aten', got {self.loss_impl!r}")
        if self.loss_lpips < 0.0:
            raise ValueError(f"loss_lpips must be >= 0, got {self.loss_lpips}")
        if self.lpips_net not in ("alex", "vgg"):
            raise ValueError(f"lpips_net must be 'alex' or 'vgg', got {self.lpips_net!r}")
        if self.vram_preset != "auto" and self.vram_preset not in VRAM_PRESETS:
            raise ValueError(f"unknown vram_preset {self.vram_preset!r}")
        if self.paired_exposure is not None and not (0.0 < self.paired_exposure <= 1.0):
            raise ValueError(f"paired_exposure must lie in (0, 1], got {self.paired_exposure}")
        if self.micro_batch is not None and (self.micro_batch < 1 or self.batch % self.micro_batch != 0):
            raise ValueError(f"batch ({self.batch}) must be a multiple of micro_batch ({self.micro_batch})")
        if min(self.log_every, self.save_every, self.max_bad_steps) < 1:
            raise ValueError("log_every, save_every, and max_bad_steps must be >= 1")
        if self.val_every < 0 or self.export_every < 0 or self.preview_every < 0:
            raise ValueError("val_every, export_every, and preview_every must be >= 0")

    def with_resolved_vram(self, device: torch.device) -> FinetuneConfig:
        """Fills unset memory knobs (``None``) from ``vram_preset`` without overriding explicit settings."""
        tier = resolve_vram_preset(self.vram_preset, device)
        defaults = VRAM_PRESETS[tier]
        micro = self.micro_batch
        if micro is None:
            candidate = int(defaults["micro_batch"])
            # Pick the largest divisor of batch <= candidate
            micro = max(d for d in range(1, min(self.batch, candidate) + 1) if self.batch % d == 0)
        return replace(
            self,
            vram_preset=tier,
            micro_batch=micro,
            render_chunk=defaults["render_chunk"] if self.render_chunk is None else self.render_chunk,
            render_checkpoint=(
                defaults["render_checkpoint"] if self.render_checkpoint is None else self.render_checkpoint
            ),
            encoder_checkpoint=(
                defaults["encoder_checkpoint"] if self.encoder_checkpoint is None else self.encoder_checkpoint
            ),
            crop=defaults["crop"] if self.crop is None else self.crop,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("scales", "every", "betas", "freeze"):
            d[key] = list(d[key])
        d["degrade"]["exposure_factor"] = list(d["degrade"]["exposure_factor"])
        d["lora"] = self.lora.to_dict()
        d["logging"] = self.logging.to_dict()
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FinetuneConfig:
        d = dict(raw)
        if "degrade" in d:
            d["degrade"] = DegradeConfig.from_dict(d["degrade"])
        if "lora" in d:
            d["lora"] = LoraConfig.from_dict(d["lora"])
        if "logging" in d:
            d["logging"] = LoggerConfig.from_dict(d["logging"])
        if "scales" in d:
            v = d["scales"]
            d["scales"] = (int(v),) if isinstance(v, int) else tuple(int(x) for x in v)
        if "every" in d:
            v = d["every"]
            d["every"] = (int(v),) if isinstance(v, int) else tuple(int(x) for x in v)
        if "betas" in d:
            d["betas"] = tuple(float(x) for x in d["betas"])
        if "freeze" in d:
            v = d["freeze"]
            d["freeze"] = normalize_freeze_prefixes([v] if isinstance(v, str) else list(v))
        return cls(**d)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> FinetuneConfig:
    """Loads a ``FinetuneConfig`` from a ``.toml`` or ``.json`` file with optional overrides."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"config file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".json":
        data = json.loads(p.read_text())
    elif suffix == ".toml":
        try:
            import tomllib
        except ImportError as exc:  # Python 3.10 fallback
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ImportError:
                raise RuntimeError(
                    "TOML config files require Python >= 3.11 or `pip install tomli`; use JSON on Python 3.10"
                ) from exc
        data = tomllib.loads(p.read_text())
    else:
        raise ValueError(f"unsupported config extension {suffix!r}; use .toml or .json")
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                data[k] = v
    return FinetuneConfig.from_dict(data)


def save_config(cfg: FinetuneConfig, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")
