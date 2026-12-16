"""Native LoRA adapters for ObsSplat: training wrappers, safetensors v1 I/O, and exact FP32 merging.

Adapter files use a self-describing safetensors format (``format = "obssplat_lora"``,
``format_version = "1"``) storing only FP32 ``lora_A`` / ``lora_B`` tensors alongside ``lora_config``
and ``base_model_config`` metadata.

At inference time, adapters are algebraically merged into the base ``state_dict`` in FP32 *before*
Hopper / Blackwell / Grace / x86 runtime packing runs, preserving 100% of native inference speed
with zero runtime overhead.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from obssplat.models.config import ObsSplatConfig
from obssplat.weights import read_config, read_metadata, read_state_dict, save_weights

LORA_FORMAT = "obssplat_lora"
LORA_FORMAT_VERSION = "1"
LORA_PRESETS = ("default", "decoder", "attention", "all")

_ATTENTION_TOKENS = (
    ".attn.qkv",
    ".attn.proj",
    ".proj_q",
    ".proj_k",
    ".proj_v",
    ".proj",
    ".q",
    ".k",
    ".v",
)


@dataclass(frozen=True)
class LoraConfig:
    """Configuration of LoRA fine-tuning adapters."""

    enabled: bool = False
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    targets: tuple[str, ...] = ("default",)
    save_merged: bool = False

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {self.rank}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha must be > 0, got {self.alpha}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"LoRA dropout must lie in [0, 1), got {self.dropout}")
        if not self.targets:
            raise ValueError("LoRA targets cannot be empty")

    @property
    def scaling(self) -> float:
        return float(self.alpha) / float(self.rank)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["targets"] = list(d["targets"])
        return d

    @classmethod
    def from_dict(cls, raw: dict | None) -> LoraConfig:
        if raw is None:
            return cls()
        d = dict(raw)
        if "targets" in d:
            t = d["targets"]
            d["targets"] = (
                (str(t),) if isinstance(t, str) else tuple(str(x).strip() for x in t if str(x).strip())
            )
        return cls(**d)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an ``nn.Linear`` layer.

    Exposes ``weight`` as a differentiable property returning ``base_weight + scaling * (B @ A)`` so
    callers that access ``module.weight`` directly automatically see the adapted weight and propagate
    gradients to ``lora_A`` and ``lora_B``.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.base_weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is not None:
            self.base_bias: nn.Parameter | None = nn.Parameter(
                base.bias.detach().clone(), requires_grad=False
            )
        else:
            self.register_parameter("base_bias", None)

        dev, dtype = base.weight.device, torch.float32
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_bias

    @property
    def weight(self) -> torch.Tensor:
        return self.effective_weight()

    def delta_weight(self, scale: float = 1.0) -> torch.Tensor:
        """FP32 weight delta ``(scale * alpha / rank) * (B @ A)``."""
        with torch.autocast(self.lora_A.device.type, enabled=False):
            return (self.lora_B.float() @ self.lora_A.float()) * (scale * self.scaling)

    def effective_weight(self) -> torch.Tensor:
        with torch.autocast(self.lora_A.device.type, enabled=False):
            delta = self.lora_B.float() @ self.lora_A.float()
            return (self.base_weight.float() + delta * self.scaling).to(self.base_weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.base_weight, self.base_bias)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + lora_out * self.scaling


class LoRAConv2d(nn.Module):
    """Low-rank adapter wrapping an ``nn.Conv2d`` (``groups == 1``) layer.

    Factorizes the weight update as ``lora_A [r, C_in, kH, kW]`` followed by ``lora_B [C_out, r, 1, 1]``,
    which merges algebraically into a single ``[C_out, C_in, kH, kW]`` kernel with zero approximation
    error. Exposes ``weight`` as a differentiable property for callers that inspect ``conv.weight``.
    """

    def __init__(self, base: nn.Conv2d, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if base.groups != 1:
            raise ValueError(f"LoRAConv2d requires groups=1, got groups={base.groups}")
        self.in_channels = base.in_channels
        self.out_channels = base.out_channels
        self.kernel_size = base.kernel_size
        self.stride = base.stride
        self.padding = base.padding
        self.dilation = base.dilation
        self.groups = base.groups
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.base_weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is not None:
            self.base_bias: nn.Parameter | None = nn.Parameter(
                base.bias.detach().clone(), requires_grad=False
            )
        else:
            self.register_parameter("base_bias", None)

        dev, dtype = base.weight.device, torch.float32
        kh, kw = self.kernel_size
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_channels, kh, kw, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(self.out_channels, self.rank, 1, 1, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_bias

    @property
    def weight(self) -> torch.Tensor:
        return self.effective_weight()

    def delta_weight(self, scale: float = 1.0) -> torch.Tensor:
        """Exact FP32 4D kernel delta ``einsum('or,rihw->oihw', B, A) * (scale * alpha / rank)``."""
        with torch.autocast(self.lora_A.device.type, enabled=False):
            b2 = self.lora_B.float().squeeze(-1).squeeze(-1)
            return torch.einsum("or,rihw->oihw", b2, self.lora_A.float()) * (scale * self.scaling)

    def effective_weight(self) -> torch.Tensor:
        with torch.autocast(self.lora_A.device.type, enabled=False):
            b2 = self.lora_B.float().squeeze(-1).squeeze(-1)
            delta = torch.einsum("or,rihw->oihw", b2, self.lora_A.float())
            return (self.base_weight.float() + delta * self.scaling).to(self.base_weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.conv2d(x, self.base_weight, self.base_bias, self.stride, self.padding, self.dilation, 1)
        hidden = F.conv2d(self.dropout(x), self.lora_A, None, self.stride, self.padding, self.dilation, 1)
        lora_out = F.conv2d(hidden, self.lora_B, None)
        return base_out + lora_out * self.scaling


def _matches_target(name: str, mod: nn.Module, target: str) -> bool:
    if not isinstance(mod, (nn.Linear, nn.Conv2d)):
        return False
    if isinstance(mod, nn.Conv2d) and mod.groups != 1:
        return False
    is_flow = name.startswith("flow.")
    if target == "all":
        return not is_flow
    if target == "decoder":
        return name.startswith(("decoder.", "fusion.", "scale_head.", "payload."))
    if target == "attention":
        return (not is_flow) and isinstance(mod, nn.Linear) and any(tok in name for tok in _ATTENTION_TOKENS)
    if target == "default":
        if name.startswith("encoder."):
            return isinstance(mod, nn.Linear)
        return name.startswith(("decoder.", "fusion.", "scale_head.", "payload."))
    # Explicit prefix or module-token match (e.g. "encoder", "motion", "qkv", "conv1", "flow")
    if target == "flow":
        return is_flow
    if is_flow:
        return name.startswith(target)
    prefix = target if target.endswith(".") else f"{target}."
    parts = name.split(".")
    return name == target or name.startswith(prefix) or target in parts


def resolve_lora_modules(model: nn.Module, targets: Sequence[str]) -> list[str]:
    """Returns sorted module names in ``model`` selected by ``targets``."""
    selected = [
        name for name, mod in model.named_modules() if any(_matches_target(name, mod, t) for t in targets)
    ]
    if not selected:
        raise ValueError(f"LoRA targets {tuple(targets)} matched zero Linear/Conv2d modules")
    return selected


def _set_submodule(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def inject_lora(model: nn.Module, cfg: LoraConfig) -> list[str]:
    """Freezes all parameters in ``model`` and wraps targeted modules with LoRA adapters in-place."""
    module_names = resolve_lora_modules(model, cfg.targets)
    for p in model.parameters():
        p.requires_grad_(False)
    for name in module_names:
        mod = model.get_submodule(name)
        if isinstance(mod, nn.Linear):
            wrapped: nn.Module = LoRALinear(mod, cfg.rank, cfg.alpha, cfg.dropout)
        elif isinstance(mod, nn.Conv2d):
            wrapped = LoRAConv2d(mod, cfg.rank, cfg.alpha, cfg.dropout)
        else:
            continue
        _set_submodule(model, name, wrapped)
    return module_names


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extracts only ``<module>.lora_A`` and ``<module>.lora_B`` tensors from a LoRA-injected model."""
    out: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, LoRAConv2d)):
            out[f"{name}.lora_A"] = mod.lora_A.detach().float().cpu().contiguous()
            out[f"{name}.lora_B"] = mod.lora_B.detach().float().cpu().contiguous()
    return out


def merged_state_dict(model: nn.Module, *, scale: float = 1.0) -> dict[str, torch.Tensor]:
    """Produces a clean, standard ``ObsSplat`` ``state_dict`` by merging active LoRA layers in FP32."""
    lora_mods: dict[str, LoRALinear | LoRAConv2d] = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, (LoRALinear, LoRAConv2d))
    }
    out: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        if "." in key:
            prefix, leaf = key.rsplit(".", 1)
        else:
            prefix, leaf = "", key
        if prefix in lora_mods:
            mod = lora_mods[prefix]
            if leaf == "base_weight":
                w = (mod.base_weight.detach().float() + mod.delta_weight(scale=scale).detach().float()).to(
                    dtype=mod.base_weight.dtype
                )
                out[f"{prefix}.weight"] = w.cpu().contiguous()
            elif leaf == "base_bias":
                out[f"{prefix}.bias"] = tensor.detach().cpu().contiguous()
            # skip lora_A and lora_B
            continue
        out[key] = tensor.detach().cpu().contiguous()
    return out


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Loads ``lora_A`` / ``lora_B`` tensors strictly into a LoRA-injected model."""
    expected: dict[str, nn.Parameter] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, LoRAConv2d)):
            expected[f"{name}.lora_A"] = mod.lora_A
            expected[f"{name}.lora_B"] = mod.lora_B
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing or unexpected:
        raise ValueError(f"LoRA state mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    with torch.no_grad():
        for k, param in expected.items():
            src = state[k]
            if src.shape != param.shape:
                raise ValueError(f"LoRA tensor {k} shape {tuple(src.shape)} != expected {tuple(param.shape)}")
            param.copy_(src.to(device=param.device, dtype=param.dtype))


def read_lora_metadata(path: str | os.PathLike) -> dict[str, str]:
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("format") != LORA_FORMAT:
        raise ValueError(
            f"{path} is not an ObsSplat LoRA file (format {meta.get('format')!r}, expected {LORA_FORMAT!r})"
        )
    if meta.get("format_version") != LORA_FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported LoRA format version {meta.get('format_version')!r}")
    return meta


def read_lora_state_dict(path: str | os.PathLike) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    meta = read_lora_metadata(path)
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            state[key] = f.get_tensor(key)
    return state, meta


def save_lora(
    path: str | os.PathLike,
    state_dict: dict[str, torch.Tensor],
    lora_cfg: LoraConfig,
    base_model_cfg: ObsSplatConfig,
    *,
    version: str = "",
    extra_metadata: dict[str, str] | None = None,
) -> None:
    """Writes an ``obssplat_lora`` v1 safetensors adapter file."""
    modules = sorted({k.rsplit(".", 1)[0] for k in state_dict if k.endswith(".lora_A")})
    tensors = {k: v.detach().float().cpu().contiguous() for k, v in state_dict.items()}
    lora_meta = {**lora_cfg.to_dict(), "modules": modules}
    metadata = {
        "format": LORA_FORMAT,
        "format_version": LORA_FORMAT_VERSION,
        "lora_config": json.dumps(lora_meta, sort_keys=True),
        "base_model_config": json.dumps(base_model_cfg.to_dict(), sort_keys=True),
        "name": "ObsSplat-LoRA",
        "version": version,
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k not in ("format", "format_version", "lora_config", "base_model_config"):
                metadata[str(k)] = str(v)
    save_file(tensors, str(path), metadata=metadata)


def merge_lora_into_state_dict(
    base_state: dict[str, torch.Tensor],
    lora_state: dict[str, torch.Tensor],
    lora_meta: dict[str, str],
    *,
    base_cfg: ObsSplatConfig | None = None,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Algebraically merges a LoRA adapter into a base model ``state_dict`` in FP32.

    Returns a new ``state_dict`` (base tensors are not mutated in-place).
    """
    if base_cfg is not None and "base_model_config" in lora_meta:
        expected_cfg = ObsSplatConfig.from_dict(json.loads(lora_meta["base_model_config"]))
        if expected_cfg != base_cfg:
            raise ValueError(
                "LoRA adapter was trained on a different model config than the provided base weights"
            )
    lcfg = json.loads(lora_meta["lora_config"])
    rank = int(lcfg["rank"])
    alpha = float(lcfg["alpha"])
    factor = float(scale) * (alpha / float(rank))

    merged = dict(base_state)
    prefixes = sorted({k[: -len(".lora_A")] for k in lora_state if k.endswith(".lora_A")})
    if not prefixes:
        raise ValueError("LoRA state dict contains no .lora_A tensors")

    for prefix in prefixes:
        a_key, b_key = f"{prefix}.lora_A", f"{prefix}.lora_B"
        w_key = f"{prefix}.weight"
        if b_key not in lora_state:
            raise ValueError(f"missing {b_key} matching {a_key}")
        if w_key not in merged:
            raise ValueError(f"base weights lack target tensor {w_key}")
        a = lora_state[a_key].float()
        b = lora_state[b_key].float()
        base_w = merged[w_key]
        if a.ndim == 2 and b.ndim == 2:
            delta = b @ a
        elif a.ndim == 4 and b.ndim == 4:
            delta = torch.einsum("or,rihw->oihw", b.squeeze(-1).squeeze(-1), a)
        else:
            raise ValueError(f"unsupported LoRA tensor ranks for {prefix}: A={a.shape}, B={b.shape}")
        if delta.shape != base_w.shape:
            raise ValueError(
                f"LoRA delta shape {tuple(delta.shape)} != base {w_key} shape {tuple(base_w.shape)}"
            )
        merged[w_key] = (base_w.float() + delta * factor).to(dtype=base_w.dtype)
    return merged


def parse_lora_spec(
    spec: str | os.PathLike | tuple[str | os.PathLike, float], default_scale: float = 1.0
) -> tuple[Path, float]:
    """Parses ``'adapter.lora.safetensors'``, ``'adapter.lora.safetensors:0.75'``, or ``(path, scale)``."""
    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise ValueError(f"expected (path, scale) tuple, got {spec!r}")
        return Path(spec[0]).expanduser(), float(spec[1])
    raw = str(spec)
    # Split trailing :scale only when the suffix parses as a float and the prefix is an existing path (or no colon in path).
    if ":" in raw:
        head, tail = raw.rsplit(":", 1)
        try:
            scale = float(tail)
            if not Path(raw).is_file():
                return Path(head).expanduser(), scale
        except ValueError:
            pass
    return Path(raw).expanduser(), float(default_scale)


def apply_lora_adapters(
    base_state: dict[str, torch.Tensor],
    base_cfg: ObsSplatConfig,
    adapters: str
    | os.PathLike
    | tuple[str | os.PathLike, float]
    | Sequence[str | os.PathLike | tuple[str | os.PathLike, float]],
    *,
    default_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Merges one or more LoRA adapter files sequentially into ``base_state`` in FP32."""
    if isinstance(adapters, (str, os.PathLike)) or (
        isinstance(adapters, tuple) and len(adapters) == 2 and isinstance(adapters[1], (int, float))
    ):
        specs = [parse_lora_spec(adapters, default_scale)]
    else:
        specs = [parse_lora_spec(item, default_scale) for item in adapters]
    state = dict(base_state)
    for path, scale in specs:
        lora_sd, lora_meta = read_lora_state_dict(path)
        state = merge_lora_into_state_dict(state, lora_sd, lora_meta, base_cfg=base_cfg, scale=scale)
    return state


def merge_lora_files(
    base_weights: str | os.PathLike,
    adapters: Sequence[str | os.PathLike | tuple[str | os.PathLike, float]],
    out_path: str | os.PathLike,
    *,
    default_scale: float = 1.0,
    version: str | None = None,
) -> Path:
    """Merges one or more ``obssplat_lora`` files into a standalone v1 ``obssplat.safetensors`` file."""
    base_path = Path(base_weights).expanduser()
    base_meta = read_metadata(base_path)
    base_cfg = read_config(base_path)
    base_state = read_state_dict(base_path)
    merged = apply_lora_adapters(base_state, base_cfg, adapters, default_scale=default_scale)
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    ver = version if version is not None else f"{base_meta.get('version') or '0.1.0'}+lora"
    save_weights(tmp, merged, base_cfg, name="ObsSplat", version=ver)
    os.replace(tmp, out)
    return out


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Returns ``(trainable_params, total_params)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
