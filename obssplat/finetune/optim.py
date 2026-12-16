"""Optimizer, cosine learning-rate schedule, and exponential moving average (EMA)."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import nn

GROUPS = ("main", "flow")


class EMA:
    """Exponential moving average of floating-point parameters; buffers are copied per dtype."""

    def __init__(self, model: nn.Module, decay: float = 0.999, *, only_trainable: bool = False):
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must lie in [0, 1), got {decay}")
        self.decay = decay
        self.only_trainable = only_trainable
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._lists = None

    def _tensor_lists(self, model: nn.Module):
        if self._lists is None or self._lists[0] is not model:
            ema_params = []
            cur_params = []
            for ep, mp in zip(self.model.parameters(), model.parameters(), strict=True):
                if not ep.is_floating_point():
                    continue
                if self.only_trainable and not mp.requires_grad:
                    continue
                ema_params.append(ep)
                cur_params.append(mp)
            groups: dict = {}
            for eb, mb in zip(self.model.buffers(), model.buffers(), strict=True):
                dst, src = groups.setdefault((eb.dtype, mb.dtype, eb.device, mb.device), ([], []))
                dst.append(eb)
                src.append(mb)
            self._lists = (model, ema_params, cur_params, list(groups.values()))
        return self._lists[1:]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        ema_params, cur_params, buffer_groups = self._tensor_lists(model)
        if ema_params:
            torch._foreach_lerp_(ema_params, cur_params, 1.0 - self.decay)
        for dst_bufs, src_bufs in buffer_groups:
            torch._foreach_copy_(dst_bufs, src_bufs)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.model.state_dict()

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(state)


@dataclass(frozen=True)
class CosineSchedule:
    """Linear warmup followed by cosine decay to ``lr_min`` (supports constant LR when ``lr_min == lr``)."""

    steps: int
    lr: float
    warmup: int = 500
    lr_min: float = 1e-6

    def __post_init__(self) -> None:
        if self.steps < 1 or not 0 <= self.warmup < self.steps or self.lr_min > self.lr:
            raise ValueError(f"invalid schedule: {self}")

    def __call__(self, step: int) -> float:
        if self.warmup > 0 and step < self.warmup:
            return self.lr * (step + 1) / self.warmup
        if self.steps - 1 <= self.warmup:
            return self.lr
        p = (step - self.warmup) / max(1, self.steps - 1 - self.warmup)
        return self.lr_min + (self.lr - self.lr_min) * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))


def param_groups(model: nn.Module, *, only_trainable: bool = False) -> dict[str, list[nn.Parameter]]:
    flow = {id(p) for p in model.flow.parameters()} if hasattr(model, "flow") else set()
    groups: dict[str, list[nn.Parameter]] = {"main": [], "flow": []}
    for p in model.parameters():
        if only_trainable and not p.requires_grad:
            continue
        groups["flow" if id(p) in flow else "main"].append(p)
    return groups


def build_optimizer(
    model: nn.Module,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.99),
    weight_decay: float = 0.0,
    fused: bool | None = None,
    *,
    only_trainable: bool = False,
) -> torch.optim.AdamW:
    groups = param_groups(model, only_trainable=only_trainable)
    active_groups = [{"params": groups[name], "name": name, "lr": lr} for name in GROUPS if groups[name]]
    if not active_groups:
        raise ValueError("no parameters available to optimize")
    if fused is None:
        fused = all(p.is_cuda for g in active_groups for p in g["params"])
    return torch.optim.AdamW(
        active_groups,
        lr=lr,
        betas=betas,
        weight_decay=weight_decay,
        fused=fused,
    )


def set_lr(optimizer: torch.optim.Optimizer, lr: float, flow_lr_scale: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr * (flow_lr_scale if group["name"] == "flow" else 1.0)
