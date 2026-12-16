"""Per-pixel trajectories of one source frame in one direction.

Displacement in LR pixels, d(u, τ) = base(τ) + s(τ):

- ``linear``: base(τ) = τ·f
- ``qvi``:    base(τ) = v·τ + a·τ²/2 with v = (f − f_b)/2, a = f + f_b (so base(1) = f)

``f`` is the flow towards the next frame in this direction, ``f_b`` the flow towards the
previous one; ``s`` is the B-spline residual (``bspline.ResidualBSpline``). The HR landing
position is ``lr_to_hr(u) + scale · d(u, τ)``. All geometry is FP32 / FP64 outside autocast.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
import torch.nn.functional as F

from obssplat.models.motion.bspline import ResidualBSpline

BASES = ("linear", "qvi")


@dataclass
class Trajectory:
    flow: torch.Tensor  # [B, 2, H, W] (x, y), LR px
    coeffs: torch.Tensor  # [B, 2, H, W, K] residual spline coefficients
    flow_back: torch.Tensor | None = None  # [B, 2, H, W], needed by the QVI base

    def maps(self) -> dict[str, torch.Tensor]:
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}


def _check_geometry(*tensors: torch.Tensor) -> None:
    for t in tensors:
        if t.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"trajectory geometry must be float32/float64, got {t.dtype}")


def displacement(
    traj: Trajectory, tau: torch.Tensor, spline: ResidualBSpline, base: str = "linear"
) -> torch.Tensor:
    """``[T, B, 2, H, W]`` displacement in LR px for every τ in ``tau [T]``."""
    if base not in BASES:
        raise ValueError(f"base must be one of {BASES}, got {base!r}")
    _check_geometry(*traj.maps().values())
    with torch.autocast(traj.flow.device.type, enabled=False):
        tau = tau.to(traj.flow.dtype).view(-1, 1, 1, 1, 1)
        if base == "linear":
            out = tau * traj.flow
        else:
            if traj.flow_back is None:
                raise ValueError("the QVI base needs flow_back")
            v = (traj.flow - traj.flow_back) / 2
            a = traj.flow + traj.flow_back
            out = v * tau + a * tau**2 / 2
        return out + spline(traj.coeffs, tau.flatten())


def displacement_at(
    traj: Trajectory, tau: torch.Tensor, spline: ResidualBSpline, base: str = "linear"
) -> torch.Tensor:
    """``[N, 2, H, W]``: like :func:`displacement` with one τ per sample (``tau [N]``)."""
    if base not in BASES:
        raise ValueError(f"base must be one of {BASES}, got {base!r}")
    _check_geometry(*traj.maps().values())
    with torch.autocast(traj.flow.device.type, enabled=False):
        t = tau.to(traj.flow.dtype).view(-1, 1, 1, 1)
        if base == "linear":
            out = t * traj.flow
        else:
            if traj.flow_back is None:
                raise ValueError("the QVI base needs flow_back")
            out = (traj.flow - traj.flow_back) / 2 * t + (traj.flow + traj.flow_back) * t**2 / 2
        return out + spline.per_sample(traj.coeffs, tau)


# Bilinear sampling on the CPU (process-wide runtime choice): "aten" (grid_sample) or "native"
# (``obssplat::bilinear_sample_border``: the same sample in pixel units, FP32)
SAMPLE_IMPLS = ("aten", "native")
_SAMPLE_IMPL = "aten"


def set_sample_impl(impl: str) -> None:
    global _SAMPLE_IMPL
    if impl not in SAMPLE_IMPLS:
        raise ValueError(f"sample impl must be one of {SAMPLE_IMPLS}, got {impl!r}")
    _SAMPLE_IMPL = impl


def sample(field: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of ``field [B, C, H, W]`` (or ``[B, 2, H, W, K]``) at LR coordinates
    ``coords [B, 2, H, W]`` (x, y); outside the frame the border value is used."""
    _check_geometry(field, coords)
    extra = field.shape[4:] if field.ndim == 5 else ()
    flat = field.movedim(-1, 2).flatten(1, 2) if extra else field
    height, width = field.shape[2:4]
    if (
        _SAMPLE_IMPL == "native"
        and flat.device.type == "cpu"
        and flat.dtype == torch.float32
        and coords.dtype == torch.float32
        and not torch.is_grad_enabled()
    ):
        from obssplat.cpu import ops

        out = ops.bilinear_sample_border(flat, coords)
        return out.unflatten(1, (field.shape[1], *extra)).movedim(2, -1) if extra else out
    with torch.autocast(field.device.type, enabled=False):
        grid = torch.stack([2 * coords[:, 0] / (width - 1) - 1, 2 * coords[:, 1] / (height - 1) - 1], dim=-1)
        out = F.grid_sample(
            flat, grid.to(flat.dtype), mode="bilinear", padding_mode="border", align_corners=True
        )
    if extra:
        out = out.unflatten(1, (field.shape[1], *extra)).movedim(2, -1)
    return out


def pixel_grid(batch: int, height: int, width: int, dtype=torch.float32, device=None) -> torch.Tensor:
    """LR pixel coordinates ``[B, 2, H, W]`` (x, y)."""
    y, x = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device),
        torch.arange(width, dtype=dtype, device=device),
        indexing="ij",
    )
    return torch.stack([x, y]).expand(batch, 2, height, width)


def resample(traj: Trajectory, coords: torch.Tensor) -> Trajectory:
    """The trajectory maps bilinearly sampled at ``coords`` (used by the chained sources)."""
    return replace(traj, **{name: sample(m, coords) for name, m in traj.maps().items()})
