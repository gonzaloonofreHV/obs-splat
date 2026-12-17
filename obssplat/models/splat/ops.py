"""The splat used by the models: the PyTorch reference (default), the Triton kernels or the C++ CPU
kernel.

``set_impl("triton")`` selects ``kernels.splat`` (same function) for FP32 positions on
CUDA; ``set_impl("native")`` selects ``obssplat::splat_fwd`` (``obssplat.cpu``, same function) for
FP32 inference on the CPU; everything else (FP64 tests, autograd) runs the reference. A runtime
choice, not part of the model config.
"""

from __future__ import annotations

import importlib.util

import torch

from obssplat.models.splat import reference

if importlib.util.find_spec("triton") is not None:
    from obssplat.models.splat import kernels
else:  # CPU-only installs without triton: the reference only
    kernels = None

IMPLS = ("reference", "triton", "native")
_impl = "reference"


def set_impl(name: str) -> None:
    global _impl
    if name not in IMPLS:
        raise ValueError(f"splat implementation must be one of {IMPLS}, got {name!r}")
    if name == "triton" and kernels is None:
        raise RuntimeError("splat implementation 'triton' needs the triton package")
    _impl = name


def get_impl() -> str:
    return _impl


def splat(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    hw: tuple[int, int],
    sigma: float = reference.SIGMA,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    from obssplat.utils.triton_compat import triton_enabled

    if (
        _impl == "triton"
        and triton_enabled()
        and kernels is not None
        and pos.is_cuda
        and pos.dtype == torch.float32
        and weight.dtype == torch.float32
    ):
        return kernels.splat(payload, pos, weight, hw, sigma, eps)
    if (
        _impl == "native"
        and pos.device.type == "cpu"
        and payload.dtype == pos.dtype == weight.dtype == torch.float32
        and not (
            torch.is_grad_enabled() and (payload.requires_grad or pos.requires_grad or weight.requires_grad)
        )
    ):
        from obssplat.cpu import ops as cpu_ops

        reference._check(payload, pos, weight)
        taps = reference.gaussian_taps(sigma, reference.RADIUS, torch.float32)
        return cpu_ops.splat_fwd(payload, pos, weight, hw[0], hw[1], taps, eps)
    return reference.splat(payload, pos, weight, hw, sigma, eps)
