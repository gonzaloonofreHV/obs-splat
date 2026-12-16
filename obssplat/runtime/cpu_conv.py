"""2-D convolution for eager CPU inference.

Without oneDNN, ATen's CPU convolution (``_slow_conv2d``: im2col + GEMM per image) parallelises over
the images of a batch, and every image then runs a single-threaded GEMM: with fewer images than
threads most cores idle (a batch of 2 uses 2 of 32 cores). ``conv2d`` runs such batches one image at
a time, so every im2col and GEMM gets all threads. It is the same kernel on the same data: the values
do not change. Large batches of small images, where the batch-parallel loop is efficient, keep the
batched call.

``use_cpu_conv`` switches a model's ``nn.Conv2d`` modules to :class:`CPUConv2d` (same parameters,
same state-dict keys).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# per-image work (FLOPs) below which a batch of at least one image per thread stays batched
SMALL_IMAGE_FLOPS = 32e6


def _batched(x: torch.Tensor, weight: torch.Tensor, stride) -> bool:
    """True if ATen's batch-parallel convolution is the better schedule for this call."""
    n = x.shape[0]
    threads = torch.get_num_threads()
    if n >= 2 * threads:
        return True
    sy, sx = (stride, stride) if isinstance(stride, int) else stride
    per_image = 2 * weight.numel() * (x.shape[-2] // sy) * (x.shape[-1] // sx)
    return n >= threads and per_image < SMALL_IMAGE_FLOPS


def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride=1,
    padding=0,
    dilation=1,
    groups: int = 1,
) -> torch.Tensor:
    """``F.conv2d``; on the CPU, batches of a few images run image by image (see the module
    docstring). Autograd, other devices and grouped convolutions take ``F.conv2d`` directly."""
    if (
        x.device.type != "cpu"
        or x.dim() != 4
        or x.shape[0] < 2
        or groups != 1
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
        or _batched(x, weight, stride)
    ):
        return F.conv2d(x, weight, bias, stride, padding, dilation, groups)
    return torch.cat([F.conv2d(x[i : i + 1], weight, bias, stride, padding, dilation) for i in range(len(x))])


class CPUConv2d(nn.Conv2d):
    """``nn.Conv2d`` computed with :func:`conv2d`, or with ``obssplat::conv2d_f32`` (the native FP32
    convolution) when :func:`obssplat.cpu.modules.use_native_fp32_convs` packed its weights."""

    _f32_weight: torch.Tensor | None = None
    # obssplat::conv2d_direct_f32 for this layer (few input channels; set by use_native_fp32_convs)
    _direct: bool = False

    def _native_ok(self, input: torch.Tensor, weight: torch.Tensor) -> bool:
        return (
            input.device.type == "cpu"
            and input.dtype == torch.float32
            and input.dim() == 4
            and weight is self.weight
            and weight.dtype == torch.float32
            and not (torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad))
        )

    def direct(self, input: torch.Tensor, act: int = 0) -> torch.Tensor | None:
        """This layer through ``obssplat::conv2d_direct_f32`` (then ``act``: 0 none, 2 ReLU), or None if that
        path does not apply."""
        if not (self._direct and self._native_ok(input, self.weight)):
            return None
        from obssplat.cpu import ops

        sy, _ = self.stride
        ph, pw = self.padding
        return ops.conv2d_direct_f32(input, self.weight, self.bias, sy, ph, pw, act)

    def _conv_forward(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        if self._direct and bias is self.bias and self._native_ok(input, weight):
            out = self.direct(input)
            if out is not None:
                return out
        if self._f32_weight is not None and self._native_ok(input, weight):
            from obssplat.cpu import ops

            kh, kw = self.kernel_size
            return ops.conv2d_f32(input, self._f32_weight, bias, kh, kw, self.out_channels)
        if self.padding_mode != "zeros":
            input = F.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            return conv2d(input, weight, bias, self.stride, 0, self.dilation, self.groups)
        return conv2d(input, weight, bias, self.stride, self.padding, self.dilation, self.groups)


def use_cpu_conv(model: nn.Module) -> None:
    """Switches every ``nn.Conv2d`` of ``model`` (exact type) to :class:`CPUConv2d`, in place."""
    for module in model.modules():
        if type(module) is nn.Conv2d:
            module.__class__ = CPUConv2d
