"""FP32 reconstruction losses for ObsSplat fine-tuning (outside autocast).

Includes a pure PyTorch reference for Charbonnier + MSE and a fused IEEE FP32 Triton kernel
(``charbonnier_u8``) that reads uint8 targets directly on CUDA with bit-identical gradients to ATen.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import torch

EPS2 = 1e-6
_INV255 = float(np.float32(1.0) / np.float32(255.0))
_HAS_TRITON = importlib.util.find_spec("triton") is not None

if _HAS_TRITON:
    import triton
    import triton.language as tl

    _FWD_BLOCK = 8192
    _FWD_WARPS = 8
    _BWD_BLOCK = 4096
    _BWD_WARPS = 8
    _REDUCE_BLOCK = 1024

    @triton.jit
    def _load_target(gt_ptr, offs, mask, inv255, U8: tl.constexpr):
        g = tl.load(gt_ptr + offs, mask=mask, other=0)
        return g.to(tl.float32) * inv255 if U8 else g

    @triton.jit
    def _charbonnier_fwd_kernel(
        pred_ptr, gt_ptr, part_ptr, n_elem, inv255, eps2, BLOCK: tl.constexpr, U8: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elem
        p = tl.load(pred_ptr + offs, mask=m, other=0.0)
        d = p - _load_target(gt_ptr, offs, m, inv255, U8)
        s = tl.sqrt_rn(d * d + eps2)
        tl.store(part_ptr + pid, tl.sum(tl.where(m, s, 0.0), axis=0))

    @triton.jit
    def _charbonnier_reduce_kernel(part_ptr, loss_ptr, num_parts, inv_n, BLOCK: tl.constexpr):
        acc = tl.zeros([BLOCK], tl.float32)
        for start in range(0, num_parts, BLOCK):
            i = start + tl.arange(0, BLOCK)
            acc += tl.load(part_ptr + i, mask=i < num_parts, other=0.0)
        tl.store(loss_ptr, tl.sum(acc, axis=0) * inv_n)

    @triton.jit
    def _charbonnier_bwd_kernel(
        pred_ptr,
        gt_ptr,
        gout_ptr,
        grad_ptr,
        n_elem,
        inv255,
        eps2,
        inv_n,
        BLOCK: tl.constexpr,
        U8: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elem
        p = tl.load(pred_ptr + offs, mask=m, other=0.0)
        d = p - _load_target(gt_ptr, offs, m, inv255, U8)
        s = tl.sqrt_rn(d * d + eps2)
        g = tl.load(gout_ptr) * inv_n
        q = tl.div_rn(g, 2.0 * s)
        a = q * d
        tl.store(grad_ptr + offs, a + a, mask=m)

    def _inv_f32(n: int) -> float:
        return float(np.float32(1.0) / np.float32(n))

    class _CharbonnierU8(torch.autograd.Function):
        @staticmethod
        def forward(ctx, pred: torch.Tensor, gt: torch.Tensor, eps2: float) -> torch.Tensor:
            n = pred.numel()
            u8 = gt.dtype == torch.uint8
            parts = torch.empty(triton.cdiv(n, _FWD_BLOCK), device=pred.device, dtype=torch.float32)
            loss = torch.empty((), device=pred.device, dtype=torch.float32)
            eps2_f = float(np.float32(eps2))
            _charbonnier_fwd_kernel[(parts.numel(),)](
                pred,
                gt,
                parts,
                n,
                _INV255,
                eps2_f,
                BLOCK=_FWD_BLOCK,
                U8=u8,
                num_warps=_FWD_WARPS,
                enable_fp_fusion=False,
            )
            _charbonnier_reduce_kernel[(1,)](
                parts, loss, parts.numel(), _inv_f32(n), BLOCK=_REDUCE_BLOCK, num_warps=4
            )
            ctx.save_for_backward(pred, gt)
            ctx.eps2 = eps2_f
            return loss

        @staticmethod
        def backward(ctx, gout: torch.Tensor):
            pred, gt = ctx.saved_tensors
            n = pred.numel()
            grad = torch.empty_like(pred)
            _charbonnier_bwd_kernel[(triton.cdiv(n, _BWD_BLOCK),)](
                pred,
                gt,
                gout.float().contiguous(),
                grad,
                n,
                _INV255,
                ctx.eps2,
                _inv_f32(n),
                BLOCK=_BWD_BLOCK,
                U8=gt.dtype == torch.uint8,
                num_warps=_BWD_WARPS,
                enable_fp_fusion=False,
            )
            return grad, None, None


def charbonnier(pred: torch.Tensor, target: torch.Tensor, eps2: float = EPS2) -> torch.Tensor:
    """``mean(sqrt((pred - target)^2 + eps2))`` in FP32 outside autocast (accepts uint8 or float target)."""
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    with torch.autocast(pred.device.type, enabled=False):
        tgt = target.float().div(255.0) if target.dtype == torch.uint8 else target.float()
        diff = pred.float() - tgt
        return torch.sqrt(diff * diff + eps2).mean()


def charbonnier_u8(pred: torch.Tensor, target: torch.Tensor, eps2: float = EPS2) -> torch.Tensor:
    """Fused Triton Charbonnier loss on CUDA (reads uint8 targets directly; falls back to PyTorch on CPU)."""
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    if (
        _HAS_TRITON
        and pred.is_cuda
        and pred.dtype == torch.float32
        and target.dtype in (torch.uint8, torch.float32)
        and pred.numel() > 0
    ):
        with torch.autocast(pred.device.type, enabled=False):
            return _CharbonnierU8.apply(pred.contiguous(), target.contiguous(), eps2)
    return charbonnier(pred, target, eps2)


def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error in FP32 outside autocast (accepts uint8 or float target)."""
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
    with torch.autocast(pred.device.type, enabled=False):
        tgt = target.float().div(255.0) if target.dtype == torch.uint8 else target.float()
        return (pred.float() - tgt).square().mean()


class LPIPSLoss:
    """Frozen IEEE-FP32 perceptual LPIPS loss (optional; requires ``lpips`` package).

    Sub-chunks large target batches so high-resolution video windows stay bounded in VRAM.
    """

    def __init__(self, net: str = "alex", device: str | torch.device = "cuda", *, chunk: int = 16):
        if net not in ("alex", "vgg"):
            raise ValueError(f"lpips_net must be 'alex' or 'vgg', got {net!r}")
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError(
                "Perceptual LPIPS loss requires `lpips` (install with `pip install 'obs-splat[eval]'`)"
            ) from exc
        self.net = net
        self.chunk = max(1, int(chunk))
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape != target.shape:
            raise ValueError(f"pred {tuple(pred.shape)} vs target {tuple(target.shape)}")
        with torch.autocast(pred.device.type, enabled=False):
            p = pred.float() * 2.0 - 1.0
            t = (
                target.float().div(127.5).sub(1.0)
                if target.dtype == torch.uint8
                else target.float() * 2.0 - 1.0
            )
            n = p.shape[0]
            if n <= self.chunk:
                return self.model(p, t).mean()
            acc = p.new_zeros(())
            for i in range(0, n, self.chunk):
                j = min(i + self.chunk, n)
                acc = acc + self.model(p[i:j], t[i:j]).sum()
            return acc / float(n)


def reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    charb_weight: float = 1.0,
    mse_weight: float = 10.0,
    lpips_loss: LPIPSLoss | None = None,
    lpips_weight: float = 0.0,
    use_triton: bool = True,
) -> torch.Tensor:
    """Weighted ``charb_weight * Charbonnier + mse_weight * MSE + lpips_weight * LPIPS`` in IEEE FP32."""
    with torch.autocast(pred.device.type, enabled=False):
        p = pred.float()
        total = p.new_zeros(())
        if charb_weight:
            c = charbonnier_u8(p, target) if use_triton else charbonnier(p, target)
            total = total + charb_weight * c
        if mse_weight:
            total = total + mse_weight * mse(p, target)
        if lpips_weight and lpips_loss is not None:
            total = total + lpips_weight * lpips_loss(p, target)
        return total
