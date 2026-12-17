"""FP32 precision policy: no TF32 anywhere.

The NGC container sets ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`` and cuDNN defaults to TF32, so
"float32" matmuls and convolutions silently run in TF32 (~3e-4 relative error) unless every
backend is switched to IEEE explicitly; the global ``torch.backends.fp32_precision`` does not
override the per-backend value set by the environment variable.

On PyTorch 2.9+, only the ``fp32_precision`` API is used (never mixing it with legacy
``allow_tf32`` flags, because torch raises when legacy flags are read after the new API is
used). On PyTorch <= 2.8, which predates ``fp32_precision``, the legacy ``allow_tf32`` flags
are cleared cleanly instead.
"""

from __future__ import annotations

import torch

_BACKENDS = {
    "global": lambda: torch.backends,
    "cuda.matmul": lambda: torch.backends.cuda.matmul,
    "cudnn.conv": lambda: torch.backends.cudnn.conv,
    "cudnn.rnn": lambda: torch.backends.cudnn.rnn,
}


def _has_fp32_precision_api() -> bool:
    return hasattr(torch.backends, "fp32_precision") and hasattr(torch.backends.cuda.matmul, "fp32_precision")


def use_ieee_fp32() -> None:
    """Disables TF32 for float32 matmul and cuDNN conv / RNN in this process."""
    if _has_fp32_precision_api():
        for get in _BACKENDS.values():
            backend = get()
            if hasattr(backend, "fp32_precision"):
                backend.fp32_precision = "ieee"
        return
    # PyTorch <= 2.8 fallback (no fp32_precision API; never mixed with it).
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def fp32_settings() -> dict[str, str]:
    if _has_fp32_precision_api():
        return {name: str(getattr(get(), "fp32_precision", "n/a")) for name, get in _BACKENDS.items()}
    return {
        "cuda.matmul.allow_tf32": str(getattr(torch.backends.cuda.matmul, "allow_tf32", "n/a")),
        "cudnn.allow_tf32": str(getattr(torch.backends.cudnn, "allow_tf32", "n/a")),
    }


def check_fp32(device: str | torch.device = "cuda", tol: float = 1e-5) -> dict[str, float]:
    """Measures float32 matmul and conv error against float64 on ``device``.

    Raises ``RuntimeError`` if either exceeds ``tol`` (TF32 gives ~1e-4, IEEE ~1e-6).
    """
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(256, 256, generator=gen).to(device)
    b = torch.randn(256, 256, generator=gen).to(device)
    x = torch.randn(1, 32, 32, 32, generator=gen).to(device)
    w = torch.randn(32, 32, 3, 3, generator=gen).to(device)

    def rel(out: torch.Tensor, ref: torch.Tensor) -> float:
        return float((out.double() - ref).abs().max() / ref.abs().max())

    errors = {
        "matmul": rel(a @ b, a.double() @ b.double()),
        "conv": rel(
            torch.nn.functional.conv2d(x, w, padding=1),
            torch.nn.functional.conv2d(x.double(), w.double(), padding=1),
        ),
    }
    bad = {k: v for k, v in errors.items() if v > tol}
    if bad:
        raise RuntimeError(
            f"float32 is not IEEE on {device} (TF32 active?): {bad}; settings {fp32_settings()}"
        )
    return errors
