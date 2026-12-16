"""The C++ extension of the CPU kernels, compiled on first use.

Nothing is built at import: :func:`load` compiles the host-specific source with
``torch.utils.cpp_extension`` the first time a kernel runs (cached by PyTorch in
``$TORCH_EXTENSIONS_DIR``, keyed by the source). IEEE FP32: no fast-math flags.
"""

from __future__ import annotations

import functools
from pathlib import Path

# -ffp-contract=off: a·b + c rounds twice, as in the PyTorch references (fused multiply-adds only where the
# kernels use them explicitly)
CFLAGS = ["-O3", "-fopenmp", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=off"]
ARM_CFLAGS = ["-mcpu=neoverse-v2"]


@functools.lru_cache(maxsize=1)
def is_available() -> bool:
    """True when the native ARMv9/Grace SVE+BF16 CPU extension can be compiled on this host."""
    import platform

    if platform.machine() not in ("aarch64", "arm64"):
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return "sve" in cpuinfo and ("bf16" in cpuinfo or "svebf16" in cpuinfo)


@functools.lru_cache(maxsize=1)
def x86_isa() -> str | None:
    """Best supported x86 kernel tier, independent of the full Grace op set (is_available)."""
    import platform

    if platform.machine().lower() not in ("x86_64", "amd64"):
        return None
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    # Linux advertises OS-enabled ISA flags. Require support on every logical processor.
    flags = [set(line.split()) for line in lines if line.startswith("flags")]
    common = set.intersection(*flags) if flags else set()
    if not {"avx2", "fma"} <= common:
        return None
    if {"avx512f", "avx512bw", "avx512vl", "avx512dq"} <= common:
        return "avx512bf16" if "avx512_bf16" in common else "avx512"
    return "avx2"


@functools.lru_cache(maxsize=1)
def load():
    """The compiled extension module."""
    import platform

    isa = x86_isa()
    source_dir = Path(__file__).with_name("csrc")
    if isa:
        name = f"obssplat_cpu_x86_{isa}"
        source = source_dir / "obssplat_cpu_x86.cpp"
        flags = CFLAGS + ["-std=c++20", "-mavx2", "-mfma"]
        if isa.startswith("avx512"):
            flags += ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mprefer-vector-width=512"]
        if isa == "avx512bf16":
            flags += ["-mavx512bf16"]
    elif is_available():
        name = "obssplat_cpu"
        flags = CFLAGS + (ARM_CFLAGS if platform.machine() == "aarch64" else [])
        source = source_dir / "obssplat_cpu.cpp"
    else:
        raise RuntimeError(f"No supported native CPU kernels for {platform.machine()}")

    from torch.utils.cpp_extension import load as load_extension

    return load_extension(
        name=name,
        sources=[str(source)],
        extra_cflags=flags,
        extra_ldflags=["-fopenmp"],
        verbose=False,
    )
