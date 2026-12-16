from __future__ import annotations

import torch

from obssplat.cpu import modules, ops


def test_caching_allocator_reuses_large_blocks():
    modules.use_caching_allocator()
    x = torch.empty((1 << 20) + 1000)  # 4 MiB + 4000 bytes: size class 4.5 MiB
    ptr = x.data_ptr()
    del x
    y = torch.empty((1 << 20) + 2000)  # the same size class: the freed block again
    assert y.data_ptr() == ptr
    y.fill_(3.0)
    assert bool((y == 3.0).all())
    small = torch.arange(1000, dtype=torch.float32)  # below 1 MiB: the plain allocator
    assert float(small.sum()) == 499500.0
    cached, blocks, cap = modules.use_caching_allocator()
    assert cap == modules.caching_allocator_cap() and blocks >= 1 and 0 <= cached <= cap


def test_caching_allocator_cap_zero_frees_blocks():
    try:
        assert modules.use_caching_allocator(0)[0] == 0
        x = torch.empty(1 << 21)
        del x
        assert modules.use_caching_allocator(0)[0] == 0  # nothing kept
    finally:
        modules.use_caching_allocator()


def test_reused_memory_does_not_change_results():
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(2, 64, 40, 56, generator=gen)
    w, b = torch.randn(64, 64, 3, 3, generator=gen) * 0.1, torch.randn(64, generator=gen)
    packed = ops.pack_conv_bf16(w)
    modules.use_caching_allocator()
    ref = ops.conv2d_bf16(x, packed, b, 3, 3, 64).clone()
    ref_aten = torch.nn.functional.conv2d(x, w, b, padding=1).clone()
    # leave freed blocks of NaN in every size class the computation can use
    for n in range(1 << 18, 1 << 23, 1 << 15):
        torch.full((n,), float("nan"))
    assert torch.equal(ops.conv2d_bf16(x, packed, b, 3, 3, 64), ref)
    assert torch.equal(torch.nn.functional.conv2d(x, w, b, padding=1), ref_aten)
