# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

import obssplat.cpu.modules as cpu_modules
from obssplat.cpu import ext


@pytest.mark.skipif(not ext.x86_isa(), reason="needs AVX2 + FMA")
def test_x86_storage_pool():
    pool = cpu_modules.use_caching_allocator
    cap = 8 << 20
    try:
        pool(0)
        pool(cap)
        x = torch.full(((1 << 20) + 1000,), float("nan"))
        ptr = x.data_ptr()
        del x
        assert 0 < pool(cap)[0] <= cap
        y = torch.empty((1 << 20) + 2000)
        assert y.data_ptr() == ptr
        y.fill_(2)
        z = torch.full_like(y, 3)
        assert z.data_ptr() != y.data_ptr()
        assert torch.equal(y + z, torch.full_like(y, 5))
        del y, z
        assert 0 < pool(cap)[0] <= cap
        assert pool(0)[0] == 0
        assert torch.arange(10).sum().item() == 45
    finally:
        pool()
