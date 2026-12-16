from __future__ import annotations

import torch
from torch._library.custom_ops import CustomOpDef
from torch._subclasses.fake_tensor import FakeTensorMode

from obssplat.cpu import ops


def _entries():
    return {name: getattr(ops, name) for name in dir(ops) if hasattr(getattr(ops, name), "custom_op")}


def test_every_op_has_an_eager_entry():
    entries = _entries()
    assert "layer_norm_f32" in entries and "conv2d_bf16" in entries and "iart_frac_encoding" in entries
    for name, entry in entries.items():
        assert isinstance(entry.custom_op, CustomOpDef)
        assert entry.custom_op._opoverload is getattr(torch.ops.obssplat, name).default


def test_eager_entry_matches_registered_op():
    gen = torch.Generator().manual_seed(95)
    x, w, b = (
        torch.randn(9, 16, generator=gen),
        torch.randn(16, generator=gen),
        torch.randn(16, generator=gen),
    )
    with torch.no_grad():
        direct = ops.layer_norm_f32(x, w, b, 1e-5)
    assert torch.equal(direct, torch.ops.obssplat.layer_norm_f32(x, w, b, 1e-5))
    assert torch.equal(direct, ops.layer_norm_f32(x, w, b, 1e-5))  # grad mode: through the dispatcher


def test_eager_entry_traces_with_fake_tensors():
    with FakeTensorMode():
        x, w, b = torch.empty(9, 16), torch.empty(16), torch.empty(16)
        out = ops.layer_norm_f32(x, w, b, 1e-5)
    assert out.shape == (9, 16)


def test_eager_entry_compiles():
    def f(x, w, b):
        return ops.layer_norm_f32(x * 2, w, b, 1e-5) + 1

    gen = torch.Generator().manual_seed(96)
    x, w, b = (
        torch.randn(9, 16, generator=gen),
        torch.randn(16, generator=gen),
        torch.randn(16, generator=gen),
    )
    with torch.no_grad():
        compiled = torch.compile(f, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x, w, b), f(x, w, b))
