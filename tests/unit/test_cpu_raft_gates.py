from __future__ import annotations

import torch

from obssplat.cpu import modules, ops
from obssplat.models.flow import raft
from obssplat.runtime import cpu_conv


def test_gru_gates_match_reference():
    gen = torch.Generator().manual_seed(111)
    zr = (torch.randn(2, 9, 7, 64, generator=gen) * 4).permute(
        0, 3, 1, 2
    )  # channels-last, as the conv returns
    h = torch.randn(2, 32, 9, 7, generator=gen)
    z, rh = ops.gru_gates(zr, h)
    z_ref, rh_ref = ops.gru_gates_reference(zr, h)
    assert z.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(z, z_ref, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(rh, rh_ref, rtol=1e-6, atol=1e-6)


def test_gru_update_matches_reference():
    gen = torch.Generator().manual_seed(112)
    q = torch.randn(3, 48, 5, 6, generator=gen) * 3
    z = torch.rand(3, 48, 5, 6, generator=gen)
    h = torch.randn(3, 5, 6, 48, generator=gen).permute(0, 3, 1, 2)
    out = ops.gru_update(q, z, h)
    torch.testing.assert_close(out, ops.gru_update_reference(q, z, h), rtol=1e-6, atol=1e-6)


def test_native_gates_flows_match():
    """The same flows as the tensor-op gates up to the rounding of exp / tanh (amplified by the BF16 convolutions
    of the following iterations: the tolerance of test_cpu_raft_glue)."""
    torch.manual_seed(113)
    flow = raft.RAFTFlow(iters=3).eval()
    cpu_conv.use_cpu_conv(flow)
    modules.use_bf16_convs(flow)
    modules.use_native_raft_gru(flow.raft, native_gates=True)
    gru = flow.raft.update_block.native_gru
    assert gru.native_gates
    frames = torch.rand(1, 3, 3, 20, 36, generator=torch.Generator().manual_seed(114))
    with torch.no_grad():
        native = flow(frames)
        gru.native_gates = False
        reference = flow(frames)
    torch.testing.assert_close(native.fwd, reference.fwd, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(native.bwd, reference.bwd, rtol=1e-2, atol=1e-2)
