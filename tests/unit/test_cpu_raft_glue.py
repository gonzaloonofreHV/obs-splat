from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules, ops
from obssplat.models.flow import raft
from obssplat.runtime import cpu_conv


def _flow() -> raft.RAFTFlow:
    torch.manual_seed(72)
    flow = raft.RAFTFlow(iters=4).eval()
    cpu_conv.use_cpu_conv(flow)
    modules.use_bf16_convs(flow)
    modules.use_native_raft_gru(flow.raft)
    assert flow.raft.update_block.native_gru is not None
    return flow


def _concatenated_gru(self, h, motion, terms):
    """The recurrent block with concatenated inputs and out-of-place gates (the layers' plain composition)."""
    n = self.hidden
    for g, (zr_ctx, q_ctx) in zip(self.grus, terms, strict=True):
        zr = ops.conv2d_bf16(torch.cat([h, motion], 1), g["zr"], None, *g["k"], 2 * n, residual=zr_ctx)
        zr = torch.sigmoid(zr)
        z, r = zr[:, :n], zr[:, n:]
        q = ops.conv2d_bf16(torch.cat([r * h, motion], 1), g["q"], None, *g["k"], n, residual=q_ctx)
        h = (1 - z) * h + z * torch.tanh(q)
    return h


def test_update_loop_parts_match_concatenated_composition(monkeypatch):
    """Motion features as parts, ReLUs in the convolutions' stores, the batched 7 x 7 flow convolution and the
    in-place gates give exactly the flows of the plain composition of the same layers."""
    flow = _flow()
    frames = torch.rand(1, 3, 3, 20, 36, generator=torch.Generator().manual_seed(73))
    with torch.no_grad():
        parts = flow(frames)
        monkeypatch.setattr(modules.NativeSepConvGRU, "__call__", _concatenated_gru)
        monkeypatch.setattr(modules.NativeSepConvGRU, "motion_parts", staticmethod(lambda enc, f, c: None))
        monkeypatch.setattr(modules.NativeSepConvGRU, "flow_head", staticmethod(lambda head, h: head(h)))
        plain = flow(frames)
    assert torch.equal(parts.fwd, plain.fwd) and torch.equal(parts.bwd, plain.bwd)


@pytest.mark.parametrize("iters", [2])
def test_update_loop_parts_match_update_block(iters):
    """...and the flows of torchvision's update block (context concatenated into every convolution: the same
    function up to the summation order of the BF16 convolutions)."""
    flow = _flow()
    flow.iters = iters
    frames = torch.rand(1, 3, 3, 20, 36, generator=torch.Generator().manual_seed(74))
    with torch.no_grad():
        native = flow(frames)
        gru = flow.raft.update_block.native_gru
        flow.raft.update_block.native_gru = None
        reference = flow(frames)
        flow.raft.update_block.native_gru = gru
    torch.testing.assert_close(native.fwd, reference.fwd, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(native.bwd, reference.bwd, rtol=1e-2, atol=1e-2)
