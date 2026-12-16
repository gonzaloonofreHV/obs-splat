from __future__ import annotations

import pytest
import torch

from obssplat.cpu import modules
from obssplat.models.flow import raft
from obssplat.runtime import cpu_conv


def _flow(native: bool) -> raft.RAFTFlow:
    torch.manual_seed(51)
    flow = raft.RAFTFlow(iters=3).eval()
    if native:
        cpu_conv.use_cpu_conv(flow)
        modules.use_bf16_convs(flow)
        modules.use_native_raft_gru(flow.raft)
    return flow


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("shape", [(1, 4, 24, 40), (2, 3, 17, 30)])
def test_clip_flows_shared_encodings(native, shape):
    """Every frame encoded once (CPU inference) gives the flows of the per-pair encoding."""
    b, t, h, w = shape
    flow = _flow(native)
    frames = torch.rand(b, t, 3, h, w, generator=torch.Generator().manual_seed(52))
    with torch.no_grad():
        shared = flow(frames)
        first, second = frames[:, :-1].flatten(0, 1), frames[:, 1:].flatten(0, 1)
        pairs = flow.pair_flow(torch.cat([first, second]), torch.cat([second, first]))
    fwd, bwd = pairs.unflatten(0, (2, b, t - 1)).unbind(0)
    torch.testing.assert_close(shared.fwd, fwd, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(shared.bwd, bwd, rtol=1e-5, atol=1e-5)


def test_clip_flows_shared_chunks():
    """The pair chunks (``max_pairs``) see the encodings of their own pairs."""
    flow = _flow(False)
    frames = torch.rand(1, 5, 3, 16, 24, generator=torch.Generator().manual_seed(53))
    with torch.no_grad():
        whole = flow(frames)
        flow.max_pairs = 3
        chunked = flow(frames)
    torch.testing.assert_close(chunked.fwd, whole.fwd, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(chunked.bwd, whole.bwd, rtol=1e-5, atol=1e-5)
