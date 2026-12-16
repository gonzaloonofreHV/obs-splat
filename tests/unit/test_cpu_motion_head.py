from __future__ import annotations

import torch

from obssplat.cpu import modules, ops
from obssplat.models.motion.trajectory_head import MotionHead, MotionInputs


def _inputs(n=2, c=16, h=9, w=14, seed=3):
    g = torch.Generator().manual_seed(seed)

    def r(ch):
        return torch.randn(n, ch, h, w, generator=g)

    return MotionInputs(r(c), r(c), r(2), r(2), r(2), r(1).abs(), r(1).abs())


def test_bf16_trunk_matches_its_op_by_op_composition():
    """The native trunk (inputs gathered by the first BF16 convolution, LeakyReLUs in the stores) equals the
    BF16 convolutions applied to the concatenated input with separate LeakyReLUs."""
    torch.manual_seed(0)
    head = MotionHead(feat_ch=16, width=32, depth=4).eval()
    with torch.no_grad():
        for conv in (head.coeff, head.vis):
            conv.weight.normal_(0, 0.1)
    modules.use_bf16_convs(head.trunk)
    inp = _inputs()
    with torch.no_grad():
        coeffs, vis, z = head(inp)
        flows = [f * head.flow_scale for f in (inp.flow, inp.flow_other, inp.flow_next)]
        stats = [torch.log1p(inp.err), torch.log1p(inp.var)]
        x = torch.cat([inp.feat, inp.aligned, *flows, *stats], 1)
        h = x
        for layer in head.trunk:  # BF16Conv2d.forward and nn.LeakyReLU, one by one
            h = layer(h)
        native = head._trunk_native([inp.feat, inp.aligned, *flows, *stats])
        assert torch.equal(native, h)
        ref = x
        for layer in head.trunk:
            if isinstance(layer, torch.nn.Conv2d):
                ref = ops.conv2d_bf16_reference(ref, layer.weight, layer.bias)
            else:
                ref = layer(ref)
        torch.testing.assert_close(native, ref, rtol=1e-4, atol=1e-4)
    assert coeffs.dtype == torch.float32 and coeffs.shape == (2, 2, 9, 14, head.num_knots)
    assert vis.shape == (2, 9, 14, head.vis_knots) and z.shape == (2, 9, 14)


def test_fp32_trunk_without_bf16_weights():
    head = MotionHead(feat_ch=16, width=32, depth=4).eval()
    inp = _inputs()
    with torch.no_grad():
        assert head._trunk_native([inp.feat]) is None
        head(inp)
