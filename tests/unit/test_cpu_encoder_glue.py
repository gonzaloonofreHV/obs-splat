from __future__ import annotations

import torch

from obssplat.cpu import modules, ops
from obssplat.models.encoders.rvrt import layers
from obssplat.models.encoders.rvrt import model as rvrt_model
from obssplat.runtime import cpu_conv


def test_linear_bf16_cat_matches_concatenation():
    gen = torch.Generator().manual_seed(81)
    x1, x2 = torch.randn(77, 32, generator=gen), torch.randn(77, 8, generator=gen)
    w, b = torch.randn(24, 40, generator=gen) * 0.2, torch.randn(24, generator=gen)
    packed = ops.pack_linear_bf16(w)
    out = ops.linear_bf16_cat(x1, x2, packed, b, 24)
    assert torch.equal(out, ops.linear_bf16(torch.cat([x1, x2], -1), packed, b, 24))
    torch.testing.assert_close(out, ops.linear_bf16_cat_reference(x1, x2, w, b), rtol=1e-5, atol=1e-5)


def test_per_clip_backbone_inputs_match_batched(monkeypatch):
    """The per-clip input convolutions of the propagation (CPU) give the batched convolution's values."""
    torch.manual_seed(82)
    cfg = rvrt_model.RVRTConfig(dim=32, heads=2, gda_heads=4, gda_groups=4, align="iart", iart_heads=2)
    net = rvrt_model.RVRT(cfg).eval()
    for gda in net.deform_align.values():
        with torch.no_grad():
            gda.conv_offset[-1].weight.normal_(0, 1e-2)
    cpu_conv.use_cpu_conv(net)
    for stage in (net.feat_extract, *net.backbone.values(), net.reconstruction):
        modules.use_bf16_linears(stage.blocks)
        modules.use_bf16_conv_in(stage, cfg.dim)
    modules.use_bf16_linears(net.deform_align)
    modules.use_native_implicit_warp(net.deform_align)
    for gda in net.deform_align.values():
        modules.use_bf16_convs(gda.conv_offset)
    b, t, h, w = 1, 6, 16, 16
    gen = torch.Generator().manual_seed(83)
    lqs = torch.randn(b, t, h, w, 3, generator=gen)
    fb, ff = torch.randn(b, t - 1, h, w, 2, generator=gen), torch.randn(b, t - 1, h, w, 2, generator=gen)
    monkeypatch.setattr(rvrt_model, "_batched_inputs", True)
    monkeypatch.setattr(layers, "_attention_impl", "native")
    with torch.no_grad():
        per_clip = net(lqs, fb, ff)
        monkeypatch.setattr(rvrt_model, "_per_clip_inputs", False)
        batched = net(lqs, fb, ff)
    assert torch.equal(per_clip, batched)
