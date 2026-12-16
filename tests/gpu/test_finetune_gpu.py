"""GPU tests for ObsSplat fine-tuning: Triton backward parity, checkpointing, and CUDA training step."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import obssplat
from obssplat.finetune.config import DegradeConfig, FinetuneConfig
from obssplat.finetune.losses import charbonnier, charbonnier_u8
from obssplat.finetune.render import render_targets
from obssplat.finetune.trainer import Finetuner, configure_train_runtime
from obssplat.models import fusion
from obssplat.models.config import ObsSplatConfig
from obssplat.models.encoders.rvrt import layers
from obssplat.models.obssplat import ObsSplat
from obssplat.models.splat import ops as splat_ops
from obssplat.utils import precision
from obssplat.weights import save_weights

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV = torch.device("cuda")


def _small_gpu_cfg() -> ObsSplatConfig:
    return ObsSplatConfig(
        raft_iters=2,
        feat_ch=64,
        num_knots=16,
        vis_knots=4,
        motion_width=64,
        motion_depth=2,
        payload_ch=16,
        fusion_embed=64,
        decoder_width=64,
        decoder_blocks=2,
        scale_head="learned",
        exposure_cond="global",
    )


def test_charbonnier_u8_triton_matches_aten_bits():
    precision.use_ieee_fp32()
    g = torch.Generator(device=DEV).manual_seed(0)
    pred = torch.rand(4, 3, 64, 64, device=DEV, generator=g, dtype=torch.float32, requires_grad=True)
    gt_u8 = torch.randint(0, 256, (4, 3, 64, 64), device=DEV, generator=g, dtype=torch.uint8)

    l_ref = charbonnier(pred, gt_u8)
    l_tri = charbonnier_u8(pred, gt_u8)
    torch.testing.assert_close(l_tri, l_ref, rtol=1e-6, atol=1e-6)

    g_ref = torch.autograd.grad(l_ref, pred, retain_graph=True)[0]
    g_tri = torch.autograd.grad(l_tri, pred)[0]
    torch.testing.assert_close(g_tri, g_ref, rtol=0, atol=0)


def test_triton_train_backward_matches_reference_and_checkpointing():
    precision.use_ieee_fp32()
    torch.manual_seed(3)
    cfg = _small_gpu_cfg()
    m_ref = ObsSplat(cfg).to(DEV).train()
    m_tri = ObsSplat(cfg).to(DEV).train()
    m_tri.load_state_dict(m_ref.state_dict())
    m_chk = ObsSplat(cfg).to(DEV).train()
    m_chk.load_state_dict(m_ref.state_dict())

    for m in (m_ref, m_tri, m_chk):
        m.set_flow_trainable(False)

    g = torch.Generator(device=DEV).manual_seed(11)
    frames = torch.rand(1, 4, 3, 16, 16, device=DEV, generator=g, dtype=torch.float32)
    gt = torch.randint(0, 256, (1, 4, 3, 64, 64), device=DEV, generator=g, dtype=torch.uint8)
    interval = torch.tensor([[0, 1, 2, 2]], device=DEV, dtype=torch.int64)
    tau = torch.tensor([[0.0, 0.5, 0.25, 1.0]], device=DEV, dtype=torch.float32)
    exposure = torch.zeros(1, 4, 2, device=DEV, dtype=torch.float32)

    # 1. Reference PyTorch path
    layers.set_attention_impl("sdpa")
    splat_ops.set_impl("reference")
    fusion.set_tokens_impl("aten")
    with m_ref.autocast(DEV):
        out_ref = render_targets(m_ref, m_ref.encode(frames, exposure=exposure), interval, tau, scale=4)
    loss_ref = charbonnier(out_ref.flatten(0, 1), gt.flatten(0, 1))
    loss_ref.backward()

    # 2. Triton training runtime path (uncheckpointed)
    configure_train_runtime(m_tri, DEV, encoder_checkpoint=False)
    torch.cuda.reset_peak_memory_stats(DEV)
    with m_tri.autocast(DEV):
        out_tri = render_targets(m_tri, m_tri.encode(frames, exposure=exposure), interval, tau, scale=4)
    loss_tri = charbonnier_u8(out_tri.flatten(0, 1), gt.flatten(0, 1))
    loss_tri.backward()
    peak_unck = torch.cuda.max_memory_allocated(DEV)

    # 3. Triton training runtime with encoder + render activation checkpointing
    configure_train_runtime(m_chk, DEV, encoder_checkpoint=True)
    torch.cuda.reset_peak_memory_stats(DEV)
    with m_chk.autocast(DEV):
        out_chk = render_targets(
            m_chk,
            m_chk.encode(frames, exposure=exposure),
            interval,
            tau,
            scale=4,
            chunk=2,
            use_checkpoint=True,
        )
    loss_chk = charbonnier_u8(out_chk.flatten(0, 1), gt.flatten(0, 1))
    loss_chk.backward()
    peak_ck = torch.cuda.max_memory_allocated(DEV)

    torch.testing.assert_close(loss_tri, loss_ref, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(loss_chk, loss_tri, rtol=1e-5, atol=1e-5)
    assert peak_ck < peak_unck

    # Frozen RAFT must have no gradients; trainable params must have finite, matching gradients.
    for p in m_tri.flow.parameters():
        assert p.grad is None
    for (n1, p1), (_, p2), (_, p3) in zip(
        m_ref.named_parameters(), m_tri.named_parameters(), m_chk.named_parameters(), strict=True
    ):
        if p1.grad is None:
            continue
        assert p2.grad is not None and torch.isfinite(p2.grad).all(), f"non-finite grad in {n1}"
        assert p3.grad is not None and torch.isfinite(p3.grad).all(), f"non-finite chk grad in {n1}"
        torch.testing.assert_close(p3.grad, p2.grad, rtol=2e-3, atol=2e-3)


def test_finetuner_cuda_smoke_and_inference_roundtrip(tmp_path: Path):
    torch.manual_seed(0)
    cfg = _small_gpu_cfg()
    base_weights = tmp_path / "base.safetensors"
    save_weights(base_weights, ObsSplat(cfg).state_dict(), cfg, version="0.1.0")

    data_dir = tmp_path / "train"
    d = data_dir / "clip0"
    d.mkdir(parents=True)
    rng = np.random.default_rng(5)
    for t in range(8):
        img = rng.integers(10, 245, size=(128, 128, 3), dtype=np.uint8)
        cv2.imwrite(str(d / f"{t:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    ft_cfg = FinetuneConfig(
        weights=str(base_weights),
        out_dir=str(tmp_path / "out"),
        data=str(data_dir),
        scales=(4,),
        frames=4,
        every=(1,),
        crop=16,
        margin=8,
        degrade=DegradeConfig.from_preset("camera"),
        steps=2,
        batch=2,
        micro_batch=1,
        lr=3e-5,
        lr_min=1e-6,
        warmup=1,
        render_chunk=2,
        render_checkpoint=True,
        encoder_checkpoint=True,
        device="cuda",
        workers=0,
        log_every=1,
        val_every=0,
        save_every=2,
        validate_data=False,
    )
    res = Finetuner(ft_cfg, log=lambda _: None).run()
    assert res.status == "finished" and res.step == 2
    assert res.final_weights and Path(res.final_weights).is_file()

    model = obssplat.load_model(res.final_weights, device="cuda")
    inp = rng.integers(0, 256, size=(4, 16, 16, 3), dtype=np.uint8)
    out = np.concatenate(list(obssplat.upscale(model, inp, scale=4, time_scale=2)), axis=0)
    assert out.shape == (7, 64, 64, 3) and out.dtype == np.uint8
