"""GPU tests for native LoRA training, Triton backward, compile, and zero-overhead merged inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import obssplat
from obssplat.finetune.config import DegradeConfig, FinetuneConfig
from obssplat.finetune.losses import charbonnier_u8
from obssplat.finetune.render import render_targets
from obssplat.finetune.trainer import Finetuner, configure_train_runtime
from obssplat.lora import (
    LoraConfig,
    LoRAConv2d,
    LoRALinear,
    inject_lora,
    lora_state_dict,
    save_lora,
)
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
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


@pytest.mark.parametrize("targets", [("default",), ("all",)])
def test_lora_cuda_bf16_triton_backward_and_checkpointing(targets: tuple[str, ...]):
    precision.use_ieee_fp32()
    torch.manual_seed(7)
    cfg = _small_gpu_cfg()
    model = ObsSplat(cfg).to(DEV).train()
    lcfg = LoraConfig(enabled=True, rank=8, alpha=8.0, targets=targets)
    names = inject_lora(model, lcfg)
    assert names
    # Perturb lora_B slightly so both A and B receive non-zero gradients on step 1.
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, (LoRALinear, LoRAConv2d)):
                mod.lora_B.normal_(std=1e-3)
    configure_train_runtime(model, DEV, encoder_checkpoint=True)

    g = torch.Generator(device=DEV).manual_seed(13)
    frames = torch.rand(1, 4, 3, 16, 16, device=DEV, generator=g, dtype=torch.float32)
    gt = torch.randint(0, 256, (1, 4, 3, 64, 64), device=DEV, generator=g, dtype=torch.uint8)
    interval = torch.tensor([[0, 1, 2, 2]], device=DEV, dtype=torch.int64)
    tau = torch.tensor([[0.0, 0.5, 0.25, 1.0]], device=DEV, dtype=torch.float32)
    exposure = torch.zeros(1, 4, 2, device=DEV, dtype=torch.float32)

    with model.autocast(DEV):
        out = render_targets(
            model,
            model.encode(frames, exposure=exposure),
            interval,
            tau,
            scale=4,
            chunk=2,
            use_checkpoint=True,
        )
    loss = charbonnier_u8(out.flatten(0, 1), gt.flatten(0, 1))
    loss.backward()

    # Frozen base weights must receive no gradients; active LoRA weights must receive finite gradients.
    direct_weight_checked = set()
    for name, p in model.named_parameters():
        if name.endswith((".lora_A", ".lora_B")):
            if name.startswith("scale_head."):
                # scale_head is unused at native x4 scale
                continue
            assert p.grad is not None, f"missing gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"
            if any(k in name for k in ("fusion.embed.0", "decoder.head", "feat_extract.conv")):
                direct_weight_checked.add(name.rsplit(".", 1)[0])
        else:
            assert p.grad is None, f"frozen parameter got gradient: {name}"

    assert "fusion.embed.0" in direct_weight_checked
    assert "decoder.head" in direct_weight_checked
    if targets == ("all",):
        assert any("feat_extract.conv" in m for m in direct_weight_checked)


def test_lora_cuda_finetune_compile_and_zero_overhead_inference(tmp_path: Path):
    torch.manual_seed(0)
    cfg = _small_gpu_cfg()
    base_weights = tmp_path / "base.safetensors"
    save_weights(base_weights, ObsSplat(cfg).state_dict(), cfg, version="0.1.0")

    data_dir = tmp_path / "train"
    d = data_dir / "clip0"
    d.mkdir(parents=True)
    rng = np.random.default_rng(17)
    for t in range(8):
        img = rng.integers(10, 245, size=(128, 128, 3), dtype=np.uint8)
        cv2.imwrite(str(d / f"{t:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    ft_cfg = FinetuneConfig(
        weights=str(base_weights),
        out_dir=str(tmp_path / "lora_out"),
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
        lr=1e-4,
        lr_min=1e-5,
        warmup=1,
        ema_decay=0.5,
        lora=LoraConfig(enabled=True, rank=8, alpha=8.0, targets=("default",), save_merged=True),
        render_chunk=2,
        render_checkpoint=True,
        encoder_checkpoint=True,
        compile=True,
        device="cuda",
        workers=0,
        log_every=1,
        val_every=0,
        save_every=2,
        validate_data=False,
    )
    trainer = Finetuner(ft_cfg, log=lambda _: None)
    res = trainer.run()
    assert res.status == "finished" and res.step == 2
    assert res.final_weights and Path(res.final_weights).is_file()
    assert res.merged_weights and Path(res.merged_weights).is_file()

    # Zero-overhead CUDA inference: load_model(base, lora=...) must match load_model(merged) bit-for-bit.
    m_lora = obssplat.load_model(base_weights, device="cuda", lora=res.final_weights)
    m_merged = obssplat.load_model(res.merged_weights, device="cuda")
    m_base = obssplat.load_model(base_weights, device="cuda")
    assert not any(isinstance(mod, (LoRALinear, LoRAConv2d)) for mod in m_lora.modules())

    inp = rng.integers(0, 256, size=(4, 16, 16, 3), dtype=np.uint8)
    out_lora = np.concatenate(list(obssplat.upscale(m_lora, inp, scale=4, time_scale=2)), axis=0)
    out_merged = np.concatenate(list(obssplat.upscale(m_merged, inp, scale=4, time_scale=2)), axis=0)
    out_base = np.concatenate(list(obssplat.upscale(m_base, inp, scale=4, time_scale=2)), axis=0)

    assert out_lora.shape == (7, 64, 64, 3) and out_lora.dtype == np.uint8
    np.testing.assert_array_equal(out_lora, out_merged)
    # Also verify unmerged EMA model matches merged inference closely under BF16 autocast.
    ema = trainer.ema.model.eval()
    lr_t = torch.from_numpy(inp).to(DEV).permute(0, 3, 1, 2)
    with torch.no_grad():
        ema_f = torch.cat(list(ema.video(lr_t, 4, 2)), dim=0)
    ema_u8 = ema_f.clamp(0, 1).mul(255).add(0.5).floor().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    mse = float(np.mean((out_lora.astype(np.float64) - ema_u8.astype(np.float64)) ** 2))
    psnr = 99.0 if mse == 0.0 else 10.0 * np.log10(255.0**2 / mse)
    assert psnr > 50.0, f"merged vs unmerged EMA PSNR too low: {psnr:.2f} dB"

    # Non-zero adapter save sanity: verify an explicit non-zero LoRA actually changes GPU output vs base.
    save_lora(
        tmp_path / "nonzero.lora.safetensors",
        {
            k: (torch.full_like(v, 0.05) if k.endswith(".lora_B") else v)
            for k, v in lora_state_dict(trainer.ema.model).items()
        },
        ft_cfg.lora,
        cfg,
        version="test",
    )
    m_nz = obssplat.load_model(base_weights, device="cuda", lora=tmp_path / "nonzero.lora.safetensors")
    out_nz = np.concatenate(list(obssplat.upscale(m_nz, inp, scale=4, time_scale=2)), axis=0)
    assert not np.array_equal(out_nz, out_base)
