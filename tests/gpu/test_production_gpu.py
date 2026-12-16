"""GPU tests for Phase 1 & 2: CUDA streaming bit-exactness under CUDA graphs and FP32 LPIPS fine-tuning."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import obssplat
from obssplat.finetune.config import DegradeConfig, FinetuneConfig
from obssplat.finetune.losses import LPIPSLoss
from obssplat.finetune.trainer import Finetuner
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.runtime.streaming import upscale_stream
from obssplat.utils import precision
from obssplat.weights import save_weights

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
HAS_LPIPS = importlib.util.find_spec("lpips") is not None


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


def test_cuda_streaming_matches_full_upscale_bit_exact(tmp_path: Path):
    torch.manual_seed(0)
    cfg = _small_gpu_cfg()
    w_path = tmp_path / "gpu_base.safetensors"
    save_weights(w_path, ObsSplat(cfg).state_dict(), cfg, version="0.1.0-test")

    model = obssplat.load_model(w_path, device="cuda")
    model.encode_window = 6  # exercise multi-window streaming under EncodeGraphs
    rng = np.random.default_rng(42)
    clip = rng.integers(15, 240, size=(10, 16, 16, 3), dtype=np.uint8)

    ref = np.concatenate(list(obssplat.upscale(model, clip, scale=4, time_scale=2)), axis=0)
    streamed = np.concatenate(
        list(upscale_stream(model, iter(clip), scale=4, time_scale=2, scene_cut=False)), axis=0
    )
    np.testing.assert_array_equal(streamed, ref)

    # Also test tiled CUDA streaming parity
    clip_lg = rng.integers(15, 240, size=(8, 24, 24, 3), dtype=np.uint8)
    ref_t = np.concatenate(
        list(obssplat.upscale(model, clip_lg, scale=2, time_scale=1, tile=16, overlap=4, halo=4)), axis=0
    )
    str_t = np.concatenate(
        list(
            upscale_stream(
                model, iter(clip_lg), scale=2, time_scale=1, tile=16, overlap=4, halo=4, scene_cut=False
            )
        ),
        axis=0,
    )
    np.testing.assert_array_equal(str_t, ref_t)


@pytest.mark.skipif(not HAS_LPIPS, reason="lpips package not installed")
def test_cuda_lpips_loss_and_finetuner_smoke(tmp_path: Path):
    precision.use_ieee_fp32()
    torch.manual_seed(0)
    lp = LPIPSLoss("alex", device="cuda", chunk=2)
    pred = torch.rand(4, 3, 64, 64, device="cuda", requires_grad=True)
    gt_u8 = torch.randint(0, 256, (4, 3, 64, 64), device="cuda", dtype=torch.uint8)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        val = lp(pred, gt_u8)
    assert val.dtype == torch.float32 and torch.isfinite(val)
    val.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()

    cfg = _small_gpu_cfg()
    base_w = tmp_path / "base.safetensors"
    save_weights(base_w, ObsSplat(cfg).state_dict(), cfg, version="0.1.0-test")
    data_dir = tmp_path / "train"
    d = data_dir / "clip0"
    d.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for t in range(8):
        img = rng.integers(10, 245, size=(128, 128, 3), dtype=np.uint8)
        cv2.imwrite(str(d / f"{t:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    ft_cfg = FinetuneConfig(
        weights=str(base_w),
        out_dir=str(tmp_path / "out_lpips"),
        data=str(data_dir),
        scales=(4,),
        frames=4,
        every=(1,),
        crop=16,
        margin=8,
        degrade=DegradeConfig.from_preset("clean"),
        steps=2,
        batch=1,
        micro_batch=1,
        lr=3e-5,
        lr_min=1e-6,
        warmup=1,
        loss_lpips=0.05,
        lpips_net="alex",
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
