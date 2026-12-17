"""Unit tests for Phase 3 (StudioEngine & ComfyUI nodes) and Phase 4 (release & governance artifacts)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]
import torch

from obssplat.lora import LoraConfig, inject_lora, lora_state_dict, save_lora
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.ui.engine import StudioEngine
from obssplat.weights import save_weights

ROOT = Path(__file__).resolve().parents[2]
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _tiny_weights_and_lora(tmp_path: Path) -> tuple[Path, Path]:
    torch.manual_seed(0)
    cfg = ObsSplatConfig(
        raft_iters=1,
        feat_ch=16,
        num_knots=4,
        vis_knots=4,
        motion_width=16,
        motion_depth=1,
        payload_ch=8,
        fusion_embed=16,
        decoder_width=32,
        decoder_blocks=1,
        scale_head="learned",
        exposure_cond="global",
        render_chunk=4,
    )
    model = ObsSplat(cfg)
    w_path = tmp_path / "tiny.safetensors"
    save_weights(w_path, model.state_dict(), cfg, version="0.1.0-test")

    lcfg = LoraConfig(enabled=True, rank=4, alpha=4.0, targets=("decoder",))
    inject_lora(model, lcfg)
    lo_path = tmp_path / "tiny.lora.safetensors"
    save_lora(lo_path, lora_state_dict(model), lcfg, cfg, version="0.1.0-test+lora")
    return w_path, lo_path


@pytest.mark.skipif(not HAS_FFMPEG, reason="needs ffmpeg and ffprobe")
def test_studio_engine_preview_upscale_cache_and_diagnostics(tmp_path: Path):
    w_path, lo_path = _tiny_weights_and_lora(tmp_path)
    in_vid = tmp_path / "sample.mp4"
    subprocess.check_call(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x32:rate=10:duration=0.4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(in_vid),
        ]
    )

    eng = StudioEngine(weights=w_path, device="cpu")
    m1 = eng.get_model()
    m2 = eng.get_model()
    assert m1 is m2  # cache hit
    m3 = eng.get_model(lora=lo_path, lora_scale=0.5)
    assert m3 is not m1  # cache invalidated on LoRA switch

    assert StudioEngine.parse_roi("4, 4, 20, 24") == (4, 4, 20, 24)
    assert StudioEngine.parse_roi("") is None
    with pytest.raises(ValueError, match="4 integers"):
        StudioEngine.parse_roi("1 2 3")

    bic, pred, meta = eng.preview_frame(in_vid, frame_index=1, scale=2, roi=(4, 4, 20, 24))
    assert bic.shape == (32, 40, 3) and pred.shape == (32, 40, 3)
    assert bic.dtype == np.uint8 and pred.dtype == np.uint8
    assert meta["output_size"] == [40, 32]

    out_path, rep = eng.upscale_file(
        in_vid, out_path=tmp_path / "ui_out.mp4", scale=2, time_scale=1, lora=lo_path
    )
    assert Path(out_path).is_file() and rep["output_size"] == [64, 64]

    diag = eng.diagnostics_text(lora=lo_path)
    assert "ObsSplat" in diag and "LoRA:" in diag


def test_comfyui_nodes_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    w_path, lo_path = _tiny_weights_and_lora(tmp_path)
    comfy_parent = str(ROOT / "integrations")
    if comfy_parent not in sys.path:
        sys.path.insert(0, comfy_parent)
    import comfyui.nodes as comfy_nodes
    from comfyui import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        ObsSplatLoader,
        ObsSplatStabilize,
        ObsSplatUpscale,
        ObsSplatUpscaleROI,
    )

    assert set(NODE_CLASS_MAPPINGS) == {
        "ObsSplatLoader",
        "ObsSplatStabilize",
        "ObsSplatUpscale",
        "ObsSplatUpscaleROI",
    }
    assert set(NODE_DISPLAY_NAME_MAPPINGS) == set(NODE_CLASS_MAPPINGS)

    # Verify progress bar + interrupt hook wiring with a mock comfy runtime
    progress_calls: list[tuple[int, int]] = []
    interrupt_checks: list[int] = []

    class _FakeProgress:
        def __init__(self, total: int):
            self.total = total

        def update_absolute(self, value: int, total: int | None = None):
            progress_calls.append((value, total or self.total))

    class _FakeUtils:
        ProgressBar = _FakeProgress

    class _FakeMM:
        @staticmethod
        def throw_exception_if_processing_interrupted():
            interrupt_checks.append(1)

    monkeypatch.setattr(comfy_nodes, "_comfy_utils", _FakeUtils)
    monkeypatch.setattr(comfy_nodes, "_comfy_mm", _FakeMM)

    (model,) = ObsSplatLoader().load(
        str(w_path), device="cpu", lora_path=str(lo_path), lora_scale=0.8, backend="pytorch"
    )
    imgs = torch.rand(3, 16, 16, 3, dtype=torch.float32)

    out_imgs, count = ObsSplatUpscale().run(model, imgs, scale=2, time_scale=2, scene_cut="off", tile=0)
    assert count == 5 and out_imgs.shape == (5, 32, 32, 3)
    assert out_imgs.dtype == torch.float32
    assert float(out_imgs.min()) >= 0.0 and float(out_imgs.max()) <= 1.0
    assert progress_calls and progress_calls[-1] == (5, 5)
    assert len(interrupt_checks) >= 1

    stab_imgs, zoom = ObsSplatStabilize().run(imgs, enabled=True, smoothing_radius=3)
    assert stab_imgs.shape == imgs.shape and zoom >= 1.0
    bypass_imgs, zoom_off = ObsSplatStabilize().run(imgs, enabled=False)
    assert bypass_imgs is imgs and zoom_off == 1.0

    roi_imgs, roi_count = ObsSplatUpscaleROI().run(
        model, imgs, scale=2, time_scale=1, y0=4, x0=4, y1=12, x1=16, tile=0
    )
    assert roi_count == 3 and roi_imgs.shape == (3, 16, 24, 3)


def test_comfyui_workflow_json_validity():
    import json

    comfy_parent = str(ROOT / "integrations")
    if comfy_parent not in sys.path:
        sys.path.insert(0, comfy_parent)
    from comfyui import NODE_CLASS_MAPPINGS

    wf_dir = ROOT / "integrations/comfyui/workflows"
    expected = {
        "obssplat_video_upscale_core.json",
        "obssplat_video_upscale_vhs.json",
        "obssplat_roi_zoom_vhs.json",
    }
    found = {p.name for p in wf_dir.glob("*.json")}
    assert expected.issubset(found)

    for name in sorted(expected):
        data = json.loads((wf_dir / name).read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in data["nodes"]}
        assert any(n["type"] in NODE_CLASS_MAPPINGS for n in nodes.values()), f"no ObsSplat node in {name}"
        for link in data["links"]:
            _, orig_id, _, tgt_id, _, _ = link
            assert orig_id in nodes and tgt_id in nodes, f"broken link {link} in {name}"
        for n in nodes.values():
            if n["type"] in NODE_CLASS_MAPPINGS:
                cls = NODE_CLASS_MAPPINGS[n["type"]]
                it = cls.INPUT_TYPES()
                widget_specs = [
                    spec
                    for section in ("required", "optional")
                    for _, spec in it.get(section, {}).items()
                    if spec[0] not in ("OBSSPLAT_MODEL", "IMAGE")
                ]
                assert len(n["widgets_values"]) == len(widget_specs), (
                    f"{name}: {n['type']} widget count mismatch"
                )


def test_public_release_artifacts_and_version_consistency():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    pkg_version = pyproject["project"]["version"]
    opt = pyproject["project"]["optional-dependencies"]
    assert {"dev", "eval", "hub", "logging", "ui", "all"}.issubset(opt.keys())

    # Required root release & governance files
    for rel in (
        "LICENSE",
        "README.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CITATION.cff",
        "MODEL_CARD.md",
        ".dockerignore",
        "docker/Dockerfile.cuda",
        "docker/Dockerfile.cpu",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
        "apps/gradio_app.py",
        "apps/requirements.txt",
        "benchmarks/render_readme_assets.py",
        ".github/workflows/docs.yml",
        "docs/package.json",
        "docs/package-lock.json",
        "docs/.vitepress/config.mts",
        "docs/.vitepress/sections.ts",
        "docs/source/index.md",
        "docs/source/quick-start-guide.md",
        "docs/_static/brand/banner-dark.svg",
        "docs/_static/brand/banner-light.svg",
        "docs/_static/readme/comparison-dark.svg",
        "docs/_static/readme/comparison-light.svg",
        "docs/_static/readme/button-documentation-dark.svg",
        "docs/_static/readme/button-documentation-light.svg",
        "docs/_static/readme/button-huggingface-dark.svg",
        "docs/_static/readme/button-huggingface-light.svg",
        "docs/_static/readme/button-quick-start-dark.svg",
        "docs/_static/readme/button-quick-start-light.svg",
        "docs/_static/readme/button-results-dark.svg",
        "docs/_static/readme/button-results-light.svg",
        "docs/_static/readme/button-changelog-dark.svg",
        "docs/_static/readme/button-changelog-light.svg",
        "integrations/comfyui/README.md",
        "integrations/comfyui/requirements.txt",
    ):
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, f"missing release artifact: {rel}"

    # All static SVGs must parse as valid XML
    import xml.etree.ElementTree as ET

    for svg in sorted((ROOT / "docs/_static").rglob("*.svg")):
        ET.parse(svg)

    # CITATION.cff version must match pyproject.toml
    cff = (ROOT / "CITATION.cff").read_text()
    assert f"version: {pkg_version}" in cff
    assert "license: Apache-2.0" in cff

    # CHANGELOG must include both Unreleased and current version
    cl = (ROOT / "CHANGELOG.md").read_text()
    assert "## [Unreleased]" in cl and f"## [{pkg_version}]" in cl

    # release.yml must pin GitHub actions by full 40-char commit SHA (no floating @v4 tags)
    rel_yml = (ROOT / ".github/workflows/release.yml").read_text()
    assert "actions/checkout@" in rel_yml and "actions/setup-python@" in rel_yml
    for line in rel_yml.splitlines():
        s = line.strip()
        if s.startswith("- uses:") or s.startswith("uses:"):
            ref = s.split("@", 1)[1].split()[0]
            assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref), f"unpinned action: {line}"


def test_gpu_backend_labels():
    from obssplat.diagnostics import _gpu_backend_label

    assert _gpu_backend_label(12, 0) == "blackwell_sm120"
    assert _gpu_backend_label(9, 0) == "hopper_sm90"
    assert _gpu_backend_label(8, 9) == "ada_sm89"
    assert _gpu_backend_label(8, 0) == "ampere_sm80"
    assert _gpu_backend_label(8, 6) == "ampere_sm86"
    assert _gpu_backend_label(7, 5) == "cuda_sm75"
