"""Unit tests for weights downloading/verification, extra metadata, and example TOML recipes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import safetensors
import torch

from obssplat.cli import main as cli_main
from obssplat.finetune.config import load_config
from obssplat.models.config import OBSSPLAT
from obssplat.weights import download_weights, read_metadata, save_weights, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_save_weights_extra_metadata_and_download_verify(tmp_path: Path, capsys):
    src = tmp_path / "source.safetensors"
    save_weights(
        src,
        {"w": torch.ones(2, 2)},
        OBSSPLAT,
        version="0.1.0+ft100",
        extra_metadata={"finetuned_steps": "100", "format": "ignored"},
    )
    meta = read_metadata(src)
    assert meta["format"] == "obssplat"
    assert meta["format_version"] == "1"
    assert meta["finetuned_steps"] == "100"
    digest = sha256_file(src)

    dst = tmp_path / "cache" / "obssplat.safetensors"
    got = download_weights(dst, url=src.as_uri(), sha256=digest)
    assert got == dst and dst.is_file() and sha256_file(dst) == digest

    # Cache hit succeeds without re-downloading
    assert download_weights(dst, url="file:///nonexistent/should_not_read", sha256=digest) == dst

    # Bad SHA-256 must fail and leave no partial file
    bad_dst = tmp_path / "cache" / "bad.safetensors"
    with pytest.raises(ValueError, match="SHA-256"):
        download_weights(bad_dst, url=src.as_uri(), sha256="0" * 64)
    assert not bad_dst.exists()
    assert not bad_dst.with_name(bad_dst.name + ".part").exists()

    # Corrupt / non-safetensors file must be rejected
    junk = tmp_path / "junk.bin"
    junk.write_text("not a safetensors file")
    with pytest.raises((ValueError, OSError, safetensors.SafetensorError)):
        download_weights(tmp_path / "cache" / "junk.safetensors", url=junk.as_uri())

    # CLI `obssplat download`
    cli_dst = tmp_path / "cli_dl.safetensors"
    assert cli_main(["download", "--out", str(cli_dst), "--url", src.as_uri(), "--sha256", digest]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sha256"] == digest and Path(out["path"]) == cli_dst


def test_all_example_toml_configs_parse():
    examples = sorted((REPO_ROOT / "examples").glob("*.toml"))
    assert len(examples) >= 4
    for path in examples:
        cfg = load_config(path)
        assert cfg.steps >= 1 and cfg.batch >= 1 and cfg.lr > 0
