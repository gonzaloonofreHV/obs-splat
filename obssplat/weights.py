"""ObsSplat weights files: a safetensors file whose metadata holds the model configuration.

Metadata keys (all strings, as safetensors requires):

- ``format``: ``"obssplat"``
- ``format_version``: ``"1"``
- ``model_config``: JSON object of ``ObsSplatConfig`` fields
- ``name``, ``version``: the model's name and release, for display

The tensors are the model's ``state_dict``, floating-point tensors in FP32.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from obssplat.models.config import ObsSplatConfig

FORMAT = "obssplat"
FORMAT_VERSION = "1"
WEIGHTS_ENV = "OBSSPLAT_WEIGHTS"
WEIGHTS_URL_ENV = "OBSSPLAT_WEIGHTS_URL"
CACHE_DIR_ENV = "OBSSPLAT_CACHE_DIR"
DEFAULT_HF_REPO = "latrixlabs/obs-splat"
DEFAULT_FILENAME = "obssplat.safetensors"
DEFAULT_SHA256 = "763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf"


def default_cache_dir() -> Path:
    custom = os.environ.get(CACHE_DIR_ENV)
    if custom:
        return Path(custom).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "obssplat"


def resolve_weights(path: str | os.PathLike | None) -> Path:
    """``path``, else ``$OBSSPLAT_WEIGHTS``, else the cached default download; the file must exist."""
    chosen = path if path is not None else os.environ.get(WEIGHTS_ENV)
    if chosen is None:
        cached = default_cache_dir() / DEFAULT_FILENAME
        if cached.is_file():
            return cached
        raise FileNotFoundError(
            f"no weights file given: pass a path, set {WEIGHTS_ENV}, or run `obssplat download`"
        )
    resolved = Path(chosen).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"weights file not found: {resolved}")
    return resolved


def read_metadata(path: str | os.PathLike) -> dict[str, str]:
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path} is not an ObsSplat weights file (format {meta.get('format')!r})")
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported format version {meta.get('format_version')!r}")
    return meta


def read_config(path: str | os.PathLike) -> ObsSplatConfig:
    return ObsSplatConfig.from_dict(json.loads(read_metadata(path)["model_config"]))


def read_state_dict(path: str | os.PathLike) -> dict[str, torch.Tensor]:
    read_metadata(path)
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            state[key] = f.get_tensor(key)
    return state


def save_weights(
    path: str | os.PathLike,
    state_dict: dict[str, torch.Tensor],
    config: ObsSplatConfig,
    *,
    name: str = "ObsSplat",
    version: str = "",
    extra_metadata: dict[str, str] | None = None,
) -> None:
    tensors = {
        k: (v.detach().float() if v.is_floating_point() else v.detach()).cpu().contiguous()
        for k, v in state_dict.items()
    }
    metadata = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "model_config": json.dumps(config.to_dict(), sort_keys=True),
        "name": name,
        "version": version,
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            if k not in ("format", "format_version", "model_config"):
                metadata[str(k)] = str(v)
    save_file(tensors, str(path), metadata=metadata)


def sha256_file(path: str | os.PathLike, chunk_bytes: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_weights(
    dest: str | os.PathLike | None = None,
    *,
    url: str | None = None,
    repo_id: str | None = None,
    filename: str = DEFAULT_FILENAME,
    revision: str = "main",
    sha256: str | None = None,
    verify_default: bool = True,
    force: bool = False,
) -> Path:
    """Downloads an ObsSplat v1 safetensors weights file atomically and validates its format.

    Resolution order: explicit ``url``, else ``$OBSSPLAT_WEIGHTS_URL``, else ``repo_id`` (defaults to
    ``latrixlabs/obs-splat``) via ``huggingface_hub`` if installed or HTTPS direct download.
    When downloading the default v0.1.0 weights without an explicit ``url`` or ``sha256``,
    ``DEFAULT_SHA256`` is verified unless ``verify_default=False``.
    """
    target = Path(dest).expanduser() if dest is not None else default_cache_dir() / filename
    resolved_url = url or os.environ.get(WEIGHTS_URL_ENV)
    expected_sha256 = sha256
    if (
        expected_sha256 is None
        and verify_default
        and resolved_url is None
        and (repo_id is None or repo_id == DEFAULT_HF_REPO)
        and filename == DEFAULT_FILENAME
        and revision == "main"
    ):
        expected_sha256 = DEFAULT_SHA256

    if target.is_file() and not force:
        if expected_sha256 is not None and sha256_file(target).lower() != expected_sha256.lower():
            raise ValueError(f"cached weights {target} failed SHA-256 check")
        read_metadata(target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    try:
        if resolved_url is None and repo_id is None:
            repo_id = DEFAULT_HF_REPO
        if resolved_url is None:
            assert repo_id is not None
            try:
                from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

                downloaded = Path(
                    hf_hub_download(
                        repo_id=repo_id, filename=filename, revision=revision, force_download=force
                    )
                )
                tmp.write_bytes(downloaded.read_bytes())
            except ImportError:
                resolved_url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
        if resolved_url is not None:
            with urllib.request.urlopen(resolved_url) as resp, open(tmp, "wb") as out:
                total_hdr = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
                total = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
                downloaded_bytes = 0
                show_progress = resolved_url.startswith(("http://", "https://")) and sys.stderr.isatty()
                while True:
                    chunk = resp.read(4 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded_bytes += len(chunk)
                    if show_progress:
                        mb = downloaded_bytes / (1024**2)
                        if total > 0:
                            tot_mb = total / (1024**2)
                            pct = min(100.0, 100.0 * downloaded_bytes / total)
                            print(
                                f"\r[download] {mb:5.1f} / {tot_mb:5.1f} MiB ({pct:5.1f}%)",
                                end="",
                                file=sys.stderr,
                                flush=True,
                            )
                        else:
                            print(f"\r[download] {mb:5.1f} MiB", end="", file=sys.stderr, flush=True)
                if show_progress:
                    print("", file=sys.stderr)
        if expected_sha256 is not None:
            got = sha256_file(tmp)
            if got.lower() != expected_sha256.lower():
                raise ValueError(
                    f"downloaded weights SHA-256 mismatch: expected {expected_sha256}, got {got}"
                )
        read_metadata(tmp)
        os.replace(tmp, target)
        return target
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
