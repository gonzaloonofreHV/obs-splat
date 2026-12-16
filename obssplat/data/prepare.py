"""Dataset preparation pipeline for ObsSplat fine-tuning.

Transforms raw user videos or frame directories into a clean, leakage-free train/val/test dataset:

1. Color & orientation normalization: HDR10 (PQ) / HLG tone-mapped via FFmpeg ``zscale`` + Mobius to
   BT.709 full-range SDR; auto-rotation applied; VFR clips decoded with ``-fps_mode passthrough``.
2. Per-frame luma statistics (brightness, frame difference, Laplacian sharpness).
3. Optional duplicate-frame removal (recovers true FPS from 24/30-in-60 compilations) and shot-cut
   splitting with guard margins on both sides of every cut.
4. Quality filtering (drops dark or severely blurred segments).
5. Leakage-free train / val / test splitting (video-level when enough videos exist, or temporally
   guarded segment-level when splitting long recordings).
6. High-quality FP32 ``INTER_AREA`` resizing (aligned to a multiple of ``align``) and segment rendering
   (JPEG q95 4:4:4 or PNG for train; lossless PNG for val/test), plus optional contact sheets.
"""

from __future__ import annotations

import itertools
import json
import math
import multiprocessing
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from obssplat.data.probe import (
    HDR_TRANSFERS,
    VideoInfo,
    discover_media,
    list_frame_files,
    natural_key,
    probe_frame_dir,
    probe_video,
)

MANIFEST_FORMAT = "obssplat_dataset"
MANIFEST_VERSION = 1

STANDARD_FPS = (23.976, 24.0, 25.0, 29.97, 30.0, 47.952, 48.0, 50.0, 59.94, 60.0, 100.0, 120.0, 240.0)


@dataclass(frozen=True)
class PrepareConfig:
    input_path: Path
    out_dir: Path
    lr_input_path: Path | None = None
    mode: str = "hr"  # "hr" | "paired"
    max_height: int = 0  # 0 keeps native resolution
    align: int = 16
    scale: int | None = None  # paired mode: expected integer scale (None = infer)
    every: int | None = None  # paired mode: expected HR/LR temporal step (None = infer)
    format: str = "jpg"  # train frame format: "jpg" (q95 4:4:4) or "png"; val/test always PNG
    jpeg_quality: int = 95
    segment_seconds: float = 3.0
    stride_seconds: float = 10.0
    min_frames: int = 32
    eval_frames: int = 32
    deduplicate: bool = True
    dup_rel: float = 0.25
    dup_floor: float = 0.03
    rep_max: float = 0.35
    cut_detect: bool = True
    cut_min: float = 18.0
    cut_k: float = 6.0
    cut_margin: int = 3
    quality_filter: bool = True
    dark_threshold: float = 12.0
    dark_max_frac: float = 0.20
    sharp_min: float = 40.0
    val_fraction: float = 0.10
    test_fraction: float = 0.05
    split_by: str = "auto"  # "auto" | "video" | "segment"
    guard_seconds: float = 10.0
    contact_sheet: bool = False
    workers: int = 4
    seed: int = 1
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.mode not in ("hr", "paired"):
            raise ValueError(f"mode must be 'hr' or 'paired', got {self.mode!r}")
        if self.mode == "paired" and self.lr_input_path is None:
            raise ValueError("paired mode requires lr_input_path")
        if self.format not in ("jpg", "png"):
            raise ValueError(f"format must be 'jpg' or 'png', got {self.format!r}")
        if self.split_by not in ("auto", "video", "segment"):
            raise ValueError(f"split_by must be 'auto', 'video', or 'segment', got {self.split_by!r}")
        if self.align < 2 or self.align % 2 != 0:
            raise ValueError(f"align must be an even integer >= 2, got {self.align}")
        if self.min_frames < 2 or self.eval_frames < 2:
            raise ValueError("min_frames and eval_frames must be >= 2")
        if not (0.0 <= self.val_fraction < 1.0 and 0.0 <= self.test_fraction < 1.0):
            raise ValueError("val_fraction and test_fraction must lie in [0, 1)")
        if self.val_fraction + self.test_fraction >= 1.0:
            raise ValueError("val_fraction + test_fraction must be < 1.0")


def tone_chain(transfer: str | None) -> str:
    """FFmpeg filter chain converting HDR (PQ/HLG) or SDR to full-range BT.709 RGB."""
    tr = (transfer or "").lower()
    if tr in HDR_TRANSFERS:
        return (
            f"zscale=tin={tr}:min=bt2020nc:pin=bt2020:rin=tv:t=linear:npl=100,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=pc,format=rgb24"
        )
    return "format=rgb24"


def target_dimensions(height: int, width: int, max_height: int, align: int) -> tuple[int, int]:
    """Output (H, W) preserving aspect ratio when ``max_height > 0``, aligned down to multiples of ``align``."""
    if max_height > 0 and height > max_height:
        scale = max_height / height
        h = int(round(height * scale))
        w = int(round(width * scale))
    else:
        h, w = height, width
    h = max(align, (h // align) * align)
    w = max(align, (w // align) * align)
    return h, w


def resize_and_align(frame: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """High-quality FP32 ``INTER_AREA`` downscale (or center crop) to ``(out_h, out_w)`` uint8."""
    h, w = frame.shape[:2]
    if (h, w) == (out_h, out_w):
        return frame
    # If only alignment trimming is needed (within < 1 alignment block), center-crop without resampling.
    if (
        h >= out_h
        and w >= out_w
        and (h - out_h) < 32
        and (w - out_w) < 32
        and abs(h / w - out_h / out_w) < 0.05
    ):
        y0 = (h - out_h) // 2
        x0 = (w - out_w) // 2
        return np.ascontiguousarray(frame[y0 : y0 + out_h, x0 : x0 + out_w])
    # Compute aspect-preserving resize covering (out_h, out_w), then center-crop exact alignment.
    scale = max(out_h / h, out_w / w)
    rh = max(out_h, int(math.ceil(h * scale)))
    rw = max(out_w, int(math.ceil(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(frame.astype(np.float32), (rw, rh), interpolation=interp)
    y0 = (rh - out_h) // 2
    x0 = (rw - out_w) // 2
    cropped = resized[y0 : y0 + out_h, x0 : x0 + out_w]
    return np.floor(np.clip(cropped, 0.0, 255.0) + 0.5).astype(np.uint8)


def detect_duplicates(diff: np.ndarray, rel: float = 0.25, floor: float = 0.03) -> np.ndarray:
    """Boolean mask of repeated frames (e.g. 24/30 fps duplicated to 60 fps). Frame 0 is never a duplicate."""
    d = np.nan_to_num(np.asarray(diff, dtype=np.float64), nan=np.inf)
    out = np.zeros(len(d), dtype=bool)
    for i in range(1, len(d)):
        window = d[max(1, i - 7) : i + 8]
        finite = window[np.isfinite(window)]
        thresh = max(floor, rel * float(np.percentile(finite, 80))) if len(finite) else floor
        out[i] = d[i] < thresh
    return out


def detect_shots(unique_diff: np.ndarray, cut_min: float = 18.0, cut_k: float = 6.0) -> list[tuple[int, int]]:
    """Splits unique-frame indices into shot intervals ``[a, b)`` at luma-difference spikes."""
    n = len(unique_diff)
    if n == 0:
        return []
    starts = [0]
    for j in range(1, n):
        nb = np.concatenate([unique_diff[max(1, j - 6) : j], unique_diff[j + 1 : j + 7]])
        med = float(np.median(nb)) if len(nb) else 0.0
        if unique_diff[j] > max(cut_min, cut_k * med):
            starts.append(j)
    return list(itertools.pairwise([*starts, n]))


def classify_fps(eff_fps: float) -> str:
    """Categorizes effective frame rate: ``hfr`` (>=90), ``hi`` (45..89), ``lo`` (<45)."""
    if eff_fps >= 90.0:
        return "hfr"
    if eff_fps >= 45.0:
        return "hi"
    return "lo"


def _is_standard_fps(eff_fps: float, tol: float = 2.0) -> bool:
    if eff_fps <= 0:
        return True
    return min(abs(eff_fps - f) for f in STANDARD_FPS) <= tol or eff_fps >= 90.0


def _analyze_video_ffmpeg(info: VideoInfo) -> dict[str, np.ndarray]:
    cv2.setNumThreads(1)
    aw = min(960, info.display_width)
    ah = max(2, int(round(info.display_height * (aw / max(1, info.display_width)))) // 2 * 2)
    aw = max(2, aw // 2 * 2)
    vf_parts = [f"scale={aw}:{ah}:flags=bilinear"]
    if info.is_hdr:
        vf_parts.append(tone_chain(info.color_transfer))
    vf_parts.append("format=gray")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        info.path,
        "-vf",
        ",".join(vf_parts),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    nbytes = aw * ah
    bright, diff, sharp = [], [], []
    prev: np.ndarray | None = None
    while True:
        buf = proc.stdout.read(nbytes)
        if len(buf) < nbytes:
            break
        gray = np.frombuffer(buf, dtype=np.uint8).reshape(ah, aw)
        gf = gray.astype(np.float32)
        bright.append(float(gf.mean()))
        diff.append(math.nan if prev is None else float(np.abs(gf - prev).mean()))
        sharp.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        prev = gf
    stderr = proc.stderr.read().decode(errors="replace") if proc.stderr is not None else ""
    if proc.wait() != 0:
        raise OSError(f"ffmpeg analysis failed for {info.path}: {stderr[-400:]}")
    return {
        "bright": np.asarray(bright, dtype=np.float32),
        "diff": np.asarray(diff, dtype=np.float32),
        "sharp": np.asarray(sharp, dtype=np.float32),
    }


def _analyze_frames_cv2(path: Path, is_video: bool) -> dict[str, np.ndarray]:
    cv2.setNumThreads(1)
    bright, diff, sharp = [], [], []
    prev: np.ndarray | None = None

    def process(bgr: np.ndarray) -> None:
        nonlocal prev
        h, w = bgr.shape[:2]
        if w > 960:
            nh = max(2, int(round(h * 960 / w)))
            bgr = cv2.resize(bgr, (960, nh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gf = gray.astype(np.float32)
        bright.append(float(gf.mean()))
        diff.append(math.nan if prev is None else float(np.abs(gf - prev).mean()))
        sharp.append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        prev = gf

    if is_video:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f"cannot open video: {path}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                process(frame)
        finally:
            cap.release()
    else:
        for img_path in list_frame_files(path):
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"cannot read image: {img_path}")
            process(frame)
    return {
        "bright": np.asarray(bright, dtype=np.float32),
        "diff": np.asarray(diff, dtype=np.float32),
        "sharp": np.asarray(sharp, dtype=np.float32),
    }


def analyze_clip(item: dict) -> dict[str, np.ndarray]:
    if item["kind"] == "video" and shutil.which("ffmpeg") is not None:
        return _analyze_video_ffmpeg(item["info"])
    return _analyze_frames_cv2(Path(item["path"]), is_video=item["kind"] == "video")


def _extract_shots(
    stats: dict[str, np.ndarray], fps: float, cfg: PrepareConfig, dropped: dict[str, int]
) -> list[dict]:
    n = len(stats["bright"])
    if n == 0:
        return []
    if cfg.deduplicate and n >= 4:
        dup = detect_duplicates(stats["diff"], cfg.dup_rel, cfg.dup_floor)
        # Never strip all frames on static footage: if >85% flagged duplicate, keep original frames.
        if float(dup.mean()) > 0.85:
            dup = np.zeros(n, dtype=bool)
    else:
        dup = np.zeros(n, dtype=bool)
    uniq = np.flatnonzero(~dup)
    if len(uniq) < cfg.min_frames:
        # Fall back to raw indices if deduplication left too few frames on a short clip.
        uniq = np.arange(n, dtype=np.int64)
        dup = np.zeros(n, dtype=bool)

    udiff = np.nan_to_num(stats["diff"][uniq], nan=0.0)
    raw_shots = detect_shots(udiff, cfg.cut_min, cfg.cut_k) if cfg.cut_detect else [(0, len(uniq))]
    shots = []
    for a, b in raw_shots:
        margin = cfg.cut_margin if (cfg.cut_detect and len(raw_shots) > 1) else 0
        lo = a + (margin if a > 0 else 0)
        hi = b - (margin if b < len(uniq) else 0)
        idx = uniq[lo:hi]
        if len(idx) < 2:
            continue
        if fps > 0 and idx[-1] > idx[0]:
            eff_fps = float((len(idx) - 1) / ((idx[-1] - idx[0]) / fps))
        else:
            eff_fps = fps if fps > 0 else 30.0
        # Reject blended frame-rate conversions where "duplicates" differ heavily from copies.
        if cfg.deduplicate and dup.any():
            span = np.arange(idx[0] + 1, idx[-1] + 1)
            rep = stats["diff"][span][dup[span]]
            real = stats["diff"][span][~dup[span]]
            if (
                len(rep)
                and len(real)
                and float(np.median(rep)) > cfg.rep_max * max(float(np.median(real)), 1e-6)
                and not _is_standard_fps(eff_fps)
            ):
                dropped["blended_fps"] = dropped.get("blended_fps", 0) + 1
                continue
        shots.append({"idx": idx, "eff_fps": eff_fps, "fps_class": classify_fps(eff_fps)})
    return shots


def _quality_reason(stats: dict[str, np.ndarray], idx: np.ndarray, cfg: PrepareConfig) -> str | None:
    if not cfg.quality_filter:
        return None
    if float(np.mean(stats["bright"][idx] < cfg.dark_threshold)) > cfg.dark_max_frac:
        return "dark"
    if float(np.median(stats["sharp"][idx])) < cfg.sharp_min:
        return "blurry"
    return None


def _sample_shot_segments(
    shots: list[dict],
    stats: dict[str, np.ndarray],
    cfg: PrepareConfig,
    dropped: dict[str, int],
    *,
    seg_frames_override: int | None = None,
    stride_override_s: float | None = None,
) -> list[dict]:
    segs: list[dict] = []
    for sh in shots:
        idx = sh["idx"]
        eff = sh["eff_fps"]
        target_len = (
            seg_frames_override
            if seg_frames_override is not None
            else max(cfg.min_frames, int(round(cfg.segment_seconds * eff)))
        )
        stride_s = cfg.stride_seconds if stride_override_s is None else stride_override_s
        stride = max(1, int(round(stride_s * eff)))
        if len(idx) < cfg.min_frames:
            dropped["too_short"] = dropped.get("too_short", 0) + 1
            continue
        for start in range(0, len(idx) - cfg.min_frames + 1, stride):
            part = idx[start : start + target_len]
            if len(part) < cfg.min_frames:
                continue
            reason = _quality_reason(stats, part, cfg)
            if reason is not None:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            segs.append({"idx": part, "eff_fps": eff, "fps_class": sh["fps_class"]})
    return segs


def _assign_video_splits(names: list[str], val_frac: float, test_frac: float, seed: int) -> dict[str, str]:
    n = len(names)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5917]))
    order = [names[i] for i in rng.permutation(n).tolist()]
    n_test = round(n * test_frac) if test_frac > 0 else 0
    n_val = round(n * val_frac) if val_frac > 0 else 0
    if val_frac > 0 and n_val == 0 and n >= 2:
        n_val = 1
    if test_frac > 0 and n_test == 0 and n >= 3:
        n_test = 1
    while n_val + n_test >= n and (n_val > 0 or n_test > 0):
        if n_test > 0:
            n_test -= 1
        else:
            n_val -= 1
    out: dict[str, str] = {}
    for i, name in enumerate(order):
        if i < n_test:
            out[name] = "test"
        elif i < n_test + n_val:
            out[name] = "val"
        else:
            out[name] = "train"
    return out


def _save_image(path: Path, rgb: np.ndarray, fmt: str, jpeg_quality: int) -> None:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if fmt == "jpg":
        params = [
            cv2.IMWRITE_JPEG_QUALITY,
            int(jpeg_quality),
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
        ]
        ok = cv2.imwrite(str(path), bgr, params)
    else:
        ok = cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"failed writing frame {path}")


def _render_job(job: dict) -> dict:
    cv2.setNumThreads(1)
    dst = Path(job["dst"])
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    wanted = [int(i) for i in job["idx"]]
    wanted_set = set(wanted)
    max_idx = max(wanted)
    out_h, out_w = int(job["out_h"]), int(job["out_w"])
    fmt = str(job["format"])
    jpeg_quality = int(job["jpeg_quality"])
    ext = "jpg" if fmt == "jpg" else "png"
    written = 0

    if job["kind"] == "frame_dir":
        files = list_frame_files(Path(job["src"]))
        for k, idx in enumerate(wanted):
            bgr = cv2.imread(str(files[idx]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"cannot read {files[idx]}")
            rgb = resize_and_align(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), out_h, out_w)
            _save_image(tmp / f"{k:06d}.{ext}", rgb, fmt, jpeg_quality)
            written += 1
    elif shutil.which("ffmpeg") is not None:
        in_w, in_h = int(job["in_w"]), int(job["in_h"])
        vf = tone_chain(job["transfer"])
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "2",
            "-i",
            str(job["src"]),
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        frame_bytes = in_w * in_h * 3
        frame_i = 0
        pos_map = {idx: k for k, idx in enumerate(wanted)}
        try:
            while frame_i <= max_idx:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                if frame_i in wanted_set:
                    rgb = np.frombuffer(buf, dtype=np.uint8).reshape(in_h, in_w, 3)
                    rgb = resize_and_align(rgb, out_h, out_w)
                    _save_image(tmp / f"{pos_map[frame_i]:06d}.{ext}", rgb, fmt, jpeg_quality)
                    written += 1
                frame_i += 1
        finally:
            proc.stdout.close()
            proc.terminate()
            proc.wait()
    else:
        cap = cv2.VideoCapture(str(job["src"]))
        if not cap.isOpened():
            raise OSError(f"cannot open video: {job['src']}")
        pos_map = {idx: k for k, idx in enumerate(wanted)}
        frame_i = 0
        try:
            while frame_i <= max_idx:
                ok, bgr = cap.read()
                if not ok:
                    break
                if frame_i in wanted_set:
                    rgb = resize_and_align(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), out_h, out_w)
                    _save_image(tmp / f"{pos_map[frame_i]:06d}.{ext}", rgb, fmt, jpeg_quality)
                    written += 1
                frame_i += 1
        finally:
            cap.release()

    if written != len(wanted):
        shutil.rmtree(tmp, ignore_errors=True)
        raise OSError(f"rendered {written}/{len(wanted)} frames for {job['name']} from {job['src']}")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    return {
        "name": job["name"],
        "path": job["rel_path"],
        "frames": written,
        "height": out_h,
        "width": out_w,
        "fps": round(float(job["eff_fps"]), 3),
        "fps_class": job["fps_class"],
        "format": ext,
        "source_video": job["source_name"],
    }


def render_contact_sheet(manifest: dict, out_dir: Path, max_tiles: int = 24) -> list[Path]:
    """Writes visual summary sheets (``preview_<split>.png``) for human spot-checking."""
    sheets: list[Path] = []
    cols, tw, th = 4, 320, 180
    for split_name, segs in manifest["splits"].items():
        if not segs:
            continue
        chosen = segs[:max_tiles]
        rows = math.ceil(len(chosen) / cols)
        canvas = np.full((rows * (th + 24), cols * tw, 3), 24, dtype=np.uint8)
        for idx, seg in enumerate(chosen):
            r, c = divmod(idx, cols)
            seg_dir = out_dir / (seg["hr_path"] if "hr_path" in seg else seg["path"])
            files = list_frame_files(seg_dir)
            if not files:
                continue
            mid = cv2.imread(str(files[len(files) // 2]), cv2.IMREAD_COLOR)
            if mid is None:
                continue
            thumb = cv2.resize(mid, (tw, th), interpolation=cv2.INTER_AREA)
            y0, x0 = r * (th + 24), c * tw
            canvas[y0 : y0 + th, x0 : x0 + tw] = thumb
            label = f"{seg['name'][:26]} ({seg['width']}x{seg['height']} {seg['frames']}f)"
            cv2.putText(
                canvas, label, (x0 + 6, y0 + th + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1
            )
        out_path = out_dir / f"preview_{split_name}.png"
        cv2.imwrite(str(out_path), canvas)
        sheets.append(out_path)
    return sheets


def _prepare_paired(cfg: PrepareConfig) -> dict:
    assert cfg.lr_input_path is not None
    lr_kind, lr_entries = discover_media(cfg.lr_input_path)
    hr_kind, hr_entries = discover_media(cfg.input_path)
    if lr_kind == "manifest" or hr_kind == "manifest":
        raise ValueError("paired preparation expects raw video files or frame directories, not manifests")

    def index_map(entries: list[Path], root: Path) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for p in entries:
            key = p.stem if p.is_file() else (str(p.relative_to(root)) if p != root else p.name)
            out[key] = p
        return out

    lr_map = index_map(lr_entries, cfg.lr_input_path)
    hr_map = index_map(hr_entries, cfg.input_path)
    common = sorted(set(lr_map) & set(hr_map), key=natural_key)
    if not common:
        raise ValueError(f"no matching clip names between {cfg.lr_input_path} and {cfg.input_path}")

    splits_map = _assign_video_splits(common, cfg.val_fraction, cfg.test_fraction, cfg.seed)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    jobs: list[dict] = []
    inferred_scale = cfg.scale
    inferred_every = cfg.every

    for name in common:
        lp, hp = lr_map[name], hr_map[name]
        if lp.is_dir():
            li = probe_frame_dir(lp, root=cfg.lr_input_path)
            lw, lh, lt, l_fps, l_tr, l_kind = li.width, li.height, li.frames, 30.0, "bt709", "frame_dir"
        else:
            li = probe_video(lp)
            lw, lh, lt = li.display_width, li.display_height, li.frames
            l_fps, l_tr, l_kind = li.avg_fps or 30.0, li.color_transfer, "video"
        if hp.is_dir():
            hi = probe_frame_dir(hp, root=cfg.input_path)
            hw, hh, ht, h_fps, h_tr, h_kind = hi.width, hi.height, hi.frames, 30.0, "bt709", "frame_dir"
        else:
            hi = probe_video(hp)
            hw, hh, ht = hi.display_width, hi.display_height, hi.frames
            h_fps, h_tr, h_kind = hi.avg_fps or 30.0, hi.color_transfer, "video"

        if hw % lw != 0 or hh % lh != 0 or hw // lw != hh // lh:
            raise ValueError(f"{name}: HR {hw}x{hh} is not an integer spatial multiple of LR {lw}x{lh}")
        scale = hw // lw
        if inferred_scale is None:
            inferred_scale = scale
        elif scale != inferred_scale:
            raise ValueError(f"{name}: scale {scale} disagrees with expected scale {inferred_scale}")

        if ht == lt:
            every = 1
        elif lt > 1 and (ht - 1) % (lt - 1) == 0:
            every = (ht - 1) // (lt - 1)
        else:
            raise ValueError(f"{name}: HR frames ({ht}) do not align with LR frames ({lt})")
        if inferred_every is None:
            inferred_every = every
        elif every != inferred_every:
            raise ValueError(f"{name}: temporal step {every} disagrees with expected {inferred_every}")

        split = splits_map[name]
        fmt = "png" if split != "train" else cfg.format
        lr_align = max(2, cfg.align // scale) if cfg.align >= scale else 2
        lr_oh, lr_ow = target_dimensions(lh, lw, 0, lr_align)
        hr_oh, hr_ow = lr_oh * scale, lr_ow * scale
        safe_name = name.replace("/", "__")
        jobs.append(
            {
                "role": "lr",
                "split": split,
                "name": safe_name,
                "src": str(lp),
                "kind": l_kind,
                "transfer": l_tr,
                "in_w": lw,
                "in_h": lh,
                "out_w": lr_ow,
                "out_h": lr_oh,
                "idx": list(range(lt)),
                "format": fmt,
                "jpeg_quality": cfg.jpeg_quality,
                "dst": str(cfg.out_dir / split / "lr" / safe_name),
                "rel_path": f"{split}/lr/{safe_name}",
                "eff_fps": l_fps,
                "fps_class": classify_fps(l_fps),
                "source_name": name,
            }
        )
        jobs.append(
            {
                "role": "hr",
                "split": split,
                "name": safe_name,
                "src": str(hp),
                "kind": h_kind,
                "transfer": h_tr,
                "in_w": hw,
                "in_h": hh,
                "out_w": hr_ow,
                "out_h": hr_oh,
                "idx": list(range(ht)),
                "format": fmt,
                "jpeg_quality": cfg.jpeg_quality,
                "dst": str(cfg.out_dir / split / "hr" / safe_name),
                "rel_path": f"{split}/hr/{safe_name}",
                "eff_fps": h_fps,
                "fps_class": classify_fps(h_fps),
                "source_name": name,
            }
        )

    rendered = _run_render_jobs(jobs, cfg.workers)
    by_key: dict[tuple[str, str], dict] = {}
    for job, rec in zip(jobs, rendered, strict=True):
        entry = by_key.setdefault((job["split"], job["name"]), {"name": job["name"]})
        if job["role"] == "lr":
            entry["lr_path"] = rec["path"]
            entry["lr_frames"] = rec["frames"]
            entry["lr_height"] = rec["height"]
            entry["lr_width"] = rec["width"]
        else:
            entry["hr_path"] = rec["path"]
            entry["frames"] = rec["frames"]
            entry["height"] = rec["height"]
            entry["width"] = rec["width"]
            entry["fps"] = rec["fps"]
            entry["fps_class"] = rec["fps_class"]
            entry["format"] = rec["format"]
            entry["source_video"] = rec["source_video"]
    for (split, _), entry in sorted(by_key.items()):
        splits[split].append(entry)

    manifest = {
        "format": MANIFEST_FORMAT,
        "format_version": MANIFEST_VERSION,
        "mode": "paired",
        "scale": inferred_scale,
        "every": inferred_every,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "align": cfg.align,
        "stats": {
            "train_segments": len(splits["train"]),
            "val_segments": len(splits["val"]),
            "test_segments": len(splits["test"]),
            "dropped": {},
        },
        "splits": splits,
    }
    return manifest


def _run_render_jobs(jobs: list[dict], workers: int) -> list[dict]:
    if not jobs:
        return []
    if workers <= 1 or len(jobs) == 1:
        return [_render_job(j) for j in jobs]
    ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=ctx) as pool:
        return list(pool.map(_render_job, jobs))


def prepare_dataset(cfg: PrepareConfig, *, log=print) -> dict:
    """Prepares a clean ObsSplat fine-tuning dataset and writes ``manifest.json``."""
    t0 = time.perf_counter()
    if cfg.out_dir.exists() and any(cfg.out_dir.iterdir()):
        if not cfg.overwrite:
            raise FileExistsError(f"output directory is not empty: {cfg.out_dir} (pass overwrite=True)")
        shutil.rmtree(cfg.out_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    if cfg.mode == "paired":
        manifest = _prepare_paired(cfg)
    else:
        kind, entries = discover_media(cfg.input_path)
        if kind == "manifest":
            raise ValueError("input_path is already a prepared manifest.json")
        sources: list[dict] = []
        root = cfg.input_path if cfg.input_path.is_dir() else cfg.input_path.parent
        if kind == "videos":
            for p in entries:
                info = probe_video(p)
                rel = str(p.relative_to(root)) if p.is_relative_to(root) else p.name
                sources.append(
                    {
                        "name": rel,
                        "path": str(p),
                        "kind": "video",
                        "info": info,
                        "w": info.display_width,
                        "h": info.display_height,
                        "fps": info.avg_fps or 30.0,
                        "transfer": info.color_transfer,
                    }
                )
        else:
            for d in entries:
                info = probe_frame_dir(d, root=root)
                sources.append(
                    {
                        "name": info.name,
                        "path": str(d),
                        "kind": "frame_dir",
                        "info": info,
                        "w": info.width,
                        "h": info.height,
                        "fps": 30.0,
                        "transfer": "bt709",
                    }
                )

        dropped: dict[str, int] = {}
        split_mode = cfg.split_by
        if split_mode == "auto":
            split_mode = "video" if len(sources) >= 3 else "segment"

        video_splits = (
            _assign_video_splits([s["name"] for s in sources], cfg.val_fraction, cfg.test_fraction, cfg.seed)
            if split_mode == "video"
            else {}
        )

        jobs: list[dict] = []
        splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

        for src in sources:
            stats = analyze_clip(src)
            shots = _extract_shots(stats, src["fps"], cfg, dropped)
            out_h, out_w = target_dimensions(src["h"], src["w"], cfg.max_height, cfg.align)
            safe_base = Path(src["name"]).with_suffix("").as_posix().replace("/", "__")

            if split_mode == "video":
                split = video_splits[src["name"]]
                if split == "train":
                    segs = _sample_shot_segments(shots, stats, cfg, dropped)
                else:
                    segs = _sample_shot_segments(
                        shots,
                        stats,
                        cfg,
                        dropped,
                        seg_frames_override=cfg.eval_frames,
                        stride_override_s=max(cfg.eval_frames / max(src["fps"], 1.0), 1.0),
                    )
                    if len(segs) > 2:
                        # Spread evaluation windows evenly across the held-out video.
                        picks = [segs[len(segs) // 3], segs[(2 * len(segs)) // 3]]
                        segs = picks
                assigned = [(split, seg) for seg in segs]
            else:
                # Temporal guarded split inside each recording.
                all_segs = _sample_shot_segments(shots, stats, cfg, dropped)
                assigned = _guarded_segment_split(all_segs, src["fps"], cfg, dropped)

            for k, (split, seg) in enumerate(assigned):
                fmt = "png" if split != "train" else cfg.format
                seg_name = f"{safe_base}_s{k:03d}_f{int(seg['idx'][0]):05d}"
                jobs.append(
                    {
                        "split": split,
                        "name": seg_name,
                        "src": src["path"],
                        "kind": src["kind"],
                        "transfer": src["transfer"],
                        "in_w": src["w"],
                        "in_h": src["h"],
                        "out_w": out_w,
                        "out_h": out_h,
                        "idx": [int(i) for i in seg["idx"]],
                        "format": fmt,
                        "jpeg_quality": cfg.jpeg_quality,
                        "dst": str(cfg.out_dir / split / seg_name),
                        "rel_path": f"{split}/{seg_name}",
                        "eff_fps": seg["eff_fps"],
                        "fps_class": seg["fps_class"],
                        "source_name": src["name"],
                    }
                )

        if not jobs:
            raise RuntimeError(
                f"no valid segments selected from {cfg.input_path} (dropped={dropped}); "
                "try lowering --min-frames, disabling --no-quality-filter, or reducing --stride-seconds"
            )
        rendered = _run_render_jobs(jobs, cfg.workers)
        for job, rec in zip(jobs, rendered, strict=True):
            splits[job["split"]].append(rec)

        manifest = {
            "format": MANIFEST_FORMAT,
            "format_version": MANIFEST_VERSION,
            "mode": "hr",
            "split_by": split_mode,
            "guard_seconds": cfg.guard_seconds if split_mode == "segment" else 0.0,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "align": cfg.align,
            "stats": {
                "train_segments": len(splits["train"]),
                "val_segments": len(splits["val"]),
                "test_segments": len(splits["test"]),
                "dropped": dropped,
                "seconds": round(time.perf_counter() - t0, 3),
            },
            "config": {
                k: (str(v) if isinstance(v, Path) else v)
                for k, v in asdict(cfg).items()
                if k not in ("input_path", "lr_input_path", "out_dir")
            },
            "splits": splits,
        }

    (cfg.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if cfg.contact_sheet:
        render_contact_sheet(manifest, cfg.out_dir)
    if log is not None:
        st = manifest["stats"]
        log(
            f"prepared {cfg.out_dir}: train={st['train_segments']}, val={st['val_segments']}, "
            f"test={st['test_segments']} (dropped={st['dropped']})"
        )
    return manifest


def _guarded_segment_split(
    segs: list[dict], fps: float, cfg: PrepareConfig, dropped: dict[str, int]
) -> list[tuple[str, dict]]:
    """Splits segments from a single recording into train/val/test with a temporal guard margin."""
    n = len(segs)
    if n == 0:
        return []
    if n == 1 or (cfg.val_fraction == 0.0 and cfg.test_fraction == 0.0):
        return [("train", s) for s in segs]

    n_test = round(n * cfg.test_fraction) if cfg.test_fraction > 0 else 0
    n_val = round(n * cfg.val_fraction) if cfg.val_fraction > 0 else 0
    if cfg.val_fraction > 0 and n_val == 0 and n >= 2:
        n_val = 1
    if cfg.test_fraction > 0 and n_test == 0 and n >= 3:
        n_test = 1
    while n_val + n_test >= n and (n_val > 0 or n_test > 0):
        if n_test > 0:
            n_test -= 1
        else:
            n_val -= 1

    held_total = n_val + n_test
    held_pos = [min(n - 1, int((k + 0.5) * n / held_total)) for k in range(held_total)] if held_total else []
    held_pos = sorted(set(held_pos))
    test_k = {int((j + 0.5) * len(held_pos) / n_test) for j in range(n_test)} if n_test else set()
    held_map: dict[int, str] = {}
    for k, pos in enumerate(held_pos):
        held_map[pos] = "test" if k in test_k else "val"

    fps_safe = max(fps, 1.0)
    held_ranges: list[tuple[float, float]] = []
    out: list[tuple[str, dict]] = []
    for pos, kind in held_map.items():
        seg = segs[pos]
        t0, t1 = float(seg["idx"][0]) / fps_safe, float(seg["idx"][-1]) / fps_safe
        held_ranges.append((t0, t1))
        # Trim eval segments to eval_frames if longer.
        if len(seg["idx"]) > cfg.eval_frames:
            seg = {**seg, "idx": seg["idx"][: cfg.eval_frames]}
        out.append((kind, seg))

    train_candidates: list[dict] = []
    for i, seg in enumerate(segs):
        if i in held_map:
            continue
        t0, t1 = float(seg["idx"][0]) / fps_safe, float(seg["idx"][-1]) / fps_safe
        if any(t1 > a - cfg.guard_seconds and t0 < b + cfg.guard_seconds for a, b in held_ranges):
            dropped["guard_margin"] = dropped.get("guard_margin", 0) + 1
            continue
        train_candidates.append(seg)

    # If a short clip had all non-held segments inside the guard margin, keep non-overlapping ones as train.
    if not train_candidates and len(segs) > len(held_map):
        for i, seg in enumerate(segs):
            if i not in held_map:
                t0, t1 = float(seg["idx"][0]) / fps_safe, float(seg["idx"][-1]) / fps_safe
                if not any(t1 >= a and t0 <= b for a, b in held_ranges):
                    train_candidates.append(seg)
    for seg in train_candidates:
        out.append(("train", seg))
    return out
