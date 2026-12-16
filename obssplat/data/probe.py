"""Media probing and dataset health inspection.

Inspects raw video files, frame directories, or prepared ObsSplat manifests and reports
resolutions, frame rates, HDR / VFR / rotation flags, and readiness for fine-tuning.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import cv2

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".mts"})
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67"})
_NUM_SPLIT = re.compile(r"(\d+)")


DEFAULT_SCALE_MIN_HR: dict[int, tuple[int, int]] = {
    2: (64, 32),
    4: (64, 32),
    6: (40, 32),
    8: (32, 24),
}


def required_min_hr(scales: tuple[int, ...], crop: int | None, margin: int | None) -> int:
    """Minimum HR spatial side (px) required across ``scales``."""
    need = 0
    for s in scales:
        dc, dm = DEFAULT_SCALE_MIN_HR.get(s, (64, 32))
        c = dc if crop is None else crop
        m = dm if margin is None else margin
        need = max(need, s * (c + 2 * m))
    return need


def natural_key(text: str) -> list[int | str]:
    """Sort key ordering embedded integers numerically without external dependencies."""
    return [int(part) if part.isdigit() else part.lower() for part in _NUM_SPLIT.split(text)]


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    display_width: int
    display_height: int
    rotation: int
    frames: int
    avg_fps: float
    r_fps: float
    is_vfr: bool
    duration_s: float
    codec: str
    pix_fmt: str
    color_transfer: str
    color_primaries: str
    color_space: str
    is_hdr: bool


@dataclass(frozen=True)
class FrameDirInfo:
    name: str
    path: str
    frames: int
    width: int
    height: int
    ext: str


@dataclass
class InspectionReport:
    path: str
    kind: str  # "manifest" | "videos" | "frame_dirs"
    num_items: int
    total_frames: int
    resolutions: dict[str, int] = field(default_factory=dict)
    hdr_count: int = 0
    vfr_count: int = 0
    rotated_count: int = 0
    fps_range: tuple[float, float] | None = None
    too_short: list[str] = field(default_factory=list)
    too_small: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recommendations: dict[str, object] = field(default_factory=dict)
    items: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            f"Path:        {self.path}",
            f"Kind:        {self.kind} ({self.num_items} items, {self.total_frames} frames)",
            f"Resolutions: {', '.join(f'{k} ({v})' for k, v in sorted(self.resolutions.items())) or 'none'}",
        ]
        if self.fps_range is not None:
            lo, hi = self.fps_range
            lines.append(f"FPS range:   {lo:.2f} .. {hi:.2f}")
        if self.kind == "videos":
            lines.append(
                f"Flags:       HDR={self.hdr_count}, VFR={self.vfr_count}, rotated={self.rotated_count}"
            )
        if self.too_short:
            lines.append(f"Too short:   {len(self.too_short)} ({', '.join(self.too_short[:5])})")
        if self.too_small:
            lines.append(f"Too small:   {len(self.too_small)} ({', '.join(self.too_small[:5])})")
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        if self.recommendations:
            lines.append("Recommendations:")
            for k, v in self.recommendations.items():
                lines.append(f"  - {k}: {v}")
        return "\n".join(lines)


def _parse_rate(value: str | None) -> float:
    if not value or value in ("0/0", "N/A"):
        return 0.0
    try:
        frac = Fraction(value)
        return float(frac) if frac > 0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def _extract_rotation(stream: dict) -> int:
    for sd in stream.get("side_data_list") or ():
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except (TypeError, ValueError):
                pass
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"]))) % 360
        except (TypeError, ValueError):
            pass
    return 0


def _count_frames_cv2(path: Path) -> tuple[int, int, int, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if count <= 0:
            count = 0
            while cap.grab():
                count += 1
        return count, w, h, fps
    finally:
        cap.release()


def _count_packets_ffprobe(path: Path) -> int:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    ).strip()
    return int(out.splitlines()[0]) if out else 0


def probe_video(path: str | Path) -> VideoInfo:
    """Probes video stream metadata via ``ffprobe`` (with OpenCV fallback when ffprobe is unavailable)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"video not found: {p}")
    if shutil.which("ffprobe") is None:
        frames, w, h, fps = _count_frames_cv2(p)
        duration = frames / fps if fps > 0 else 0.0
        return VideoInfo(
            path=str(p),
            width=w,
            height=h,
            display_width=w,
            display_height=h,
            rotation=0,
            frames=frames,
            avg_fps=round(fps, 4),
            r_fps=round(fps, 4),
            is_vfr=False,
            duration_s=round(duration, 4),
            codec="unknown",
            pix_fmt="unknown",
            color_transfer="unknown",
            color_primaries="unknown",
            color_space="unknown",
            is_hdr=False,
        )
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(p),
        ],
        text=True,
    )
    data = json.loads(raw)
    streams = data.get("streams") or []
    if not streams:
        raise OSError(f"no video stream found in {p}")
    st = streams[0]
    w, h = int(st["width"]), int(st["height"])
    rotation = _extract_rotation(st)
    swapped = rotation in (90, 270)
    dw, dh = (h, w) if swapped else (w, h)
    avg_fps = _parse_rate(st.get("avg_frame_rate"))
    r_fps = _parse_rate(st.get("r_frame_rate"))
    duration = float(st.get("duration") or data.get("format", {}).get("duration") or 0.0)
    nb_frames_raw = st.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        frames = int(nb_frames_raw)
    else:
        try:
            frames = _count_packets_ffprobe(p)
        except (subprocess.SubprocessError, ValueError):
            frames = _count_frames_cv2(p)[0]
    if frames <= 0 and duration > 0 and avg_fps > 0:
        frames = int(round(duration * avg_fps))
    if duration <= 0 and frames > 0 and avg_fps > 0:
        duration = frames / avg_fps
    is_vfr = False
    if avg_fps > 0 and r_fps > 0:
        ratio = abs(avg_fps - r_fps) / max(avg_fps, r_fps)
        is_vfr = ratio > 0.03
    transfer = str(st.get("color_transfer") or "unknown").lower()
    primaries = str(st.get("color_primaries") or "unknown").lower()
    space = str(st.get("color_space") or "unknown").lower()
    return VideoInfo(
        path=str(p),
        width=w,
        height=h,
        display_width=dw,
        display_height=dh,
        rotation=rotation,
        frames=frames,
        avg_fps=round(avg_fps, 4),
        r_fps=round(r_fps, 4),
        is_vfr=is_vfr,
        duration_s=round(duration, 4),
        codec=str(st.get("codec_name") or "unknown"),
        pix_fmt=str(st.get("pix_fmt") or "unknown"),
        color_transfer=transfer,
        color_primaries=primaries,
        color_space=space,
        is_hdr=transfer in HDR_TRANSFERS,
    )


def list_frame_files(directory: Path) -> list[Path]:
    """Returns naturally sorted image files directly inside ``directory``."""
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda p: natural_key(p.name))


def probe_frame_dir(directory: Path, root: Path | None = None) -> FrameDirInfo:
    files = list_frame_files(directory)
    if not files:
        raise ValueError(f"no image frames found in {directory}")
    img = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise OSError(f"cannot read image frame: {files[0]}")
    h, w = img.shape[:2]
    name = str(directory.relative_to(root)) if root is not None and directory != root else directory.name
    return FrameDirInfo(
        name=name,
        path=str(directory),
        frames=len(files),
        width=int(w),
        height=int(h),
        ext=files[0].suffix.lower().lstrip("."),
    )


def discover_media(path: str | Path) -> tuple[str, list[Path]]:
    """Detects whether ``path`` is a prepared manifest, video file(s), or frame directory(ies)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"path not found: {p}")
    if p.is_file():
        if p.name == "manifest.json" or p.suffix.lower() == ".json":
            return "manifest", [p]
        if p.suffix.lower() in VIDEO_EXTENSIONS:
            return "videos", [p]
        raise ValueError(f"unsupported input file: {p}")
    manifest = p / "manifest.json"
    if manifest.is_file():
        return "manifest", [manifest]
    direct_images = list_frame_files(p)
    if direct_images:
        return "frame_dirs", [p]
    videos = sorted(
        (f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda f: natural_key(str(f.relative_to(p))),
    )
    if videos:
        return "videos", videos
    frame_dirs = sorted(
        (d for d in p.rglob("*") if d.is_dir() and list_frame_files(d)),
        key=lambda d: natural_key(str(d.relative_to(p))),
    )
    if frame_dirs:
        return "frame_dirs", frame_dirs
    raise ValueError(f"no videos, frame directories, or manifest.json found under {p}")


def inspect_path(
    path: str | Path,
    *,
    scales: tuple[int, ...] = (4,),
    frames: int = 14,
    crop: int | None = None,
    margin: int | None = None,
    every: int = 1,
) -> InspectionReport:
    """Inspects raw media or a prepared dataset and reports fine-tuning readiness."""
    kind, entries = discover_media(path)
    min_frames = (frames - 1) * every + 1
    max_scale = max(scales)
    min_hr = required_min_hr(scales, crop, margin)

    resolutions: dict[str, int] = {}
    items: list[dict] = []
    too_short: list[str] = []
    too_small: list[str] = []
    warnings: list[str] = []
    fps_values: list[float] = []
    hdr_count = vfr_count = rotated_count = total_frames = 0

    if kind == "manifest":
        data = json.loads(entries[0].read_text())
        if data.get("format") != "obssplat_dataset":
            raise ValueError(f"{entries[0]} is not an ObsSplat dataset manifest")
        for split_name, segs in (data.get("splits") or {}).items():
            for seg in segs:
                w, h, n = int(seg["width"]), int(seg["height"]), int(seg["frames"])
                fps = float(seg.get("fps") or 0.0)
                total_frames += n
                key = f"{w}x{h}"
                resolutions[key] = resolutions.get(key, 0) + 1
                if fps > 0:
                    fps_values.append(fps)
                label = f"{split_name}/{seg['name']}"
                if n < min_frames:
                    too_short.append(label)
                if min(w, h) < min_hr:
                    too_small.append(label)
                items.append({"split": split_name, **seg})
    elif kind == "videos":
        for vpath in entries:
            info = probe_video(vpath)
            total_frames += info.frames
            key = f"{info.display_width}x{info.display_height}"
            resolutions[key] = resolutions.get(key, 0) + 1
            if info.avg_fps > 0:
                fps_values.append(info.avg_fps)
            hdr_count += int(info.is_hdr)
            vfr_count += int(info.is_vfr)
            rotated_count += int(info.rotation != 0)
            if info.frames < min_frames:
                too_short.append(vpath.name)
            if min(info.display_width, info.display_height) < min_hr:
                too_small.append(vpath.name)
            items.append(asdict(info))
    else:
        root = Path(path)
        for d in entries:
            info = probe_frame_dir(d, root=root)
            total_frames += info.frames
            key = f"{info.width}x{info.height}"
            resolutions[key] = resolutions.get(key, 0) + 1
            if info.frames < min_frames:
                too_short.append(info.name)
            if min(info.width, info.height) < min_hr:
                too_small.append(info.name)
            items.append(asdict(info))

    fps_range = (min(fps_values), max(fps_values)) if fps_values else None
    if hdr_count:
        warnings.append(
            f"{hdr_count} HDR video(s) detected (PQ/HLG): run `obssplat prepare` to tone-map to BT.709 SDR"
        )
    if vfr_count:
        warnings.append(
            f"{vfr_count} variable-frame-rate (VFR) video(s) detected: `obssplat prepare` decodes true frames "
            "with passthrough timing"
        )
    if rotated_count:
        warnings.append(
            f"{rotated_count} rotated video(s) detected: `obssplat prepare` normalizes display orientation"
        )
    if too_short:
        warnings.append(
            f"{len(too_short)} clip(s) have fewer than {min_frames} frames required for "
            f"frames={frames}, every={every}"
        )
    if too_small:
        warnings.append(
            f"{len(too_small)} clip(s) are smaller than {min_hr} px required for scales={list(scales)}"
        )

    all_min_side = [
        min(
            int(it.get("display_width", it.get("width", 0))),
            int(it.get("display_height", it.get("height", 0))),
        )
        for it in items
    ]
    min_side = min(all_min_side) if all_min_side else 0
    supported_scales = [s for s in (2, 4, 6, 8) if min_side >= required_min_hr((s,), crop, margin)]
    high_fps = fps_range is not None and fps_range[1] >= 90.0
    recommendations: dict[str, object] = {
        "needs_prepare": bool(kind == "videos" and (hdr_count or vfr_count or rotated_count)),
        "fps_mode": "hfr" if high_fps else "standard",
        "suggested_every": 4 if (fps_range and fps_range[1] >= 90.0) else 1,
        "supported_scales": supported_scales,
    }
    if min_side > 0 and min_side < min_hr:
        eff_margin = DEFAULT_SCALE_MIN_HR.get(max_scale, (64, 32))[1] if margin is None else margin
        max_crop = max(8, ((min_side // max_scale) - 2 * eff_margin) // 8 * 8)
        if not math.isnan(max_crop):
            recommendations["max_crop_at_margin"] = max_crop

    return InspectionReport(
        path=str(path),
        kind=kind,
        num_items=len(items),
        total_frames=total_frames,
        resolutions=resolutions,
        hdr_count=hdr_count,
        vfr_count=vfr_count,
        rotated_count=rotated_count,
        fps_range=fps_range,
        too_short=too_short,
        too_small=too_small,
        warnings=warnings,
        recommendations=recommendations,
        items=items,
    )
