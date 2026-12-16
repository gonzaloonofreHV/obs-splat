"""Video, frame-directory, manifest, and paired clip readers for fine-tuning and evaluation."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from obssplat.data.prepare import MANIFEST_FORMAT, classify_fps
from obssplat.data.probe import discover_media, list_frame_files, natural_key, probe_frame_dir, probe_video


class ClipSource:
    """Common interface for reading HR (or LR) frame crops ``[N, h, w, 3]`` uint8 RGB."""

    shapes: dict[str, tuple[int, int, int]]
    fps_classes: dict[str, str]

    def read(self, name: str, indices: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
        raise NotImplementedError

    def read_full(self, name: str, max_frames: int | None = None) -> np.ndarray:
        t, h, w = self.shapes[name]
        n = t if max_frames is None else min(t, max_frames)
        return self.read(name, np.arange(n, dtype=np.int64), 0, 0, h, w)


class FrameDirSource(ClipSource):
    """Reads crops from ``<root>/<clip>/*.{png,jpg,...}`` directories."""

    def __init__(
        self,
        directories: list[Path],
        *,
        root: Path | None = None,
        names: list[str] | None = None,
        fps_classes: dict[str, str] | None = None,
    ):
        self.files: dict[str, list[Path]] = {}
        self.shapes = {}
        self.fps_classes = {}
        for idx, d in enumerate(directories):
            info = probe_frame_dir(d, root=root)
            name = info.name if names is None else names[idx]
            self.files[name] = list_frame_files(d)
            self.shapes[name] = (info.frames, info.height, info.width)
            self.fps_classes[name] = (fps_classes or {}).get(name, "lo")

    def read(self, name: str, indices: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
        out = np.empty((len(indices), h, w, 3), dtype=np.uint8)
        cache: dict[int, np.ndarray] = {}
        files = self.files[name]
        for k, i in enumerate(np.asarray(indices, dtype=np.int64).tolist()):
            if i not in cache:
                img = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
                if img is None:
                    raise OSError(f"cannot read image frame: {files[i]}")
                cache[i] = img[y : y + h, x : x + w, ::-1]
            out[k] = cache[i]
        return out


class VideoSource(ClipSource):
    """Reads crops directly from video files with sequential seek-and-step and a bounded LRU cache."""

    def __init__(self, videos: list[Path], *, root: Path | None = None, max_cache_bytes: int = 256 << 20):
        self.paths: dict[str, Path] = {}
        self.shapes = {}
        self.fps_classes = {}
        self._max_cache_bytes = max_cache_bytes
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        for p in videos:
            info = probe_video(p)
            name = str(p.relative_to(root)) if root is not None and p.is_relative_to(root) else p.name
            self.paths[name] = p
            self.shapes[name] = (info.frames, info.display_height, info.display_width)
            self.fps_classes[name] = classify_fps(info.avg_fps or 30.0)

    def _decode_all(self, path: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f"cannot open video: {path}")
        frames = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        if not frames:
            raise OSError(f"no frames decoded from {path}")
        return np.stack(frames)

    def _decode_span(self, path: Path, lo: int, hi: int) -> dict[int, np.ndarray]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f"cannot open video: {path}")
        decoded: dict[int, np.ndarray] = {}
        try:
            if lo > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(lo))
                pos = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                if pos > lo:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                    pos = 0
            else:
                pos = 0
            while pos <= hi:
                ok, frame = cap.read()
                if not ok:
                    break
                if pos >= lo:
                    decoded[pos] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pos += 1
        finally:
            cap.release()
        return decoded

    def read(self, name: str, indices: np.ndarray, y: int, x: int, h: int, w: int) -> np.ndarray:
        idx_list = np.asarray(indices, dtype=np.int64).tolist()
        t, vh, vw = self.shapes[name]
        est_bytes = t * vh * vw * 3
        if est_bytes <= self._max_cache_bytes // 2:
            arr = self._cache.get(name)
            if arr is None:
                arr = self._decode_all(self.paths[name])
                while self._cache and self._cache_bytes + arr.nbytes > self._max_cache_bytes:
                    _, old = self._cache.popitem(last=False)
                    self._cache_bytes -= old.nbytes
                self._cache[name] = arr
                self._cache_bytes += arr.nbytes
            else:
                self._cache.move_to_end(name)
            return np.ascontiguousarray(arr[idx_list, y : y + h, x : x + w])
        lo, hi = min(idx_list), max(idx_list)
        span = self._decode_span(self.paths[name], lo, hi)
        out = np.empty((len(idx_list), h, w, 3), dtype=np.uint8)
        for k, i in enumerate(idx_list):
            if i not in span:
                raise IndexError(f"frame {i} missing when decoding {self.paths[name]}")
            out[k] = span[i][y : y + h, x : x + w]
        return out


class PairedSource:
    """Synchronized LR + HR clip source from a paired manifest or two matching directories."""

    def __init__(self, lr: ClipSource, hr: ClipSource, *, scale: int | None = None, every: int | None = None):
        common = sorted(set(lr.shapes) & set(hr.shapes), key=natural_key)
        if not common:
            raise ValueError("no matching clip names between LR and HR sources")
        self.lr = lr
        self.hr = hr
        self.names = common
        self.lr_shapes = {n: lr.shapes[n] for n in common}
        self.hr_shapes = {n: hr.shapes[n] for n in common}
        inferred_scale = scale
        inferred_every = every
        for n in common:
            lt, lh, lw = self.lr_shapes[n]
            ht, hh, hw = self.hr_shapes[n]
            if hh % lh != 0 or hw % lw != 0 or hh // lh != hw // lw:
                raise ValueError(f"{n}: HR {hw}x{hh} is not an integer multiple of LR {lw}x{lh}")
            sc = hh // lh
            if inferred_scale is None:
                inferred_scale = sc
            elif sc != inferred_scale:
                raise ValueError(f"{n}: scale {sc} disagrees with {inferred_scale}")
            if ht == lt:
                ev = 1
            elif lt > 1 and (ht - 1) % (lt - 1) == 0:
                ev = (ht - 1) // (lt - 1)
            else:
                raise ValueError(f"{n}: HR frames ({ht}) do not align with LR frames ({lt})")
            if inferred_every is None:
                inferred_every = ev
            elif ev != inferred_every:
                raise ValueError(f"{n}: temporal step {ev} disagrees with {inferred_every}")
        assert inferred_scale is not None and inferred_every is not None
        self.scale = int(inferred_scale)
        self.every = int(inferred_every)


def open_clip_source(path: str | Path, *, split: str = "train") -> ClipSource:
    """Opens a prepared manifest split, a video file/directory, or frame directory(ies)."""
    p = Path(path)
    kind, entries = discover_media(p)
    if kind == "manifest":
        mpath = entries[0]
        data = json.loads(mpath.read_text())
        if data.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"{mpath} is not an ObsSplat dataset manifest")
        if data.get("mode") == "paired":
            raise ValueError(f"{mpath} is a paired manifest; open it with open_paired_source()")
        segs = (data.get("splits") or {}).get(split) or []
        if not segs:
            raise ValueError(f"manifest {mpath} has no segments in split {split!r}")
        root = mpath.parent
        dirs = [root / s["path"] for s in segs]
        names = [str(s["name"]) for s in segs]
        fps_classes = {str(s["name"]): str(s.get("fps_class", "lo")) for s in segs}
        return FrameDirSource(dirs, names=names, fps_classes=fps_classes)
    if kind == "videos":
        root = p if p.is_dir() else p.parent
        return VideoSource(entries, root=root)
    return FrameDirSource(entries, root=p if p.is_dir() else p.parent)


def open_paired_source(
    path_or_hr: str | Path,
    lr_path: str | Path | None = None,
    *,
    split: str = "train",
    scale: int | None = None,
    every: int | None = None,
) -> PairedSource:
    """Opens a paired dataset from a paired ``manifest.json`` or matching ``(lr_path, hr_path)``."""
    p = Path(path_or_hr)
    if lr_path is None:
        kind, entries = discover_media(p)
        if kind != "manifest":
            raise ValueError("paired source without lr_path requires a paired manifest.json")
        mpath = entries[0]
        data = json.loads(mpath.read_text())
        if data.get("mode") != "paired":
            raise ValueError(f"{mpath} is not a paired manifest (mode={data.get('mode')!r})")
        segs = (data.get("splits") or {}).get(split) or []
        if not segs:
            raise ValueError(f"manifest {mpath} has no paired segments in split {split!r}")
        root = mpath.parent
        names = [str(s["name"]) for s in segs]
        lr_src = FrameDirSource([root / s["lr_path"] for s in segs], names=names)
        hr_src = FrameDirSource([root / s["hr_path"] for s in segs], names=names)
        return PairedSource(
            lr_src,
            hr_src,
            scale=scale or int(data["scale"]),
            every=every or int(data["every"]),
        )
    lr_src = open_clip_source(lr_path, split=split)
    hr_src = open_clip_source(p, split=split)
    # Match by stem if videos have different extensions (e.g. .mp4 vs .mkv)
    if not (set(lr_src.shapes) & set(hr_src.shapes)):
        for src in (lr_src, hr_src):
            remapped = {Path(k).stem: k for k in src.shapes}
            if len(remapped) == len(src.shapes):
                src.shapes = {stem: src.shapes[old] for stem, old in remapped.items()}
                src.fps_classes = {stem: src.fps_classes[old] for stem, old in remapped.items()}
                if isinstance(src, FrameDirSource):
                    src.files = {stem: src.files[old] for stem, old in remapped.items()}
                elif isinstance(src, VideoSource):
                    src.paths = {stem: src.paths[old] for stem, old in remapped.items()}
    return PairedSource(lr_src, hr_src, scale=scale, every=every)


def is_paired_manifest(path: str | Path | None) -> bool:
    if path is None:
        return False
    p = Path(path)
    m = p if p.is_file() and p.suffix.lower() == ".json" else p / "manifest.json"
    if not m.is_file():
        return False
    try:
        data = json.loads(m.read_text())
        return data.get("format") == MANIFEST_FORMAT and data.get("mode") == "paired"
    except (OSError, json.JSONDecodeError):
        return False


def has_manifest_split(path: str | Path | None, split: str) -> bool:
    if path is None:
        return False
    p = Path(path)
    m = p if p.is_file() and p.suffix.lower() == ".json" else p / "manifest.json"
    if not m.is_file():
        return False
    try:
        data = json.loads(m.read_text())
        return data.get("format") == MANIFEST_FORMAT and bool((data.get("splits") or {}).get(split))
    except (OSError, json.JSONDecodeError):
        return False
