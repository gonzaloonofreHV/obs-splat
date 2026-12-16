"""Video & frame-sequence I/O: auto-HDR/rotation decoding, modern codecs, and audio preservation.

Standard upright SDR frames decode with OpenCV (BGR -> RGB, bit-compatible with evaluation).
HDR10/HLG or rotated videos decode via FFmpeg with Mobius BT.2020->BT.709 tone-mapping and
auto-rotation. Output supports H.264, H.265/HEVC, AV1, ProRes, NVENC hardware encoders, lossless
PNG frame sequences, and single-pass original audio muxing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from obssplat.data.probe import HDR_TRANSFERS, list_frame_files, probe_video

_MP4_COPY_AUDIO_CODECS = frozenset({"aac", "mp3", "ac3", "eac3", "alac", "flac"})

CODEC_PROFILES: dict[str, dict] = {
    "h264": {
        "encoder": "libx264",
        "default_preset": "fast",
        "default_pix_fmt": "yuv420p",
        "rate_flag": "-crf",
    },
    "hevc": {
        "encoder": "libx265",
        "default_preset": "fast",
        "default_pix_fmt": "yuv420p",
        "rate_flag": "-crf",
    },
    "h265": {
        "encoder": "libx265",
        "default_preset": "fast",
        "default_pix_fmt": "yuv420p",
        "rate_flag": "-crf",
    },
    "av1": {"encoder": "libsvtav1", "default_preset": "6", "default_pix_fmt": "yuv420p", "rate_flag": "-crf"},
    "prores": {
        "encoder": "prores_ks",
        "default_preset": None,
        "default_pix_fmt": "yuv422p10le",
        "rate_flag": None,
    },
    "h264_nvenc": {
        "encoder": "h264_nvenc",
        "default_preset": "p4",
        "default_pix_fmt": "yuv420p",
        "rate_flag": "-cq",
    },
    "hevc_nvenc": {
        "encoder": "hevc_nvenc",
        "default_preset": "p4",
        "default_pix_fmt": "yuv420p",
        "rate_flag": "-cq",
    },
    "av1_nvenc": {
        "encoder": "av1_nvenc",
        "default_preset": "p4",
        "default_pix_fmt": "yuv420p",
        "rate_flag": "-cq",
    },
}


@dataclass(frozen=True)
class StreamInfo:
    """Metadata needed to configure streaming decode, progress reporting, and audio muxing."""

    width: int
    height: int
    fps: Fraction
    frame_count: int | None
    has_audio: bool = False
    audio_codec: str | None = None
    is_hdr: bool = False
    color_transfer: str | None = None
    rotation: int = 0


def probe_stream_info(path: str | Path) -> StreamInfo:
    """Probes a video file or frame directory for resolution, FPS, frame count, HDR, rotation, and audio."""
    p = Path(path)
    if p.is_dir():
        files = list_frame_files(p)
        if not files:
            raise OSError(f"no image frames found in directory: {p}")
        sample = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
        if sample is None:
            raise OSError(f"cannot read first frame: {files[0]}")
        h, w = sample.shape[:2]
        return StreamInfo(width=w, height=h, fps=Fraction(30, 1), frame_count=len(files))

    _require("ffprobe")
    vinfo = probe_video(p)
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(p),
        ],
        text=True,
    )
    streams = json.loads(out).get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if vstream is None:
        raise OSError(f"no video stream found in {p}")
    raw_rate = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "0/1"
    fps = Fraction(raw_rate) if "/" in raw_rate and raw_rate.split("/")[1] != "0" else Fraction(0, 1)
    if fps <= 0:
        fps = Fraction(vinfo.fps).limit_denominator(10000)
    frame_count = vinfo.frames if vinfo.frames > 0 else None
    return StreamInfo(
        width=vinfo.width,
        height=vinfo.height,
        fps=fps,
        frame_count=frame_count,
        has_audio=astream is not None,
        audio_codec=astream.get("codec_name") if astream is not None else None,
        is_hdr=vinfo.is_hdr,
        color_transfer=vinfo.color_transfer,
        rotation=vinfo.rotation,
    )


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    """Yields RGB uint8 frames ``[H, W, 3]`` in decoding order via OpenCV (BGR -> RGB)."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"cannot open video: {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def iter_frames_ffmpeg(
    path: str | Path,
    width: int,
    height: int,
    *,
    color_transfer: str | None = None,
    max_frames: int | None = None,
) -> Iterator[np.ndarray]:
    """Streams RGB uint8 frames via FFmpeg pipe with auto-rotation and optional HDR10/HLG Mobius tone-map."""
    _require("ffmpeg")
    from obssplat.data.prepare import tone_chain

    vf = tone_chain(color_transfer)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = width * height * 3
    read_count = 0
    try:
        assert proc.stdout is not None
        while max_frames is None or read_count < max_frames:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            read_count += 1
            yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
    finally:
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
        if max_frames is not None and read_count >= max_frames and proc.poll() is None:
            proc.terminate()
            proc.wait()
        else:
            rc = proc.wait()
            if rc != 0 and read_count == 0:
                err = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
                raise RuntimeError(f"ffmpeg decode failed for {path}: {err.strip()}")
        if proc.stderr and not proc.stderr.closed:
            proc.stderr.close()


def iter_frame_dir(dir_path: str | Path, *, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yields RGB uint8 frames from a directory of PNG/JPG images in natural filename order."""
    files = list_frame_files(Path(dir_path))
    if not files:
        raise OSError(f"no image frames found in {dir_path}")
    if max_frames is not None:
        files = files[:max_frames]
    for fp in files:
        bgr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"failed reading frame {fp}")
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def iter_frames_auto(
    path: str | Path,
    *,
    max_frames: int | None = None,
    hdr_tonemap: str = "auto",
    stream_info: StreamInfo | None = None,
) -> Iterator[np.ndarray]:
    """Streams RGB uint8 frames from a video file or frame directory with automatic HDR/rotation handling.

    Upright SDR videos stay on fast OpenCV decoding; HDR10/HLG or rotated videos route through FFmpeg
    Mobius BT.709 tone-mapping and auto-rotation.
    """
    if hdr_tonemap not in ("auto", "on", "off"):
        raise ValueError(f"hdr_tonemap must be 'auto', 'on', or 'off', got {hdr_tonemap!r}")
    p = Path(path)
    if p.is_dir():
        yield from iter_frame_dir(p, max_frames=max_frames)
        return

    info = stream_info if stream_info is not None else probe_stream_info(p)
    need_ffmpeg = (hdr_tonemap == "on") or (hdr_tonemap == "auto" and (info.is_hdr or info.rotation != 0))
    if need_ffmpeg:
        tr = info.color_transfer if (hdr_tonemap != "off" and info.is_hdr) else None
        if hdr_tonemap == "on" and tr is None and (info.color_transfer or "").lower() in HDR_TRANSFERS:
            tr = info.color_transfer
        yield from iter_frames_ffmpeg(p, info.width, info.height, color_transfer=tr, max_frames=max_frames)
        return

    count = 0
    for fr in iter_frames(p):
        yield fr
        count += 1
        if max_frames is not None and count >= max_frames:
            break


def read_video(path: str | Path, max_frames: int | None = None) -> np.ndarray:
    """Decodes a video into one ``[T, H, W, 3]`` uint8 RGB array."""
    frames = []
    for frame in iter_frames(path):
        frames.append(frame)
        if max_frames is not None and len(frames) >= max_frames:
            break
    if not frames:
        raise OSError(f"no frames decoded: {path}")
    return np.stack(frames)


def frame_rate(path: str | Path) -> Fraction:
    """Average frame rate of the first video stream (``ffprobe``)."""
    _require("ffprobe")
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate", "-of", "json", str(path),
        ],
        text=True,
    )  # fmt: skip
    rate = json.loads(out)["streams"][0]["avg_frame_rate"]
    value = Fraction(rate)
    if value <= 0:
        raise ValueError(f"{path}: unknown frame rate {rate!r}")
    return value


class VideoWriter:
    """Writes RGB uint8 frames ``[H, W, 3]`` to MP4/MKV/MOV via FFmpeg with optional audio muxing."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: Fraction,
        crf: int = 14,
        *,
        codec: str = "h264",
        preset: str | None = None,
        pix_fmt: str | None = None,
        audio_source: str | Path | None = None,
        audio_codec: str | None = None,
        keep_audio: bool = False,
    ):
        _require("ffmpeg")
        if codec not in CODEC_PROFILES:
            raise ValueError(f"unsupported codec {codec!r}; expected one of {sorted(CODEC_PROFILES)}")
        prof = CODEC_PROFILES[codec]
        enc = prof["encoder"]
        chosen_pix = pix_fmt or prof["default_pix_fmt"]
        chosen_preset = preset if preset is not None else prof["default_preset"]

        self.path, self.size = Path(path), (height, width)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Ensure even dimensions for 4:2:0 subsampled pixel formats (e.g., odd ROI crops).
        vf_parts = []
        if "420" in chosen_pix and (width % 2 != 0 or height % 2 != 0):
            vf_parts.append(f"crop={width - (width % 2)}:{height - (height % 2)}:0:0")
        vf_parts.append(f"scale=out_color_matrix=bt709:out_range=tv,format={chosen_pix}")
        vf = ",".join(vf_parts)

        cmd = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]
        mux_audio = bool(keep_audio and audio_source is not None)
        if mux_audio:
            cmd.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0?"])

        cmd.extend(["-vf", vf, "-c:v", enc])
        if chosen_preset is not None:
            cmd.extend(["-preset", str(chosen_preset)])
        if codec == "prores":
            cmd.extend(["-profile:v", "3"])
        elif prof["rate_flag"] is not None:
            cmd.extend([prof["rate_flag"], str(crf)])
        if enc in ("libx265", "hevc_nvenc") and self.path.suffix.lower() in (".mp4", ".mov"):
            cmd.extend(["-tag:v", "hvc1"])
        cmd.extend(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])

        if mux_audio:
            is_mp4 = self.path.suffix.lower() in (".mp4", ".m4v", ".mov")
            can_copy = (not is_mp4) or (audio_codec in _MP4_COPY_AUDIO_CODECS)
            if can_copy:
                cmd.extend(["-c:a", "copy"])
            else:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
            cmd.append("-shortest")

        if self.path.suffix.lower() in (".mp4", ".m4v", ".mov"):
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(str(self.path))

        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (*self.size, 3) or frame.dtype != np.uint8:
            raise ValueError(
                f"expected a {self.size[1]}×{self.size[0]} RGB uint8 frame, got {frame.shape} {frame.dtype}"
            )
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frames += 1

    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            self._proc.stdin.close()
        rc = self._proc.wait()
        err = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
        if self._proc.stderr and not self._proc.stderr.closed:
            self._proc.stderr.close()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}: {err.strip()}")

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self._proc.kill()
            self._proc.wait()
            if self._proc.stderr and not self._proc.stderr.closed:
                self._proc.stderr.close()


class FrameDirWriter:
    """Writes RGB uint8 frames sequentially as ``000000.png`` (or ``.jpg``) in a target directory."""

    def __init__(self, out_dir: str | Path, *, ext: str = "png", jpeg_quality: int = 95):
        if ext not in ("png", "jpg"):
            raise ValueError(f"ext must be 'png' or 'jpg', got {ext!r}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ext = ext
        self.jpeg_quality = int(jpeg_quality)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(f"expected [H, W, 3] uint8 RGB frame, got {frame.shape} {frame.dtype}")
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        fp = self.out_dir / f"{self.frames:06d}.{self.ext}"
        params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality] if self.ext == "jpg" else []
        if not cv2.imwrite(str(fp), bgr, params):
            raise OSError(f"failed writing frame {fp}")
        self.frames += 1

    def close(self) -> None:
        pass

    def __enter__(self) -> FrameDirWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _require(tool: str) -> None:
    if shutil.which(tool) is None:
        raise RuntimeError(f"{tool} is required for video files; install FFmpeg")
