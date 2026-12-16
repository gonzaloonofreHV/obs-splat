"""On-the-fly camera, motion-blur (exposure), bicubic, and video-codec degradation for fine-tuning.

Everything here is a pure function of its inputs and a ``numpy.random.Generator`` so training
batches remain 100% reproducible across workers and exact restarts.
"""

from __future__ import annotations

import functools
import math
import shutil
import subprocess
from dataclasses import dataclass, replace

import cv2
import numpy as np

from obssplat.finetune.config import DegradeConfig

# ------------------------------------------------------------------ MATLAB-compatible bicubic
_KERNEL_WIDTH = 4.0


def _cubic(x: np.ndarray) -> np.ndarray:
    absx = np.abs(x)
    absx2 = absx * absx
    absx3 = absx2 * absx
    return (1.5 * absx3 - 2.5 * absx2 + 1.0) * (absx <= 1.0) + (
        -0.5 * absx3 + 2.5 * absx2 - 4.0 * absx + 2.0
    ) * ((absx > 1.0) & (absx <= 2.0))


@functools.lru_cache(maxsize=256)
def _contributions(in_length: int, out_length: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
    if scale < 1.0:
        kernel_width = _KERNEL_WIDTH / scale

        def h(x: np.ndarray) -> np.ndarray:
            return scale * _cubic(scale * x)
    else:
        kernel_width = _KERNEL_WIDTH
        h = _cubic
    x = np.arange(1, out_length + 1)
    u = x / scale + 0.5 * (1.0 - 1.0 / scale)
    left = np.floor(u - kernel_width / 2.0)
    num_taps = math.ceil(kernel_width) + 2
    indices = (left[:, None] + np.arange(num_taps) - 1).astype(np.int32)
    weights = h(u[:, None] - indices - 1)
    weights = weights / weights.sum(axis=1, keepdims=True)
    mirror = np.concatenate((np.arange(in_length), np.arange(in_length - 1, -1, -1))).astype(np.int32)
    indices = mirror[np.mod(indices, mirror.size)]
    keep = np.any(weights, axis=0)
    return weights[:, keep].astype(np.float32), indices[:, keep].astype(np.int64)


def downsample_uint8(frame: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """MATLAB-compatible antialiased bicubic resize of ``[H, W, C]`` uint8, rounded after each axis."""
    if frame.dtype != np.uint8:
        raise TypeError(f"expected uint8 frame, got {frame.dtype}")
    in_hw = frame.shape[:2]
    scales = [out_hw[k] / in_hw[k] for k in range(2)]
    contrib = [_contributions(in_hw[k], out_hw[k], scales[k]) for k in range(2)]
    out = frame
    for dim in np.argsort(np.array(scales, dtype=np.float32)):
        weights, indices = contrib[int(dim)]
        values = np.take(out, indices, axis=int(dim)).astype(np.float32)
        if dim == 0:
            acc = np.sum(weights[:, :, None, None] * values, axis=1)
        else:
            acc = np.sum(weights[None, :, :, None] * values, axis=2)
        out = np.around(np.clip(acc, 0, 255)).astype(np.uint8)
    return out


# ------------------------------------------------------------------ sRGB ↔ linear exposure
def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


SRGB_TO_LINEAR = _srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)


def linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    """Linear light in [0, 1] → sRGB uint8 (round half up)."""
    lin = np.clip(lin, 0.0, 1.0)
    c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.floor(c * 255.0 + 0.5).astype(np.uint8)


def expose(frames: np.ndarray) -> np.ndarray:
    """Linear-light exposure average of ``[n, H, W, 3]`` uint8 frames → ``[H, W, 3]`` uint8."""
    if frames.dtype != np.uint8 or frames.ndim != 4:
        raise TypeError(f"expected uint8 [n, H, W, C], got {frames.dtype} {frames.shape}")
    if len(frames) == 1:
        return frames[0].copy()
    acc = SRGB_TO_LINEAR[frames[0]].copy()
    for f in frames[1:]:
        acc += SRGB_TO_LINEAR[f]
    return linear_to_srgb_u8(acc / len(frames))


def effective_n(index: int, n: int, num_frames: int) -> int:
    """Symmetric odd exposure length around ``index``, shrunk near clip boundaries."""
    if n < 1 or n % 2 == 0:
        raise ValueError(f"exposure length must be an odd integer >= 1, got {n}")
    if not 0 <= index < num_frames:
        raise IndexError(f"frame {index} out of bounds for length {num_frames}")
    half = min((n - 1) // 2, index, num_frames - 1 - index)
    return 2 * half + 1


# ------------------------------------------------------------------ Camera sensor & ISP simulation
TIERS = ("mild", "medium", "severe")
_K_RB = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4.0
_K_G = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4.0


@dataclass(frozen=True)
class CameraParams:
    wb: tuple[float, float]
    shot: float
    read: float
    row: float = 0.0
    adc_bits: int | None = None
    tnr: float = 0.0
    tnr_threshold: float = 0.03
    sharpen: float = 0.0
    sharpen_radius: float = 1.0
    gray: bool = False


def mosaic(rgb: np.ndarray) -> np.ndarray:
    """``[T, H, W, 3]`` → RGGB Bayer ``[T, H, W]``."""
    t, h, w, _ = rgb.shape
    if h % 2 or w % 2:
        raise ValueError(f"Bayer mosaic requires even dimensions, got {h}x{w}")
    out = np.empty((t, h, w), rgb.dtype)
    out[:, 0::2, 0::2] = rgb[:, 0::2, 0::2, 0]
    out[:, 0::2, 1::2] = rgb[:, 0::2, 1::2, 1]
    out[:, 1::2, 0::2] = rgb[:, 1::2, 0::2, 1]
    out[:, 1::2, 1::2] = rgb[:, 1::2, 1::2, 2]
    return out


def demosaic(bayer: np.ndarray) -> np.ndarray:
    """Normalized bilinear RGGB demosaic ``[T, H, W]`` → ``[T, H, W, 3]`` (exact on constant images)."""
    t, h, w = bayer.shape
    masks = np.zeros((3, h, w), np.float32)
    masks[0, 0::2, 0::2] = 1.0
    masks[1, 0::2, 1::2] = masks[1, 1::2, 0::2] = 1.0
    masks[2, 1::2, 1::2] = 1.0
    out = np.empty((t, h, w, 3), np.float32)
    for c, kernel in ((0, _K_RB), (1, _K_G), (2, _K_RB)):
        norm = cv2.filter2D(masks[c], -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        for i in range(t):
            out[i, ..., c] = (
                cv2.filter2D(bayer[i] * masks[c], -1, kernel, borderType=cv2.BORDER_REFLECT_101) / norm
            )
    return out


def sensor_noise(bayer: np.ndarray, p: CameraParams, rng: np.random.Generator) -> np.ndarray:
    """Heteroscedastic Poisson-Gaussian sensor noise, optional row banding and ADC quantization."""
    var = p.read + p.shot * np.clip(bayer, 0.0, None)
    out = bayer + rng.standard_normal(bayer.shape, dtype=np.float32) * np.sqrt(var).astype(np.float32)
    if p.row > 0:
        out = out + (rng.standard_normal(bayer.shape[:2], dtype=np.float32) * p.row)[..., None]
    out = np.clip(out, 0.0, 1.0)
    if p.adc_bits:
        q = float(2**p.adc_bits - 1)
        out = np.round(out * q) / q
    return out.astype(np.float32)


def temporal_nr(frames: np.ndarray, alpha: float, threshold: float) -> np.ndarray:
    """Motion-adaptive recursive 3DNR filter on ``[T, H, W, 3]`` float sRGB."""
    if alpha <= 0:
        return frames
    out = np.empty_like(frames)
    out[0] = frames[0]
    for i in range(1, len(frames)):
        diff = np.abs(frames[i] - out[i - 1]).mean(-1, keepdims=True)
        a = alpha * np.exp(-((diff / threshold) ** 2))
        out[i] = a * out[i - 1] + (1.0 - a) * frames[i]
    return out


def unsharp(frames: np.ndarray, amount: float, radius: float) -> np.ndarray:
    if amount <= 0:
        return frames
    blur = np.stack([cv2.GaussianBlur(f, (0, 0), radius, borderType=cv2.BORDER_REFLECT_101) for f in frames])
    return frames + amount * (frames - blur)


def simulate_camera(linear: np.ndarray, p: CameraParams, rng: np.random.Generator) -> np.ndarray:
    """Linear ``[T, H, W, 3]`` float in [0, 1] → simulated camera sRGB uint8 ``[T, H, W, 3]``."""
    if linear.ndim != 4 or linear.shape[-1] != 3:
        raise ValueError(f"expected [T, H, W, 3], got {linear.shape}")
    gains = np.array([p.wb[0], 1.0, p.wb[1]], np.float32)
    raw = mosaic(np.clip(linear, 0.0, 1.0).astype(np.float32) / gains)
    raw = sensor_noise(raw, p, rng)
    rgb = np.clip(demosaic(raw) * gains, 0.0, 1.0)
    if p.gray:
        y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        rgb = np.repeat(y[..., None], 3, axis=-1)
    srgb = linear_to_srgb_u8(rgb).astype(np.float32) / 255.0
    srgb = temporal_nr(srgb, p.tnr, p.tnr_threshold)
    srgb = unsharp(srgb, p.sharpen, p.sharpen_radius)
    return np.floor(np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _third(rng: np.random.Generator, lo: float, hi: float, tier: str, log: bool = False) -> float:
    k = TIERS.index(tier)
    a, b = (np.log(lo), np.log(hi)) if log else (lo, hi)
    v = rng.uniform(a + k * (b - a) / 3.0, a + (k + 1) * (b - a) / 3.0)
    return float(np.exp(v)) if log else float(v)


def sample_camera(rng: np.random.Generator, tier: str, exposure: float, night: bool = False) -> CameraParams:
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}, expected one of {TIERS}")
    full = _third(rng, 1e-4, 3e-3, tier, log=True)
    shot = float(np.clip(full / max(exposure, 1e-3), 1e-4, 2.4e-2))
    read = float(np.exp(rng.normal(2.18 * np.log(shot) + 1.2, 0.26)))
    severe = tier == "severe"
    return CameraParams(
        wb=(float(rng.uniform(1.9, 2.4)), float(rng.uniform(1.5, 1.9))),
        shot=shot,
        read=read,
        row=float(rng.uniform(0.0005, 0.003)) if severe and rng.random() < 0.3 else 0.0,
        adc_bits=int(rng.choice((10, 12))) if severe and rng.random() < 0.3 else None,
        tnr=float(rng.uniform(0.3, 0.8)) if rng.random() < 0.25 else 0.0,
        tnr_threshold=float(rng.uniform(0.02, 0.06)),
        sharpen=float(rng.uniform(0.3, 1.5)) if rng.random() < 0.6 else 0.0,
        sharpen_radius=float(rng.uniform(0.5, 1.5)),
        gray=bool(night and rng.random() < 0.5),
    )


# ------------------------------------------------------------------ Real FFmpeg codec round-trip
CODECS = {"h264": "libx264", "h265": "libx265", "av1": "libsvtav1"}
_CODEC_BASE_WEIGHTS = {"h264": 0.6, "h265": 0.3, "av1": 0.1}
_PRESETS = {
    "h264": ("slow", "medium", "fast", "faster", "superfast"),
    "h265": ("slow", "medium", "fast", "faster", "superfast"),
    "av1": ("6", "8", "10", "12", "12"),
}
_PRESET_P = (0.1, 0.5, 0.25, 0.12, 0.03)
_CRF_RANGE = {"h264": (18, 35), "h265": (22, 38), "av1": (31, 55)}


@dataclass(frozen=True)
class CodecParams:
    codec: str
    crf: int
    keyint: int
    bframes: int
    preset: str
    lead: int = 0


@functools.lru_cache(maxsize=1)
def available_codecs() -> tuple[str, ...]:
    """Returns which of (``h264``, ``h265``, ``av1``) encoders are installed in FFmpeg."""
    if shutil.which("ffmpeg") is None:
        return ()
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        return ()
    text = out.stdout
    return tuple(name for name, enc in CODECS.items() if enc in text)


def raw_input_bytes(frames: np.ndarray) -> bytes:
    """Raw RGB bytes for ``ffmpeg -f rawvideo`` with ID3v2 false-header protection.

    FFmpeg probes every input stream for a leading ID3v2 tag even with ``-f rawvideo``. If the first
    pixel happens to be RGB ``(73, 68, 51)`` (ASCII ``ID3``), FFmpeg skips bytes and misaligns or
    drops frames. Lowering that first byte by 1 (73 -> 72) prevents the probe hit cleanly.
    """
    raw = np.ascontiguousarray(frames).tobytes()
    return b"H" + raw[1:] if raw[:3] == b"ID3" else raw


def _encoder_args(p: CodecParams) -> list[str]:
    common = ["-g", str(p.keyint), "-bf", str(p.bframes), "-crf", str(p.crf), "-preset", p.preset]
    if p.codec == "h264":
        return [
            "-c:v",
            "libx264",
            *common,
            "-threads",
            "1",
            "-x264-params",
            "sliced-threads=0:scenecut=0:log-level=error",
        ]
    if p.codec == "h265":
        x265 = (
            f"pools=none:frame-threads=1:log-level=error:scenecut=0:"
            f"keyint={p.keyint}:min-keyint={p.keyint}:bframes={p.bframes}"
        )
        return ["-c:v", "libx265", *common, "-x265-params", x265]
    return [
        "-c:v",
        "libsvtav1",
        "-g",
        str(p.keyint),
        "-crf",
        str(p.crf),
        "-preset",
        p.preset,
        "-svtav1-params",
        "lp=1:scd=0:keyint=" + str(p.keyint),
    ]


def _run_pipe(cmd: list[str], data: bytes) -> bytes:
    res = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:6])} failed: {res.stderr.decode(errors='replace')[-600:]}")
    return res.stdout


def encode_decode(frames: np.ndarray, p: CodecParams) -> np.ndarray:
    """Single-threaded deterministic encode + decode round-trip of ``[T, H, W, 3]`` uint8 RGB."""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected [T, H, W, 3] uint8, got {frames.shape} {frames.dtype}")
    _, h, w, _ = frames.shape
    if h % 2 or w % 2:
        raise ValueError(f"4:2:0 encoding requires even sizes, got {h}x{w}")
    if p.codec == "av1" and min(h, w) < 64:
        p = replace(p, codec="h264", preset="fast", crf=min(35, max(18, round(p.crf * 0.65))))
    if p.lead:
        frames = np.concatenate([np.repeat(frames[:1], p.lead, axis=0), frames])
    raw = raw_input_bytes(frames)
    fmt = {"h264": "h264", "h265": "hevc", "av1": "ivf"}[p.codec]
    encoded = _run_pipe(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            "30",
            "-i",
            "-",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            *_encoder_args(p),
            "-f",
            fmt,
            "-",
        ],
        raw,
    )
    decoded = _run_pipe(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-f",
            fmt,
            "-i",
            "-",
            "-vf",
            "scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        encoded,
    )
    n = len(frames)
    out = np.frombuffer(decoded, dtype=np.uint8)
    if out.size != n * h * w * 3:
        raise RuntimeError(f"decoded {out.size // (h * w * 3)} frames, expected {n}")
    return out.reshape(n, h, w, 3)[p.lead :].copy()


def sample_codec(rng: np.random.Generator, tier: str, min_side: int = 64) -> CodecParams | None:
    codecs = available_codecs()
    if not codecs:
        return None
    if min_side < 64:
        codecs = tuple(c for c in codecs if c != "av1")
        if not codecs:
            return None
    if rng.random() < 0.1:
        return None
    weights = np.array([_CODEC_BASE_WEIGHTS[c] for c in codecs], dtype=np.float64)
    weights /= weights.sum()
    codec = codecs[int(rng.choice(len(codecs), p=weights))]
    lo, hi = _CRF_RANGE[codec]
    third = (hi - lo) / 3.0
    k = TIERS.index(tier)
    crf = round(rng.uniform(lo + k * third, lo + (k + 1) * third))
    keyint = int(rng.choice((15, 30, 32, 60, 120, 400)))
    bframes = 0 if rng.random() < 0.7 else 2
    preset = _PRESETS[codec][int(rng.choice(5, p=_PRESET_P))]
    lead = int(rng.integers(0, min(keyint, 64)))
    return CodecParams(codec, crf, keyint, bframes, preset, lead)


# ------------------------------------------------------------------ Clip degradation plan & runner
PATHS = ("clean", "exposure", "camera")
_RESIZE = {
    "area": cv2.INTER_AREA,
    "bicubic": cv2.INTER_CUBIC,
    "bilinear": cv2.INTER_LINEAR,
    "lanczos": cv2.INTER_LANCZOS4,
}
_RESIZE_P = {"area": 0.5, "bicubic": 0.2, "bilinear": 0.15, "lanczos": 0.15}


@dataclass(frozen=True)
class DegradationPlan:
    path: str
    n: np.ndarray  # [T] odd exposure length per keyframe
    every: int
    tier: str | None = None
    night: bool = False
    codec_tier: str | None = None
    noise: bool = True


def exposure_levels(every: int) -> np.ndarray:
    """Odd exposure frame counts that fit inside one input interval: ``[1]`` when ``every <= 2``."""
    return np.arange(1, max(2, every), 2, dtype=np.int64)


def _draw_codec_tier(rng: np.random.Generator, cfg: DegradeConfig, camera_tier: str | None) -> str | None:
    if not cfg.codec or not available_codecs():
        return None
    if camera_tier is None and rng.random() >= cfg.codec_on_clean:
        return None
    if cfg.codec_tiers is None:
        return camera_tier or "medium"
    return str(rng.choice(list(cfg.codec_tiers), p=list(cfg.codec_tiers.values())))


def draw_plan(rng: np.random.Generator, cfg: DegradeConfig, every: int, frames: int) -> DegradationPlan:
    u = rng.random()
    levels = exposure_levels(every)
    if u < cfg.clean:
        return DegradationPlan(
            "clean", np.ones(frames, np.int64), every, codec_tier=_draw_codec_tier(rng, cfg, None)
        )
    path = "exposure" if u < cfg.clean + cfg.exposure else "camera"
    tier = None
    night = False
    if path == "camera":
        tier = str(rng.choice(list(cfg.tiers), p=list(cfg.tiers.values())))
        night = bool(rng.random() < cfg.night)
    if night:
        n = np.full(frames, levels[-1], dtype=np.int64)
    elif len(levels) > 1 and rng.random() < cfg.variable_exposure:
        k = int(rng.integers(len(levels)))
        n = np.empty(frames, np.int64)
        step_len = int(rng.choice((5, 7)))
        for i in range(frames):
            if i and i % step_len == 0:
                k = int(np.clip(k + rng.choice((-1, 0, 1)), 0, len(levels) - 1))
            n[i] = levels[k]
    else:
        n1 = path == "camera" and rng.random() < 0.3
        n = np.full(frames, 1 if n1 or len(levels) == 1 else int(rng.choice(levels[1:])), dtype=np.int64)
    noise = path != "camera" or rng.random() < cfg.noise
    return DegradationPlan(path, n, every, tier, night, _draw_codec_tier(rng, cfg, tier), noise)


def exposure_windows(keyframes: np.ndarray, n: np.ndarray, num_frames: int) -> list[np.ndarray]:
    out = []
    for g, k in zip(keyframes.tolist(), n.tolist(), strict=True):
        m = effective_n(g, k, num_frames)
        out.append(np.arange(g - m // 2, g + m // 2 + 1))
    return out


def degrade_clip(
    frames: dict[int, np.ndarray],
    wins: list[np.ndarray],
    plan: DegradationPlan,
    scale: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Builds the LR context clip ``[T, H/scale, W/scale, 3]`` uint8 from HR context frames."""
    h, w = next(iter(frames.values())).shape[:2]
    size = (h // scale, w // scale)
    if plan.path in ("clean", "exposure"):
        out = np.stack([downsample_uint8(expose(np.stack([frames[i] for i in win])), size) for win in wins])
        return _maybe_codec(out, plan, rng)
    tier = plan.tier or "medium"
    k = TIERS.index(tier)
    sigma = float(rng.uniform(0.2 + k * 0.93, 0.2 + (k + 1) * 0.93))
    kernel = str(rng.choice(list(_RESIZE_P), p=list(_RESIZE_P.values())))
    lr = np.empty((len(wins), *size, 3), np.float32)
    for t, win in enumerate(wins):
        lin = SRGB_TO_LINEAR[frames[win[0]]].copy()
        for i in win[1:]:
            lin += SRGB_TO_LINEAR[frames[i]]
        lin /= len(win)
        lin = cv2.GaussianBlur(lin, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
        lr[t] = cv2.resize(lin, size[::-1], interpolation=_RESIZE[kernel])
    e = float(np.mean([len(win) for win in wins])) / max(1, plan.every)
    params = sample_camera(rng, tier, min(1.0, e), night=plan.night)
    if not plan.noise:
        params = replace(params, shot=0.0, read=0.0, row=0.0, adc_bits=None)
    out = simulate_camera(np.clip(lr, 0.0, 1.0), params, rng)
    return _maybe_codec(out, plan, rng)


def _maybe_codec(out: np.ndarray, plan: DegradationPlan, rng: np.random.Generator) -> np.ndarray:
    if not plan.codec_tier:
        return out
    cp = sample_codec(rng, plan.codec_tier, min_side=min(out.shape[1], out.shape[2]))
    if cp is not None:
        out = encode_decode(out, cp)
    return out
