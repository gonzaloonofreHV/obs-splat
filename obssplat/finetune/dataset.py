"""Deterministic fine-tuning datasets and DataLoader utilities.

Every sample is a pure function of ``(seed, global_index)``, so resuming from any optimizer step
reproduces the exact batch sequence regardless of DataLoader worker count or DDP world size.

Supports both:
- ``every == 1`` (spatial-only super-resolution: keyframes at ``tau = 0``, last keyframe at ``tau = 1``),
- ``every > 1`` (continuous space-time super-resolution with symmetric stratified intermediate targets).
"""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass, replace

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from obssplat.finetune import degrade as D
from obssplat.finetune.config import DegradeConfig, ScaleSpec
from obssplat.finetune.sources import ClipSource, PairedSource


@dataclass(frozen=True)
class SamplerConfig:
    frames: int = 14
    every: int = 1
    crop: int = 64  # LR pixels
    scale: int = 4
    taus_per_interval: int = 3
    hflip: bool = True
    vflip: bool = True
    reverse: bool = True

    @property
    def span(self) -> int:
        return (self.frames - 1) * self.every

    @property
    def active_taus(self) -> int:
        if self.every <= 1:
            return 0
        return min(self.taus_per_interval, self.every - 1)


def symmetric_strata(every: int, count: int) -> list[np.ndarray]:
    """Splits offsets ``1 .. every - 1`` into ``count`` contiguous strata symmetric about ``tau = 0.5``."""
    if every <= 1 or count <= 0:
        return []
    offsets = np.arange(1, every, dtype=np.int64)
    count = min(count, len(offsets))
    small, big = divmod(len(offsets), count)
    sizes = [small] * count
    if count % 2 and big % 2:
        sizes[count // 2] += 1
        big -= 1
    if big % 2:
        # When an even count has an odd remainder (e.g. every=4, count=2 -> offsets [1,2,3]),
        # drop to the largest symmetric count <= count.
        return symmetric_strata(every, count - 1)
    for i in range(count // 2 - 1, count // 2 - 1 - big // 2, -1):
        sizes[i] += 1
        sizes[count - 1 - i] += 1
    return list(np.split(offsets, np.cumsum(sizes)[:-1]))


@dataclass(frozen=True)
class Sample:
    video: str
    start: int
    y: int
    x: int
    hflip: bool
    vflip: bool
    reverse: bool
    targets: np.ndarray  # [M] offsets g in [0, span] in the model's (possibly reversed) clip

    def keyframes(self, cfg: SamplerConfig) -> np.ndarray:
        return self.start + cfg.every * np.arange(cfg.frames, dtype=np.int64)

    def target_frames(self, cfg: SamplerConfig) -> np.ndarray:
        g = cfg.span - self.targets if self.reverse else self.targets
        return self.start + g

    def interval_tau(self, cfg: SamplerConfig) -> tuple[np.ndarray, np.ndarray]:
        interval = np.minimum(self.targets // cfg.every, cfg.frames - 2)
        tau = (self.targets - cfg.every * interval) / float(cfg.every)
        return interval.astype(np.int64), tau.astype(np.float32)


class WindowSampler:
    """Uniform window and crop sampler over all clips (pure function of ``seed`` and ``index``)."""

    def __init__(self, shapes: dict[str, tuple[int, int, int]], cfg: SamplerConfig, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.shapes = dict(shapes)
        valid_names = []
        valid_counts = []
        for name in sorted(self.shapes):
            t, h, w = self.shapes[name]
            if h >= cfg.crop and w >= cfg.crop and t > cfg.span:
                valid_names.append(name)
                valid_counts.append(t - cfg.span)
        if not valid_names:
            raise ValueError(
                f"no clip has enough frames (> {cfg.span}) and LR size (>= {cfg.crop}x{cfg.crop}) "
                f"for scale={cfg.scale}, every={cfg.every}"
            )
        self.names = valid_names
        self.cumulative = np.cumsum(valid_counts, dtype=np.int64)
        self.strata = symmetric_strata(cfg.every, cfg.active_taus)

    def __len__(self) -> int:
        return int(self.cumulative[-1])

    def sample(self, index: int) -> Sample:
        cfg = self.cfg
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, index])))
        window = int(rng.integers(len(self)))
        v = int(np.searchsorted(self.cumulative, window, side="right"))
        start = window - (int(self.cumulative[v - 1]) if v else 0)
        name = self.names[v]
        _, h, w = self.shapes[name]
        y = int(rng.integers(h - cfg.crop + 1))
        x = int(rng.integers(w - cfg.crop + 1))
        hflip = cfg.hflip and bool(rng.random() < 0.5)
        vflip = cfg.vflip and bool(rng.random() < 0.5)
        reverse = cfg.reverse and bool(rng.random() < 0.5)
        keys = cfg.every * np.arange(cfg.frames, dtype=np.int64)
        if self.strata:
            picks = np.array([[rng.choice(s) for s in self.strata] for _ in range(cfg.frames - 1)])
            inter = (cfg.every * np.arange(cfg.frames - 1, dtype=np.int64))[:, None] + picks
            targets = np.sort(np.concatenate([keys, inter.ravel()]))
        else:
            targets = keys
        return Sample(name, start, y, x, hflip, vflip, reverse, targets.astype(np.int64))


class SyntheticFinetuneDataset(Dataset):
    """Fine-tuning dataset from HR clips with on-the-fly camera, blur, bicubic, and codec degradation."""

    def __init__(
        self,
        source: ClipSource,
        scale_specs: tuple[ScaleSpec, ...],
        degrade_cfg: DegradeConfig,
        *,
        seed: int,
        batch: int,
        frames: int = 14,
        everies: tuple[int, ...] = (1,),
        taus_per_interval: int = 3,
        fps_mode: str = "auto",
    ):
        self.source = source
        self.scale_specs = scale_specs
        total_p = sum(o.p for o in scale_specs)
        self.scale_p = np.array([o.p / total_p for o in scale_specs], dtype=np.float64)
        self.degrade_cfg = degrade_cfg
        self.seed = seed
        self.batch = batch
        self.frames = frames
        self.everies = tuple(sorted(set(int(e) for e in everies)))
        self.fps_mode = fps_mode

        self.samplers: dict[tuple[int, int], WindowSampler] = {}
        for opt in scale_specs:
            ctx = opt.crop + 2 * opt.margin
            lr_shapes = {}
            for name, (t, h, w) in source.shapes.items():
                lh, lw = h // opt.scale, w // opt.scale
                if min(lh, lw) >= ctx:
                    lr_shapes[name] = (t, lh, lw)
            if not lr_shapes:
                raise ValueError(
                    f"no clip fits scale={opt.scale}, crop={opt.crop}, margin={opt.margin} "
                    f"(needs HR >= {opt.scale * ctx}px)"
                )
            for ev in self.everies:
                scfg = SamplerConfig(
                    frames=frames,
                    every=ev,
                    crop=opt.crop,
                    scale=opt.scale,
                    taus_per_interval=taus_per_interval,
                )
                self.samplers[(opt.scale, ev)] = WindowSampler(lr_shapes, scfg, seed)

    def __len__(self) -> int:
        return sum(len(s) for s in self.samplers.values())

    def scale_of(self, step: int) -> ScaleSpec:
        if len(self.scale_specs) == 1:
            return self.scale_specs[0]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, step, 0x5CA1E]))
        return self.scale_specs[int(rng.choice(len(self.scale_specs), p=self.scale_p))]

    def every_of(self, step: int) -> int:
        if len(self.everies) == 1:
            return self.everies[0]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, step, 0xE7E0]))
        return self.everies[int(rng.integers(len(self.everies)))]

    def _is_hfr_clip(self, name: str) -> bool:
        if self.fps_mode == "hfr":
            return True
        if self.fps_mode == "standard":
            return False
        return self.source.fps_classes.get(name, "lo") == "hfr"

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        step = index // self.batch
        opt = self.scale_of(step)
        every = self.every_of(step)
        sampler = self.samplers[(opt.scale, every)]
        scfg = sampler.cfg
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, index, 0x7EA1])))
        sample = sampler.sample(index)

        num_frames, h, w = self.source.shapes[sample.video]
        keys = sample.keyframes(scfg)
        plan = D.draw_plan(rng, self.degrade_cfg, every, self.frames)
        is_hfr = self._is_hfr_clip(sample.video)
        if not is_hfr:
            # Standard 24-60 fps footage: averaging frames ghosts; keep single frame and unknown exposure.
            plan = replace(plan, n=np.ones_like(plan.n))
        wins = D.exposure_windows(keys, plan.n, num_frames)
        tgt = sample.target_frames(scfg)

        sc, m, c = opt.scale, opt.margin, opt.crop
        ctx = c + 2 * m
        cy = int(np.clip(sample.y - m, 0, h // sc - ctx))
        cx = int(np.clip(sample.x - m, 0, w // sc - ctx))
        oy, ox = sample.y - cy, sample.x - cx

        need = np.unique(np.concatenate([*wins, tgt]))
        crops = self.source.read(sample.video, need, sc * cy, sc * cx, sc * ctx, sc * ctx)
        hr_map = {int(i): crops[j] for j, i in enumerate(need)}
        lr_ctx = D.degrade_clip(hr_map, wins, plan, sc, rng)
        gt = np.stack([hr_map[int(i)][sc * oy : sc * (oy + c), sc * ox : sc * (ox + c)] for i in tgt])

        exposure = np.zeros((self.frames, 2), dtype=np.float32)
        if is_hfr and rng.random() >= self.degrade_cfg.unknown:
            factor = float(rng.uniform(*self.degrade_cfg.exposure_factor))
            exposure[:, 0] = np.array([len(win) for win in wins], dtype=np.float32) / max(1, every) * factor
            exposure[:, 1] = 1.0

        if sample.reverse:
            lr_ctx = lr_ctx[::-1]
            exposure = exposure[::-1]
        if sample.hflip:
            lr_ctx, gt, ox = lr_ctx[:, :, ::-1], gt[:, :, ::-1], ctx - ox - c
        if sample.vflip:
            lr_ctx, gt, oy = lr_ctx[:, ::-1], gt[:, ::-1], ctx - oy - c

        lr_ctx = np.ascontiguousarray(lr_ctx)
        lr = np.ascontiguousarray(lr_ctx[:, oy : oy + c, ox : ox + c])
        interval, tau = sample.interval_tau(scfg)
        return {
            "lr": torch.from_numpy(lr).permute(0, 3, 1, 2),
            "lr_ctx": torch.from_numpy(lr_ctx).permute(0, 3, 1, 2),
            "ctx_offset": torch.tensor([oy, ox], dtype=torch.int64),
            "gt": torch.from_numpy(np.ascontiguousarray(gt)).permute(0, 3, 1, 2),
            "interval": torch.from_numpy(interval),
            "tau": torch.from_numpy(tau),
            "exposure": torch.from_numpy(np.ascontiguousarray(exposure)),
            "scale": torch.tensor(sc, dtype=torch.int64),
            "index": torch.tensor(index, dtype=torch.int64),
        }


class PairedFinetuneDataset(Dataset):
    """Fine-tuning dataset from pre-paired LR and HR clips (no synthetic degradation)."""

    def __init__(
        self,
        source: PairedSource,
        *,
        seed: int,
        batch: int,
        frames: int = 14,
        crop: int = 64,
        margin: int = 32,
        taus_per_interval: int = 3,
        exposure: float | None = None,
    ):
        self.source = source
        self.seed = seed
        self.batch = batch
        self.frames = frames
        self.crop = crop
        self.margin = margin
        self.exposure = exposure
        ctx = crop + 2 * margin
        # Sampler operates in HR-frame counts with LR spatial dimensions.
        sampler_shapes = {}
        for name in source.names:
            lt, lh, lw = source.lr_shapes[name]
            ht = source.hr_shapes[name][0]
            if min(lh, lw) >= ctx and lt >= frames:
                sampler_shapes[name] = (ht, lh, lw)
        if not sampler_shapes:
            raise ValueError(
                f"no paired clip fits frames={frames}, crop={crop}, margin={margin} (needs LR >= {ctx}px)"
            )
        self.scfg = SamplerConfig(
            frames=frames,
            every=source.every,
            crop=crop,
            scale=source.scale,
            taus_per_interval=taus_per_interval,
        )
        # Window positions must align with LR keyframes (multiples of source.every).
        self._lr_shapes = {n: source.lr_shapes[n] for n in sampler_shapes}
        self._lr_sampler = WindowSampler(
            self._lr_shapes,
            SamplerConfig(frames=frames, every=1, crop=crop, scale=source.scale, taus_per_interval=0),
            seed,
        )
        self._strata = symmetric_strata(source.every, self.scfg.active_taus)

    def __len__(self) -> int:
        return len(self._lr_sampler)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        s_lr = self._lr_sampler.sample(index)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, index, 0x9A1E])))
        ev = self.source.every
        sc, m, c = self.source.scale, self.margin, self.crop
        ctx = c + 2 * m
        _, lh, lw = self._lr_shapes[s_lr.video]
        cy = int(np.clip(s_lr.y - m, 0, lh - ctx))
        cx = int(np.clip(s_lr.x - m, 0, lw - ctx))
        oy, ox = s_lr.y - cy, s_lr.x - cx

        lr_idx = s_lr.start + np.arange(self.frames, dtype=np.int64)
        lr_ctx = self.source.lr.read(s_lr.video, lr_idx, cy, cx, ctx, ctx)

        keys = ev * np.arange(self.frames, dtype=np.int64)
        if self._strata:
            picks = np.array([[rng.choice(st) for st in self._strata] for _ in range(self.frames - 1)])
            inter = (ev * np.arange(self.frames - 1, dtype=np.int64))[:, None] + picks
            targets = np.sort(np.concatenate([keys, inter.ravel()]))
        else:
            targets = keys
        sample_hr = Sample(
            s_lr.video, s_lr.start * ev, s_lr.y, s_lr.x, s_lr.hflip, s_lr.vflip, s_lr.reverse, targets
        )
        tgt_hr = sample_hr.target_frames(self.scfg)
        gt = self.source.hr.read(s_lr.video, tgt_hr, sc * s_lr.y, sc * s_lr.x, sc * c, sc * c)

        exposure = np.zeros((self.frames, 2), dtype=np.float32)
        if self.exposure is not None:
            exposure[:, 0] = float(self.exposure)
            exposure[:, 1] = 1.0

        if s_lr.reverse:
            lr_ctx = lr_ctx[::-1]
            exposure = exposure[::-1]
        if s_lr.hflip:
            lr_ctx, gt, ox = lr_ctx[:, :, ::-1], gt[:, :, ::-1], ctx - ox - c
        if s_lr.vflip:
            lr_ctx, gt, oy = lr_ctx[:, ::-1], gt[:, ::-1], ctx - oy - c

        lr_ctx = np.ascontiguousarray(lr_ctx)
        lr = np.ascontiguousarray(lr_ctx[:, oy : oy + c, ox : ox + c])
        interval, tau = sample_hr.interval_tau(self.scfg)
        return {
            "lr": torch.from_numpy(lr).permute(0, 3, 1, 2),
            "lr_ctx": torch.from_numpy(lr_ctx).permute(0, 3, 1, 2),
            "ctx_offset": torch.tensor([oy, ox], dtype=torch.int64),
            "gt": torch.from_numpy(np.ascontiguousarray(gt)).permute(0, 3, 1, 2),
            "interval": torch.from_numpy(interval),
            "tau": torch.from_numpy(tau),
            "exposure": torch.from_numpy(np.ascontiguousarray(exposure)),
            "scale": torch.tensor(sc, dtype=torch.int64),
            "index": torch.tensor(index, dtype=torch.int64),
        }


class StepBatchSampler(Sampler[list[int]]):
    """Yields global sample indices for steps ``[start, stop)``, sharded across DDP ranks."""

    def __init__(self, batch: int, start: int, stop: int, *, rank: int = 0, world_size: int = 1):
        if batch % world_size != 0:
            raise ValueError(f"global batch ({batch}) must be divisible by world_size ({world_size})")
        self.batch = batch
        self.start = start
        self.stop = stop
        self.rank = rank
        self.world_size = world_size
        self.local_batch = batch // world_size

    def __len__(self) -> int:
        return max(0, self.stop - self.start)

    def __iter__(self):
        for step in range(self.start, self.stop):
            base = step * self.batch + self.rank * self.local_batch
            yield list(range(base, base + self.local_batch))


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(0)


def make_loader(
    dataset: Dataset,
    batch: int,
    start: int,
    stop: int,
    *,
    workers: int = 4,
    prefetch: int = 2,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    kw: dict = {}
    if workers > 0:
        kw = {
            "multiprocessing_context": multiprocessing.get_context("forkserver"),
            "persistent_workers": False,
            "prefetch_factor": prefetch,
            "worker_init_fn": _worker_init,
        }
    return DataLoader(
        dataset,
        batch_sampler=StepBatchSampler(batch, start, stop, rank=rank, world_size=world_size),
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        **kw,
    )
