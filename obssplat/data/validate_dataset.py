"""Pre-flight dataset validator for ObsSplat fine-tuning.

Checks manifest integrity, frame readability, split hygiene (no train/val/test leakage),
paired LR/HR alignment, and spatial / temporal sufficiency before launching GPU training.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2

from obssplat.data.prepare import MANIFEST_FORMAT, MANIFEST_VERSION
from obssplat.data.probe import (
    discover_media,
    list_frame_files,
    probe_frame_dir,
    probe_video,
    required_min_hr,
)


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    clip: str | None = None


@dataclass
class DatasetValidationReport:
    path: str
    ok: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def format_text(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [f"Dataset validation: {status} ({self.path})"]
        for k, v in self.summary.items():
            lines.append(f"  {k}: {v}")
        if self.errors:
            lines.append(f"Errors ({len(self.errors)}):")
            for err in self.errors:
                prefix = f"[{err.clip}] " if err.clip else ""
                lines.append(f"  - ({err.code}) {prefix}{err.message}")
        if self.warnings:
            lines.append(f"Warnings ({len(self.warnings)}):")
            for warn in self.warnings:
                prefix = f"[{warn.clip}] " if warn.clip else ""
                lines.append(f"  - ({warn.code}) {prefix}{warn.message}")
        return "\n".join(lines)


def _check_frame_dir(
    directory: Path,
    expected_frames: int | None,
    expected_hw: tuple[int, int] | None,
    *,
    clip: str,
    check_decode: bool,
    errors: list[ValidationIssue],
) -> tuple[int, int, int] | None:
    if not directory.is_dir():
        errors.append(ValidationIssue("error", "missing_dir", f"directory not found: {directory}", clip))
        return None
    files = list_frame_files(directory)
    if not files:
        errors.append(ValidationIssue("error", "empty_dir", f"no image frames in {directory}", clip))
        return None
    if expected_frames is not None and len(files) != expected_frames:
        errors.append(
            ValidationIssue(
                "error", "frame_count", f"found {len(files)} frames, manifest lists {expected_frames}", clip
            )
        )
    sample_indices = sorted({0, len(files) // 2, len(files) - 1}) if check_decode else [0]
    shape_hw: tuple[int, int] | None = None
    for idx in sample_indices:
        img = cv2.imread(str(files[idx]), cv2.IMREAD_COLOR)
        if img is None:
            errors.append(ValidationIssue("error", "corrupt_frame", f"cannot decode {files[idx].name}", clip))
            return None
        hw = (int(img.shape[0]), int(img.shape[1]))
        if shape_hw is None:
            shape_hw = hw
        elif hw != shape_hw:
            errors.append(
                ValidationIssue(
                    "error", "inconsistent_size", f"{files[idx].name} is {hw}, expected {shape_hw}", clip
                )
            )
    if expected_hw is not None and shape_hw is not None and shape_hw != expected_hw:
        errors.append(
            ValidationIssue(
                "error", "size_mismatch", f"decoded {shape_hw}, manifest lists {expected_hw}", clip
            )
        )
    assert shape_hw is not None
    return (len(files), shape_hw[0], shape_hw[1])


def validate_dataset(
    path: str | Path,
    *,
    scales: tuple[int, ...] = (4,),
    frames: int = 14,
    crop: int | None = None,
    margin: int | None = None,
    every: int = 1,
    lr_path: str | Path | None = None,
    check_decode: bool = True,
) -> DatasetValidationReport:
    """Validates a prepared ObsSplat manifest or raw dataset directory before training."""
    p = Path(path)
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    min_frames = (frames - 1) * every + 1
    min_hr = required_min_hr(scales, crop, margin)

    try:
        kind, entries = discover_media(p)
    except (FileNotFoundError, ValueError) as exc:
        errors.append(ValidationIssue("error", "discovery", str(exc)))
        return DatasetValidationReport(str(p), False, errors, warnings, {})

    if kind == "manifest":
        mpath = entries[0]
        root = mpath.parent
        try:
            data = json.loads(mpath.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(ValidationIssue("error", "manifest_parse", str(exc)))
            return DatasetValidationReport(str(p), False, errors, warnings, {})

        if data.get("format") != MANIFEST_FORMAT or data.get("format_version") != MANIFEST_VERSION:
            errors.append(
                ValidationIssue(
                    "error",
                    "manifest_format",
                    f"unexpected format {data.get('format')!r} v{data.get('format_version')!r}",
                )
            )
            return DatasetValidationReport(str(p), False, errors, warnings, {})

        mode = data.get("mode", "hr")
        splits = data.get("splits") or {}
        if not splits.get("train"):
            errors.append(ValidationIssue("error", "no_train", "manifest has zero training segments"))
        if not splits.get("val"):
            warnings.append(ValidationIssue("warning", "no_val", "manifest has no validation split"))

        seen_names: dict[str, str] = {}
        split_sources: dict[str, set[str]] = {}
        total_clips = 0
        for split_name, segs in splits.items():
            src_set = split_sources.setdefault(split_name, set())
            for seg in segs:
                total_clips += 1
                name = str(seg["name"])
                if name in seen_names:
                    errors.append(
                        ValidationIssue(
                            "error",
                            "split_leakage",
                            f"segment {name!r} appears in both {seen_names[name]!r} and {split_name!r}",
                            name,
                        )
                    )
                seen_names[name] = split_name
                if "source_video" in seg:
                    src_set.add(str(seg["source_video"]))
                if mode == "paired":
                    hr_info = _check_frame_dir(
                        root / seg["hr_path"],
                        int(seg["frames"]),
                        (int(seg["height"]), int(seg["width"])),
                        clip=f"{split_name}/{name}:hr",
                        check_decode=check_decode,
                        errors=errors,
                    )
                    lr_info = _check_frame_dir(
                        root / seg["lr_path"],
                        int(seg["lr_frames"]),
                        (int(seg["lr_height"]), int(seg["lr_width"])),
                        clip=f"{split_name}/{name}:lr",
                        check_decode=check_decode,
                        errors=errors,
                    )
                    if hr_info and lr_info:
                        sc = int(data["scale"])
                        if hr_info[1] != lr_info[1] * sc or hr_info[2] != lr_info[2] * sc:
                            errors.append(
                                ValidationIssue(
                                    "error",
                                    "paired_scale",
                                    f"HR {hr_info[1:]} != {sc}x LR {lr_info[1:]}",
                                    f"{split_name}/{name}",
                                )
                            )
                else:
                    info = _check_frame_dir(
                        root / seg["path"],
                        int(seg["frames"]),
                        (int(seg["height"]), int(seg["width"])),
                        clip=f"{split_name}/{name}",
                        check_decode=check_decode,
                        errors=errors,
                    )
                    if info and split_name == "train":
                        t, h, w = info
                        if t < min_frames:
                            errors.append(
                                ValidationIssue(
                                    "error",
                                    "too_short",
                                    f"{t} frames < required {min_frames} (frames={frames}, every={every})",
                                    f"{split_name}/{name}",
                                )
                            )
                        if min(h, w) < min_hr:
                            errors.append(
                                ValidationIssue(
                                    "error",
                                    "too_small",
                                    f"{w}x{h} < required {min_hr}px for scales={list(scales)}",
                                    f"{split_name}/{name}",
                                )
                            )

        # Check source-video leakage across train vs val/test when split_by != "segment"
        if data.get("split_by") != "segment":
            train_src = split_sources.get("train", set())
            for held in ("val", "test"):
                overlap = sorted(train_src & split_sources.get(held, set()))
                if overlap:
                    warnings.append(
                        ValidationIssue(
                            "warning",
                            "source_overlap",
                            f"{len(overlap)} source video(s) appear in both train and {held}: {overlap[:3]}",
                        )
                    )

        summary = {
            "kind": f"manifest ({mode})",
            "train": len(splits.get("train") or ()),
            "val": len(splits.get("val") or ()),
            "test": len(splits.get("test") or ()),
            "total_clips": total_clips,
        }
        return DatasetValidationReport(str(p), not errors, errors, warnings, summary)

    # Raw directory or paired raw directories
    if lr_path is not None:
        lp = Path(lr_path)
        l_kind, l_entries = discover_media(lp)
        h_map = {(e.stem if e.is_file() else e.name): e for e in entries}
        l_map = {(e.stem if e.is_file() else e.name): e for e in l_entries}
        missing_lr = sorted(set(h_map) - set(l_map))
        missing_hr = sorted(set(l_map) - set(h_map))
        if missing_lr:
            warnings.append(
                ValidationIssue("warning", "unmatched_hr", f"HR clips without LR: {missing_lr[:5]}")
            )
        if missing_hr:
            warnings.append(
                ValidationIssue("warning", "unmatched_lr", f"LR clips without HR: {missing_hr[:5]}")
            )
        common = sorted(set(h_map) & set(l_map))
        if not common:
            errors.append(ValidationIssue("error", "no_pairs", "no matching clip names between LR and HR"))
        for name in common:
            he, le = h_map[name], l_map[name]
            hi = probe_video(he) if he.is_file() else probe_frame_dir(he)
            li = probe_video(le) if le.is_file() else probe_frame_dir(le)
            hw = (getattr(hi, "display_height", hi.height), getattr(hi, "display_width", hi.width))
            lw = (getattr(li, "display_height", li.height), getattr(li, "display_width", li.width))
            if hw[0] % lw[0] != 0 or hw[1] % lw[1] != 0 or hw[0] // lw[0] != hw[1] // lw[1]:
                errors.append(
                    ValidationIssue("error", "paired_scale", f"HR {hw} not integer multiple of LR {lw}", name)
                )
        summary = {"kind": f"raw_paired ({l_kind}/{kind})", "matched_pairs": len(common)}
        return DatasetValidationReport(str(p), not errors, errors, warnings, summary)

    valid_count = 0
    for entry in entries:
        if kind == "videos":
            info = probe_video(entry)
            t, h, w = info.frames, info.display_height, info.display_width
            if info.is_hdr:
                warnings.append(
                    ValidationIssue(
                        "warning",
                        "hdr_input",
                        "HDR video should be tone-mapped with `obssplat prepare`",
                        entry.name,
                    )
                )
            if info.is_vfr:
                warnings.append(
                    ValidationIssue(
                        "warning",
                        "vfr_input",
                        "VFR video should be normalized with `obssplat prepare`",
                        entry.name,
                    )
                )
            clip_name = entry.name
        else:
            info = probe_frame_dir(entry, root=p if p.is_dir() else p.parent)
            t, h, w = info.frames, info.height, info.width
            clip_name = info.name
        if t < min_frames:
            errors.append(ValidationIssue("error", "too_short", f"{t} frames < {min_frames}", clip_name))
        elif min(h, w) < min_hr:
            errors.append(ValidationIssue("error", "too_small", f"{w}x{h} < {min_hr}px", clip_name))
        else:
            valid_count += 1
    summary = {"kind": f"raw_{kind}", "total_clips": len(entries), "valid_clips": valid_count}
    return DatasetValidationReport(str(p), not errors, errors, warnings, summary)
