# File Formats

ObsSplat reads and writes a small set of files: weights and LoRA adapters in `safetensors` with self-describing metadata, the `manifest.json` of a prepared dataset, fine-tuning recipes in TOML or JSON, and JSON reports from upscaling, evaluation and fine-tuning. Weights and adapters name their format and its version in the file, and readers check both before anything else.

## Weights files

An ObsSplat weights file (`obssplat.safetensors`) is a [`safetensors`](https://github.com/huggingface/safetensors) file whose tensors are the model's `state_dict` and whose metadata records the model configuration. It is read and written by [`obssplat/weights.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/weights.py) (`read_metadata`, `read_config`, `read_state_dict`, `save_weights`). Metadata values are strings, as `safetensors` requires:

| Key | Value |
|---|---|
| `format` | `"obssplat"` |
| `format_version` | `"1"` |
| `model_config` | JSON object with every field of `ObsSplatConfig` (`obssplat/models/config.py`), keys sorted |
| `name` | Display name, `"ObsSplat"` |
| `version` | Release of the weights, such as `"0.1.0"`; fine-tuned weights append `+ft<step>`, merged LoRA weights `+lora<step>` or `+lora` |

Files written by fine-tuning also carry `finetuned_steps` (the step count) and `finetuned_scales` (comma-separated scales, such as `"2,4"`), and the merged `final.safetensors` of a LoRA run has `lora_merged = "true"`. Readers ignore metadata keys they do not use.

Floating-point tensors are stored in FP32; integer buffers keep their type. Tensor names are the `state_dict` keys, whose first component is the top-level module: `flow` (RAFT), `encoder`, `motion`, `visibility`, `payload`, `fusion`, `decoder` and `scale_head`.

A reader rejects a file whose `format` is not `"obssplat"` or whose `format_version` is not `"1"` (`ValueError`), a `model_config` with unknown fields (`ValueError`), and a configuration that selects options this package does not implement (`NotImplementedError` when the model is built).

### The released file

| Property | Value |
|---|---|
| File | `obssplat.safetensors`, v0.1.0 |
| Size | 80,977,916 bytes (77.23 MiB) |
| SHA-256 | `763b6d82bf82c78ec9df4a08ccf6b4e95ef1f1767ed495e1779fff94671695cf` |
| Tensors | 967: 922 parameters (20,210,139 values) and 45 buffers; 952 FP32 tensors and 15 int64 (`num_batches_tracked` of RAFT's BatchNorm layers) |

`obssplat download` checks this digest. Reading the metadata of the released file:

```python
import json
from obssplat.weights import read_metadata

meta = read_metadata("obssplat.safetensors")
print({k: v for k, v in meta.items() if k != "model_config"})
print(json.dumps(json.loads(meta["model_config"]), indent=2))
```

```text
{'name': 'ObsSplat', 'version': '0.1.0', 'format_version': '1', 'format': 'obssplat'}
{
  "backproj_iters": 0,
  "base": "linear",
  "consistency_weight": true,
  "context_ch": 0,
  "decoder_attn_blocks": 0,
  "decoder_blocks": 6,
  "decoder_width": 192,
  "degrade_cond": false,
  "encoder": "rvrt128_iart",
  "exposure_cond": "global",
  "feat_ch": 64,
  "fusion": "set",
  "fusion_coverage": true,
  "fusion_embed": 64,
  "hr_feedback": false,
  "keyframe_projection": false,
  "knots": "uniform",
  "motion_depth": 4,
  "motion_width": 64,
  "num_knots": 16,
  "payload_ch": 16,
  "preclean_blocks": 0,
  "preclean_ch": 64,
  "projection_delta": 0.00392156862745098,
  "raft": "large",
  "raft_iters": 12,
  "raft_scale": 1,
  "refine_iters": 0,
  "render_chunk": 8,
  "rgb_base": true,
  "scale_head": "learned",
  "sources": 2,
  "vis_knots": 4,
  "visibility": "decoupled"
}
```

The order of the metadata keys is not fixed. `safetensors` alone reads the same data, without the checks: `safe_open(path, framework="pt").metadata()`.

## LoRA adapter files

A LoRA adapter (`*.lora.safetensors`) is a `safetensors` file with only the low-rank factors of the adapted layers. It is read and written by [`obssplat/lora.py`](https://github.com/latrixlabs/obs-splat/blob/main/obssplat/lora.py) (`read_lora_metadata`, `read_lora_state_dict`, `save_lora`).

| Key | Value |
|---|---|
| `format` | `"obssplat_lora"` |
| `format_version` | `"1"` |
| `lora_config` | JSON object: `rank`, `alpha`, `dropout`, `enabled`, `targets` (list), `save_merged`, and `modules`, the sorted names of the adapted layers |
| `base_model_config` | JSON `model_config` of the weights the adapter was trained on |
| `name` | `"ObsSplat-LoRA"` |
| `version` | Written by fine-tuning as the base version followed by `+lora<step>`, such as `"0.1.0+lora3000"` |

Adapters exported by fine-tuning also carry `finetuned_steps` and `finetuned_scales`, as weights files do.

The tensors are FP32 and named `<layer>.lora_A` and `<layer>.lora_B`, where `<layer>` is the name of a `Linear` or `Conv2d` module in the base model:

| Layer | `lora_A` | `lora_B` | Weight update |
|---|---|---|---|
| `Linear(in, out)` | `[r, in]` | `[out, r]` | `B @ A` |
| `Conv2d(C_in, C_out, k)`, `groups=1` | `[r, C_in, kH, kW]` | `[C_out, r, 1, 1]` | `einsum("or,rihw->oihw", B, A)` |

Merging adds `scale · (alpha / rank) · update` to `<layer>.weight` of the base state dict, in FP32; `scale` is the per-adapter scale given to `load_model`, `merge_lora_files` or the CLI (default 1.0). Several adapters are merged one after the other. A merge fails with `ValueError` when the file's `format` or `format_version` differs, when `base_model_config` differs in any field from the `model_config` of the base weights, when a `lora_B` is missing for a `lora_A`, when the base has no `<layer>.weight`, or when the update's shape differs from the weight's.

For example, the adapter that a 3,000-step ×4 run with the default `LoraConfig` writes at the end carries metadata of this form (the 249 module names shortened):

```python
import json
from obssplat.lora import read_lora_metadata

meta = read_lora_metadata("final.lora.safetensors")
print({k: v for k, v in meta.items() if k not in ("lora_config", "base_model_config")})
cfg = json.loads(meta["lora_config"])
print({**cfg, "modules": cfg["modules"][:3] + ["..."]})
```

```text
{'format_version': '1', 'finetuned_steps': '3000', 'finetuned_scales': '4', 'version': '0.1.0+lora3000', 'format': 'obssplat_lora', 'name': 'ObsSplat-LoRA'}
{'alpha': 16.0, 'dropout': 0.0, 'enabled': True, 'modules': ['decoder.blocks.0.conv1', 'decoder.blocks.0.conv2', 'decoder.blocks.0.film', '...'], 'rank': 16, 'save_merged': False, 'targets': ['default']}
```

Its first tensors are `decoder.blocks.0.conv1.lora_A` (`[16, 192, 3, 3]`) and `decoder.blocks.0.conv1.lora_B` (`[192, 16, 1, 1]`), and the file is 6.76 MiB. [`LoraConfig`](/reference/python/data-and-finetuning#loraconfig) lists the sizes of the other target presets.

## Dataset manifest

`obssplat prepare` ([`prepare_dataset`](/reference/python/data-and-finetuning#prepare-dataset)) writes `manifest.json` at the root of a dataset. `inspect_path`, `validate_dataset`, `finetune` and `evaluate_weights` read it when they are given the directory or the file. Paths inside it are relative to the manifest's directory.

```text
my_dataset/
  manifest.json
  train/<segment>/000000.jpg, 000001.jpg, ...    # or .png with format="png"
  val/<segment>/000000.png, ...
  test/<segment>/000000.png, ...
  preview_train.png, preview_val.png, ...        # with contact_sheet=True
```

A paired dataset stores `<split>/lr/<clip>/` and `<split>/hr/<clip>/` instead.

Top-level keys:

| Key | Type | Mode | Meaning |
|---|---|---|---|
| `format` | string | both | `"obssplat_dataset"` |
| `format_version` | integer | both | `1` |
| `mode` | string | both | `"hr"` or `"paired"` |
| `split_by` | string | `hr` | Split method used: `"video"` or `"segment"` |
| `guard_seconds` | number | `hr` | Guard interval around held-out segments; `0.0` for `"video"` |
| `scale` | integer | `paired` | HR/LR spatial factor |
| `every` | integer | `paired` | HR frames per LR frame step |
| `created_utc` | string | both | Creation time, `YYYY-MM-DDTHH:MM:SSZ` |
| `align` | integer | both | `align` used for the frame size |
| `stats` | object | both | `train_segments`, `val_segments`, `test_segments`, `dropped` (count per reason), and in `hr` mode `seconds` (preparation time) |
| `config` | object | `hr` | The `PrepareConfig` fields, without the three paths |
| `splits` | object | both | `train`, `val` and `test`: lists of segment entries |

Drop reasons in `stats.dropped`: `too_short` (shot shorter than `min_frames`), `dark`, `blurry`, `blended_fps` (blended frame-rate conversion) and `guard_margin` (training segment too close to a held-out one).

Segment entries in `hr` mode:

| Key | Type | Meaning |
|---|---|---|
| `name` | string | Unique segment name, `<source>_s<k>_f<first>`: the source path without extension (`/` replaced by `__`), the segment's index in that source (3 digits) and the source frame it starts at (5 digits) |
| `path` | string | Frame directory, such as `train/<name>` |
| `frames` | integer | Number of frames |
| `height`, `width` | integer | Frame size in pixels |
| `fps` | number | Effective frame rate after duplicate removal (frame-directory sources are taken as 30 fps) |
| `fps_class` | string | `"hfr"` from 90 fps, `"hi"` from 45 fps, `"lo"` below |
| `format` | string | `"jpg"` or `"png"` |
| `source_video` | string | Source file or directory, relative to the input |

Segment entries in `paired` mode have `name`, `fps`, `fps_class`, `format` and `source_video` as above, and:

| Key | Type | Meaning |
|---|---|---|
| `hr_path`, `lr_path` | string | HR and LR frame directories, such as `train/hr/<name>` |
| `frames`, `height`, `width` | integer | HR frame count and size |
| `lr_frames`, `lr_height`, `lr_width` | integer | LR frame count and size |

A manifest written for three short test-pattern videos (trimmed to one segment per split, and `config` shortened):

```json
{
  "format": "obssplat_dataset",
  "format_version": 1,
  "mode": "hr",
  "split_by": "video",
  "guard_seconds": 0.0,
  "created_utc": "2026-12-14T18:46:24Z",
  "align": 16,
  "stats": {
    "train_segments": 1,
    "val_segments": 2,
    "test_segments": 2,
    "dropped": {},
    "seconds": 5.036
  },
  "config": {
    "mode": "hr",
    "max_height": 0,
    "align": 16,
    "format": "jpg",
    "segment_seconds": 3.0,
    "stride_seconds": 10.0,
    "min_frames": 32,
    "eval_frames": 32,
    "split_by": "auto",
    "seed": 1
  },
  "splits": {
    "train": [
      {
        "name": "cam01_s000_f00000",
        "path": "train/cam01_s000_f00000",
        "frames": 90,
        "height": 352,
        "width": 640,
        "fps": 30.0,
        "fps_class": "lo",
        "format": "jpg",
        "source_video": "cam01.mp4"
      }
    ],
    "val": [
      {
        "name": "cam03_s000_f00032",
        "path": "val/cam03_s000_f00032",
        "frames": 32,
        "height": 352,
        "width": 640,
        "fps": 30.0,
        "fps_class": "lo",
        "format": "png",
        "source_video": "cam03.mp4"
      }
    ],
    "test": [
      {
        "name": "cam02_s000_f00032",
        "path": "test/cam02_s000_f00032",
        "frames": 32,
        "height": 352,
        "width": 640,
        "fps": 30.0,
        "fps_class": "lo",
        "format": "png",
        "source_video": "cam02.mp4"
      }
    ]
  }
}
```

## Fine-tuning recipes

A recipe is a TOML or JSON file that [`load_config`](/reference/python/data-and-finetuning#load-config-and-save-config) and `obssplat finetune --config` turn into a [`FinetuneConfig`](/reference/python/data-and-finetuning#finetuneconfig). Top-level keys are `FinetuneConfig` fields; the tables `[degrade]`, `[lora]` and `[logging]` hold the fields of `DegradeConfig`, `LoraConfig` and `LoggerConfig`. Every key is optional except `weights`, `out_dir` and the data (`data`, or both `lr_data` and `hr_data`); an unknown key is an error. TOML has no null value: leave a key out to keep a `None` default. Command-line flags given with `--config` replace the recipe's values. A run saves its resolved configuration to `<out_dir>/finetune_config.json` with the same structure, so that file is itself a recipe (with `--resume`, it continues the run). On Python 3.10, TOML is read with `tomli`, which the package installs.

The repository has five recipes in [`examples/`](https://github.com/latrixlabs/obs-splat/tree/main/examples): `finetune_domain_standard.toml` (×4 on 24–60 fps footage), `finetune_hfr_multiscale.toml` (×2 to ×8 with `every = [4, 8]` on 120–240 fps footage), `finetune_lora_domain.toml` (LoRA adapter), `finetune_low_vram_16gb.toml` (`vram_preset = "16gb"`) and `finetune_paired_spatial.toml` (real LR–HR pairs). This is `finetune_lora_domain.toml` without its comments:

```toml
weights = "obssplat.safetensors"
out_dir = "runs/lora_domain"
data = "my_dataset"

scales = [4]
frames = 14
every = [1]
fps_mode = "auto"

steps = 3000
batch = 8
lr = 1e-4
lr_min = 5e-6
warmup = 300
ema_decay = 0.999
loss_charbonnier = 1.0
loss_mse = 10.0

vram_preset = "auto"
workers = 4
log_every = 50
val_every = 500
val_at_start = true
save_every = 500
preview_every = 500

[degrade]
preset = "real"
codec = true

[lora]
enabled = true
rank = 16
alpha = 16.0
dropout = 0.0
targets = ["default"]
save_merged = false

[logging]
tensorboard = true
wandb = false
wandb_project = "obssplat"
```

### Top-level keys

The [`FinetuneConfig`](/reference/python/data-and-finetuning#finetuneconfig) reference describes each key in full.

| Key | TOML type | Default | Summary |
|---|---|---|---|
| `weights` | string | required | Base weights file |
| `out_dir` | string | required | Run directory |
| `data` | string | none | Prepared dataset or raw HR clips |
| `lr_data`, `hr_data` | string | none | Raw LR and HR clips for paired training |
| `val_data`, `val_lr_data` | string | none | Held-out validation data |
| `scales` | integer or array of integers | `[4]` | Spatial scales, from 2, 4, 6, 8 |
| `frames` | integer | `14` | LR frames per clip |
| `every` | integer or array of integers | `[1]` | Source frames per LR frame step |
| `taus_per_interval` | integer | `3` | Targets between two LR frames when `every > 1` |
| `crop`, `margin` | integer | none | LR crop side and context margin |
| `fps_mode` | string | `"auto"` | `"auto"`, `"standard"` or `"hfr"` |
| `degrade` | string or table | `"real"` preset | Degradation preset name, or the `[degrade]` table |
| `paired_exposure` | float | none | Known exposure of paired clips |
| `steps` | integer | `5000` | Optimizer steps |
| `batch` | integer | `8` | Clips per step |
| `micro_batch` | integer | none | Clips per forward and backward pass |
| `lr`, `lr_min` | float | `3e-5`, `1e-6` | Peak and final learning rate |
| `warmup` | integer | `500` | Warmup steps |
| `betas` | array of two floats | `[0.9, 0.99]` | AdamW betas |
| `weight_decay` | float | `0.0` | AdamW weight decay |
| `grad_clip` | float | `1.0` | Gradient norm limit |
| `ema_decay` | float | `0.999` | EMA decay |
| `loss_charbonnier`, `loss_mse`, `loss_lpips` | float | `1.0`, `10.0`, `0.0` | Loss weights |
| `lpips_net` | string | `"alex"` | `"alex"` or `"vgg"` |
| `loss_impl` | string | `"auto"` | `"auto"`, `"triton"` or `"aten"` |
| `freeze` | string or array of strings | `[]` | Modules or prefixes to freeze |
| `freeze_until`, `unfreeze_flow_at` | integer | none | Steps that end the freeze and start RAFT training |
| `flow_lr_scale` | float | `0.1` | RAFT learning-rate multiplier |
| `device` | string | `"cuda"` | Training device |
| `vram_preset` | string | `"auto"` | `"auto"`, `"gh200"`, `"32gb"`, `"24gb"`, `"16gb"`, `"12gb"` or `"8gb"` |
| `render_chunk` | integer | none | Targets per render chunk |
| `render_checkpoint`, `encoder_checkpoint` | boolean | none | Activation checkpointing |
| `compile` | boolean | `false` | `torch.compile` the heavy modules |
| `compile_mode` | string | `"default"` | `torch.compile` mode |
| `static_shapes` | boolean | `true` | Compile for static shapes |
| `seed` | integer | `1` | Random seed |
| `workers`, `prefetch` | integer | `4`, `2` | Data loader processes and prefetch per process |
| `log_every`, `val_every`, `save_every` | integer | `50`, `1000`, `1000` | Logging, validation and checkpoint intervals |
| `export_every`, `preview_every` | integer | `0`, `0` | Weights export and preview intervals (`0` is off) |
| `val_at_start` | boolean | `false` | Validate before the first step |
| `val_max_clips`, `val_max_frames` | integer | `8`, `32` | Validation size |
| `val_degrade` | string | `"clean"` | Recorded only |
| `resume` | boolean | `false` | Continue from `checkpoints/latest.pt` |
| `max_bad_steps` | integer | `5` | Non-finite steps tolerated in a row |
| `validate_data` | boolean | `true` | Validate HR data before training |

### `[degrade]`

`preset` names the starting point (`"real"`, `"clean"`, `"camera"`, `"mild"` or `"heavy"`) and the other keys override it. `degrade = "heavy"` at the top level is the same as a table with only `preset`. See [`DegradeConfig`](/reference/python/data-and-finetuning#degradeconfig).

| Key | TOML type | Default (`real`) |
|---|---|---|
| `preset` | string | `"real"` |
| `clean`, `exposure` | float | `0.30`, `0.20` |
| `tiers` | inline table | `{ mild = 0.35, medium = 0.45, severe = 0.20 }` |
| `variable_exposure`, `night`, `unknown` | float | `0.30`, `0.15`, `0.25` |
| `exposure_factor` | array of two floats | `[0.5, 1.2]` |
| `codec` | boolean | `true` |
| `codec_on_clean` | float | `0.0` |
| `codec_tiers` | inline table | none (follow the camera tier) |
| `noise` | float | `1.0` |

### `[lora]`

| Key | TOML type | Default |
|---|---|---|
| `enabled` | boolean | `false` |
| `rank` | integer | `16` |
| `alpha` | float | `16.0` |
| `dropout` | float | `0.0` |
| `targets` | string or array of strings | `["default"]` |
| `save_merged` | boolean | `false` |

See [`LoraConfig`](/reference/python/data-and-finetuning#loraconfig).

### `[logging]`

| Key | TOML type | Default |
|---|---|---|
| `tensorboard` | boolean | `false` |
| `tb_dir` | string | `<out_dir>/tb` |
| `wandb` | boolean | `false` |
| `wandb_project` | string | `"obssplat"` |
| `wandb_name`, `wandb_entity` | string | none |
| `wandb_tags` | string or array of strings | `[]` |
| `wandb_mode` | string | `"online"` (`"online"`, `"offline"` or `"disabled"`) |

See [`LoggerConfig`](/reference/python/data-and-finetuning#loggerconfig).

## Upscale report

[`upscale_video`](/reference/python/inference#upscale-video) returns this report and `obssplat upscale` prints it as JSON:

| Key | Type | Value |
|---|---|---|
| `input`, `output` | string | Input and output paths as given |
| `input_frames` | integer | Input frames decoded |
| `output_frames` | integer | Output frames written |
| `output_size` | array | Output `[width, height]` |
| `output_fps` | string | Output frame rate as a fraction, such as `"60"` or `"60000/1001"` |
| `codec` | string | Video codec, or `"png"` for a PNG sequence |
| `audio_preserved` | boolean | Whether the input's audio was added to the output |
| `hdr_tonemapped` | boolean | Whether HDR input was tone-mapped |
| `seconds` | number | Wall time of the whole call |
| `frames_per_second` | number | `output_frames / seconds` |
| `peak_gpu_gib` | number | Peak allocated CUDA memory in GiB; CUDA only |

The CLI adds:

- `lora`: the `--lora` values as given, when adapters were used.
- `gpus` with `--gpus`: the CUDA devices used. When the video is split across several GPUs, the report also has `segments` (the number of segments), counts `input_frames` from the probed length, and has no `hdr_tonemapped` or `peak_gpu_gib`. Videos of 40 frames or fewer, of unknown length or with PNG output run on the first GPU only.
- For a directory of videos, one object `{"batch": true, "count": <n>, "videos": [<report>, ...]}`.

[`upscale_video`](/reference/python/inference#upscale-video) shows a complete report.

## Evaluation report

[`evaluate_weights`](/reference/python/evaluation-and-utilities#evaluate-weights) returns this report; `obssplat evaluate --json` prints it and `--out` writes it as indented JSON.

| Key | Type | Value |
|---|---|---|
| `weights` | string | Evaluated weights |
| `lora` | array | Adapters merged onto `weights` (empty without) |
| `lora_scale` | number or null | Default adapter scale, or null without adapters |
| `compare_weights` | string or null | Baseline weights |
| `data`, `split` | string | Evaluation data and manifest split |
| `scale`, `time_scale` | integer | Factors used (taken from the data for pairs) |
| `degrade` | string | LR profile: `"clean"`, `"camera"`, `"h264"`, or `"paired"` for paired data |
| `clips_evaluated` | integer | Clips scored |
| `total_frames` | integer | Ground-truth frames scored |
| `seconds` | number | Wall time |
| `summary` | object | Clip-averaged results (below) |
| `clips` | array | Per-clip results: `clip` (name), `frames`, and the same keys as `summary` |

`summary` and every element of `clips` have:

| Key | Present | Value |
|---|---|---|
| `model` | always | Metrics of the evaluated model |
| `bicubic` | always | Metrics of the bicubic baseline |
| `baseline` | with `compare_weights` | Metrics of the baseline weights |
| `delta_vs_bicubic` | always | `model − bicubic` for `psnr_y` and `ssim_y` |
| `delta_vs_baseline` | with `compare_weights` | `model − baseline` for `psnr_y`, `ssim_y` and `tof` |

A metrics object has `psnr_y` (dB), `ssim_y`, `tof` (lower is better) and, with LPIPS, `lpips`. Per-clip metrics are the mean over the clip's frames (`tof` over consecutive frame pairs); `summary` metrics are the mean over clips, rounded to 5 decimals. Differences are rounded to 4 decimals for `psnr_y` and 5 for `ssim_y` and `tof`. The structure, with the numbers left out:

```text
{
  "weights": "obssplat.safetensors",
  "lora": ["runs/my_lora/best.lora.safetensors"],
  "lora_scale": 1.0,
  "compare_weights": "obssplat.safetensors",
  "data": "my_dataset",
  "split": "val",
  "scale": 4,
  "time_scale": 2,
  "degrade": "clean",
  "clips_evaluated": 2,
  "total_frames": 18,
  "seconds": …,
  "summary": {
    "model": {"psnr_y": …, "ssim_y": …, "tof": …},
    "bicubic": {"psnr_y": …, "ssim_y": …, "tof": …},
    "baseline": {"psnr_y": …, "ssim_y": …, "tof": …},
    "delta_vs_baseline": {"psnr_y": …, "ssim_y": …, "tof": …},
    "delta_vs_bicubic": {"psnr_y": …, "ssim_y": …}
  },
  "clips": [
    {
      "clip": "cam03_s000_f00032",
      "frames": 9,
      "model": {…}, "bicubic": {…}, "baseline": {…},
      "delta_vs_baseline": {…}, "delta_vs_bicubic": {…}
    },
    …
  ]
}
```

## Fine-tuning run directory

[`finetune`](/reference/python/data-and-finetuning#finetune) writes into `out_dir`:

| Path | Content |
|---|---|
| `finetune_config.json` | The resolved configuration, a JSON recipe |
| `checkpoints/latest.pt` | PyTorch checkpoint for `resume`: `step`, `lora_only`, `model` and `ema` (adapter tensors only in LoRA runs), `optimizer`, `rng` (Python, NumPy, PyTorch and CUDA states), `skipped`, `bad_steps`, `best_psnr_y`, `elapsed`, `seed`, `wandb_run_id`, `config` |
| `best.safetensors` | EMA weights with the highest validation PSNR-Y; `best.lora.safetensors` in LoRA runs |
| `final.safetensors` | EMA weights at the last step; `final.lora.safetensors` in LoRA runs, and also `final.safetensors` with `save_merged` |
| `step_<N>.safetensors` | Periodic exports with `export_every` (`.lora.safetensors` in LoRA runs) |
| `train.jsonl` | One JSON object per `log_every` steps |
| `valid.jsonl` | One JSON object per validation |
| `previews/step_<NNNNNN>.png` | `LR (bicubic) \| prediction \| ground truth` panels with `preview_every` |
| `tb/` | TensorBoard event files with `logging.tensorboard` (or `logging.tb_dir`) |

Weights and adapters are exported in the formats above, with `finetuned_steps` and `finetuned_scales` in their metadata. Checkpoints and exports are written to a temporary name and renamed.

`train.jsonl` records have `step`, `loss` (mean over the logging window), `lr`, `grad_norm`, `step_s` and `data_s` (mean seconds per step for compute and for data loading), `scale`, `targets` (targets per clip in the last step), `skipped` (non-finite steps so far), `elapsed_s`, `time` (Unix time), `loss_lpips` with an LPIPS loss, and `peak_mem_gib` on CUDA. `valid.jsonl` records have `step`, `psnr_y` (dB, mean over frames), `clips`, `frames`, `scale`, `time_scale`, `seconds` and `time`.
