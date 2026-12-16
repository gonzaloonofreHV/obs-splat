# LoRA Adapters

A LoRA (low-rank adaptation) adapter changes selected layers of the model by a low-rank update and leaves every base weight untouched. For a layer with weight $W$, the adapter learns two small matrices $A$ and $B$ of rank $r$, and the layer computes with

$$
W' = W + \frac{\alpha}{r} \, B A
$$

An adapter for the default targets at rank 16 is 6.76 MiB, against 77.2 MiB for the full weights. You can keep one adapter per camera or domain next to a single base file, apply several at once with individual strengths, and merge them into a standalone weights file. Because the base weights stay fixed, a small dataset has less room to damage what the released model already does well.

At inference the adapter costs nothing: it is added to the weights when they are loaded, before the model is built, so the network that runs is an ordinary ObsSplat model.

## Train an adapter

Add `--lora` to any `obssplat finetune` command. Everything else on the [Fine-Tuning Guide](/finetuning/guide) applies: data, degradation, memory presets, validation and resume. A short run on the dataset from [Data Preparation](/finetuning/data-preparation):

```text
$ obssplat finetune -w obssplat.safetensors --data my_dataset -o runs/lora_smoke --lora \
    --preset 8gb --batch 2 --frames 6 --steps 6 --warmup 2 \
    --log-every 2 --val-every 3 --save-every 3 --workers 2 --lora-save-merged
LoRA enabled: rank=16, alpha=16, targets=default, modules=249, trainable=1,750,976/21,961,115 (7.97%)
step 2/6: loss=0.04846, lr=1.00e-04, |g|=0.168, 2.08s (+1.48s data), 1.62 GiB, ETA 0.2m
valid @ 3: NEW BEST PSNR-Y 36.351 dB -> best.lora.safetensors
step 4/6: loss=0.06588, lr=7.52e-05, |g|=0.268, 1.45s (+0.00s data), 12.64 GiB, ETA 0.0m
step 6/6: loss=0.07664, lr=1.00e-06, |g|=0.249, 1.42s (+0.00s data), 1.62 GiB, ETA 0.0m
valid @ 6: NEW BEST PSNR-Y 36.352 dB -> best.lora.safetensors
{
  "status": "finished",
  "step": 6,
  "out_dir": "runs/lora_smoke",
  "final_weights": "runs/lora_smoke/final.lora.safetensors",
  "best_weights": "runs/lora_smoke/best.lora.safetensors",
  "best_psnr_y": 36.35153954799181,
  "elapsed_s": 12.858,
  "merged_weights": "runs/lora_smoke/final.safetensors"
}
```

The first line counts the adapter's 1,750,976 parameters against the total of the wrapped model, which is the 20,210,139 base parameters plus the adapter. The run directory:

| File | Bytes |
|---|---:|
| `best.lora.safetensors` | 7,084,184 |
| `final.lora.safetensors` | 7,084,184 |
| `final.safetensors` (from `--lora-save-merged`) | 80,977,988 |
| `checkpoints/latest.pt` | 28,728,263 |

A real run uses the full defaults, for example:

```bash
obssplat finetune -w obssplat.safetensors --data ./my_dataset -o ./runs/my_lora \
  --lora --lora-rank 16 --steps 3000 --tensorboard
```

[`examples/finetune_lora_domain.toml`](https://github.com/latrixlabs/obs-splat/blob/main/examples/finetune_lora_domain.toml) is a complete LoRA recipe as a config file ([Configuration files](/finetuning/guide#configuration-files)).

### What changes with `--lora`

| Aspect | Full fine-tuning | LoRA |
|---|---|---|
| Trained parameters | Every parameter except RAFT | Only the adapter tensors `lora_A` and `lora_B` |
| Default learning rate on the command line | 3e-5 | 1e-4 |
| Optimizer state and EMA | All parameters | Adapter tensors only |
| Exported files | `best`, `final`, `step_<N>` `.safetensors` | The same names ending in `.lora.safetensors` |
| `checkpoints/latest.pt` | Model, EMA and optimizer | Adapters, their EMA and their optimizer state |
| `--freeze` | Freezes modules | Freezes the adapters inside those modules |
| `--unfreeze-flow-at` | Trains RAFT from step N | No effect |
| `--lora-save-merged` | | Also writes the merged `final.safetensors` at the end |

The adapter starts as an exact no-op: $A$ is initialized with Kaiming-uniform values and $B$ with zeros, so $BA = 0$ and step 0 is the base model. Validation and every export use the EMA of the adapter tensors.

During training, a wrapped layer computes the base output and the low-rank path separately, $Wx + \frac{\alpha}{r} B(A\,\mathrm{dropout}(x))$, so the base weight never needs a gradient. Only at load time are the two folded into one weight.

## Target layers

`--lora-targets` selects the layers that receive an adapter. Only `Linear` layers and `Conv2d` layers with `groups = 1` can be wrapped, and RAFT is excluded unless named explicitly.

| Preset | Layers | Modules (`Linear` + `Conv2d`) | Parameters at r = 16 | File at r = 16 |
|---|---|---:|---:|---:|
| `default` | Every `Linear` of the encoder, and every `Linear` and `Conv2d` of `decoder`, `fusion`, `scale_head` and `payload` | 249 (229 + 20) | 1,750,976 | 6.76 MiB |
| `decoder` | Every `Linear` and `Conv2d` of `decoder`, `fusion`, `scale_head` and `payload` | 33 (13 + 20) | 483,264 | 1.85 MiB |
| `attention` | `Linear` layers whose names contain an attention projection: `.attn.qkv`, `.attn.proj`, `.proj_q`, `.proj_k`, `.proj_v`, `.proj`, `.q`, `.k` or `.v` | 108 (108 + 0) | 645,120 | 2.50 MiB |
| `all` | Every `Linear` and `Conv2d` outside RAFT | 286 (229 + 57) | 2,413,152 | 9.29 MiB |

The counts were measured on the released weights. Parameters and file size are proportional to the rank: a linear adapter has $r \cdot (\text{in} + \text{out})$ parameters, a convolution adapter $r \cdot (C_\text{in} k_h k_w + C_\text{out})$.

- `default` adapts every linear layer of the encoder (attention projections, MLPs and the other linear projections) and the whole reconstruction path behind the splatting. It is the preset of the README and the recipes.
- `decoder` leaves the encoder and the motion head untouched. Nothing before the payload head then needs a gradient, so the encoder runs without a backward graph, as with `--freeze encoder`.
- `attention` adapts only the encoder's attention projections, all 108 of which are in the encoder.
- `all` adds the encoder's convolutions and the motion head to `default`.

Instead of a preset, pass a comma-separated list. Each entry is a preset name or a module name:

| Entry | Selects |
|---|---|
| `encoder`, `motion.trunk`, … | Modules named exactly so or below it (`motion.trunk.*`) |
| `qkv`, `conv1`, … | Modules that have the entry as one component of their dotted name |
| `flow`, `flow.…` | RAFT modules. RAFT is only adapted when an entry starts with `flow`; it then trains, and its flow is computed on the LR crop with gradients. |

```bash
obssplat finetune -w obssplat.safetensors --data ./my_dataset -o ./runs/lora_dm \
  --lora --lora-targets decoder,motion
```

A list that selects no module is an error.

## Rank, alpha and dropout

| Option | Config key | Default | Meaning |
|---|---|---|---|
| `--lora` | `enabled` | off | Train an adapter |
| `--lora-rank` | `rank` | `16` | Rank r of $A$ and $B$, at least 1 |
| `--lora-alpha` | `alpha` | `16.0` | Scale α; the update is multiplied by α / r |
| `--lora-dropout` | `dropout` | `0.0` | Dropout on the adapter's input, in [0, 1) |
| `--lora-targets` | `targets` | `default` | Preset or list of module names |
| `--lora-save-merged` | `save_merged` | off | Also export the merged `final.safetensors` |

With the defaults, α / r = 1. The update is scaled by α / r, so when you change the rank with α fixed you also change the effective step size; set α equal to r to keep the scale at 1. A higher rank can represent a larger change at proportionally larger file size.

## Adapter files

A `.lora.safetensors` file is a safetensors file with the `obssplat_lora` v1 format. It stores, in FP32, the pair `<module>.lora_A` and `<module>.lora_B` for each wrapped module: $A$ is `[r, in]` and $B$ is `[out, r]` for a linear layer, $A$ is `[r, C_in, k_h, k_w]` and $B$ is `[C_out, r, 1, 1]` for a convolution. The adapter above holds 498 tensors for its 249 modules, for example `decoder.blocks.0.conv1.lora_A` of shape `[16, 192, 3, 3]` and `decoder.blocks.0.conv1.lora_B` of shape `[192, 16, 1, 1]`.

The metadata makes the file self-describing:

| Key | Content |
|---|---|
| `format`, `format_version` | `obssplat_lora`, `1` |
| `lora_config` | JSON: `rank`, `alpha`, `dropout`, `targets`, `enabled`, `save_merged`, and the list of wrapped `modules` |
| `base_model_config` | JSON configuration of the model the adapter was trained on |
| `name`, `version` | `ObsSplat-LoRA`, and the base version with the step, for example `0.1.0+lora6` |
| `finetuned_steps`, `finetuned_scales` | Training steps and the scales trained |

[File Formats](/reference/file-formats) specifies both weight formats in full.

## Use an adapter

Every command that loads weights takes adapters:

```text
$ obssplat upscale -i small.mp4 -o small_x4.mp4 -w obssplat.safetensors \
    --lora runs/lora_smoke/final.lora.safetensors:0.8 --scale 4
{
  "input": "small.mp4",
  "input_frames": 50,
  "output": "small_x4.mp4",
  "output_frames": 50,
  "output_size": [
    1280,
    720
  ],
  "output_fps": "25",
  "codec": "h264",
  "audio_preserved": false,
  "hdr_tonemapped": false,
  "seconds": 2.104,
  "frames_per_second": 23.767,
  "peak_gpu_gib": 6.024,
  "lora": [
    "runs/lora_smoke/final.lora.safetensors:0.8"
  ]
}
```

The progress line on stderr is omitted. The report lists the adapters that were applied.

| Interface | How to pass adapters |
|---|---|
| `obssplat upscale` | `--lora PATH[:SCALE]`, repeatable; `--lora-scale` sets the default scale |
| `obssplat evaluate` | The same, applied to `--weights` only; `--compare` loads its weights without adapters ([Evaluation](/finetuning/evaluation)) |
| `obssplat merge-lora` | The same; `--scale` sets the default scale |
| `obssplat ui` | `--lora PATH`: the adapter used when none is uploaded in the Web Studio, which also has its own adapter upload and strength slider |
| `obssplat.load_model` | `lora=` and `lora_scale=` |

```python
import obssplat

model = obssplat.load_model(
    "obssplat.safetensors",
    lora="./runs/my_lora/final.lora.safetensors",
    lora_scale=1.0,
)
```

`lora` accepts a path, a `"path:scale"` string, a `(path, scale)` tuple, or a list of any of these.

### Scale and stacking

The scale $s$ multiplies an adapter's update, $W' = W + s \cdot \frac{\alpha}{r} BA$. At 1.0 the adapter applies as trained, 0.5 applies half of the change, and 0 none of it. A trailing `:SCALE` is split off a path only when it parses as a number and the whole string is not an existing file, so file names that contain a colon still work.

Several adapters are merged one after another into the same weights:

$$
W' = W + \sum_i s_i \, \frac{\alpha_i}{r_i} \, B_i A_i
$$

Because the updates add, the order of the adapters does not change the result beyond floating-point rounding. Adapters may have different ranks, alphas and targets; each must have been trained on the same model configuration as the base.

```bash
obssplat upscale -i camera.mp4 -o camera_x4.mp4 -w obssplat.safetensors \
  --lora ./runs/style_a/final.lora.safetensors:0.7 \
  --lora ./runs/camera_b/final.lora.safetensors:0.5
```

## Merging

Adapters are merged into the weights when they are loaded, not applied as an extra branch at run time. `load_model` reads the base state dict, adds each adapter's update in FP32, and only then builds the model. The GPU backends and the CPU kernels pack these weights exactly as they pack the released file, so an adapted model runs at the speed of the base model, with no extra layers, memory or kernel launches. The update is computed in FP32 because the base weights are stored in FP32; adding a rounded update would change the result, while an FP32 merge leaves the merged weights within FP32 rounding of $W + s \frac{\alpha}{r} BA$. Inference then applies the same precision policy to the merged weights as to the released ones ([Numerics & Precision](/architecture/numerics-and-precision)).

For a linear layer the merged weight is $W + s \frac{\alpha}{r} BA$; for a convolution each kernel element gets $s \frac{\alpha}{r} \sum_k B_{o,k} A_{k,i,h,w}$, which is again an ordinary convolution kernel of the same shape. The merge is exact algebra: no approximation is involved.

`obssplat merge-lora` performs the same merge once and writes the result as a standalone weights file:

```text
$ obssplat merge-lora -w obssplat.safetensors \
    --lora runs/lora_smoke/final.lora.safetensors:0.8 -o merged/obssplat_cam.safetensors
{
  "base_weights": "obssplat.safetensors",
  "adapters": [
    "runs/lora_smoke/final.lora.safetensors:0.8"
  ],
  "scale": 1.0,
  "out": "merged/obssplat_cam.safetensors",
  "size_mb": 77.23
}
```

`scale` in the summary is the default for adapters given without `:SCALE`. The output is an ordinary ObsSplat v1 weights file with the same 967 tensors as the base. Its metadata version is `<base version>+lora` (`0.1.0+lora` here), or the value of `--version`. It is written to a temporary file and renamed when complete.

| Option | Default | Meaning |
|---|---|---|
| `-w`, `--weights` | `$OBSSPLAT_WEIGHTS`, then the cached download | Base weights |
| `--lora` | required, repeatable | `PATH` or `PATH:SCALE` |
| `--scale` | `1.0` | Scale of adapters given without `:SCALE` |
| `-o`, `--out` | required | Output file |
| `--version` | `<base version>+lora` | Version string in the metadata |

`--lora-save-merged` during training writes the same kind of file at the end of the run, from the EMA adapter at scale 1.0, with the metadata `lora_merged = "true"` and version `0.1.0+lora<step>`. In the run above, merging `final.lora.safetensors` with `merge-lora` instead gave a file whose tensors differ from that `final.safetensors` by at most 1.5e-8 (in 85 of 967 tensors), because the training run merged on the GPU and `merge-lora` merges on the CPU.

Keep the adapter when you want to switch, scale or stack it at load time. Merge it when you distribute a single model, or for tools that take only a weights file.

## Inspect an adapter

`obssplat info --lora` reads an adapter's metadata:

```text
$ obssplat info -w obssplat.safetensors --lora runs/lora_smoke/final.lora.safetensors
ObsSplat 0.1.0 | Python 3.12.3 | PyTorch 2.15.0a0+875d815502.nv26.10
CPU:     aarch64 (72 logical cores) | backend=grace_arm64_sve_neon
Triton:  3.8.0 (gluon=available)
Logging: tensorboard=available, wandb=available
FFmpeg:  available (encoders: h264, h265, av1)
GPU[0]:  NVIDIA GH200 480GB (sm_90, 95.0 GiB, backend=hopper_sm90)
Weights: obssplat.safetensors (77.2 MB, v0.1.0, encoder=rvrt128_iart, scale_head=learned, exposure=global)
LoRA:    runs/lora_smoke/final.lora.safetensors (6.76 MB, r=16, alpha=16, modules=249, targets=default, base=rvrt128_iart)
```

With `--json`, the `lora` object has `path`, `size_mb`, `name`, `version`, `format_version`, `rank`, `alpha`, `targets`, `modules` (the count) and `base_encoder`:

```json
{
  "path": "runs/lora_smoke/final.lora.safetensors",
  "size_mb": 6.76,
  "name": "ObsSplat-LoRA",
  "version": "0.1.0+lora6",
  "format_version": "1",
  "rank": 16,
  "alpha": 16.0,
  "targets": [
    "default"
  ],
  "modules": 249,
  "base_encoder": "rvrt128_iart"
}
```

`info` only describes the file; it does not check the adapter against the weights given with `-w`.

## Compatibility checks

Each time an adapter is applied, in `load_model`, `upscale`, `evaluate` and `merge-lora`, it is checked against the base weights, and loading stops with an error at the first mismatch:

| Check | Error message |
|---|---|
| The file is an adapter | `... is not an ObsSplat LoRA file (format ..., expected 'obssplat_lora')` |
| Its format version is supported | `...: unsupported LoRA format version ...` |
| `base_model_config` equals the configuration of the base weights | `LoRA adapter was trained on a different model config than the provided base weights` |
| Every `lora_A` has its `lora_B` | `missing <module>.lora_B matching <module>.lora_A` |
| The base has each target weight | `base weights lack target tensor <module>.weight` |
| The update has the target's shape | `LoRA delta shape (...) != base <module>.weight shape (...)` |

The configuration check identifies the architecture, not a particular set of weights. An adapter trained on top of a fine-tuned model passes the check against the released weights too, but it was trained to correct the fine-tuned weights. Apply an adapter to the weights it was trained on.

Next: [Evaluation](/finetuning/evaluation).
