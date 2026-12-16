# Real-World Results

The target of ObsSplat is real camera footage, with exposure blur, sensor noise, camera processing and lossy codecs. This page measures it on three kinds of degraded input:

- A degradation board: fixed windows of Adobe240 valid with eight degradation profiles, from clean to a simulated night-time security camera.
- Real motion blur: BSD, blurred and sharp frames captured at the same time.
- License-plate OCR: FANVID, where an OCR model reads the same plate on the ground truth and on the output.

Two references appear in the tables. ObsSplat-Adobe has the same architecture as ObsSplat and was trained on clean Adobe240 only. Bicubic is the MATLAB-compatible bicubic upscale of the nearest input frame. ObsSplat was trained on our private dataset. The profiles, sets and metrics are described under [Methodology](#methodology).

## Degradation board

PSNR-Y Average in dB on the 64-window ×4 board, higher is better:

| Model | clean | exp3 | exp7 | noise | H.264 | H.265 | security | night |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ObsSplat-Adobe | 32.72 | 30.43 | 27.80 | 25.97 | 25.81 | 25.55 | 24.96 | 23.63 |
| ObsSplat | 32.56 | 32.49 | 31.44 | 28.62 | 26.93 | 26.50 | 26.83 | 25.84 |
| ObsSplat − ObsSplat-Adobe | −0.16 | +2.06 | +3.64 | +2.65 | +1.12 | +0.95 | +1.87 | +2.21 |

<BenchChart id="board-psnr" />

ObsSplat is ahead on all seven degraded profiles and 0.16 dB behind on clean input. The largest gains are on exposure blur (+3.64 dB on exp7) and sensor noise (+2.65 dB). The codec profiles gain the least, +1.12 dB on H.264 and +0.95 dB on H.265. Night is the lowest-scoring profile for both models.

LPIPS (AlexNet) Average on the same board, lower is better:

| Model | clean | exp3 | exp7 | noise | H.264 | H.265 | security | night |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ObsSplat-Adobe | 0.1064 | 0.1827 | 0.2804 | 0.5648 | 0.4504 | 0.4495 | 0.4926 | 0.5836 |
| ObsSplat | 0.1169 | 0.1194 | 0.1464 | 0.2103 | 0.3911 | 0.4148 | 0.3633 | 0.4109 |

ObsSplat-Adobe has the lower LPIPS on clean input. ObsSplat has the lower LPIPS on the other seven profiles; the largest differences are on noise (0.5648 against 0.2103) and at night (0.5836 against 0.4109).

## Other scales

One set of weights renders ×2, ×4, ×6 and ×8. The ×2, ×6 and ×8 boards use the same 64 windows, with the low-resolution input made at their own scale. PSNR-Y Average in dB:

| Scale | Input size | clean | exp7 | noise | H.264 | security | night |
|---|---|---:|---:|---:|---:|---:|---:|
| ×2 | 640×360 | 35.55 | 33.48 | 31.39 | 30.03 | 29.60 | 27.80 |
| ×4 | 320×180 | 32.56 | 31.44 | 28.62 | 26.93 | 26.83 | 25.84 |
| ×6 | 213×120 | 29.95 | 29.34 | 26.55 | 25.30 | 25.21 | 24.55 |
| ×8 | 160×90 | 28.26 | 27.86 | 25.33 | 24.25 | 24.20 | 23.71 |

## Real motion blur

BSD records blurred and sharp frames of the same scene at the same time through a beam splitter. The input is the blurred frames downscaled ×4; the ground truth is the sharp frames; the time factor is ×1. With known exposure the model receives the exposure of the blurred frames; with unknown exposure it receives none. Bicubic does not use the exposure.

| Setting | Model | Exposure | PSNR-Y | SSIM-Y | LPIPS |
|---|---|---|---:|---:|---:|
| 2ms16ms | Bicubic | — | 26.81 | 0.8037 | 0.4018 |
| 2ms16ms | ObsSplat | known | 32.37 | 0.9225 | 0.1764 |
| 2ms16ms | ObsSplat | unknown | 32.09 | 0.9191 | 0.1834 |
| 3ms24ms | Bicubic | — | 26.72 | 0.8036 | 0.4011 |
| 3ms24ms | ObsSplat | known | 31.97 | 0.9173 | 0.1713 |
| 3ms24ms | ObsSplat | unknown | 31.82 | 0.9156 | 0.1755 |

With known exposure, ObsSplat is +5.56 dB above bicubic on 2ms16ms and +5.25 dB on 3ms24ms. Knowing the exposure helps on both settings, on all three metrics. Without it, ObsSplat is still more than 5 dB above bicubic on both settings.

## License-plate OCR

PSNR does not show whether a plate is read correctly, or drawn sharp but with the wrong characters. Here an OCR model reads the same plate on the ground truth and on the output, and three rates are reported:

- Character accuracy: the share of plate characters read correctly.
- Exact reads: the share of plate frames whose whole plate is read correctly.
- Confident-wrong characters: the share of characters read with high confidence that are not on the plate.

FANVID, 209 clips with 5,522 plate frames and 36,288 scored characters, ×4 in space and ×2 in time. All values are in percent.

| Input | Character accuracy, bicubic | Character accuracy, ObsSplat | Exact reads, bicubic | Exact reads, ObsSplat | Confident-wrong, bicubic | Confident-wrong, ObsSplat |
|---|---:|---:|---:|---:|---:|---:|
| clean | 45.6 | 83.3 | 10.8 | 51.3 | 2.38 | 1.29 |
| H.264 | 17.2 | 18.2 | 1.2 | 1.2 | 1.15 | 2.48 |
| security | 11.0 | 15.4 | 0.2 | 0.9 | 0.85 | 1.74 |
| night | 6.0 | 9.4 | 0.0 | 1.7 | 0.37 | 1.39 |

The OCR's ceiling is its result on the clean ground truth: 100.0% character accuracy by construction, 78.9% exact reads and 0.42% confident-wrong characters.

<BenchChart id="ocr-fanvid-char" />

On clean input ObsSplat raises exact plate reads from 10.8% to 51.3% and character accuracy from 45.6% to 83.3%, and lowers the confident-wrong rate from 2.38% to 1.29%.

On degraded input the result is different. Character accuracy on H.264 is close to bicubic's (18.2% against 17.2%), and higher on security (15.4% against 11.0%) and at night (9.4% against 6.0%). The confident-wrong rate is higher than bicubic's on all three degraded profiles: 2.48% against 1.15% on H.264, 1.74% against 0.85% on security, and 1.39% against 0.37% at night.

<BenchChart id="ocr-fanvid-confident-wrong" />

### The open problem

On input where the plate cannot be read, ObsSplat draws a confident character more often than bicubic does. For a model that puts fidelity first, this is the main open problem of the real-world results. Characters that ObsSplat renders on small plates, or on text in heavily compressed or night footage, should not be relied on without the input frames.

### Plate width and frame type

Character accuracy on clean input, in percent, by the plate's width in the low-resolution frame and by frame type. Intermediate frames are the frames ObsSplat creates between input frames; bicubic repeats the nearest input frame there.

|  | Under 12 px | 12 to 20 px | 20 px and wider | Keyframes | Intermediate frames |
|---|---:|---:|---:|---:|---:|
| Plate frames | 75 | 1,150 | 4,297 | 2,836 | 2,686 |
| Bicubic | 1.5 | 11.6 | 54.7 | 46.3 | 45.0 |
| ObsSplat | 12.6 | 58.5 | 90.6 | 83.6 | 83.0 |

Plates 12 to 20 pixels wide in the input gain the most, from 11.6% to 58.5%. Intermediate frames are read almost as well as keyframes (83.0% against 83.6%).

## Methodology

**Model runs.** The released weights, one forward pass per window, no test-time augmentation, the streaming encoder window of 20 input frames with a halo of 2, and IEEE FP32 geometry. All runs used one NVIDIA GH200 480GB. Low-resolution inputs are made with the MATLAB-compatible bicubic downscale of the [protocol](/performance/protocol-results#methodology), rounded to `uint8` after each axis, and outputs are quantized to `uint8` before scoring. PSNR-Y, SSIM-Y and LPIPS (AlexNet) are the protocol metrics.

**The board.** The 16 Adobe240 validation videos with four evenly spaced windows per video: 64 windows of 105 ground-truth frames at 1280×720. Each window gives 14 input frames, ×4 in space and ×8 in time. Average is the protocol's Average subset, pooled over all windows. On the exposure profiles the model receives the profile's exposure. The ObsSplat-Adobe and ObsSplat rows use the same windows and the same degraded inputs.

**Degradation profiles.** Each profile is a fixed setting. The noise seed is derived from the window and the profile name, so every model sees the same input.

- exp n is the mean of n consecutive 240 FPS ground-truth frames in linear light, before the bicubic downscale. At the first and last keyframe of a window the exposure window is shortened to the frames that exist.
- The camera path is inverse white balance, an RGGB mosaic, Poisson-Gaussian noise, demosaicing, white balance, conversion to sRGB, temporal denoising (3DNR) and sharpening.
- The codec is a real FFmpeg encode without B-frames, with preset `medium`.

| Profile | Exposure | Camera | Codec |
|---|---|---|---|
| clean | 1 frame | — | — |
| exp3 | 3 frames | — | — |
| exp7 | 7 frames | — | — |
| noise | 1 frame | shot noise 0.004 | — |
| H.264 | 1 frame | — | H.264, CRF 30, GOP 32 |
| H.265 | 1 frame | — | H.265, CRF 34, GOP 60 |
| security | 3 frames | shot noise 0.003, 3DNR 0.3, sharpening 0.8 | H.264, CRF 28, GOP 32 |
| night | 7 frames | shot noise 0.012, 3DNR 0.5, sharpening 0.8 | H.265, CRF 32, GOP 60 |

**Other scales.** The ×2, ×6 and ×8 boards crop the ground truth to a multiple of the scale (1278×720 at ×6) and run six of the eight profiles.

**Real blur.** The test sequences of the BSD settings 2ms16ms and 3ms24ms: 20 sequences and 3,000 frames per setting, captured at 15 FPS. Known exposure is the blurred frames' exposure as a fraction of the 66.7 ms frame interval: 0.24 for 2ms16ms and 0.36 for 3ms24ms. All frames are scored and pooled over the sequences.

**OCR.** [fast-alpr](https://github.com/ankandrew/fast-alpr) reads the plates, with the YOLOv9 plate detector `yolo-v9-s-608-license-plate-end2end` and the CCT OCR model `cct-s-v2-global-model`. The procedure keeps the OCR's own errors out of the measurement:

- The detector runs on the ground truth only. The ground-truth plate box is cropped from every output, so a missed detection cannot hide a reading error.
- The labels are FANVID's plate texts. Only the characters that the OCR reads correctly on the ground truth are scored, which is why character accuracy on the ground truth is 100% by construction.
- An exact read matches the whole label. A confident-wrong character is one read with a confidence of at least 0.9 that replaces or adds to a label character, after alignment, as a share of the scored characters.

The FANVID input is every second frame, downscaled ×4; ObsSplat renders all frames, and the frames between inputs are the intermediate frames. The H.264, security and night inputs use the board's profiles. The FANVID clips run at about 30 FPS, so the 3- and 7-frame exposure windows of the security and night profiles cover far more motion there than at 240 FPS on the board.
