# Running on an NVIDIA GPU

This guide sets up filmscan-restore on a Linux machine with an NVIDIA card, checks that the GPU
path works, and says what to report back. It is written to be followed step by step by a person
or by an AI coding agent: every step has the exact command, the expected result, and what to do
if the result is different.

**Status:** GPU support has been tested only on CPU-only machines so far (there the output is
byte-identical to the CPU-only version). The CUDA path itself has not been run yet. Steps 1–4
are that first test.

## What runs where

| Part of the pipeline | Device |
| --- | --- |
| Scratch detector (BOPBTL), inpainting (LaMa), denoise (SCUNet), faces (CodeFormer), colorization (DDColor) | GPU if available, else CPU |
| Defect masks, face detection (YuNet via OpenCV), tones, file I/O | always CPU |

The device is chosen by `--device` (default `auto`: CUDA if PyTorch sees a GPU, else CPU).
The code is in `photorepair/common.py` (`set_device`, `device`, `to_tensor`); every model loader
in `photorepair/layers.py` and `photorepair/scratch_net.py` moves its model there.

## Requirements

- Linux x86_64 with an NVIDIA card and its driver installed: `nvidia-smi` lists the card.
- 8 GB of video memory or more is recommended (not measured yet; the largest tiles are
  1280×1280 px for LaMa and the scratch detector).
- `git` and `curl` (`sudo apt install git curl`). `./setup.sh` installs [uv](https://github.com/astral-sh/uv) and Python 3.12 itself if they are missing.
- About 6 GB of disk: ~2.8 GB of model weights plus PyTorch with CUDA.
- A few of your own scans (`.jpg`, `.tif`, `.png`): the repository contains no sample photos.

## Step 1. Check the driver

```bash
nvidia-smi
```

Expected: a table with the card name, its memory, and `CUDA Version: X.Y` in the header.
If the command is missing or reports an error, install or fix the NVIDIA driver first;
nothing below will use the GPU without it.

## Step 2. Install

```bash
git clone https://github.com/ndm234234/filmscan-restore.git
cd filmscan-restore
./setup.sh --gpu
```

This creates a virtual environment in `~/.venvs/photorepair` (override with `VENV=/path`),
installs PyTorch with CUDA from PyPI, and downloads the models into `models/`.
`--gpu` reinstalls torch, so it also replaces a CPU-only build that is already in the environment.

Expected line near the end:

```
PyTorch 2.x.x - CUDA available: True - <your card name>
```

If it says `CUDA available: False`, see [Troubleshooting](#troubleshooting).

## Step 3. Self-check: GPU output vs CPU output

```bash
~/.venvs/photorepair/bin/python tools/gpu_check.py
```

It builds a synthetic 768×768 test image, runs each of the five networks on it on the GPU and
then on the CPU, and compares the outputs. It takes a few minutes (the CPU half is the slow one).
Expected output format (`…` = your numbers; no GPU figures have been measured yet):

```
GPU: cuda (<card name>, <N> GB) · torch 2.x.x · CUDA 12.x

network                      max |diff|   CPU s   GPU s speed-up
scratch detector (BOPBTL)       …           …       …       …x
inpainting (LaMa)               …           …       …       …x
denoise (SCUNet)                …           …       …       …x
faces (CodeFormer)              …           …       …       …x
color (DDColor)                 …           …       …       …x

peak video memory: … GB
OK: GPU output matches CPU
```

- Pass: the last line is `OK: GPU output matches CPU`, exit code 0.
- Fail: `FAIL: GPU output differs from CPU` (some `max |diff|` is above 0.02 or not a number),
  exit code 1, or a Python traceback. Keep the full output for the report.

Small non-zero differences are normal: on recent cards PyTorch uses TF32 for convolutions.

Optional: `tools/gpu_check.py cuda:1` checks a second card; `tools/gpu_check.py cpu` compares
CPU with CPU (all diffs must be exactly 0; this tests the script itself).

## Step 4. Process real photos

```bash
cp /path/to/your/scans/*.tif Job/In/
./restore.sh
```

Expected at the start:

```
Photos: N · in parallel: 1 × M threads · device: GPU cuda (<card name>, <N> GB) · logs: Out/logs/
```

The status line under the overall progress bar shows the same device for the whole run
(green `GPU …`; a yellow `CPU` means the GPU is not used). On a GPU photos are processed one
at a time by default; `--jobs N` overrides it.

To exercise every network on one photo, including the optional face networks:

```bash
./restore.sh Job/In/<one scan> --faces --retouch --force
```

Results:

- `Job/Out/Restored/<name>.png` and `<name>_color.png`: the finished photos
- `Job/Out/<name>_compare.jpg`: before / after
- `Job/Out/logs/<name>.txt`: the log; its second line is `device: …`, the last line has the total time

Look at the compare image: it should look like a normal restoration (no black, noisy or
color-shifted areas). For the time comparison, the same photo on the CPU takes about
6–9 minutes on a 16-thread i7-14700K; `--device cpu` runs it on the CPU on your machine.

## What to report back

1. The output of `nvidia-smi` (the header lines are enough).
2. The full output of `tools/gpu_check.py`.
3. For one real photo: `Job/Out/logs/<name>.txt` and whether the result looked right.
4. Any traceback, complete.

## Options

| Option | Effect |
| --- | --- |
| `--device auto` | default: CUDA if available, else CPU |
| `--device cpu` | force the CPU |
| `--device cuda` / `cuda:1` | a specific GPU; exits with an error if PyTorch sees no CUDA GPU |
| `--jobs N` | photos processed in parallel (GPU default: 1; each process loads all networks into video memory) |

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `CUDA available: False` after `./setup.sh --gpu` | Driver missing or too old for the CUDA version of the installed torch. Compare `CUDA Version` in `nvidia-smi` with `~/.venvs/photorepair/bin/python -c "import torch; print(torch.version.cuda)"`: the driver's version must be the same or higher. Update the driver, or install a torch build for an older CUDA from https://pytorch.org/get-started/locally/ into the same environment. |
| `--device cuda: PyTorch sees no CUDA GPU (torch ...+cpu ...)` | A CPU-only torch is installed: run `./setup.sh --gpu`. |
| Status line shows yellow `CPU` on a GPU machine | Same as above: `auto` fell back to the CPU because PyTorch sees no GPU. |
| `torch.OutOfMemoryError: CUDA out of memory` | The card has too little free video memory. Close other GPU programs, make sure `--jobs` is 1, or run with `--device cpu`. Report the card's memory size. |
| `FutureWarning: torch.jit.load is deprecated` | Harmless, also printed on CPU. |
