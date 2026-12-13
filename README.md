# filmscan-restore

Local restoration of scanned old black-and-white photos and film negatives:
scratches, dust, dense faint stripes, grain — plus optional colorization.

**Fidelity first.** The pipeline removes defects but never redraws faces: eyes, brows,
nose and mouth are protected from generative inpainting, and generative face restoration
(CodeFormer) is off by default. A remaining scratch is preferred over an invented feature.

Everything runs offline, using several neural networks in layers, each doing one narrow job.
A regular CPU is enough; an NVIDIA GPU is used automatically if there is one (see [GPU.md](GPU.md)).

## Install (once)

Tested on Ubuntu (x86_64); other Linux distributions should work the same way.
You need `git` and `curl`; everything else is installed by the setup script.

    sudo apt install git curl          # if they are not there yet
    git clone https://github.com/ndm234234/filmscan-restore.git
    cd filmscan-restore
    ./setup.sh                         # or ./setup.sh --gpu with an NVIDIA card

`./setup.sh`:

- installs [uv](https://github.com/astral-sh/uv) into `~/.local/bin` if it is missing,
  and through it Python 3.12 (no system Python or `sudo` needed);
- creates a virtual environment in `~/.venvs/photorepair` (override with `VENV=/path`) and
  installs PyTorch and the other dependencies at the pinned versions from `requirements.txt`;
- downloads the model weights (~2.8 GB) into `models/` and checks each file's SHA-256.

It is safe to run again: finished downloads are kept, an interrupted one is restarted.
`--gpu` installs PyTorch with CUDA (see [GPU.md](GPU.md)); `--skip-models` sets up the
environment only, `--test-models` downloads only what the tests need.

Requirements: ~6 GB of free disk (models + PyTorch), 8 GB of RAM or more
(about 6 GB per photo processed in parallel), any x86_64 CPU.

To update later: `git pull && ./setup.sh`.

## Usage

Put scans into `Job/In/` (subfolders are fine) and run:

    ./restore.sh                              # everything in Job/In -> Job/Out (B/W + color)
    ./restore.sh --no-color                   # B/W only
    ./restore.sh Job/In/024.jpg               # a single file
    ./restore.sh Job/In/024.jpg --crop 0.5,0.3,0.2,0.3   # quick test on a fragment
    ./restore.sh --force                      # redo photos that are already done
    ./restore.sh --help                       # all options

A subfolder of `Job/In/` is an album. Finished photos go to `Job/Albums/`, one folder per
album, the same layout inside every album:

    Job/Albums/Wedding/
        Preview/BW/080.jpg      light JPEG, long side at most 3840 px (4K): for viewing
        Preview/Color/080.jpg
        Restored/BW/080.png     B/W, 16-bit, at scan resolution: for printing
        Restored/Color/080.png  colorized version
        Scans/080.jpg           copy of the original scan

Scans lying directly in `Job/In/` go to the album `No album`. Working files stay in `Job/Out/`:

    Job/Out/Wedding/080_compare.jpg         before / after
    Job/Out/steps/Wedding/080/              intermediate layers (1_mask.png = detected defects)
    Job/Out/logs/Wedding/080.txt            processing log

`--albums DIR` puts the albums elsewhere (e.g. straight into your photo archive),
`--preview-prefix` starts preview file names with the album name (`Wedding-080.jpg`).
Previews are made only for new or redone photos; to rebuild them without processing anything:
`~/.venvs/photorepair/bin/python -m photorepair.albums [Job/Albums]`. A `--crop` test fragment
is not a photo: it is saved to `Job/Out/` only.

When a folder is processed, photos that already have a result are skipped, so you can keep
adding scans to `Job/In/` and run again. A file given explicitly is always processed. Hidden folders are ignored.

Per-photo options: put `<name>.args` next to the scan, e.g. `Job/In/080.args` containing
`--blobs --dark-blobs`.

A live progress screen shows the overall progress with an ETA, and for each photo in work
the current stage (of 8), tile progress and what exactly is being done.

## How it works

Large scans are processed at a working size of 2560 px (`--max-size`): the real sharpness of
a 35 mm negative is below that, above it there is only grain and scratches. The result is
upscaled back to the scan resolution (Lanczos) — no detail is invented.

| # | Layer | Tool |
|---|-------|------|
| 0c | Scratch compensation at scan resolution, a software "wet scan": a scratch on the film base adds brightness on top of the picture without erasing it, so that added brightness is measured along the line and subtracted — the grain, skin and fabric under the scratch stay the real ones. Only thin straight bright lines are taken: not spots or catchlights, not fabric texture; eyes, nose, mouth and earlobes are left out. What it cannot fix (dust, emulsion damage) goes on to the mask | algorithm |
| 0 | Dense faint stripes: the brightness offset of each stripe is subtracted, details are not redrawn | algorithm |
| 1 | Defect mask at two scales (1280 for large, 2560 for fine defects): horizontal, vertical and oblique scratches (a line must be brighter than both sides, so object edges are not taken), a scratch-detection network confirmed by line thinness, dust; texture filter (brick, needles, lace, pinstripes) | algorithm + BOPBTL |
| 1w | Wide soft-edged abrasions (~5–12 px bands on the 1280 copy): the scratch network on a 2× smaller copy, where they have the width it was trained on; parts thicker than an abrasion (a pocket square touching the band) are cut off | BOPBTL |
| 1t | Scratch tracing: each detected piece is followed past its ends while the line stays brighter than both sides; joins scratches found only in pieces, follows curves, stops along object edges | algorithm |
| 1a | Faces (multi-scale detection): eyes with brows, nose and mouth are never inpainted; earrings are protected; skin gets a more sensitive search | YuNet |
| 1b | Scratch-detection network on a 2× upscaled copy (sees thin scratches); dark rims of large spots | BOPBTL |
| 2 | Inpainting of the mask | LaMa |
| 2b | Thin bright lines inside protected face zones: brightness is only clamped to the neighbours, nothing is drawn; catchlights are kept | algorithm |
| 2b' | Mouth and nose: scratches across the lips and dust specks are inpainted with a narrow mask (eyes untouched) | LaMa |
| 2a | Suppression of thin bright scratches on skin (no redraw, skin brightness preserved) | algorithm |
| 2c | Up to 3 more detection + inpainting rounds on the cleaned image (line-shaped defects and wide abrasions); stops early when a round finds almost nothing | algorithm + LaMa |
| 3 | Denoise: 70 % on the background, 20 % on faces (stronger makes skin look like rubber) | SCUNet |
| 4 | Optional (`--faces`): generative face restoration — off by default, changes features | CodeFormer |
| 5 | Tone: auto levels, auto gamma for over/under-exposed frames, local contrast, clarity, gentle sharpening | algorithm |
| 6 | Colorization (`--no-color` to skip): the network predicts only color; brightness and detail come from the B/W result | DDColor (artistic + modelscope weights, averaged; near-white kept neutral) |

## Speed

On an i7-14700K VM (16 vCPU) one photo takes ~6–9 min alone. Several photos are processed in
parallel (`--jobs`, default: auto, up to 4 depending on free memory, ~6 GB per photo).
On CPUs with efficiency cores, one process with 8 threads is as fast as with 16, so 4 processes
× 4 threads give ~1.8–2.4× more photos per hour. Results are identical.

- `--jobs 1` — one photo at a time (e.g. when another heavy program is running)
- `--threads N` — threads per photo (default: cores / jobs)

## Useful options

- `--denoise 0.7`, `--face-denoise 0.2` — denoise strength on background / faces (0 = off)
- `--grain 0.3` — bring back part of the removed film grain (default 0)
- `--destripe 0.8` — stronger stripe removal (default 1.0; 0 = off)
- `--scratch-threshold 2.0` — catch more scratches (default 2.5)
- `--blobs` — large white spots (indoor shots), `--dark-blobs` — also dark blots
- `--clarity`, `--sharpen` — local contrast and sharpness (default 0.25 / 0.25)
- `--saturation 0.7` — calmer colors (default 0.9)
- `--skin-clean 0` — do not touch thin scratches on skin (default 0.5)
- `--no-mouth-clean`, `--no-face-lines`, `--no-net2x`, `--second-pass 0` — disable individual layers
- `--no-compensate` — do not subtract the brightness of thin scratches at scan resolution (they are then only inpainted)
- `--no-wide`, `--no-trace`, `--no-vertical` — disable wide-abrasion detection, scratch tracing, vertical line search
- `--second-pass 1` — one extra detection + inpainting round instead of up to 3 (faster)
- `--faces` — CodeFormer face restoration (may make faces look younger / "drawn")
- `--retouch` — additionally save `<name>_retouch` with full generative face retouching; the main result is unchanged
- `--no-auto-gamma` — do not correct over/under-exposure
- `--recolor` — only re-run colorization on finished results (seconds)
- `--max-size 0` — work at full scan resolution (slow and usually worse)
- `--no-steps` — do not save intermediate layers
- `--verbose` — plain line-by-line log instead of the progress screen

## Models and licenses

The code of this project is MIT-licensed (see `LICENSE`). Model weights are **not** part of the
repository: `./setup.sh` downloads them from their authors, and they keep their own licenses.

| Model | Used for | Source | License |
|---|---|---|---|
| LaMa (big-lama) | inpainting | [advimman/lama](https://github.com/advimman/lama) (TorchScript from Sanster/models) | Apache-2.0 |
| SCUNet | denoising | [cszn/SCUNet](https://github.com/cszn/SCUNet) | Apache-2.0 |
| BOPBTL scratch detection | scratch detection | [microsoft/Bringing-Old-Photos-Back-to-Life](https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life) | MIT |
| YuNet | face detection | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) | MIT |
| DDColor | colorization | [piddnad/DDColor](https://github.com/piddnad/DDColor) | Apache-2.0 |
| CodeFormer | only with `--faces` / `--retouch` | [sczhou/CodeFormer](https://github.com/sczhou/CodeFormer) | S-Lab License 1.0 — **non-commercial use only** |

Vendored code: `photorepair/ddcolor/` (DDColor, Apache-2.0, license included) and the network
architecture in `photorepair/scratch_net.py` (ported from Microsoft BOPBTL, MIT).

## GPU

With `./setup.sh --gpu` and an NVIDIA card, all networks (scratch detector, LaMa, SCUNet,
CodeFormer, DDColor) run on the GPU; the rest of the pipeline (masks, face detection, tones)
stays on the CPU. The device is chosen automatically and shown in the start line, on the status
line during the whole run (green `GPU cuda (…)` or yellow `CPU`) and in each photo's log.

**Setting up and testing on a GPU machine, step by step: [GPU.md](GPU.md).**

- `--device cpu` — force the CPU (e.g. if the card runs out of video memory)
- `--device cuda:1` — a specific card
- On a GPU photos are processed one at a time by default (`--jobs` overrides this).

Results on GPU and CPU may differ slightly (floating-point rounding).
To check a new machine: `~/.venvs/photorepair/bin/python tools/gpu_check.py` runs every network
on the same input on CPU and GPU and prints the difference and the speed-up.

## Development

Working on the code (by hand or with an AI coding agent): read [AGENTS.md](AGENTS.md) first.
It lists the priorities, layout, conventions and how to verify a change.

## Tests

    VIRTUAL_ENV=~/.venvs/photorepair uv pip install -r requirements-dev.txt
    ~/.venvs/photorepair/bin/python -m pytest

The tests use synthetic images (grain, scratches, abrasions, textures, tree trunks); they pin
what each detector must find and what it must leave alone. Real photos are the final check.
The tests need two of the models (`./setup.sh --test-models` fetches only those);
GitHub Actions runs them on every push
(`.github/workflows/tests.yml`).
