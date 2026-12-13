# AGENTS.md

Guide for AI coding agents (and humans) working on this repository. Read it before changing
anything. User-facing documentation is in [README.md](README.md); GPU setup in [GPU.md](GPU.md).

## What this is

A local, offline pipeline that restores scans of old black-and-white photos and film negatives
(1970s family photos): removes scratches, dust, dense faint stripes and grain, then optionally
colorizes. One entry point, `restore.py` (wrapped by `restore.sh`), processes `Job/In/` into
`Job/Albums/` (finished photos) and `Job/Out/` (comparisons, intermediate layers, logs).

## The rule that decides every trade-off

**Fidelity over beauty. An altered face is worse than a remaining scratch.**

- Never invent or redraw content. Eyes (with brows), nose and mouth are never inpainted by a
  generative model; inside them only non-generative brightness clamping is allowed.
- Prefer subtracting a defect (as `compensate.py` and `destripe` do) over cutting it out and
  inpainting.
- Real detail must survive: tree branches, fabric patterns, lace, pinstripes, eyelashes,
  earrings, moles, catchlights. A dark spot on a face may be a real mole.
- Generative face restoration (CodeFormer) is off by default and must stay off by default:
  the owner rejected its look ("drawn", younger faces). Strong denoise on faces is rejected too
  (default 20 % on faces, 70 % on background; more makes skin look like rubber).
- When unsure whether something is a defect, leave it.

## Commands

```bash
./setup.sh                      # once: uv, Python 3.12, venv in ~/.venvs/photorepair, models (~2.8 GB)
./setup.sh --test-models        # environment + only the 2 models the tests need (~450 MB)
PY=~/.venvs/photorepair/bin/python

VIRTUAL_ENV=~/.venvs/photorepair uv pip install -r requirements-dev.txt
$PY -m pytest -q                # ~1 min on 16 cores; must pass before every commit

./restore.sh Job/In/024.jpg --crop 0.4,0.4,0.15,0.15   # fast real check on a fragment (~1 min)
./restore.sh --help             # all options
```

`uv` lives in `~/.local/bin` if `setup.sh` installed it. Always use the venv's Python, not the
system one. The machine it was developed on is CPU-only (16 cores, 30 GB RAM): a full photo
takes ~6–9 minutes, so test on `--crop` fragments, not whole scans.

## Layout

| Path | What it is |
|---|---|
| `restore.py` | CLI, the per-photo pipeline (`process()`), parallel jobs, progress screen, album output |
| `photorepair/compensate.py` | layer 0c: subtract the brightness thin scratches add, at scan resolution ("wet scan") |
| `photorepair/scratches.py` | layer 0/1: `destripe`, classic defect detector `detect_defects`, `ScratchConfig` (all thresholds) |
| `photorepair/scratch_net.py` | BOPBTL scratch-detection network (architecture ported from Microsoft, MIT) |
| `photorepair/scratch_extra.py` | network on a 2× copy, blob rims, non-generative line clamping in protected zones |
| `photorepair/scratch_wide.py` | layer 1w: wide soft-edged abrasions (network on a 2× smaller copy) |
| `photorepair/scratch_trace.py` | layer 1t: follows detected scratch pieces past their ends |
| `photorepair/rounds.py` | layer 2c: repeat detect → inpaint rounds, stop criteria |
| `photorepair/layers.py` | layers 2–6: LaMa inpaint, SCUNet denoise, faces (YuNet, CodeFormer), tones, DDColor |
| `photorepair/albums.py` | output layout `Job/Albums/<album>/{Preview,Restored,Scans}`, previews |
| `photorepair/common.py` | image I/O, device selection (`set_device`), model paths, tiling (`run_tiled`) |
| `photorepair/progress.py` | stage/tile progress hooks used by the progress screen |
| `photorepair/ddcolor/` | vendored DDColor (Apache-2.0); avoid editing |
| `tests/` | pytest on synthetic images; `tests/synth.py` draws grain, scratches, arcs, textures |
| `tools/gpu_check.py` | CPU vs GPU comparison of every network; `tools/rangezip.py` used by setup |
| `docs/design/` | design and plan of the scratch-removal work: why the layers are built this way (history; completed) |
| `models/` | weights, downloaded by `setup.sh`, never committed |
| `Job/` | the owner's private scans and results, never committed |

The pipeline order with what each layer does is the table in README, "How it works"; the stage
numbers there match the comments and `P.stage(n)` calls in `restore.py: process()`.

## Conventions

- **Scales.** Detectors are tuned on a ~1280 px working copy; the main working size is 2560 px
  (`--max-size`); results are upscaled back to scan resolution (scans are ~5600×3700).
  Any pixel size in a detector refers to the 1280 px copy; `restore.py` rescales via
  `detect_scaled` / `wide_scaled`. Keep new thresholds in that convention.
- **Images** are `float32` numpy arrays in [0, 1], RGB (`load_image` / `save_image` in
  `common.py`). Defect masks are `uint8` HxW with 1 = defect (`detect_defects`); check a function's docstring
  before assuming 0/1 vs 0/255. Synthetic test coordinates are (x, y); angles
  in degrees with y pointing up (same as `scratches._line_kernel`).
- **Tunables** go into the config dataclasses (`ScratchConfig`, `FaceConfig`, `ToneConfig`) with
  a comment saying what the value means, and get a CLI flag in `parse_args` if the user may
  need to change them. Every new layer gets a `--no-<layer>` switch.
- **Intermediate results** are saved to `Job/Out/steps/<album>/<name>/` (`1_mask.png` is the
  detected defects). Keep this when adding a layer: it is how changes are judged.
- **Device.** Networks go through `common.device()`; never hard-code `cuda` or `cpu`.
  Results must stay identical regardless of `--jobs` / `--threads`.
- **Language.** Everything in the repository is English: code, comments, docs, commit messages.
  (The owner talks to agents in Russian; that does not change the repository language.)
- **Comments** explain *why* (what was measured, which photo broke) — keep that style.
- Dependencies are pinned in `requirements.txt`. If you add one, pin it and make sure
  `./setup.sh` on a clean machine still works. New model weights: add a `fetch` line with the
  SHA-256 in `setup.sh` and a row to README, "Models and licenses" (check the license).

## Verifying a change

1. `pytest` passes. Tests pin both sides: what a detector must find **and what it must leave
   alone** (texture, object edges, tree trunks, flat bright objects). A negative test that
   starts failing is a regression even if more scratches are found.
2. For a new detection behaviour, add a synthetic test in `tests/` with `tests/synth.py`.
3. Real check: run `--crop` fragments of real scans before and after the change and compare
   `Job/Out/<name>_crop_compare.jpg` and `steps/.../1_mask.png`. Look specifically at faces,
   eyes, fabric texture and thin real lines. The owner judges results visually; do not claim an
   improvement without having looked.
4. A full photo run (`./restore.sh Job/In/<file>`) only once crops look right.

## Privacy

`Job/` holds private family photos. Never commit, upload or send them anywhere (no cloud vision
models, no pasting into issues). Tests use synthetic images only. Photo names (e.g. `080`) may
appear in comments as references; the images themselves never leave the machine.

## Git workflow

- Work on a branch (`feat/…`, `fix/…`, `chore/…`, `docs/…`), merge into `main` with
  `git merge --no-ff`; commit messages: short imperative summary, prefixed by the area when
  useful (`Scratch compensation: …`, `CI: …`).
- GitHub Actions (`.github/workflows/tests.yml`) runs `setup.sh --test-models` and pytest on
  every push; keep it green.
- Do not commit `models/`, `Job/`, virtual environments or editor/agent folders (see `.gitignore`).
