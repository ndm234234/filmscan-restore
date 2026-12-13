# Scratch Removal ("no scratches left") Implementation Plan

> **Status: completed** (merged into `main`, released in v1.0.0). Kept as a record of how the
> scratch layers were built; do not execute it again. Deviations from this plan: the long-line
> texture exception was dropped (see commit "Test scratches across texture; drop the planned
> long-line exception"), and `tools/scratch_eval.py` / `tools/eval_crops.txt` never became part
> of the repository: real-photo checks are done with `--crop` runs, see AGENTS.md, "Verifying a change".

**Goal:** Remove the scratches the pipeline leaves today (wide abrasions, scratches found only in pieces, scratches across texture, vertical ones) fully automatically, without painting over real detail or touching facial features.

**Architecture:** Three new detection steps plug into `detect_defects` (`photorepair/scratches.py`): a wide-abrasion ridge detector, a texture-filter exception for long lines that cross a texture at its own angle, and scratch tracing that follows found segments past their ends. Vertical line search becomes default. In `restore.py` the single second pass becomes up to 3 detect → inpaint rounds that stop early.

**Tech Stack:** Python 3.12, NumPy, OpenCV, existing PyTorch models; pytest (dev only) with synthetic images.

**Spec:** `docs/design/specs/2026-12-05-scratch-removal-design.md`

## Global Constraints

- Local and CPU-only; no new runtime dependencies (pytest goes to `requirements-dev.txt` only).
- Eyes, brows, nose and mouth stay protected exactly as today (`mask &= 1 - protect`, `protected_cleanup`); CodeFormer stays off by default.
- Real detail must not be masked: tree trunks and branches, fabric pattern, lace, eyelashes, earrings, moles.
- Time per photo at most ~2–3× today's 6–9 min (one photo alone, 16 threads): target ≤ 25 min.
- Detectors work on the ~1280 px copy as today (`detect_scaled`), masks upscaled.
- Every new detector has a CLI switch to turn it off; existing flags and `.args` files keep working.
- Images in the code: grayscale `float32` 0..1, shape `(H, W)`; masks: `uint8` 0/1, same shape.
- Work on branch `feat/no-scratches`; merge to `main` only after the owner approves the results.

## Review Focus

1. A clean photo area (grain only) must gain almost no new mask: < 0.05 % of the area from all new detectors together — test in Task 1, 2, 3.
2. Vertical tree trunks and step edges in a forest must not be masked once vertical search is on — test in Task 4.
3. Pinstripe / woven fabric must not be masked while a scratch across it is — test in Task 3.
4. Compact round spots (moles, earrings, buttons) must not be taken by the wide detector — test in Task 1.
5. Tracing must stop where the line ends and must not crash at the image border — test in Task 2.

---

### Task 1: Test scaffolding and the wide-abrasion detector

**Files:**
- Create: `requirements-dev.txt` (`pytest`)
- Create: `tests/synth.py`, `tests/test_wide.py`
- Create: `photorepair/scratch_wide.py`
- Modify: `photorepair/scratch_extra.py` (`two_sided`, `ridge_mask`: new `side_d` parameter)
- Modify: `photorepair/scratches.py` (`ScratchConfig`, `detect_defects`)
- Modify: `restore.py` (`--no-wide`)

**Interfaces:**
- Produces (tests/synth.py):
  - `grain(h: int, w: int, level: float = 0.45, sigma: float = 0.02, seed: int = 0) -> np.ndarray`
  - `draw_line(g, p0: tuple[float, float], p1: tuple[float, float], width: float, contrast: float) -> tuple[np.ndarray, np.ndarray]` — adds a bright line with a Gaussian cross-profile (FWHM = `width`), returns `(image, truth)`; `truth` = pixels where the added brightness > 25 % of `contrast`.
  - `draw_arc(g, center, radius, a0_deg, a1_deg, width, contrast) -> tuple[np.ndarray, np.ndarray]` — same, along a circular arc.
  - `pinstripes(h, w, period: int = 6, angle_deg: float = 90, contrast: float = 0.06, seed: int = 0) -> np.ndarray` — grain + parallel 1-px bright stripes.
  - `coverage(mask, truth) -> float` (fraction of truth covered) and `false_rate(mask, truth) -> float` (masked pixels outside `dilate(truth, 5x5)` / image area).
- Produces (photorepair/scratch_wide.py):
  - `wide_abrasion_mask(g: np.ndarray, sigmas: tuple[float, ...] = (2.0, 3.0, 4.5, 6.0), hi: float = 3.0, lo: float = 1.5, min_len: int = 60, max_density: float = 0.04) -> np.ndarray`
- Produces (ScratchConfig): `wide: bool = True`, `wide_hi: float = 3.0`, `wide_min_length: int = 60`.

- [ ] **Step 1: Install pytest in the dev environment**

Run: `VIRTUAL_ENV=~/.venvs/photorepair uv pip install -r requirements-dev.txt`
Expected: `~/.venvs/photorepair/bin/python -m pytest --version` prints a version.

- [ ] **Step 2: Write the failing tests** (`tests/test_wide.py`, 600×600 images unless noted)

```python
def test_wide_band_covered():          # 12 px soft band, contrast 0.08, diagonal
    g, t = draw_line(grain(600, 600), (50, 80), (560, 400), width=12, contrast=0.08)
    assert coverage(wide_abrasion_mask(g), t) >= 0.85

def test_wide_arc_covered():           # curved abrasion like the 041 lapel
    g, t = draw_arc(grain(600, 600), (300, 700), 450, 60, 120, width=10, contrast=0.07)
    assert coverage(wide_abrasion_mask(g), t) >= 0.80

def test_clean_grain_untouched():
    assert wide_abrasion_mask(grain(600, 600)).mean() < 0.0005

def test_round_spot_untouched():       # mole / earring: bright and dark disc, r = 7 px
    g = grain(600, 600); cv2.circle(g, (300, 300), 7, 0.75, -1); cv2.circle(g, (150, 150), 7, 0.15, -1)
    assert wide_abrasion_mask(g)[280:320, 280:320].sum() == 0

def test_step_edge_and_trunk_untouched():   # bright 30 px vertical trunk with hard edges
    g = grain(600, 600); g[:, 280:310] += 0.15
    assert wide_abrasion_mask(g).mean() < 0.0005

def test_speed_2560():
    g = grain(1700, 2560); t = time.time(); wide_abrasion_mask(g)
    assert time.time() - t < 30
```

- [ ] **Step 3: Run to verify they fail**

Run: `~/.venvs/photorepair/bin/python -m pytest tests/test_wide.py -v`
Expected: FAIL with `ModuleNotFoundError: photorepair.scratch_wide`.

- [ ] **Step 4: Add `side_d: float = 3.0` to `two_sided` and `ridge_mask` in `photorepair/scratch_extra.py`** (the across-line offset; existing calls keep 3). Then implement `wide_abrasion_mask` in `photorepair/scratch_wide.py`:

`ridge_mask(g, sign=1.0, hi, lo, L=min_len // 2 * 2 + 1, sigmas=sigmas, max_density=max_density, dense_win=81, side_d=2.5 * max(sigmas))`, then `shape_gate(core, max_width=30, min_len=min_len)` to drop short/compact pieces, then grow each kept component over its soft edges: dilate with an ellipse of diameter `2 * round(1.5 * sigma) + 1` where sigma is the median best-sigma of that component (need `ridge_response` to also return the winning sigma per pixel — add `return_sigma: bool = False`).

- [ ] **Step 5: Run tests to verify they pass**

Run: `~/.venvs/photorepair/bin/python -m pytest tests/test_wide.py -v`
Expected: 6 passed. Tune `hi`, `lo`, `side_d` factor within the signature if needed; do not relax the asserts.

- [ ] **Step 6: Wire into `detect_defects`:** `if cfg.wide: mask |= wide_abrasion_mask(g, hi=cfg.wide_hi, min_len=cfg.wide_min_length)` (bright only; added before dust). `restore.py`: `--no-wide` sets `wide=False` in `ScratchConfig(...)`.

- [ ] **Step 7: Verify the pipeline still runs on a crop**

Run: `./restore.sh Job/In/041.tif /tmp/claude-1000/s/934218086983/scratchpad/t1 --crop 0.75,0.35,0.22,0.35 --no-color`
Expected: exit 0; `steps/041_crop/1_mask.png` shows the lapel arc covered end to end (inspect visually).

- [ ] **Step 8: Commit**

```bash
git add requirements-dev.txt tests/ photorepair/scratch_wide.py photorepair/scratch_extra.py photorepair/scratches.py restore.py
git commit -m "Detect wide soft-edged abrasions"
```

### Task 2: Scratch tracing

**Files:**
- Create: `photorepair/scratch_trace.py`, `tests/test_trace.py`
- Modify: `photorepair/scratches.py` (`ScratchConfig`, `detect_defects`), `restore.py` (`--no-trace`)

**Interfaces:**
- Consumes: `tests/synth.py` helpers (Task 1); `_block_noise` from `photorepair/scratches.py`.
- Produces: `trace_scratches(g: np.ndarray, mask: np.ndarray, lower: float = 1.5, step: int = 3, max_gap: int = 3, max_extend: int = 400, min_seed_len: int = 15) -> np.ndarray` — returns only the NEW pixels to add.
- Produces (ScratchConfig): `trace: bool = True`, `trace_lower: float = 1.5`.

- [ ] **Step 1: Write the failing tests** (`tests/test_trace.py`)

```python
def test_faded_middle_joined():   # 2 px line; middle 40 % at 1/3 contrast, seeds = the two strong ends
    g, t = faded_line(...)        # helper in the test: draw_line three times with different contrasts
    seed = detect_defects(np.dstack([g]*3), ScratchConfig(trace=False, wide=False))
    assert coverage(seed | trace_scratches(g, seed), t) >= 0.90

def test_curved_followed():       # arc radius 300 px, width 2; seed = first 25 % of it
    ...; assert coverage(seed | trace_scratches(g, seed), t) >= 0.80

def test_stops_at_line_end():     # line ends at x = 300; nothing added beyond x = 310
    ...; assert trace_scratches(g, seed)[:, 310:].sum() == 0

def test_border_no_crash():       # line running off the image edge
    ...; trace_scratches(g, seed)   # no exception

def test_grain_only_adds_little():
    g = grain(600, 600); seed = np.zeros_like(g, np.uint8); seed[300, 100:130] = 1
    assert trace_scratches(g, seed).sum() < 40
```

- [ ] **Step 2: Run to verify they fail** — `pytest tests/test_trace.py -v` → `ModuleNotFoundError`.

- [ ] **Step 3: Implement `trace_scratches` in `photorepair/scratch_trace.py`**

For each component of `mask` with length ≥ `min_seed_len` and aspect ≥ 4 (from `cv2.minAreaRect`): fit a direction with `cv2.fitLine` and its width (2 × 75th pct of the distance transform, ≥ 1). From each end, march in `step` px: at the new point take the across-line contrast = value − max of the two samples at ±(width + 2) px across (bilinear), divided by the local `_block_noise` of `g − blur3(g)`. Accept the point if contrast > `lower`; allow up to `max_gap` misses in a row; stop at `max_extend`, the image border, or after `max_gap` misses. Re-estimate the direction from the last 30 px of accepted points (follows curves). Draw accepted segments into the output with `cv2.line` of thickness = width; return output minus `mask`.

- [ ] **Step 4: Run tests to verify they pass** — 5 passed.

- [ ] **Step 5: Wire in:** in `detect_defects`, after the line, oblique, net and wide masks and before dust: `if cfg.trace: mask |= trace_scratches(g, mask, lower=cfg.trace_lower)`. `restore.py`: `--no-trace`.

- [ ] **Step 6: Crop run as in Task 1 Step 7** on `041` and `007`; inspect `1_mask.png`: scratches found in pieces are now continuous, no runaway lines across faces or sky.

- [ ] **Step 7: Commit** — `git commit -m "Trace scratches past their detected ends"`

### Task 3: Texture-filter exception for long crossing lines

**Files:**
- Modify: `photorepair/scratches.py` (`_drop_dense`, `_oblique_mask`, `_net_mask`, `ScratchConfig`)
- Create: `tests/test_texture.py`

**Interfaces:**
- Produces: `_drop_dense(mask, win, max_density, keep_long: int = 0, parallel_tol: float = 15.0, max_parallel: float = 0.3) -> np.ndarray` — `keep_long = 0` keeps today's behaviour.
- Produces (ScratchConfig): `keep_long: int = 80` (px on the 1280 copy; 0 = off).

- [ ] **Step 1: Write the failing tests**

```python
def test_scratch_across_pinstripes_kept():       # vertical pinstripes + 2 px scratch at 30 deg
    g = pinstripes(600, 600, period=6, angle_deg=90); g, t = draw_line(g, (20, 500), (580, 180), 2, 0.08)
    m = detect_defects(np.dstack([g]*3), ScratchConfig(wide=False, trace=False))
    assert coverage(m, t) >= 0.80

def test_pinstripes_not_masked():
    g = pinstripes(600, 600, period=6, angle_deg=90)
    assert detect_defects(np.dstack([g]*3), ScratchConfig()).mean() < 0.005

def test_needles_not_masked():                    # 400 random short (8-15 px) bright segments
    ...; assert detect_defects(np.dstack([g]*3), ScratchConfig()).mean() < 0.01
```

- [ ] **Step 2: Run to verify the first test fails** (the scratch is dropped as texture today).

- [ ] **Step 3: Implement the exception in `_drop_dense`:** a component that would be dropped is kept if its `minAreaRect` length ≥ `keep_long`, its aspect ≥ 8, and the area of OTHER components inside `win`-padded bbox whose angle is within `parallel_tol` degrees of its own is < `max_parallel` × total area of other components there. Pass `keep_long=cfg.keep_long` from `_oblique_mask` and `_net_mask`.

- [ ] **Step 4: Run all tests** — `pytest tests -v` → all pass (Task 1 and 2 tests included).

- [ ] **Step 5: Crop run on the 041 jacket** (Task 1 Step 7 crop): hairlines on the jacket are in the mask, the pinstripe pattern is not. `restore.py`: `--keep-long N` (0 = off).

- [ ] **Step 6: Commit** — `git commit -m "Keep long scratches that cross texture"`

### Task 4: Vertical search on by default

**Files:**
- Modify: `photorepair/scratches.py` (`ScratchConfig.vertical_lines = True`, new `destripe_vertical: bool = False`; `destripe` uses `destripe_vertical` instead of `vertical_lines`)
- Modify: `restore.py`: new `--no-vertical`; keep `--vertical` accepted (no-op, help says "default now")
- Create: `tests/test_vertical.py`

- [ ] **Step 1: Write the tests**

```python
def test_vertical_scratch_found():
    g, t = draw_line(grain(600, 600), (300, 20), (302, 580), 2, 0.08)
    assert coverage(detect_defects(np.dstack([g]*3), ScratchConfig()), t) >= 0.85

def test_forest_trunks_untouched():   # 6 trunks 15-40 px wide, hard edges, +-0.15, plus grain
    ...; assert detect_defects(np.dstack([g]*3), ScratchConfig()).mean() < 0.002

def test_destripe_horizontal_only():  # a faint vertical 1 px stripe is NOT changed by destripe
    ...; assert np.allclose(destripe(rgb, ScratchConfig()), rgb, atol=1e-6) on that column
```

- [ ] **Step 2: Run** — the first test fails today (vertical off).
- [ ] **Step 3: Change the defaults and flags as listed above.**
- [ ] **Step 4: Run all tests** — all pass.
- [ ] **Step 5: Crop run on a forest area of 041** (`--crop 0.0,0.0,0.3,0.4`): no trunks or branches in `1_mask.png`.
- [ ] **Step 6: Commit** — `git commit -m "Search vertical scratches by default"`

### Task 5: Repeated detect → inpaint rounds

**Files:**
- Modify: `restore.py` (the `for _ in range(args.second_pass ...)` loop in `process`, the `--second-pass` flag)

**Interfaces:**
- Consumes: `wide_abrasion_mask` (Task 1) via `detect_scaled`.

- [ ] **Step 1: Change the loop:** `--second-pass` default 3 (help: "up to N extra detect + inpaint rounds, stops when a round finds < 0.05 % of the area; 0 = off"). Inside a round, the gated mask is built as today; add the wide-abrasion mask of the round (`detect_scaled(img, replace(scfg, only the wide detector on — use a new helper `wide_only(cfg)` returning `replace(cfg, use_net=False, oblique=False, line_threshold=1e9, detect_dark=False, blobs=False, dust_threshold=1e9, trace=False)`), scale, skin) & (1 - protect)`) without `shape_gate`, since `shape_gate(max_width=7)` drops wide bands. Stop when `m2.mean() < 0.0005`. Step label `2c. round {k} ({pct:.2f}%)`, file `2c_pass{k}.png`; `P.detail` shows the round number.
- [ ] **Step 2: Run** `./restore.sh Job/In/041.tif <scratch>/t5 --no-color --verbose` and check the log: rounds stop early or after 3; per-round percentages fall.
- [ ] **Step 3: Commit** — `git commit -m "Repeat detection and inpainting until nothing new is found"`

### Task 6: Validation on real photos and tuning

**Files:**
- Create: `tools/scratch_eval.py` — runs `restore.py` with `--crop` for each line of a crop list and writes, per crop, one montage `source | mask overlay | result` into `<out>/eval/`.
- Create: `tools/eval_crops.txt` — `name x,y,w,h note` per line (photo names only; photos stay private).

- [ ] **Step 1: Crop list:** 041 jacket (lapel arc, hairlines), 041 forest (trunks), 041 right background band, 007 and 001 faces, 080 forehead mole and earrings, a lace area, a clean sky/wall area.
- [ ] **Step 2: Baseline:** run `tools/scratch_eval.py` on `main` (pre-change commit) into `<scratch>/eval_before`, and on the branch into `<scratch>/eval_after`.
- [ ] **Step 3: Inspect every montage visually.** Pass: no visible scratch remains in scratch crops; no change of the real detail in the texture/face crops (mole, earrings, eyes, trunks, lace intact). On failure, tune the new `ScratchConfig` values, re-run, record each change and why in the commit message.
- [ ] **Step 4: Time:** full run of 041 alone (`--jobs 1`), log time ≤ 25 min.
- [ ] **Step 5: Run all tests** — all pass.
- [ ] **Step 6: Commit** — `git commit -m "Add scratch evaluation crops and tune thresholds"`

### Task 7: Documentation and hand-over

**Files:**
- Modify: `README.md` (layer table: wide abrasions, tracing, vertical, rounds; new flags `--no-wide`, `--no-trace`, `--keep-long`, `--no-vertical`; `--second-pass` default; how to run tests)

- [ ] **Step 1: Update README.**
- [ ] **Step 2: Full run of all photos into a separate folder** (`./restore.sh Job/In <scratch>/full --force`), and show the owner before/after for 3–4 photos.
- [ ] **Step 3: Commit;** merge to `main` and push only after the owner approves.
