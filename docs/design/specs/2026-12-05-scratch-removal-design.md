# Scratch removal: no scratches left — design

Date: 2026-12-05. Status: implemented (merged into `main`, released in v1.0.0).

## Intent

The owner's main complaint about current results: scratches remain — horizontal, vertical,
diagonal. The goal is photos with no visible scratches, done fully automatically: the owner
does not mark anything by hand, only runs `./restore.sh` and judges the result
("got it / did not"). Longer processing and several passes are acceptable.

These are family photos (1970s B/W negatives). An altered face is worse than a remaining scratch.

## Goals

- No visible scratches of any direction: horizontal, vertical, oblique, curved.
- Wide soft-edged abrasions (~5–20 px on the 2560 px working copy) are removed too, not only
  1–3 px hairlines.
- Scratches crossing textured areas (forest, striped/woven fabric, lace) are removed.
- Fully automatic, local, CPU-only.

## Non-goals

- Manual or interactive marking of scratches.
- Sending photos anywhere (no cloud models), and no local vision-language model as an inspector.
- Sharpness, tones, blown highlights: separate work, later.

## Anti-goals (a failure even if scratches are gone)

- Real detail painted over: tree branches and trunks, fabric pattern, lace, eyelashes, earrings,
  moles (e.g. the mole on the bride's forehead in 080).
- Faces changed: eyes, brows, nose and mouth stay protected from generative inpainting, as now
  (brightness clamping only). No CodeFormer-style "rubber" faces.

## Constraints

- CPU VM, 16 cores, 30 GB RAM; today ~6–9 min per photo.
- Detectors are tuned on a ~1280 px copy, masks upscaled (existing design, kept).
- Default output must not get worse on photos that are already clean.

## Findings that drive the design (photo 041, right man's jacket)

1. A curved bright abrasion ~10–15 px wide across the lapel and shoulder, and a wide horizontal
   band in the background: the mask covers them only in patches, because the line detectors
   assume width ≤ 3 px (`line_max_width`, 5×5 top-hat in the oblique detector).
2. Fine hairlines on the striped jacket are detected, then dropped by the texture filter
   (`_drop_dense`): many lines nearby are taken for texture.
3. Vertical lines are not searched by default (`vertical_lines=False`); only those the oblique
   detector happens to catch are removed.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Extend the classic detectors (wide abrasions, scratch tracing, vertical) and repeat detect → inpaint → re-detect until nothing new is found | Quick visible gain, every change checkable on the owner's photos; each new defect type needs tuning |
| B (next, if A plateaus) | Fine-tune our own scratch-detector network on synthetic scratches drawn onto clean areas of the owner's scans, trained overnight on CPU | Best in textured areas; more work, success not guaranteed |
| C (rejected) | Local vision-language model inspects results and points at remaining scratches | ~5–6 GB download, hours per photo on CPU, only coarse locations |

The owner chose A, with B as the follow-up.

## How (approach A)

1. **Wide abrasion detector.** Multi-scale ridge (Hessian) response at several widths on the
   1280 px copy; keep only long, elongated, low-curvature components whose contrast stands out
   from local grain. Bright by default (as the other detectors).
2. **Scratch tracing.** For each detected line segment, estimate its direction and follow it
   past both ends with a lowered threshold, as long as the line stays consistent (same sign,
   similar width, smooth direction). Completes scratches that are found only in pieces.
3. **Texture filter exception.** A long, straight (or smoothly curved) line that runs across a
   dense area is kept: texture lines are short and many, scratches are long and few.
4. **Vertical lines on by default**, gated by the same thinness/length checks, so tree trunks
   and edges are not taken.
5. **Repeat passes.** After inpainting, run detection again (all detectors) on the cleaned image,
   up to N rounds (start with 3), stopping early when a round finds almost nothing new
   (e.g. < 0.05 % of the area). Replaces today's single fixed `--second-pass`.
6. Face protection rules stay as they are.

## Validation

- A fixed set of crops: 041 jacket and forest, 007, 001 faces, 080 (mole, earrings), plus
  textured areas (forest, lace) to catch false positives.
- For each change: mask overlay and before/after crops, inspected visually by Claude; the owner
  then judges the full photos.
- Track time per photo; my call: target at most ~2–3× today's time.

## Left to the builder

Exact thresholds, widths and stopping criteria, tuned on the validation crops; new CLI flags to
switch each new detector off.
