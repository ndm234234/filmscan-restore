"""Wide soft-edged abrasions are found; round spots, edges, flat bright objects and clean grain are not.

Sizes are those measured on the ~1280 px working copy of 041: an abrasion is ~7 px wide (FWHM),
0.15-0.3 brighter than its surroundings, with soft edges; a white shirt between jacket lapels is
~30 px wide, 0.4 brighter, with hard edges and a flat top.

The detector is the BOPBTL network on a 2x smaller copy. On these smooth synthetic bands it
answers only for faint ones (contrast <= ~0.08); the real abrasions of 041 (0.15-0.3) are traced
in full. So the positive cases below are faint bands, and the real check is a --crop run on
real scans (see AGENTS.md, "Verifying a change"); the negative cases are the contract that matters most here."""
import time

import cv2
import numpy as np

from photorepair.scratch_wide import wide_abrasion_mask
from synth import coverage, draw_arc, draw_line, grain


def test_wide_band_covered():
    g, t = draw_line(grain(600, 600), (50, 80), (560, 400), width=6, contrast=0.06)
    assert coverage(wide_abrasion_mask(g), t) >= 0.85


def test_wide_arc_covered():
    g, t = draw_arc(grain(600, 600), (300, 700), 450, 60, 120, width=6, contrast=0.06)
    assert coverage(wide_abrasion_mask(g), t) >= 0.80


def test_clean_grain_untouched():
    assert wide_abrasion_mask(grain(600, 600)).mean() < 0.0005


def test_round_spot_untouched():
    g = grain(600, 600)
    cv2.circle(g, (300, 300), 7, 0.75, -1)
    cv2.circle(g, (150, 150), 7, 0.15, -1)
    m = wide_abrasion_mask(g)
    assert m[280:320, 280:320].sum() == 0 and m[130:170, 130:170].sum() == 0


def test_step_edge_and_trunk_untouched():
    g = grain(600, 600)
    g[:, 280:310] += 0.15
    assert wide_abrasion_mask(g).mean() < 0.0005


def test_speed_2560():
    g = grain(1700, 2560)
    t = time.time()
    wide_abrasion_mask(g)
    assert time.time() - t < 30


def test_faint_band_covered():
    g, t = draw_line(grain(600, 600), (60, 520), (540, 120), width=8, contrast=0.05)
    assert coverage(wide_abrasion_mask(g), t) >= 0.80


def test_flat_hard_edged_strips_untouched():   # shirt, collar, pole: flat top, hard edges
    g = grain(600, 600)
    for x, wdt in ((100, 12), (250, 20), (420, 30)):
        g[50:550, x:x + wdt] += 0.35
    assert wide_abrasion_mask(g).mean() < 0.0005


def test_thick_blob_attached_to_band_removed():   # pocket square stuck to the 041 arc
    from photorepair.scratch_wide import _drop_thick
    m = np.zeros((200, 300), np.uint8)
    cv2.line(m, (10, 100), (290, 100), 1, 4)                       # band 4 px wide
    cv2.fillPoly(m, [np.array([[120, 102], [170, 102], [145, 150]])], 1)  # triangle hanging off it
    out = _drop_thick(m, max_width=6.0)
    assert out[100, 20:110].all() and out[100, 190:280].all()        # the band away from the blob stays
    assert out[115:150, 130:160].sum() <= 10    # the triangle is gone (its thin apex may stay)
