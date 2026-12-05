"""Vertical scratches are searched by default; tree trunks are not taken; faint-stripe removal stays horizontal."""
import numpy as np

from photorepair.scratches import ScratchConfig, destripe, detect_defects
from synth import coverage, draw_line, grain, pinstripes


def test_vertical_scratch_found():
    g, t = draw_line(grain(600, 600), (300, 20), (302, 580), 2, 0.08)
    assert coverage(detect_defects(np.dstack([g] * 3), ScratchConfig()), t) >= 0.85


def _trunks():
    g = grain(600, 600)
    for x, w, c in ((40, 15, 0.15), (120, 25, -0.15), (210, 40, 0.15), (330, 18, -0.15), (420, 30, 0.15), (520, 22, 0.15)):
        g[:, x:x + w] += c
    return np.dstack([np.clip(g, 0, 1)] * 3)


def test_forest_trunks_gain_little():
    """The old detectors already put ~0.24 % on trunk edges; the defaults must not add much."""
    rgb = _trunks()
    old = detect_defects(rgb, ScratchConfig(vertical_lines=False, wide=False, trace=False)).mean()
    assert detect_defects(rgb, ScratchConfig()).mean() - old < 0.002


def test_destripe_keeps_vertical_twig():
    g = grain(400, 400)
    g[:, 200] += 0.02                      # a faint 1 px vertical line: a twig, not a stripe
    out = destripe(np.dstack([g] * 3), ScratchConfig())[..., 0]
    assert (out[:, 200] - 0.5 * (out[:, 197] + out[:, 203])).mean() > 0.018


def test_border_pinstripe_not_taken():
    """The outermost stripe of a striped fabric has few neighbours in the density window;
    it is still a stripe, not a scratch."""
    g = grain(400, 400)
    stripes = pinstripes(400, 400, period=16, contrast=0.08) - grain(400, 400)
    g[:, 100:300] += stripes[:, 100:300]          # the fabric covers the middle only
    rgb = np.dstack([np.clip(g, 0, 1)] * 3)
    old = detect_defects(rgb, ScratchConfig(vertical_lines=False)).mean()
    assert detect_defects(rgb, ScratchConfig()).mean() - old < 0.001
