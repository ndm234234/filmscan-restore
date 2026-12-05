"""Scratch tracing: a scratch found only in pieces is followed past the ends of each piece."""
import numpy as np

from photorepair.scratch_trace import trace_scratches
from photorepair.scratches import ScratchConfig, detect_defects
from synth import coverage, draw_arc, draw_line, grain


def _seed(g):
    return detect_defects(np.dstack([g] * 3), ScratchConfig(trace=False, wide=False))


def _faded_line():
    """2 px line from x=40 to x=560; the middle 40 % is 4x fainter (the detector loses most of it)."""
    g = grain(600, 600)
    g, t1 = draw_line(g, (40, 300), (196, 290), 2, 0.10)
    g, t2 = draw_line(g, (196, 290), (404, 277), 2, 0.025)
    g, t3 = draw_line(g, (404, 277), (560, 267), 2, 0.10)
    return g, t1 | t2 | t3, t2


def test_faded_middle_joined():
    g, t, middle = _faded_line()
    seed = _seed(g)
    assert coverage(seed, middle) < 0.6                   # the detector alone loses most of the middle
    assert coverage(seed | trace_scratches(g, seed), t) >= 0.90


def test_curved_followed():
    g, t = draw_arc(grain(600, 600), (300, 600), 300, 30, 150, 2, 0.05)
    seed = np.zeros_like(t)
    x = np.arange(600)[None, :]
    seed[(t > 0) & ((x < 140) | (x > 460))] = 1   # only the two ends of the arc are known
    assert coverage(seed | trace_scratches(g, seed), t) >= 0.80


def test_free_extension_is_short():
    """Past the last detected piece (nothing to connect to) only a short tail is added."""
    g, t = draw_line(grain(600, 600), (40, 300), (560, 300), 2, 0.10)
    seed = np.zeros_like(t)
    seed[299:302, 250:290] = 1
    cols = np.nonzero(trace_scratches(g, seed).any(axis=0))[0]
    assert cols.min() >= 250 - 31 and cols.max() <= 290 + 31


def test_stops_at_line_end():
    g, t = draw_line(grain(600, 600), (40, 300), (300, 300), 2, 0.10)
    seed = np.zeros_like(t)
    seed[299:302, 40:150] = 1
    assert trace_scratches(g, seed)[:, 310:].sum() == 0


def test_border_no_crash():
    g, t = draw_line(grain(300, 300), (150, 150), (299, 150), 2, 0.10)
    seed = np.zeros_like(t)
    seed[149:152, 150:200] = 1
    out = trace_scratches(g, seed)
    assert out.shape == g.shape


def test_grain_only_adds_little():
    g = grain(600, 600)
    seed = np.zeros_like(g, np.uint8)
    seed[300, 100:130] = 1
    assert trace_scratches(g, seed).sum() < 40


def test_does_not_follow_rim_along_object_edge():
    """A thin bright rim along the edge of a tree trunk (dark forest left, lighter bark right)
    is real detail: a short piece of it may be detected, but tracing must not run along it."""
    g = grain(600, 600)
    g[:, 300:] += 0.25
    g, t = draw_line(g, (301, 0), (301, 599), 2, 0.08)
    seed = np.zeros_like(t)
    seed[280:320, 300:303] = 1
    assert trace_scratches(g, seed).sum() < 60


def test_does_not_run_along_narrow_bright_object():
    """A thin pole, twig, strap or necklace: a 4-8 px bright strip with hard edges. A short piece
    of its edge may be detected; tracing must not paint the whole object."""
    for wdt in (4, 6, 8):
        g = grain(600, 600)
        g[:, 300:300 + wdt] += 0.15
        seed = np.zeros_like(g, np.uint8)
        seed[280:303, 300:304] = 1
        rows = np.nonzero(trace_scratches(g, seed).any(axis=1))[0]
        assert len(rows) < 70, wdt     # a short tail at most, not the 600 px object
