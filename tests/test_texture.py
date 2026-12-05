"""A long scratch that crosses a texture is kept; the texture itself gains (almost) no new mask.

Synthetic textures are cruder than real ones: the existing detectors already mask ~10 % of the
"needles" image below, and a 1 px check pattern looks like scratches to them. So the texture
tests compare with the old behaviour (no wide abrasions, no tracing): the new steps may add at
most 1 % of the area (tracing extends some needles a little).

A planned exception in the texture filter for long lines was dropped: on the 041 jacket it kept
one real scratch but also the jacket's edge and the pocket welt. Tracing already recovers a
scratch across a texture (test below)."""
import numpy as np

from photorepair.scratches import ScratchConfig, detect_defects
from synth import coverage, draw_line, grain, pinstripes

OLD = dict(wide=False, trace=False)


def _detect(g, **kw):
    return detect_defects(np.dstack([g] * 3), ScratchConfig(**kw))


def _needles(n=400, contrast=0.08, seed=1):
    """n short (8-15 px) bright segments at random angles: pine needles, grass."""
    rng = np.random.default_rng(seed)
    g = grain(600, 600)
    for _ in range(n):
        x, y = rng.uniform(10, 590, 2)
        a, ln = rng.uniform(0, np.pi), rng.uniform(8, 15)
        g, _ = draw_line(g, (x, y), (x + ln * np.cos(a), y + ln * np.sin(a)), 1.5, contrast)
    return g


def test_scratch_across_needles_kept():
    g, t = draw_line(_needles(), (20, 500), (580, 180), 2, 0.06)
    assert coverage(_detect(g, **OLD), t) < 0.85          # the texture filter drops part of it today
    assert coverage(_detect(g), t) >= 0.95                # tracing joins the pieces


def test_scratch_across_pinstripes_kept():
    g, t = draw_line(pinstripes(600, 600, period=6, angle_deg=90), (20, 500), (580, 180), 2, 0.08)
    assert coverage(_detect(g), t) >= 0.80


def test_needles_gain_little():
    g = _needles()
    assert _detect(g).mean() - _detect(g, **OLD).mean() < 0.01


def test_pinstripes_gain_little():
    g = pinstripes(600, 600, period=6, angle_deg=90)
    assert _detect(g).mean() - _detect(g, **OLD).mean() < 0.01
