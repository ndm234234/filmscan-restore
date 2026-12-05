"""Repeat detect -> inpaint rounds: what a round may inpaint and when the rounds stop."""
import numpy as np

from photorepair.rounds import new_fraction, round_mask


def test_rounds_stop_when_only_already_inpainted_pixels_are_found():
    # inpainting leaves a seam that is found again every round: not new, the rounds must stop
    done = np.zeros((100, 100), np.uint8)
    done[10:20, 10:90] = 1
    m2 = done.copy()
    assert new_fraction(m2, done) == 0.0


def test_new_pixels_are_counted():
    done = np.zeros((100, 100), np.uint8)
    done[10:20, :] = 1
    m2 = np.zeros_like(done)
    m2[10:30, :] = 1              # half of it is new
    assert abs(new_fraction(m2, done) - 0.10) < 1e-9


def test_round_never_touches_earlobe_zone():
    # elongated (drop) earrings pass the compact-spot filter: rounds leave the ear zone alone
    m2 = np.zeros((100, 100), np.uint8)
    m2[20:60, 50:53] = 1          # vertical, elongated: looks like a scratch
    ears = np.zeros_like(m2)
    ears[15:65, 40:60] = 1
    protect = np.zeros_like(m2)
    assert round_mask(m2, protect, ears).sum() == 0


def test_round_keeps_protected_zone_out_and_rest_in():
    m2 = np.ones((50, 50), np.uint8)
    protect = np.zeros_like(m2)
    protect[:10] = 1
    ears = np.zeros_like(m2)
    out = round_mask(m2, protect, ears)
    assert out[:10].sum() == 0 and out[10:].all()
