"""Scratch compensation: the brightness a scratch adds is subtracted and the picture under it comes
back; grain, spots, object edges and fabric texture are left alone.

Scale 1.0 = a ~5600 px scan, where the scratches of 025 are 2-4 px wide and 0.04-0.15 brighter
than their surroundings; the synthetic grain (sigma 0.02) is a bit finer than the real one."""
import cv2
import numpy as np

from photorepair.compensate import compensate_scratches
from synth import draw_line, grain, pinstripes


def _scene(h=400, w=600):
    """Grain over a soft gradient with a dark diagonal edge: content the scratch must not erase."""
    g = grain(h, w)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    g = g + 0.15 * (X / w) - 0.2 * (Y > 0.6 * X + 40)
    return np.clip(g, 0, 1).astype(np.float32)


def _residual(clean, scratched, fixed, truth):
    """Remaining share of the added brightness on the scratch pixels (1 = untouched, 0 = gone)."""
    t = truth > 0
    added = float((scratched - clean)[t].mean())
    return float((fixed - clean)[t].mean()) / added


def test_horizontal_scratch_removed_and_content_kept():
    clean = _scene()
    g, t = draw_line(clean, (20, 200), (580, 205), width=3, contrast=0.10)
    out, _ = compensate_scratches(g, scale=1.0)
    assert _residual(clean, g, out, t) < 0.25
    # what is left under the scratch is the real picture: close to the clean image, not flat
    tt = t > 0
    assert np.abs(out - clean)[tt].mean() < 0.4 * np.abs(g - clean)[tt].mean()
    assert np.corrcoef(out[tt], clean[tt])[0, 1] > 0.8


def test_oblique_scratch_removed():
    clean = _scene()
    g, t = draw_line(clean, (60, 380), (540, 40), width=2.5, contrast=0.10)
    out, _ = compensate_scratches(g, scale=1.0)
    assert _residual(clean, g, out, t) < 0.3


def test_dense_horizontal_pack_removed():
    """Parallel horizontal scratches ~10 px apart (as across the faces of 025) are not 'texture'."""
    clean = _scene()
    g, truth = clean, np.zeros(clean.shape, np.uint8)
    for y in range(120, 280, 11):
        g, t = draw_line(g, (30, y), (570, y + 2), width=2.5, contrast=0.09)
        truth |= t
    out, _ = compensate_scratches(g, scale=1.0)
    assert _residual(clean, g, out, truth) < 0.35


def test_clean_grain_untouched():
    g = _scene()
    out, w = compensate_scratches(g, scale=1.0)
    assert (w > 0.5).mean() < 0.002
    assert np.abs(out - g).mean() < 0.001


def test_spots_and_edges_untouched():
    g = _scene()
    spot = np.zeros_like(g)
    cv2.circle(spot, (150, 70), 6, 1.0, -1)
    spot = cv2.GaussianBlur(spot, (0, 0), 1.0)      # a catchlight, soft-edged like anything the lens drew
    g = np.maximum(g, 0.95 * spot)
    cv2.rectangle(g, (380, 60), (600, 160), 0.85, -1)   # flat bright object with straight edges
    out, _ = compensate_scratches(g, scale=1.0)
    assert np.abs(out - g)[50:91, 130:171].max() < 0.03     # neither the spot nor a halo around it
    assert np.abs(out - g)[50:170, 370:600].mean() < 0.003


def test_diagonal_texture_untouched():
    """Twill-like parallel bright stripes at 45 degrees are fabric, not scratches."""
    g = pinstripes(400, 600, period=10, angle_deg=45, contrast=0.08)
    out, _ = compensate_scratches(g, scale=1.0)
    assert np.abs(out - g).mean() < 0.004


def test_color_offset_same_in_all_channels():
    clean = _scene()
    g, _ = draw_line(clean, (20, 200), (580, 205), width=3, contrast=0.10)
    rgb = np.dstack([g, g * 0.9, g * 0.8]).astype(np.float32)
    out, _ = compensate_scratches(rgb, scale=1.0)
    d = rgb - out
    assert np.allclose(d[..., 0], d[..., 1], atol=1e-5) and np.allclose(d[..., 0], d[..., 2], atol=1e-5)


def test_protected_zone_untouched():
    """Eyes are excluded (a catchlight next to a dark pupil leaves a thin mid-tone rim that looks
    like a line); scratches there are left to the face-line layer, which only clamps brightness."""
    clean = _scene()
    g, t = draw_line(clean, (20, 200), (580, 205), width=3, contrast=0.10)
    protect = np.zeros(g.shape, np.uint8)
    protect[150:260, 200:350] = 1
    out, _ = compensate_scratches(g, scale=1.0, protect=protect)
    assert np.abs(out - g)[150:260, 200:350].max() == 0
    outside = (t > 0) & (protect == 0)
    assert (g - out)[outside].mean() > 0.5 * (g - clean)[outside].mean()


def test_full_scan_without_faces_keeps_shapes():
    """A scan larger than the working size with no faces in it: the empty protection mask must
    still be brought to scan size (007-009 failed with a shape mismatch)."""
    from restore import compensate_full
    g = grain(900, 1400)
    src = np.repeat(g[..., None], 3, axis=2).astype(np.float32)
    out = compensate_full(src, max_size=640)
    assert out.shape == src.shape
