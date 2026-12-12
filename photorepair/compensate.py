"""Scratch compensation: a software "wet scan".

A scratch on the film base does not destroy the image under it: it scatters light, so on the scan
it is a bright line *added* on top of the picture (measured on 025: inside a scratch the brightness
is ~1.0 x the neighbours + a constant, correlation 0.85-1.0). So instead of cutting the line out and
letting a network invent the content, the added brightness is measured and subtracted; the grain,
skin pores and fabric under the scratch stay the real ones.

How the added brightness is measured, for each of NANG directions:
  S   = the image averaged along a line of length L through the pixel (grain averages out,
        a scratch running in that direction does not),
  S±k = the same averages on the two parallel lines k px to either side,
  E   = S - max(S+k, S-k): how much brighter this line is than *both* sides (an object edge gives ~0).
The direction with the largest E wins. It is a scratch if
  - E is well above the grain level,
  - E is much larger than its mean over all directions (a small spot is bright in every direction),
  - the pixel belongs to a thin bright structure that is straight along a whole ELONG-px segment
    (see elongated_excess: catchlights, beads and the pixels around them are not),
  - it has no parallel twin 2k px away: that is texture (twill, lace, pinstripes) - except for
    near-horizontal lines, which in this archive come in dense horizontal packs of scratches.

What it does not handle: emulsion damage (the image is really gone: dust, holes, "combs" of
small dents) - those stay for the mask and inpainting.

Parameters are tuned on a ~5600 px scan of a 35 mm negative and scaled with the scan size."""
from __future__ import annotations

import cv2
import numpy as np

REF_SIDE = 5600          # scan size the parameters are tuned on
NANG = 24                # directions
LENGTH = 31              # averaging length along the line, px at REF_SIDE
OFFSET = 5               # distance to the parallel side lines, px at REF_SIDE
T0, T1 = 9 / 255, 15 / 255   # excess where compensation starts / is full (above the grain level)
ANISO = 1.5              # a scratch must be this much brighter than the mean over all directions
HORIZ_FREE_DEG = 15      # lines within this angle of horizontal skip the texture test
ELONG = 13               # a scratch is bright along at least this many px (spots/catchlights are shorter)

_kcache: dict = {}


def _kernel(theta: float, length: int, shift: float, pad: int) -> np.ndarray:
    """Normalized line kernel along theta, moved `shift` px perpendicular to it."""
    key = (round(theta, 6), length, round(shift, 3), pad)
    k = _kcache.get(key)
    if k is None:
        n = length + 2 * pad + 2
        k = np.zeros((n, n), np.float32)
        c = n // 2
        dx, dy = np.cos(theta), np.sin(theta)
        px, py = -dy * shift, dx * shift
        half = length // 2
        for t in np.linspace(-half, half, length * 3):
            k[int(round(c + py + t * dy)), int(round(c + px + t * dx))] = 1
        k /= k.sum()
        _kcache[key] = k
    return k


def scale_for(shape: tuple[int, ...]) -> float:
    return float(np.clip(max(shape[:2]) / REF_SIDE, 0.4, 1.5))


def scratch_excess(g: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """For a gray float image: (E along the best direction, mean positive E over all directions).

    The mean tells a line (bright in one direction) from a small spot (bright in all)."""
    L = max(9, int(round(LENGTH * scale)) | 1)
    k = max(2.0, OFFSET * scale)
    pad = int(np.ceil(3 * k))
    best = None
    total = np.zeros_like(g)
    for i in range(NANG):
        th = np.pi * i / NANG
        f = lambda s: cv2.filter2D(g, -1, _kernel(th, L, s, pad), borderType=cv2.BORDER_REFLECT)
        S, Sp, Sm = f(0), f(k), f(-k)
        E = S - np.maximum(Sp, Sm)
        deg = np.degrees(th) % 180
        if min(deg, 180 - deg) > HORIZ_FREE_DEG:
            S2p, S2m, S3p, S3m = f(2 * k), f(-2 * k), f(3 * k), f(-3 * k)
            twin = np.maximum(S2p - np.maximum(Sp, S3p), S2m - np.maximum(Sm, S3m))
            E = np.where(twin > 0.5 * E, np.minimum(E, 0), E)
        total += np.maximum(E, 0)
        best = E if best is None else np.maximum(best, E)
    return best, total / NANG


def elongated_excess(g: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """How much of a pixel's brightness belongs to a thin, straight, *elongated* bright structure.

    First everything thinner than ~2*OFFSET px is taken out (the image minus its opening by a disk:
    scratches, grain, the rim of a small spot), then that is opened by a straight segment of ELONG
    px in every direction: only what is bright along a whole straight segment survives - a scratch,
    not grain, not a catchlight or a bead, not the curved crescent at the edge of a small spot.

    Without this check a line through a pixel next to a bright spot crosses the spot while its
    parallel neighbours cross only its edge, so E is positive there and the spot would be dimmed
    or get a dark halo."""
    r = max(2, int(round(0.8 * OFFSET * scale)))
    thin = g - cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    n = max(7, int(round(ELONG * scale)) | 1)
    best = None
    for i in range(NANG):
        se = (_kernel(np.pi * i / NANG, n, 0.0, 0) > 0).astype(np.uint8)
        o = cv2.morphologyEx(thin, cv2.MORPH_OPEN, se, borderType=cv2.BORDER_REFLECT)
        best = o if best is None else np.maximum(best, o)
    return best


def compensate_scratches(img: np.ndarray, scale: float | None = None,
                         protect: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the brightness that bright thin scratches add. img: float32 0..1, HxW or HxWx3.

    protect: optional HxW mask of zones left untouched (eyes with brows, nose, mouth): a catchlight
    next to a dark pupil leaves a thin mid-tone rim that looks like a line.
    Returns (compensated image, weight map 0..1 of where it acted). The same offset is subtracted
    from every channel, so colours are not shifted."""
    if scale is None:
        scale = scale_for(img.shape)
    g = img if img.ndim == 2 else img @ np.array([0.299, 0.587, 0.114], np.float32)
    g = np.ascontiguousarray(g, dtype=np.float32)
    E, Emean = scratch_excess(g, scale)
    T = elongated_excess(g, scale)
    w = (np.clip((E - T0) / (T1 - T0), 0, 1)
         * np.clip((E - ANISO * Emean) / T0, 0, 1)                 # a line, not a spot
         * np.clip((T - 0.5 * E) / (0.3 * E + 1e-6), 0, 1))         # elongated: not on or next to a spot
    if protect is not None:
        w = w * (protect == 0)
    off = np.maximum(E, 0) * w
    out = img - (off if img.ndim == 2 else off[..., None])
    return np.clip(out, 0, 1).astype(np.float32), w
