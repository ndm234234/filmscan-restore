"""Wide soft-edged abrasions: bright bands ~5-12 px wide on the ~1280 px working copy.

The BOPBTL scratch network was trained on scratches 2-6 px wide. On the working copy it sees
hairlines well but only patches of wider abrasions; on a copy downscaled 2x those abrasions are
2.5-6 px, which it traces end to end, across object boundaries. Flat bright objects (a shirt
between lapels, a pole) are not scratches to it. The mask is kept to elongated pieces, upscaled,
and grown over the soft edges so the inpainting does not copy them back in.
"""
from __future__ import annotations

import cv2
import numpy as np

from .scratch_extra import shape_gate
from .scratch_net import _scratch_probability


def _drop_thick(m: np.ndarray, max_width: float) -> np.ndarray:
    """Cuts off the parts of the mask thicker than an abrasion (a pocket square or a highlight
    touching a band): pixels deeper than max_width / 2 inside the mask, grown back to their full
    extent, are removed; the band on either side stays."""
    dt = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    core = (dt > max_width / 2).astype(np.uint8)
    if not core.any():
        return m
    r = int(np.ceil(max_width / 2)) + 1
    thick = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return m & (1 - thick)


def wide_abrasion_mask(g: np.ndarray, thr: float = 0.5, min_len: int = 40, factor: float = 2.0,
                       max_width: float = 6.0, grow: int = 2) -> np.ndarray:
    """uint8 mask (1 = abrasion); g: gray float32 0..1, the ~1280 px working copy.
    min_len, grow: px on g; max_width: px on the downscaled copy."""
    h, w = g.shape
    small = cv2.resize(g, (max(16, round(w / factor)), max(16, round(h / factor))), interpolation=cv2.INTER_AREA)
    p = _scratch_probability(small.astype(np.float32), 1.0)
    m = shape_gate(_drop_thick((p > thr).astype(np.uint8), max_width), max_width=max_width, min_len=max(4, round(min_len / factor)),
                   dust_area=0)
    m = (cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.3).astype(np.uint8)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return m
