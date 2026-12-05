"""Synthetic test images: film grain, scratches with a soft cross-profile, texture.

Coordinates are (x, y) in pixels; angles in degrees with y pointing up
(the same convention as photorepair.scratches._line_kernel)."""
from __future__ import annotations

import cv2
import numpy as np


def grain(h: int, w: int, level: float = 0.45, sigma: float = 0.02, seed: int = 0) -> np.ndarray:
    """Flat gray with film-like grain (slightly blurred Gaussian noise)."""
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.7)
    n *= sigma / max(float(n.std()), 1e-6)
    return np.clip(level + n, 0, 1).astype(np.float32)


def _add_profile(g: np.ndarray, dist: np.ndarray, width: float, contrast: float):
    s = width / 2.355                              # FWHM -> sigma
    add = contrast * np.exp(-dist ** 2 / (2 * s * s))
    truth = (add > 0.25 * contrast).astype(np.uint8)
    return np.clip(g + add, 0, 1).astype(np.float32), truth


def draw_line(g, p0, p1, width: float, contrast: float):
    """Bright straight line with a Gaussian cross-profile (FWHM = width). Returns (image, truth)."""
    h, w = g.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((X - x0) * dx + (Y - y0) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
    dist = np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy))
    return _add_profile(g, dist, width, contrast)


def draw_arc(g, center, radius: float, a0_deg: float, a1_deg: float, width: float, contrast: float):
    """Bright circular arc from angle a0 to a1 (y up). Returns (image, truth)."""
    h, w = g.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cx, cy = center
    ang = np.degrees(np.arctan2(cy - Y, X - cx)) % 360
    inside = (ang >= a0_deg) & (ang <= a1_deg)
    dist = np.where(inside, np.abs(np.hypot(X - cx, Y - cy) - radius), 1e6)
    return _add_profile(g, dist, width, contrast)


def pinstripes(h: int, w: int, period: int = 6, angle_deg: float = 90, contrast: float = 0.06,
               seed: int = 0) -> np.ndarray:
    """Grain plus parallel 1 px bright stripes running at angle_deg."""
    g = grain(h, w, seed=seed)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a = np.radians(angle_deg + 90)                 # the stripes' normal
    u = X * np.cos(a) - Y * np.sin(a)
    return np.clip(g + contrast * ((u % period) < 1), 0, 1).astype(np.float32)


def coverage(mask: np.ndarray, truth: np.ndarray) -> float:
    """Fraction of the truth pixels that are in the mask."""
    t = truth > 0
    return float(((mask > 0) & t).sum() / max(t.sum(), 1))


def false_rate(mask: np.ndarray, truth: np.ndarray) -> float:
    """Masked pixels away from the truth (outside a 5x5 dilation of it), as a fraction of the image."""
    near = cv2.dilate(truth.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(((mask > 0) & ~near).sum() / mask.size)
