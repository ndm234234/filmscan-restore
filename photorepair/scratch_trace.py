"""Scratch tracing: follows each detected line segment past its ends.

A scratch is often found only in pieces: where it runs over a busy background or fades, it
falls below the detectors' thresholds. Starting from each elongated piece of the mask, we walk
along its direction and keep going while the walked line is still brighter than BOTH sides of
it (relative to the local grain), with a lower threshold than detection; short gaps are bridged,
small turns are allowed at every step, so gently curved scratches are followed.
"""
from __future__ import annotations

import cv2
import numpy as np

from .scratches import _block_noise


def _sample(img: np.ndarray, x: float, y: float) -> float:
    """Bilinear sample; coordinates are clamped to the image."""
    h, w = img.shape
    x = min(max(x, 0.0), w - 1.001)
    y = min(max(y, 0.0), h - 1.001)
    x0, y0 = int(x), int(y)
    fx, fy = x - x0, y - y0
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return float(a * (1 - fy) + b * fy)


def _contrast(gb, noise, p, d, side):
    """(how much brighter p is than both points +-side px across direction d, side1 - side2),
    both in grain units."""
    n = np.array([-d[1], d[0]])
    c = _sample(gb, *p)
    s1 = _sample(gb, *(p + side * n))
    s2 = _sample(gb, *(p - side * n))
    nz = max(_sample(noise, *p), 1e-4)
    return (c - max(s1, s2)) / nz, (s1 - s2) / nz


def _segment_score(gb, noise, q0, dc, side, look):
    """Mean contrast along a segment, minus half the mean (signed) difference between its sides:
    a scratch lies on a similar background on both sides, a bright rim along the edge of an
    object (a tree trunk) does not. Differences up to 1.5 grain units are grain and are ignored
    (a step edge gives 10-20)."""
    vals = [_contrast(gb, noise, q0 + k * dc, dc, side) for k in range(1, look + 1, 2)]
    return float(np.mean([v[0] for v in vals]) - 0.5 * max(0.0, abs(np.mean([v[1] for v in vals])) - 1.5))


def _rot(d: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s_ = np.cos(a), np.sin(a)
    return np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1]])


def _walk(gb, noise, start, d, width, lower, step, max_gap, max_extend, look=12,
          turns=(-8.0, -4.0, 0.0, 4.0, 8.0), shifts=(-1.0, 0.0, 1.0)):
    """Points accepted when walking from start along d (unit vector, x/y).

    Each step scores candidate continuations: a few small turns and lateral shifts, each judged
    by the mean contrast over a segment of `look` px AHEAD (a matched filter, so single grain
    specks do not steer the walk). The best one is taken if it beats `lower`."""
    h, w = gb.shape
    side = width / 2 + 2
    acc, misses, pos, walked = [], 0, start.astype(np.float64), 0
    while walked < max_extend:
        n = np.array([-d[1], d[0]])
        best, best_d, best_o = -1e9, d, 0.0
        for t in turns:
            dc = _rot(d, t)
            for o in shifts:
                q0 = pos + o * n
                v = _segment_score(gb, noise, q0, dc, side, look)
                if v > best:
                    best, best_d, best_o = v, dc, o
        if best > lower:
            d = best_d
            pos = pos + best_o * n + step * d
            misses = 0
        else:
            pos = pos + step * d
            misses += 1
        walked += step
        if not (0 <= pos[0] <= w - 1 and 0 <= pos[1] <= h - 1) or misses > max_gap:
            break
        if misses == 0:
            acc.append(pos.copy())
    return acc


def _keep(acc, end, lab, own, tail):
    """A walk that reaches another piece of the mask is a bridge between two pieces of one
    scratch: kept whole. A walk into nothing may just as well be running along a real narrow
    bright object (a pole, a twig, a necklace): only a short tail of it is kept."""
    h, w = lab.shape
    for k, p in enumerate(acc):
        x, y = int(round(p[0])), int(round(p[1]))
        win = lab[max(y - 2, 0):min(y + 3, h), max(x - 2, 0):min(x + 3, w)]
        if ((win != 0) & (win != own)).any():
            return acc[:k + 1]
    return [p for p in acc if np.hypot(*(p - end)) <= tail]


def trace_scratches(g: np.ndarray, mask: np.ndarray, lower: float = 1.2, step: int = 3, max_gap: int = 3,
                    max_extend: int = 400, min_seed_len: int = 15) -> np.ndarray:
    """New mask pixels (uint8 0/1) continuing the elongated pieces of mask; g: gray float32 0..1."""
    m = (mask > 0).astype(np.uint8)
    out = np.zeros_like(m)
    gb = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 0.8)
    noise = _block_noise(g - cv2.blur(g, (3, 3)))
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, area = st[i]
        if max(bw, bh) < min_seed_len:
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        if max(rw, rh) < min_seed_len or max(rw, rh) < 4 * max(min(rw, rh), 1):
            continue
        vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy], np.float64)
        c = np.array([cx, cy], np.float64)
        t = (pts - c) @ d
        width = float(np.clip(2 * np.percentile(dt[ys + y, xs + x], 75), 1, 6))
        thick = max(1, int(round(width)))
        for sgn in (1, -1):
            # start from the piece's own last 30 px (a curved piece drifts away from its chord):
            # its extreme pixel, and the direction fitted to that stretch only
            ts = sgn * t
            near = ts >= ts.max() - 30
            de = d
            if near.sum() >= 5:
                ex, ey = cv2.fitLine(pts[near], cv2.DIST_L2, 0, 0.01, 0.01).ravel()[:2]
                de = np.array([ex, ey], np.float64)
                if de @ d < 0:
                    de = -de
            end = pts[int(np.argmax(ts))].astype(np.float64)
            acc = _walk(gb, noise, end, sgn * de, width, lower, step, max_gap, max_extend)
            acc = _keep(acc, end, lab, i, min(30.0, float(max(rw, rh))))
            prev = end
            for p in acc:
                cv2.line(out, (int(round(prev[0])), int(round(prev[1]))), (int(round(p[0])), int(round(p[1]))), 1, thick)
                prev = p
    return out & (1 - m)
