"""Layer 1: defect detection (film scratches and dust) -> binary mask.

Classic detector tuned for defects in negative scans:
  * long thin lines (horizontal by default, along the film transport direction);
  * small dust specks.
The threshold is adaptive: it is relative to the local grain level,
so grain is not mistaken for scratches.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np


@dataclass
class ScratchConfig:
    line_threshold: float = 2.5     # how many times the deviation must exceed the grain
    line_min_length: int = 25       # minimum scratch length, px
    line_smooth: int = 21           # averaging length along the line (sensitivity to faint ones)
    line_max_width: int = 3         # maximum scratch width, px
    detect_bright: bool = True      # light scratches (typical for negatives)
    detect_dark: bool = False       # dark scratches (careful: catches bark texture, brick joints)
    vertical_lines: bool = True     # also look for vertical ones
    use_net: bool = True            # neural scratch detector (Microsoft BOPBTL)
    net_threshold: float = 0.4      # "scratch" probability threshold
    net_scale: float = 1.0          # downscale before the network (1 = full resolution)
    net_max_density: float = 0.10   # density of network hits above which it is texture (brickwork etc.)
    oblique: bool = True            # oblique/curved scratches in any direction
    oblique_threshold: float = 3.0  # oblique sensitivity (lower = catches more)
    oblique_min_length: int = 21    # minimum straight-segment length of an oblique scratch, px
    oblique_angle_step: float = 7.5 # angle search step, degrees
    oblique_max_density: float = 0.06  # line density above which it is treated as texture
    dust_threshold: float = 4.0
    dust_max_area: int = 30         # maximum dust speck area, px
    blob_min_area: int = 8          # minimum spot area, px
    blobs: bool = False             # large isolated spots (white; dark ones via dark_blobs). In nature scenes they get confused with gaps in foliage
    blob_threshold: float = 6.0     # spot contrast relative to grain
    blob_min_contrast: float = 0.12 # and absolute contrast (fraction of the brightness range)
    blob_max_area: int = 600        # maximum spot area, px (on the 1280 copy)
    blob_max_solidity: float = 1.01 # "raggedness": area / convex hull area (1.01 = do not check)
    dark_blobs: bool = False        # dark blotches (confused with shadows in nature scenes, off by default)
    dilate: int = 1                 # mask dilation, px
    destripe_threshold: float = 1.0 # faint stripes: threshold (0 = off)
    scale: float = 1.0              # photo scale relative to ~1280 px (for destriping at full resolution)
    destripe_min_length: int = 25   # faint stripes: minimum straight-segment length, px
    destripe_vertical: bool = False # faint-stripe removal also on vertical lines (dims thin twigs)
    wide: bool = True               # wide soft-edged abrasions (5-20 px bands), see scratch_wide.py
    wide_threshold: float = 0.5     # abrasion probability threshold (BOPBTL on a 2x smaller copy)
    wide_min_length: int = 40       # minimum abrasion length, px on the working copy
    trace: bool = True              # follow detected scratches past their ends (scratch_trace.py)
    trace_lower: float = 1.2        # contrast to keep following, in grain units (lower = goes further)


def _line_mask(g: np.ndarray, cfg: ScratchConfig, sign: float, axis: int) -> np.ndarray:
    """Lines along axis (1 = horizontal, 0 = vertical)."""
    k = 2 * cfg.line_max_width + 3
    # median across the line: removes the thin line while preserving object edges
    base = _median_1d(g, k, vertical=(axis == 1))
    resid = sign * (g - base)
    # matched filter: average along the line -> grain cancels out, the scratch remains
    n = cfg.line_smooth
    along_box = (n, 1) if axis == 1 else (1, n)
    rs = cv2.blur(resid, along_box)
    noise = _local_noise(rs)
    cand = (rs > cfg.line_threshold * noise).astype(np.uint8)
    # a scratch is brighter (darker) than BOTH sides; the edge of a wide object is not, although
    # the median across it is biased (it is the extreme of the object's pixels) and leaves a residual
    d = cfg.line_max_width + 2
    s1 = _shift(g, d, axis)
    s2 = _shift(g, -d, axis)
    two = cv2.blur(np.minimum(sign * (g - s1), sign * (g - s2)), along_box)
    cand &= (two > 0.5 * rs).astype(np.uint8)
    # bridge gaps and keep only long structures
    L = cfg.line_min_length
    along = (L, 1) if axis == 1 else (1, L)
    gap = (7, 1) if axis == 1 else (1, 7)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, gap))
    return cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, along))


def _shift(g: np.ndarray, d: int, axis: int) -> np.ndarray:
    """g shifted by d px across lines along axis (1 = horizontal lines: shift in y), edges replicated."""
    if axis == 1:
        idx = np.clip(np.arange(g.shape[0]) + d, 0, g.shape[0] - 1)
        return g[idx]
    idx = np.clip(np.arange(g.shape[1]) + d, 0, g.shape[1] - 1)
    return g[:, idx]


def _median_1d(g: np.ndarray, k: int, vertical: bool) -> np.ndarray:
    """Vertical (or horizontal) median with window k; computed in chunks so that
    large scans do not eat all memory."""
    if not vertical:
        return _median_1d(g.T, k, True).T
    pad = k // 2
    out = np.empty_like(g, dtype=np.float32)
    step = max(64, int(4e6 // (k * g.shape[0])))
    for x in range(0, g.shape[1], step):
        col = g[:, x:x + step]
        p = np.pad(col, ((pad, pad), (0, 0)), mode="reflect")
        stack = np.stack([p[i:i + col.shape[0]] for i in range(k)])
        out[:, x:x + step] = np.median(stack, axis=0)
    return out


def _local_noise(resid: np.ndarray) -> np.ndarray:
    """Local grain level estimate (robust)."""
    a = np.abs(resid)
    sigma = cv2.GaussianBlur(a, (0, 0), 12) * 1.25
    floor = max(float(np.median(a)) * 1.25, 1.0 / 255)
    return np.maximum(sigma, floor)


def _blob_mask(g: np.ndarray, cfg: ScratchConfig) -> np.ndarray:
    """Large spots (bigger than dust): white "holes" in the emulsion, dark blotches.

    Only ragged spots (solidity < blob_max_solidity) with strong contrast are taken:
    buttons, highlights and flowers in hair are smooth/round and are not picked up.
    """
    g8 = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    bg = cv2.medianBlur(g8, 41).astype(np.float32) / 255
    resid = g - bg
    noise = _block_noise(g - cv2.blur(g, (3, 3)))
    out = np.zeros(g.shape, np.uint8)
    for sign in ((1.0, -1.0) if cfg.dark_blobs else (1.0,)):
        cand = ((sign * resid > cfg.blob_threshold * noise) & (sign * resid > cfg.blob_min_contrast)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if not (cfg.blob_min_area <= area <= cfg.blob_max_area):
                continue
            x, y, w, h = stats[i, :4]
            comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(np.vstack(cnts)))
            if hull <= 0 or area / hull >= cfg.blob_max_solidity:
                continue
            # ring around the spot: the spot must differ from ALL of its surroundings
            r = max(4, int(np.sqrt(area) * 0.6))
            y0, x0 = max(0, y - 2 * r), max(0, x - 2 * r)
            y1, x1 = min(g.shape[0], y + h + 2 * r), min(g.shape[1], x + w + 2 * r)
            c = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
            ring = cv2.dilate(c, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) & (1 - cv2.dilate(c, np.ones((5, 5), np.uint8)))
            ringv = g[y0:y1, x0:x1][ring.astype(bool)]
            blobv = float(np.median(g[y0:y1, x0:x1][c.astype(bool)]))
            if ringv.size == 0:
                continue
            gap = cfg.blob_min_contrast * 0.5
            if sign > 0 and np.percentile(ringv, 95) < blobv - gap or \
               sign < 0 and np.percentile(ringv, 5) > blobv + gap:
                out[y:y + h, x:x + w] |= comp
    return cv2.dilate(out, np.ones((3, 3), np.uint8))


def _dust_mask(g: np.ndarray, cfg: ScratchConfig) -> np.ndarray:
    """Dust: a spot brighter (darker) than ALL of its surrounding ring.

    Edges of light objects (eye highlights, flowers) are not caught this way: the ring
    around them always contains equally light pixels.
    """
    ring = np.ones((11, 11), np.uint8)
    ring[2:9, 2:9] = 0
    noise = _local_noise(g - cv2.blur(g, (3, 3)))
    m = np.zeros(g.shape, np.uint8)
    if cfg.detect_bright:
        m |= (g - cv2.dilate(g, ring) > cfg.dust_threshold * noise).astype(np.uint8)
    if cfg.detect_dark:
        m |= (cv2.erode(g, ring) - g > cfg.dust_threshold * noise).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] <= cfg.dust_max_area
    return keep[lab]


def detect_defects(rgb: np.ndarray, cfg: ScratchConfig, skin: np.ndarray | None = None) -> np.ndarray:
    """Returns a uint8 mask (1 = defect) of size HxW.

    skin: face skin mask; the "texture" filter is not applied there (skin has no
    texture of its own, and a heavily scratched face would otherwise be taken for texture).
    """
    g = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    mask = np.zeros(g.shape, np.uint8)
    axes = [1] + ([0] if cfg.vertical_lines else [])
    signs = ([1.0] if cfg.detect_bright else []) + ([-1.0] if cfg.detect_dark else [])
    for axis in axes:
        for s in signs:
            m = _line_mask(g, cfg, s, axis)
            if axis == 0:   # vertical: pinstripes and tree trunks give rows of parallel lines, scratches do not
                m = _drop_dense(m, 41, cfg.oblique_max_density) & _drop_paralleled(m, 40)
            mask |= m
    if cfg.oblique:
        mask |= _oblique_mask(g, cfg, skin)
    if cfg.use_net:
        mask |= _net_mask(g, cfg, skin)
    if skin is not None and skin.any():
        # facial skin has no fine texture of its own, so search more sensitively
        sens = replace(cfg, oblique_threshold=cfg.oblique_threshold * 0.7,
                       net_threshold=cfg.net_threshold * 0.6, line_threshold=cfg.line_threshold * 0.8)
        extra = np.zeros(g.shape, np.uint8)
        if cfg.oblique:
            extra |= _oblique_mask(g, sens, skin)
        if cfg.use_net:
            extra |= _net_mask(g, sens, skin)
        for s_ in ([1.0] if cfg.detect_bright else []) + ([-1.0] if cfg.detect_dark else []):
            extra |= _line_mask(g, sens, s_, 1)
        mask |= extra & skin
    if cfg.wide and cfg.detect_bright:
        from .scratch_wide import wide_abrasion_mask
        mask |= wide_abrasion_mask(g, thr=cfg.wide_threshold, min_len=cfg.wide_min_length)
    if cfg.trace:
        from .scratch_trace import trace_scratches
        mask |= trace_scratches(g, mask, lower=cfg.trace_lower)
    mask |= _dust_mask(g, cfg)
    if cfg.blobs:
        mask |= _blob_mask(g, cfg)
    if cfg.dilate > 0:
        d = 2 * cfg.dilate + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    return mask


def overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Debug image: defect mask drawn in red over the photo."""
    out = rgb.copy()
    m = mask.astype(bool)
    out[m] = 0.35 * out[m] + 0.65 * np.array([1.0, 0.1, 0.1], np.float32)
    return out


def destripe(rgb: np.ndarray, cfg: ScratchConfig) -> np.ndarray:
    """Layer 1a: removes FAINT long stripes by subtracting their brightness (no repainting).

    The image under the stripe is preserved; only the brightness offset along the line changes.
    Only straight lines of length >= destripe_min_length are touched, so
    natural objects (branches, seams) are practically unaffected.
    """
    if cfg.destripe_threshold <= 0:
        return rgb
    g = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    axes = [1] + ([0] if cfg.destripe_vertical else [])
    corr = np.zeros_like(g)
    for axis in axes:
        # narrow window: stripes are dense (every 3-5 rows), a wide window "sees" them as background
        resid = g - _median_1d(g, _odd(5 * cfg.scale), vertical=(axis == 1))
        n = _odd(cfg.destripe_min_length * cfg.scale)
        box = (n, 1) if axis == 1 else (1, n)
        rs = cv2.blur(resid, box)            # mean brightness offset along the line
        noise = _block_noise(rs, int(48 * cfg.scale))
        m = np.zeros(g.shape, np.uint8)
        if cfg.detect_bright:
            m |= (rs > cfg.destripe_threshold * noise).astype(np.uint8)
        if cfg.detect_dark:
            m |= (-rs > cfg.destripe_threshold * noise).astype(np.uint8)
        along = (n, 1) if axis == 1 else (1, n)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, along))
        w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)
        corr += w * rs
    return np.clip(rgb - corr[..., None], 0, 1)


def _block_noise(r: np.ndarray, block: int = 48) -> np.ndarray:
    """Robust local noise level: blockwise median of |r| (not inflated by stripes)."""
    h, w = r.shape
    bh, bw = max(1, h // block), max(1, w // block)
    a = np.abs(r[: bh * block, : bw * block]).reshape(bh, block, bw, block)
    med = np.median(a.transpose(0, 2, 1, 3).reshape(bh, bw, -1), axis=2) * 1.4826
    med = cv2.resize(med.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(med, 0.5 / 255)


def _line_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Structuring element/kernel: a line segment of the given length at the given angle."""
    k = np.zeros((length, length), np.uint8)
    c = (length - 1) / 2
    t = np.deg2rad(angle_deg)
    dx, dy = np.cos(t) * c, -np.sin(t) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def _oblique_mask(g: np.ndarray, cfg: ScratchConfig, skin: np.ndarray | None = None) -> np.ndarray:
    """Thin scratches in ANY direction (oblique, slightly curved).

    1) a 5x5 white/black top-hat extracts structures 1-3 px wide;
    2) for each angle: averaging along a segment (matched filter), thresholded
       relative to grain;
    3) directional "opening" with the same segment: only elongated lines remain.
    Loose details (lace, pine needles) fail step 3 because they are not elongated enough.
    """
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ths = []
    if cfg.detect_bright:
        ths.append(g - cv2.morphologyEx(g, cv2.MORPH_OPEN, se))
    if cfg.detect_dark:
        ths.append(cv2.morphologyEx(g, cv2.MORPH_CLOSE, se) - g)
    L = cfg.oblique_min_length
    mask = np.zeros(g.shape, np.uint8)
    for th in ths:
        th = th - cv2.blur(th, (31, 31))           # remove the constant top-hat "background" caused by grain
        pix_noise = _block_noise(th)
        for ang in np.arange(0, 180, cfg.oblique_angle_step):
            ker = _line_kernel(L, ang).astype(np.float32)
            rs = cv2.filter2D(th, -1, ker / ker.sum())
            cand = (rs > cfg.oblique_threshold * _block_noise(rs)).astype(np.uint8)
            cand &= (th > 0.5 * pix_noise).astype(np.uint8)   # the pixel itself must stand out
            cand = cv2.dilate(cand, np.ones((2, 2), np.uint8))  # join the stair steps of a slanted line
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _line_kernel(L, ang))
            mask |= cand
    # texture (pine needles, grass, lace) yields many nearby lines; scratches are sparse
    raw = mask
    mask = _drop_dense(mask, 41, cfg.oblique_max_density)
    if skin is not None:
        mask |= raw & skin
    # keep only the thin core of the line
    core = np.zeros(g.shape, np.uint8)
    for th in ths:
        core |= (th - cv2.blur(th, (31, 31)) > 0.5 * _block_noise(th)).astype(np.uint8)
    return mask & cv2.dilate(core, np.ones((3, 3), np.uint8))


def _thin_core(g: np.ndarray, both: bool = True) -> np.ndarray:
    """Pixels belonging to thin (1-3 px) light/dark structures."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th = g - cv2.morphologyEx(g, cv2.MORPH_OPEN, se)
    if both:
        th = np.maximum(th, cv2.morphologyEx(g, cv2.MORPH_CLOSE, se) - g)
    th = th - cv2.blur(th, (31, 31))
    return (th > 1.0 * _block_noise(th)).astype(np.uint8)


def _net_mask(g: np.ndarray, cfg: ScratchConfig, skin: np.ndarray | None = None) -> np.ndarray:
    """Network mask confirmed by "thinness": object edges (brightness steps)
    are discarded, only real thin lines remain."""
    from .scratch_net import scratch_probability

    p = scratch_probability(g, cfg.net_scale)
    m = (p > cfg.net_threshold).astype(np.uint8)
    # only light thin lines (unless dark scratches are enabled): otherwise the mask
    # picks up brick joints, eye slits, the mouth line, clothing folds
    core = cv2.dilate(_thin_core(g, both=cfg.detect_dark), np.ones((3, 3), np.uint8))
    raw = m & core
    out = _drop_dense(raw, 81, cfg.net_max_density)
    return out | (raw & skin) if skin is not None else out


def _drop_dense(mask: np.ndarray, win: int, max_density: float) -> np.ndarray:
    """Removes mask components lying in "dense" areas: regular structures
    (brickwork, pine needles, lace) produce a grid of lines, while scratches are sparse."""
    dens = cv2.blur(mask.astype(np.float32), (win, win))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    mean_d = np.bincount(lab.ravel(), weights=dens.ravel(), minlength=n) / np.maximum(stats[:, cv2.CC_STAT_AREA], 1)
    keep = (mean_d <= max_density).astype(np.uint8)
    keep[0] = 0
    return keep[lab]


def _drop_paralleled(mask: np.ndarray, reach: int, min_len: int = 15) -> np.ndarray:
    """Removes long vertical components that have a parallel neighbour of similar extent within
    `reach` px: the outermost stripe of a striped fabric (too few neighbours for _drop_dense) or
    the two edges of a trunk. A scratch runs alone."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x, y, bw, bh = (st[1:, k].astype(np.float64) for k in range(4))
    ids = np.nonzero((bh >= min_len) & (bh >= 3 * bw))[0]
    keep = np.ones(n, np.uint8)
    keep[0] = 0
    if len(ids) > 1:
        cx, top, bot, h = x[ids] + bw[ids] / 2, y[ids], y[ids] + bh[ids], bh[ids]
        dx = np.abs(cx[:, None] - cx[None, :])
        over = np.minimum(bot[:, None], bot[None, :]) - np.maximum(top[:, None], top[None, :])
        par = (dx > 2) & (dx <= reach) & (over >= 0.5 * np.minimum(h[:, None], h[None, :]))
        keep[ids[par.any(1)] + 1] = 0
    return keep[lab]


def _odd(x: float) -> int:
    n = max(1, int(round(x)))
    return n if n % 2 else n + 1


def suppress_thin_bright(rgb: np.ndarray, region: np.ndarray, strength: float = 1.0,
                        width: int = 5, tolerance: float = 1.5) -> np.ndarray:
    """Clips thin LIGHT brightness spikes inside region (facial skin).

    Negative scratches appear light and thin (1-3 px) on the positive. A morphological
    "opening" with window width removes such structures; pixel brightness is capped at
    the "opening" level plus a grain tolerance. Dark details (wrinkles, shadows, brows) are
    unchanged, nothing is painted in.
    """
    if strength <= 0 or not region.any():
        return rgb
    g = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    op = cv2.morphologyEx(g, cv2.MORPH_OPEN, se)
    op = cv2.GaussianBlur(op, (0, 0), 0.8)
    resid = g - op
    noise = _block_noise(g - cv2.blur(g, (3, 3)))
    excess = np.maximum(resid - tolerance * noise, 0)
    w = cv2.GaussianBlur(region.astype(np.float32), (0, 0), 3) * strength
    corr = excess * w
    # clipping grain peaks darkens the skin slightly, so restore the mean brightness
    # (thin lines are barely visible in the blurred correction, and the overall tone is kept)
    corr = corr - cv2.GaussianBlur(corr, (0, 0), 4 * width)
    return np.clip(rgb - corr[..., None], 0, 1)


def speck_mask(rgb: np.ndarray, region: np.ndarray, scale: float = 1.0, k: float = 4.0) -> np.ndarray:
    """Small light specks (dust) inside region: points brighter than the local median by k*noise
    and no larger than a few pixels. Large light details (teeth, highlights) are not included."""
    if not region.any():
        return np.zeros(region.shape, np.uint8)
    g = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    g8 = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    med = cv2.medianBlur(g8, 5).astype(np.float32) / 255
    d = g - med
    sig = 1.4826 * np.median(np.abs(d[region > 0])) + 1e-4
    sp = ((d > k * sig) & (region > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sp, connectivity=8)
    max_area = int(4 * scale * scale)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] <= max_area
    return cv2.dilate(keep[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
