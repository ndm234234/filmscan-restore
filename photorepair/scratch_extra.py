"""Additional anti-scratch layers (prototype).

  * scratch_prob_2x   - BOPBTL on a 2x upscaled copy (2-6 px scratches, as in the network's training), tiled;
  * net_mask_2x       - mask from it, with wide structures (beads, folds) filtered out;
  * grow_blobs        - expands the mask of large spots to cover their dark/light rim;
  * protected_lines / clamp_lines - NON-generative cleanup of thin light lines in
    protected face zones (eyes/brows/nose/mouth): line brightness is clamped to the mean
    of its neighbours across the line; highlights (pupils) are left untouched;
  * shape_gate        - filter for the second detection pass.
"""
from __future__ import annotations
import cv2
import numpy as np
from .scratches import _block_noise, _line_kernel, _drop_dense, _thin_core
from .scratch_net import _scratch_probability
from . import progress

# ---------------------------------------------------------------- ridge (Hessian) detector

def hessian(g, s):
    b = cv2.GaussianBlur(g, (0, 0), s)
    xx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3); yy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
    tmp = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    la = 0.5 * (xx + yy + tmp); lb = 0.5 * (xx + yy - tmp)   # la >= lb
    # direction of line = eigenvector of the eigenvalue with smaller |.|
    theta = 0.5 * np.arctan2(2 * xy, xx - yy)                 # direction of max curvature (la)
    return la, lb, theta, s * s

def ridge_response(g, sign=1.0, sigmas=(1.0, 1.5)):
    """Returns (R, angle_deg of line direction, 0..180)."""
    best = np.zeros_like(g); ang = np.zeros_like(g)
    for s in sigmas:
        la, lb, th, n = hessian(g, s)
        if sign > 0:   # bright line: strongly negative curvature across
            l2, l1 = lb, la; th_across = th + np.pi / 2
            r = np.maximum(0, -l2) - np.abs(l1)
        else:
            l2, l1 = la, lb; th_across = th
            r = np.maximum(0, l2) - np.abs(l1)
        r = np.maximum(r, 0) * n
        # line direction is perpendicular to 'across' direction
        across = th_across if sign > 0 else th
        d = (90 - np.degrees(across)) % 180   # same convention as _line_kernel (y up)
        upd = r > best
        best = np.where(upd, r, best); ang = np.where(upd, d, ang)
    return best, ang

def two_sided(g, A, sign, d=3, side_d=None):
    """value minus the more extreme of the two samples +-d px across the line (side_d overrides d)."""
    if side_d is not None:
        d = side_d
    t = np.radians(A) + np.pi / 2
    dx, dy = (np.cos(t) * d).astype(np.float32), (-np.sin(t) * d).astype(np.float32)
    h, w = g.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    gb = cv2.GaussianBlur(g, (0, 0), 0.8)
    s1 = cv2.remap(gb, X + dx, Y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    s2 = cv2.remap(gb, X - dx, Y - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if sign > 0:
        return gb - np.maximum(s1, s2)
    return np.minimum(s1, s2) - gb

def ridge_mask(g, sign=1.0, hi=2.2, lo=1.2, L=21, step=7.5, max_density=0.06,
               sigmas=(1.0, 1.5), dense_win=41, return_score=False, pix=1.0):
    R, A = ridge_response(g, sign, sigmas)
    lvl = cv2.GaussianBlur(R, (0, 0), 16)
    lvl = np.maximum(lvl, np.percentile(R, 30) + 1e-4)
    Rn = R / lvl                              # ~1 on grain
    Rn *= two_sided(g, A, sign, d=3) > 0      # reject step edges: brighter than BOTH sides
    best = np.zeros_like(g)
    m = np.zeros(g.shape, np.uint8)
    pixok = (Rn > pix).astype(np.float32)
    for a in np.arange(0, 180, step):
        d = np.abs(((A - a) + 90) % 180 - 90)
        sel = Rn * (d <= step).astype(np.float32)   # only orientation-consistent pixels
        k = _line_kernel(L, a).astype(np.float32)
        sc = cv2.filter2D(sel, -1, k / k.sum())
        best = np.maximum(best, sc)
        cand = (sc > lo).astype(np.uint8)
        cand = cv2.dilate(cand, np.ones((2, 2), np.uint8))
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _line_kernel(L, a))
        m |= cand
    # hysteresis: keep only line pieces that contain a strong seed
    strong = (best > hi) & (m > 0)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    seeds = np.bincount(lab[strong], minlength=n) > 0
    seeds[0] = False
    m = seeds[lab].astype(np.uint8)
    core = m & (Rn > 0.7).astype(np.uint8)
    if max_density < 1:
        core = _drop_dense(core, dense_win, max_density)
    return (core, best, Rn) if return_score else core

# ---------------------------------------------------------------- protected-zone clamp

def across_interp(g, A, d=3.0):
    """Mean of the two samples +-d px across the line direction A (deg, y-up)."""
    t = np.radians(A) + np.pi / 2
    dx, dy = (np.cos(t) * d).astype(np.float32), (-np.sin(t) * d).astype(np.float32)
    h, w = g.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    s1 = cv2.remap(g, X + dx, Y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    s2 = cv2.remap(g, X - dx, Y - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return 0.5 * (s1 + s2), s1, s2

def protected_lines(g, prot, min_len=20, outside_frac=0.35, steep=40.0, face_angle=0.0,
                    max_rms=0.9, sign=1.0, debug=False, ext_mask=None, ext_len=40, ext_frac=0.5):
    """Ridge lines to fix inside protected zones (eyes/brows/nose/mouth).
    Natural thin bright features there (eyelid highlights, teeth row, lip highlight) are
    short, curved and roughly parallel to the eye line and confined to the zone. A component is
    accepted only if it is straight AND long AND (it continues well outside the zone OR it runs
    steeply to the eye line)."""
    core = ridge_mask(g, sign, max_density=1)
    _, Ang = ridge_response(g, sign)
    support = cv2.dilate(core, np.ones((3, 3), np.uint8)) & (1 - prot)
    H, W = g.shape
    res = np.zeros_like(core); info = []
    for a0 in np.arange(0, 180, 10):            # split crossing scratches by orientation
        dd = np.abs(((Ang - a0) + 90) % 180 - 90)
        part = core & (dd <= 12).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(part, np.ones((3, 3), np.uint8)), connectivity=8)
        inside = np.bincount(lab.ravel(), weights=prot.ravel().astype(np.float64), minlength=n)
        keep = np.zeros(n, bool)
        for i in range(1, n):
            if inside[i] == 0: continue
            x, y, w, h = st[i, :4]
            ys, xs = np.nonzero((lab[y:y+h, x:x+w] == i) & (part[y:y+h, x:x+w] > 0))
            if len(xs) < 8: continue
            pts = np.stack([xs, ys], 1).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            proj = (pts[:, 0] - x0) * vx + (pts[:, 1] - y0) * vy
            rms = float(np.sqrt(np.mean(((pts[:, 0] - x0) * vy - (pts[:, 1] - y0) * vx) ** 2)))
            length = float(proj.max() - proj.min())
            ang = abs(((np.degrees(np.arctan2(-vy, vx)) - face_angle) + 90) % 180 - 90)
            out = 1 - inside[i] / st[i, 4]
            # collinear continuation outside the zone (scratches run on; features stop)
            cont = 0.0
            if rms <= max_rms and length >= 10:
                ts = np.concatenate([np.arange(proj.max() + 3, proj.max() + ext_len), np.arange(proj.min() - ext_len, proj.min() - 3)])
                ex = np.clip(np.round(x + x0 + ts * vx).astype(int), 0, W - 1); ey = np.clip(np.round(y + y0 + ts * vy).astype(int), 0, H - 1)
                outside_pts = prot[ey, ex] == 0
                if outside_pts.sum() >= 10:
                    la = np.degrees(np.arctan2(-vy, vx)) % 180
                    da = np.abs(((Ang[ey, ex] - la) + 90) % 180 - 90)
                    sup = support[ey, ex] & (da <= 15)
                    cont = float(sup[outside_pts].mean())
            ok = rms <= max_rms and ((length >= min_len and (out >= outside_frac or (ang >= steep and length >= 1.5 * min_len)))
                                     or (length >= 10 and cont >= ext_frac))
            keep[i] = ok; info.append((a0, round(length), round(rms, 2), round(ang), round(out, 2), round(cont, 2), ok))
        res |= part & keep[lab].astype(np.uint8)
    res &= prot
    return (res, info) if debug else res

def clamp_lines(g, lines, sign=1.0, d=3.0, tol=0.5):
    """Non-generative: on line pixels, pull brightness down (bright scratch) to the
    across-line interpolation of immediate neighbours. Never brightens; only touches `lines`."""
    if not lines.any(): return g
    _, A = ridge_response(g, sign)
    m = cv2.dilate(lines, np.ones((3, 3), np.uint8))   # scratch is 1-3 px wide
    # angle of line pixels propagated to its 1px halo
    Ab = cv2.dilate(np.where(lines > 0, A + 1, 0).astype(np.float32), np.ones((3, 3), np.uint8)) - 1
    Ab = np.where(lines > 0, A, Ab)
    interp, _, _ = across_interp(g, Ab, d)
    noise = _block_noise(g - cv2.blur(g, (3, 3)))
    if sign > 0:
        new = np.minimum(g, interp + tol * noise)
    else:
        new = np.maximum(g, interp - tol * noise)
    # never touch compact highlights (eye catchlights, glints): a point brighter than its
    # WHOLE ring r=4..6 px is a blob; a line pixel always has its own line in the ring
    ring = np.ones((13, 13), np.uint8); ring[3:10, 3:10] = 0
    gb = cv2.GaussianBlur(g, (0, 0), 0.8)
    blob = (gb - cv2.dilate(gb, ring) > 1.0 * noise).astype(np.uint8)
    blob = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = m & (1 - blob)
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.6)
    w = np.maximum(w, m) * (1 - blob)
    return g * (1 - w) + new * w

# ---------------------------------------------------------------- shape gate
def shape_gate(mask, max_width=7.0, min_len=12, dust_area=30, line_score=None, min_score=1.0):
    """Keep only thin elongated components (scratch remnants, also crossing ones) and
    small dust specks. Wide bands (fabric folds, highlights) and compact blobs (lace holes)
    are dropped. Width = 2 x 90th pct of the distance transform, length = area / width."""
    m = mask.astype(np.uint8)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        a = st[i, 4]
        if a <= dust_area:
            keep[i] = True; continue
        x, y, w, h = st[i, :4]
        d = dt[y:y+h, x:x+w][lab[y:y+h, x:x+w] == i]
        width = 2 * float(np.percentile(d, 75))
        ok = width <= max_width and a / max(width, 1) >= min_len and max(w, h) >= min_len
        if ok and line_score is not None:   # straight-line evidence along the component
            ok = float(np.median(line_score[y:y+h, x:x+w][lab[y:y+h, x:x+w] == i])) >= min_score
        keep[i] = ok
    return keep[lab].astype(np.uint8)

# ---------------------------------------------------------------- blobs
def grow_blobs(g, mask, k=4.0, extra=3, iters=4):
    """Compact thick defects (emulsion holes, blots): grow the mask into the adjacent
    anomalous halo (dark rim) + extra dilation, so LaMa does not copy the rim inward.
    Thin lines and crossings are left alone (only compact cores, aspect < 3)."""
    noise=_block_noise(g-cv2.blur(g,(3,3)))
    bg=cv2.medianBlur((np.clip(g,0,1)*255).astype(np.uint8),31).astype(np.float32)/255
    anom=(np.abs(g-bg)>k*noise).astype(np.uint8)
    dt=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3)
    core=(dt>=4).astype(np.uint8)
    n,lab,st,_=cv2.connectedComponentsWithStats(core,connectivity=8)
    big=np.zeros_like(core)
    for i in range(1,n):
        if st[i,4]<20: continue
        x,y,w,h=st[i,:4]; ys,xs=np.nonzero(lab[y:y+h,x:x+w]==i)
        (_,_),(rw,rh),_=cv2.minAreaRect(np.stack([xs,ys],1).astype(np.float32))
        if max(rw,rh)<=3*max(min(rw,rh),1): big[lab==i]=1
    if not big.any(): return mask, big
    grown=cv2.dilate(big,np.ones((9,9),np.uint8))&mask
    for _ in range(iters):
        grown=cv2.dilate(grown,np.ones((3,3),np.uint8))&(anom|mask)
    grown=cv2.dilate(grown,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*extra+1,2*extra+1)))
    return mask|grown, grown

# ---------------------------------------------------------------- BOPBTL x2
def scratch_prob_2x(gray, tile=1024, overlap=64):
    """BOPBTL on a 2x upscaled copy (scratches become 2-6 px, as in its training data),
    tiled to bound memory; probability returned at the working size."""
    h, w = gray.shape
    up = cv2.resize(gray, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)
    H, W = up.shape; out = np.zeros((H, W), np.float32); step = tile - 2 * overlap
    total, done = len(range(0, H, step)) * len(range(0, W, step)), 0
    for y in range(0, H, step):
        for x in range(0, W, step):
            done += 1
            progress.sub(done, total)
            y0, x0 = max(0, y - overlap), max(0, x - overlap)
            y1, x1 = min(H, y + step + overlap), min(W, x + step + overlap)
            p = _scratch_probability(up[y0:y1, x0:x1], 1.0)
            out[y:min(H, y + step), x:min(W, x + step)] = p[y - y0:y - y0 + min(step, H - y), x - x0:x - x0 + min(step, W - x)]
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)

def net_mask_2x(p, protect, thr=0.4, max_width=4.0):
    """Mask from the BOPBTL 2x probability: only thin (<=4 px) elongated marks, outside protected zones."""
    m = shape_gate((p > thr).astype(np.uint8), max_width=max_width, min_len=8, dust_area=6)
    return cv2.dilate(m, np.ones((3, 3), np.uint8)) & (1 - protect)


def protected_cleanup(img_gray_src, out_gray, protect, p2x=None, net_thr=0.5):
    """Lines in protected zones: ridge rules + (if available) BOPBTL 2x and a thin light core."""
    lines = protected_lines(img_gray_src, protect)
    if p2x is not None:
        lines |= ((p2x > net_thr) & (_thin_core(img_gray_src, both=False) > 0)).astype(np.uint8) & protect
    return clamp_lines(out_gray, lines), lines
