"""Layers 2-5: defect inpainting, denoising, faces, tones."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import torch

from . import progress
from .common import device, from_tensor, model_path, run_tiled, to_tensor


# ---------------------------------------------------------------- 2. LaMa
@lru_cache(maxsize=1)
def _lama():
    m = torch.jit.load(str(model_path("big-lama.pt")), map_location="cpu")
    m.eval()
    return m.to(device())


def inpaint(rgb: np.ndarray, mask: np.ndarray, tile: int = 1280, overlap: int = 128,
            margin: int = 192) -> np.ndarray:
    """Inpaints masked areas with the LaMa network; pixels outside the mask are unchanged.
    Large photos are processed in tiles (nearby context is enough for thin scratches).
    A sparse mask (mouth, second pass) is inpainted only around the defects
    (±margin px of context), instead of running the network on whole 1280x1280 tiles for a dozen pixels."""
    if not mask.any():
        return rgb
    m8 = mask.astype(np.uint8)
    reach = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * margin + 1, 2 * margin + 1)))
    if reach.mean() < 0.5:
        out = rgb.copy()
        n, lab, st, _ = cv2.connectedComponentsWithStats(reach, connectivity=8)
        for i in range(1, n):
            progress.sub(i, n - 1, "regions")
            x, y, bw, bh, _ = st[i]
            sub = ((lab[y:y + bh, x:x + bw] == i) & (m8[y:y + bh, x:x + bw] > 0)).astype(np.uint8)
            out[y:y + bh, x:x + bw] = _inpaint_tiled(out[y:y + bh, x:x + bw], sub, tile, overlap)
        return out
    return _inpaint_tiled(rgb, mask, tile, overlap)


def _inpaint_tiled(rgb: np.ndarray, mask: np.ndarray, tile: int, overlap: int) -> np.ndarray:
    h, w = mask.shape
    if max(h, w) > tile * 1.25:
        out = rgb.copy()
        step = tile - overlap
        total, done = len(range(0, h, step)) * len(range(0, w, step)), 0
        for y in range(0, h, step):
            for x in range(0, w, step):
                done += 1
                progress.sub(done, total)
                y0, x0 = min(y, max(h - tile, 0)), min(x, max(w - tile, 0))
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                inner = mask[y0:y1, x0:x1]
                if not inner.any():
                    continue
                # write only into the mask: overlaps are safe, the source is taken from out
                patch = _inpaint_one(out[y0:y1, x0:x1], inner)
                m = inner.astype(bool)
                out[y0:y1, x0:x1][m] = patch[m]
        return out
    return _inpaint_one(rgb, mask)


def _inpaint_one(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    ph, pw = (-h) % 8, (-w) % 8
    img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    m = np.pad(mask.astype(np.float32), ((0, ph), (0, pw)), mode="reflect")
    with torch.inference_mode():
        out = _lama()(to_tensor(img), torch.from_numpy(m)[None, None].to(device()))
    out = from_tensor(out)[:h, :w]
    alpha = mask.astype(np.float32)[..., None]
    return out * alpha + rgb * (1.0 - alpha)


# ---------------------------------------------------------------- 3. SCUNet
@lru_cache(maxsize=1)
def _scunet():
    from spandrel import ModelLoader

    d = ModelLoader().load_from_file(str(model_path("scunet_color_real_psnr.pth")))
    d.model.eval()
    return d.to(device())


def denoise(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Removes grain/noise. strength 0..1: denoising amount (lower = more grain is kept)."""
    if strength <= 0:
        return rgb
    model = _scunet()

    def run(patch: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return from_tensor(model(to_tensor(patch)))

    den = run_tiled(run, rgb, tile=512, overlap=48)
    return strength * den + (1.0 - strength) * rgb


# ---------------------------------------------------------------- 4. Faces
# 5 facial landmarks in a 512x512 frame (FFHQ template, as in CodeFormer/GFPGAN)
_FFHQ_5PTS = np.array(
    [[192.98, 239.95], [318.90, 240.19], [256.63, 314.02], [201.26, 371.41], [313.09, 371.15]],
    np.float32,
)


@dataclass
class FaceConfig:
    fidelity: float = 1.0      # CodeFormer w: 1.0 = closest to the source, 0 = most "beautified"
    blend: float = 0.35        # how much of the restored face to blend into the original
    min_size: int = 24         # faces smaller than this (px) are left alone
    score: float = 0.7         # detector confidence threshold


@lru_cache(maxsize=1)
def _codeformer():
    import spandrel_extra_arches
    from spandrel import ModelLoader

    spandrel_extra_arches.install(ignore_duplicates=True)
    d = ModelLoader().load_from_file(str(model_path("codeformer.pth")))
    d.model.eval()
    return d.to(device()).model


def _detect_faces(rgb: np.ndarray, cfg: FaceConfig) -> list[np.ndarray]:
    """Returns a list of 5x2 landmark arrays (in source coordinates).

    The detector runs at several scales (copies at 480/960/1600/2560/5120 px): small faces
    in group photos are found on the large copy, large portrait faces on the small one.
    Duplicates are merged.
    """
    bgr = (np.clip(rgb[..., ::-1], 0, 1) * 255).astype(np.uint8)
    side = max(rgb.shape[:2])
    found: list[tuple[float, np.ndarray]] = []
    for target in (480, 960, 1600, 2560, 5120):
        scale = min(2.0, target / side)
        big = cv2.resize(bgr, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        det = cv2.FaceDetectorYN.create(
            str(model_path("face_detection_yunet_2023mar.onnx")), "",
            (big.shape[1], big.shape[0]), cfg.score, 0.3, 5000,
        )
        _, faces = det.detect(big)
        for f in (faces if faces is not None else []):
            if min(f[2], f[3]) / scale < cfg.min_size:
                continue
            pts = f[4:14].reshape(5, 2) / scale
            eyes = pts[:2][np.argsort(pts[:2, 0])]
            mouth = pts[3:5][np.argsort(pts[3:5, 0])]
            found.append((float(f[14]), np.vstack([eyes, pts[2:3], mouth]).astype(np.float32)))
        if scale >= 2.0:
            break
    # merge duplicates: the same face found at different scales
    found.sort(key=lambda t: -t[0])
    result: list[np.ndarray] = []
    for _, pts in found:
        d = float(np.linalg.norm(pts[1] - pts[0]))
        if all(np.linalg.norm(pts.mean(0) - q.mean(0)) > 0.7 * d for q in result):
            result.append(pts)
    return result


def face_regions(rgb: np.ndarray, cfg: FaceConfig | None = None, scale: float = 1.0,
                 big_face: float = 45.0) -> np.ndarray:
    return face_masks(rgb, cfg, scale, big_face)[0]


def face_masks(rgb: np.ndarray, cfg: FaceConfig | None = None, scale: float = 1.0,
               big_face: float = 45.0) -> tuple[np.ndarray, np.ndarray]:
    """(protect, skin): uint8 masks.

    protect: areas that are never inpainted;
    skin: the rest of the face oval (the "texture" filter is disabled there).

    Only the eyes (with brows), nose tip and mouth are protected, since these are what
    the detectors mistake for defects. Forehead, cheeks and chin are cleaned as usual.
    On small faces (eye distance < big_face px on the 1280 copy) the zones
    are wider, because the landmarks are less accurate.
    """
    cfg = cfg or FaceConfig(min_size=12, score=0.6)
    h, w = rgb.shape[:2]
    m = np.zeros((h, w), np.uint8)
    skin = np.zeros((h, w), np.uint8)
    ears = np.zeros((h, w), np.uint8)
    lower = np.zeros((h, w), np.uint8)       # nose + mouth (no eyes)

    def ell(c, ax, ay, ang=0.0):
        cv2.ellipse(m, (int(c[0]), int(c[1])), (max(1, int(ax)), max(1, int(ay))), ang, 0, 360, 1, -1)

    faces = _detect_faces(rgb, cfg)
    face_masks.count = len(faces)
    for pts in faces:
        le, re, nose, lm, rm = pts
        d = float(np.linalg.norm(re - le))      # distance between the eyes
        ang = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
        # landmarks are less accurate on small faces, so widen the zones
        k = 1.35 if d / scale < big_face else 1.0
        cx, cy = pts.mean(axis=0)
        cv2.ellipse(skin, (int(cx), int(cy - 0.15 * d)), (int(1.2 * d), int(1.6 * d)), ang, 0, 360, 1, -1)
        for eye in (le, re):                    # eye + brow
            ell(eye - (0, 0.12 * d), k * 0.42 * d, k * 0.32 * d, ang)
        ell(nose, k * 0.25 * d, k * 0.2 * d, ang)       # nose tip, nostrils
        mouth = (lm + rm) / 2
        mw = float(np.linalg.norm(rm - lm))
        ell(mouth, k * (0.5 * mw + 0.15 * d), k * 0.28 * d, ang)   # lips, teeth
        for c, ax, ay in ((nose, 0.25 * d, 0.2 * d), (mouth, 0.5 * mw + 0.15 * d, 0.28 * d)):
            cv2.ellipse(lower, (int(c[0]), int(c[1])), (max(1, int(k * ax)), max(1, int(k * ay))), ang, 0, 360, 1, -1)
        # earlobes (to protect earrings from the blob detector)
        ex = (re - le) / max(d, 1e-6)
        ey = np.array([-ex[1], ex[0]])
        mid = (le + re) / 2
        for side in (-1, 1):
            c = mid + side * 1.15 * d * ex + 0.8 * d * ey
            cv2.ellipse(ears, (int(c[0]), int(c[1])), (int(0.45 * d), int(0.65 * d)), ang, 0, 360, 1, -1)
    face_masks.ears = ears
    face_masks.lower = lower
    return m, skin & (1 - m)


def keep_earrings(mask: np.ndarray, ears: np.ndarray, max_elong: float = 3.0) -> np.ndarray:
    """Removes compact spots in the earlobe zone (earrings) from the mask; keeps elongated scratches."""
    if not ears.any():
        return mask
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = mask.copy()
    hit = np.unique(lab[(ears > 0) & (mask > 0)])
    for i in hit[hit > 0]:
        x, y, bw, bh, area = st[i]
        elong = max(bw, bh) / max(1, min(bw, bh))
        if elong < max_elong and area > 0.3 * bw * bh:
            out[lab == i] = 0
    return out


def restore_faces(rgb: np.ndarray, cfg: FaceConfig) -> tuple[np.ndarray, int]:
    faces = _detect_faces(rgb, cfg)
    if not faces:
        return rgb, 0
    net = _codeformer()
    h, w = rgb.shape[:2]
    out = rgb.copy()
    for pts in faces:
        M, _ = cv2.estimateAffinePartial2D(pts, _FFHQ_5PTS, method=cv2.LMEDS)
        crop = cv2.warpAffine(rgb, M, (512, 512), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT101)
        # black-and-white input -> equal channels, as in the source
        x = to_tensor(crop) * 2.0 - 1.0
        with torch.inference_mode():
            y = net(x, weight=cfg.fidelity)
        if isinstance(y, (tuple, list)):
            y = y[0]
        restored = from_tensor((y + 1.0) / 2.0)
        Minv = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(restored, Minv, (w, h), flags=cv2.INTER_AREA,
                              borderMode=cv2.BORDER_CONSTANT)
        # soft mask: feathered face oval, so there is no seam
        fmask = np.zeros((512, 512), np.float32)
        cv2.ellipse(fmask, (256, 280), (190, 230), 0, 0, 360, 1.0, -1)
        fmask = cv2.GaussianBlur(fmask, (0, 0), 25)
        fmask = cv2.warpAffine(fmask, Minv, (w, h), flags=cv2.INTER_LINEAR)[..., None]
        a = fmask * cfg.blend
        # transfer luminance only (the face may drift slightly in color)
        if np.allclose(rgb[..., 0], rgb[..., 1], atol=0.02):
            back = np.repeat(back.mean(axis=2, keepdims=True), 3, axis=2)
        out = back * a + out * (1.0 - a)
    return out, len(faces)


# ---------------------------------------------------------------- 5. Tones
@dataclass
class ToneConfig:
    black_clip: float = 0.1     # % of pixels clipped to pure black
    white_clip: float = 0.1     # % of pixels clipped to pure white
    levels_amount: float = 1.0  # auto-levels strength
    clahe_amount: float = 0.3   # local contrast strength (0 = off)
    clahe_clip: float = 1.5
    clarity: float = 0.25       # "depth": large-radius local contrast
    sharpen: float = 0.25       # light sharpening (after denoising; stronger = "painted" look)
    sharpen_radius: float = 1.5
    scale: float = 1.0          # photo scale relative to ~1280 px
    auto_gamma: bool = True     # midtone correction for overexposed/dark frames
    bright_median: float = 0.62 # brightness median above this = overexposed frame
    dark_median: float = 0.22   # median below this = dark frame
    max_gamma: float = 2.0


def tone(rgb: np.ndarray, cfg: ToneConfig) -> np.ndarray:
    y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(y, [cfg.black_clip, 100 - cfg.white_clip])
    if hi - lo > 0.05:
        lv = (rgb - lo) / (hi - lo)
        rgb = cfg.levels_amount * lv + (1 - cfg.levels_amount) * rgb
    rgb = np.clip(rgb, 0, 1)
    if cfg.auto_gamma:
        # overexposed (faded) or dark frames: shift the midtones,
        # black and white points stay in place
        med = float(np.median(rgb @ np.array([0.299, 0.587, 0.114], np.float32)))
        gamma = 1.0
        if med > cfg.bright_median:
            gamma = min(cfg.max_gamma, np.log(cfg.bright_median) / np.log(max(med, 1e-3)))
        elif med < cfg.dark_median:
            gamma = max(1 / cfg.max_gamma, np.log(cfg.dark_median) / np.log(max(med, 1e-3)))
        if abs(gamma - 1) > 0.02:
            rgb = np.power(np.clip(rgb, 1e-6, 1), gamma)
    if cfg.clahe_amount > 0:
        y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        y16 = (y * 65535).astype(np.uint16)
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8))
        y2 = clahe.apply(y16).astype(np.float32) / 65535
        ratio = (y2 - y)[..., None] * cfg.clahe_amount
        rgb = np.clip(rgb + ratio, 0, 1)
    y = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    delta = np.zeros_like(y)
    if cfg.clarity > 0:
        # stronger in midtones, weaker in shadows/highlights, to avoid halos and "muddiness"
        mid = 1.0 - (2.0 * y - 1.0) ** 2
        delta += cfg.clarity * mid * (y - cv2.GaussianBlur(y, (0, 0), 20 * cfg.scale))
    if cfg.sharpen > 0:
        delta += cfg.sharpen * (y - cv2.GaussianBlur(y, (0, 0), cfg.sharpen_radius * cfg.scale ** 0.5))
    return np.clip(rgb + delta[..., None], 0, 1)


# ---------------------------------------------------------------- 6. Color
# Two DDColor weight sets, averaged. "modelscope" alone paints white fabric, lace and
# birch bark pink; "artistic" keeps whites white but sometimes leaves skin greyish.
# Their weighted mean keeps the best of both.
DDCOLOR_WEIGHTS = (("ddcolor_artistic.pth", 0.8), ("ddcolor_modelscope.pth", 0.2))


@lru_cache(maxsize=2)
def _ddcolor(weights: str = "ddcolor_artistic.pth"):
    from .ddcolor import DDColor

    net = DDColor(encoder_name="convnext-l", decoder_name="MultiScaleColorDecoder",
                  input_size=[512, 512], num_output_channels=2, last_norm="Spectral",
                  do_normalize=False, num_queries=100, num_scales=3, dec_layers=9)
    ck = torch.load(str(model_path(weights)), map_location="cpu", weights_only=False)
    net.load_state_dict(ck.get("params", ck), strict=False)
    net.eval()
    return net.to(device())


def colorize(rgb: np.ndarray, saturation: float = 1.0, chroma_limit: float = 28.0) -> np.ndarray:
    """Colorization with DDColor. The network predicts only color (the a,b channels in Lab);
    luminance L is taken unchanged from our restored photo,
    so details and tones stay exactly the same as in the B&W version."""
    img = np.clip(rgb, 0, 1).astype(np.float32)
    h, w = img.shape[:2]
    L = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[..., :1]
    small = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    Ls = cv2.cvtColor(small, cv2.COLOR_RGB2Lab)[..., :1]
    gray = cv2.cvtColor(np.concatenate([Ls, np.zeros_like(Ls), np.zeros_like(Ls)], -1), cv2.COLOR_Lab2RGB)
    ab = 0.0
    with torch.inference_mode():
        for weights, k in DDCOLOR_WEIGHTS:
            ab = ab + k * _ddcolor(weights)(to_tensor(gray))[0].float().cpu().numpy().transpose(1, 2, 0)
    ab = cv2.resize(ab, (w, h), interpolation=cv2.INTER_CUBIC) * saturation
    # near-white stays near-white: a bright surface in a B&W photo is far more often
    # white cloth, lace, bark or sky than a pastel colour, so chroma fades out above L≈72
    t = np.clip((L - 72.0) / (95.0 - 72.0), 0, 1)
    ab = ab * (1 - 0.75 * t * t * (3 - 2 * t))
    # soft saturation limit: muted colors are unchanged, "loud" ones
    # (sunburnt skin, garish hues) are gently toned down
    c = np.hypot(ab[..., 0], ab[..., 1])[..., None]
    ab = ab * (chroma_limit * np.tanh(c / chroma_limit) / np.maximum(c, 1e-6))
    return np.clip(cv2.cvtColor(np.concatenate([L, ab], -1), cv2.COLOR_Lab2RGB), 0, 1)
