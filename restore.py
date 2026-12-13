#!/usr/bin/env python3
"""Local restoration of old photos with several layers of neural networks (CPU, or an NVIDIA GPU if present).

Examples:
    python restore.py                              # everything from Job/In -> Job/Out
    python restore.py Job/In/024.jpg               # a single file -> Job/Out
    python restore.py Job/In/024.jpg --denoise 0.5

Layers (in order):
    0c. scratch compensation at scan resolution: the brightness thin scratches add is subtracted,
        the picture under them is kept (a software "wet scan")  -> steps/<name>/0c_compensate.png
    0. faint stripe removal (subtraction)   -> steps/<name>/0_destripe.png
    1. defect mask (scratches, dust)        -> steps/<name>/1_mask.png
    2. defect inpainting (LaMa)             -> steps/<name>/2_inpaint.png
    3. denoising (SCUNet)                   -> steps/<name>/3_denoise.png
    4. face restoration (CodeFormer, only with --faces) -> steps/<name>/4_faces.png
    5. tones (levels + clarity + sharpening) -> Job/Albums/<album>/Restored/BW/<name>.png (scan resolution)
    6. add back some of the real film grain (texture instead of a "plastic" look)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import multiprocessing as mp
import os
import shlex
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import queue as queue_mod
import sys
import time
from pathlib import Path

from dataclasses import replace

# When loading the face detector, OpenCV prints useless WARN lines straight to the terminal and
# breaks the progress screen; the variable must be set before importing cv2 (child processes inherit it)
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
import torch

from photorepair.common import IMAGE_EXTS, device_info, load_image, save_image, set_device
from photorepair.rounds import new_fraction, round_mask
from photorepair.layers import FaceConfig, colorize, face_masks, keep_earrings, ToneConfig, denoise, inpaint, restore_faces, tone
from photorepair.scratches import ScratchConfig, destripe, detect_defects, overlay, speck_mask, suppress_thin_bright
from photorepair import albums as A
from photorepair import progress as P
from photorepair.compensate import compensate_scratches
from photorepair import scratch_extra as SX


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, nargs="?", default=Path("Job/In"), help="input file or folder (default: Job/In)")
    p.add_argument("output", type=Path, nargs="?", default=Path("Job/Out"), help="output folder (default: Job/Out)")
    g = p.add_argument_group("scratches")
    g.add_argument("--scratch-threshold", type=float, default=ScratchConfig.line_threshold,
                   help="scratch sensitivity: lower = catches more (default: %(default)s)")
    g.add_argument("--destripe", type=float, default=ScratchConfig.destripe_threshold,
                   help="faint stripe removal threshold, lower = stronger, 0 = off (default: %(default)s)")
    g.add_argument("--destripe-passes", type=int, default=2, help="number of stripe removal passes")
    g.add_argument("--no-compensate", action="store_true",
                   help="do not subtract the brightness of thin scratches at scan resolution (they are then only inpainted)")
    g.add_argument("--dark-scratches", action="store_true", help="also detect dark scratches")
    g.add_argument("--blobs", action="store_true",
                   help="remove large white spots (emulsion damage). For indoor shots; outdoors it confuses them with gaps in foliage")
    g.add_argument("--dark-blobs", action="store_true", help="also remove dark blotches (careful: shadows, gaps in foliage)")
    g.add_argument("--vertical", action="store_true", help="(kept for old .args files: vertical scratches are now searched by default)")
    g.add_argument("--no-vertical", action="store_true", help="do not search vertical scratches with the line detector")
    g.add_argument("--no-wide", action="store_true", help="do not detect wide soft-edged abrasions (5-20 px bands)")
    g.add_argument("--no-trace", action="store_true", help="do not follow detected scratches past their ends")
    g.add_argument("--inpaint-faces", action="store_true",
                   help="inpaint defects on faces too (by default faces are protected: teeth/smiles are easily mistaken for scratches)")
    g.add_argument("--no-inpaint", action="store_true", help="do not inpaint defects")
    g.add_argument("--no-net2x", action="store_true", help="skip BOPBTL network scratch detection on a 2x copy (saves ~100 s)")
    g.add_argument("--skin-tolerance", type=float, default=3.0,
                   help="grain tolerance for skin cleanup (higher = fewer dark speckles, default: %(default)s)")
    g.add_argument("--no-mouth-clean", dest="mouth_clean", action="store_false",
                   help="do not inpaint scratches and specks around the mouth and nose")
    g.add_argument("--no-face-lines", action="store_true", help="do not clean thin bright lines in protected face areas")
    g.add_argument("--second-pass", type=int, default=3,
                   help="up to N extra detection + inpainting rounds on the cleaned image; stops early when a round "
                        "finds < 0.05%% of the area (0 = off, default: %(default)s)")
    g.add_argument("--skin-clean", type=float, default=0.5,
                   help="suppress thin bright scratches on facial skin 0..1 (default: %(default)s)")
    g = p.add_argument_group("noise")
    g.add_argument("--denoise", type=float, default=0.7, help="denoising strength 0..1 outside faces (default: %(default)s)")
    g.add_argument("--face-denoise", type=float, default=0.2,
                   help="denoising strength on faces 0..1 (default: %(default)s; higher = smoother but more rubbery)")
    g.add_argument("--grain", type=float, default=0.0,
                   help="how much real film grain to add back at the end 0..1 (default: %(default)s)")
    g = p.add_argument_group("faces")
    g.add_argument("--retouch", action="store_true",
                   help="also save <name>_retouch: full neural face retouch (CodeFormer). "
                        "Cleaner, but features are partly hallucinated; the main result is unchanged")
    g.add_argument("--retouch-fidelity", type=float, default=0.7,
                   help="retouch fidelity 0..1 (higher = closer to the original, default: %(default)s)")
    g.add_argument("--faces", action="store_true",
                   help="restore faces with CodeFormer (may alter facial features; off by default)")
    g.add_argument("--face-fidelity", type=float, default=FaceConfig.fidelity,
                   help="1.0 = as close to the original as possible, 0 = more invention (default: %(default)s)")
    g.add_argument("--face-blend", type=float, default=FaceConfig.blend,
                   help="blend amount of the restored face 0..1 (default: %(default)s)")
    g = p.add_argument_group("tones")
    g.add_argument("--no-tone", action="store_true", help="leave tones/contrast untouched")
    g.add_argument("--no-auto-gamma", action="store_true", help="do not correct midtones of overexposed/dark frames")
    g.add_argument("--clahe", type=float, default=ToneConfig.clahe_amount, help="CLAHE local contrast 0..1")
    g.add_argument("--clarity", type=float, default=ToneConfig.clarity, help="clarity (default: %(default)s, 0 = off)")
    g.add_argument("--sharpen", type=float, default=ToneConfig.sharpen, help="sharpening (default: %(default)s, 0 = off)")
    p.add_argument("--max-size", type=int, default=2560,
                   help="working size along the long side, px (default: %(default)s; 0 = same as the original). "
                        "Larger is rarely useful: the negative is not that sharp, anything above is just grain and scratches")
    p.add_argument("--color", action=argparse.BooleanOptionalAction, default=True,
                   help="also save a colorized version with DDColor (default: yes; --no-color for B&W only)")
    p.add_argument("--recolor", action="store_true",
                   help="only recolor already restored B/W photos (no reprocessing)")
    p.add_argument("--saturation", type=float, default=0.9, help="colorization saturation (default: %(default)s)")
    p.add_argument("--crop", type=str, default="",
                   help="process only the x,y,w,h fragment (fractions 0..1), for quickly testing settings")
    p.add_argument("--force", action="store_true",
                   help="reprocess already processed photos too (by default only new ones in a folder are processed)")
    p.add_argument("--no-steps", action="store_true", help="do not save intermediate layers")
    p.add_argument("--albums", type=Path, default=Path("Job/Albums"),
                   help="where the finished photos go, one folder per album with "
                        "Preview / Restored / Scans inside (default: %(default)s)")
    p.add_argument("--preview-prefix", action="store_true",
                   help="start preview file names with the album name (1985 Wedding-080.jpg)")
    p.add_argument("--verbose", action="store_true",
                   help="detailed line-by-line output instead of the progress screen (one photo at a time)")
    p.add_argument("--jobs", type=int, default=0,
                   help="how many photos to process in parallel (0 = auto: up to 4, based on free memory, ~6 GB per photo)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads per photo (0 = cores / jobs)")
    p.add_argument("--device", default="auto",
                   help="where the networks run: auto (NVIDIA GPU if PyTorch sees one, else CPU), cpu, cuda, cuda:1... "
                        "(default: %(default)s)")
    return p.parse_args(argv)


def collect(inp: Path) -> list[Path]:
    if inp.is_file():
        return [inp]
    if inp.is_dir():
        # include all subfolders; skip hidden folders/files
        return sorted(f for f in inp.rglob("*")
                      if f.is_file() and f.suffix.lower() in IMAGE_EXTS
                      and not any(part.startswith(".") for part in f.relative_to(inp).parts))
    sys.exit(f"Not found: {inp}")


def side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    gap = np.ones((a.shape[0], 8, 3), np.float32)
    return np.concatenate([a, gap, b], axis=1)


WORK_SIZE = 1280  # size the detectors are tuned for


def _odd_int(x: float) -> int:
    n = max(3, int(round(x)))
    return n if n % 2 else n + 1


def _small(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (round(w / scale), round(h / scale)), interpolation=cv2.INTER_AREA)


def compensate_full(src: np.ndarray, max_size: int) -> np.ndarray:
    """Scratch compensation on the full-resolution scan, with eyes, nose, mouth and earlobes left out.

    Faces are found on a working-size copy (as everywhere else); the protected zones are scaled up."""
    side = max(src.shape[:2])
    k = side / max_size if max_size and side > max_size else 1.0
    small = _small(src, k) if k > 1 else src
    protect, _ = face_masks(small, scale=max(1.0, max(small.shape[:2]) / WORK_SIZE))
    protect = protect | face_masks.ears
    if protect.shape != src.shape[:2]:   # even when empty: no faces found must not break the shapes
        protect = cv2.resize(protect, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_NEAREST)
    out, _ = compensate_scratches(src, protect=protect)
    return out


def destripe_scaled(img: np.ndarray, cfg: ScratchConfig, scale: float, passes: int) -> np.ndarray:
    """Stripe removal: on a large scan the correction is computed on a ~WORK_SIZE px copy
    (where the detector is tuned and grain does not interfere) and upscaled to full size."""
    if scale <= 1:
        for _ in range(passes):
            img = destripe(img, cfg)
        return img
    small = _small(img, scale)
    fixed = small
    for _ in range(passes):
        fixed = destripe(fixed, cfg)
    corr = (small - fixed)[..., :1]          # the correction is the same for all channels
    h, w = img.shape[:2]
    corr = cv2.resize(corr, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(img - corr, 0, 1)


def detect_scaled(img: np.ndarray, cfg: ScratchConfig, scale: float, skin: np.ndarray | None = None) -> np.ndarray:
    """Detects defects on a ~WORK_SIZE px copy and upscales the mask to full size."""
    if scale <= 1:
        return detect_defects(img, cfg, skin)
    h, w = img.shape[:2]
    # fine scratches: at the current size; wide abrasions only on the copy (their widths are tuned for ~1280 px)
    full = detect_defects(img, replace(cfg, wide=False), skin) if scale <= 2.5 else 0
    small = _small(img, scale)
    sskin = None if skin is None else cv2.resize(skin, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = detect_defects(small, replace(cfg, dilate=0), sskin)
    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    m = (m > 0.3).astype(np.uint8)
    d = 2 * max(1, round(cfg.dilate * scale / 2)) + 1   # ~1 px margin on the copy -> scaled proportionally
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))) | full


def wide_scaled(img: np.ndarray, cfg: ScratchConfig, scale: float) -> np.ndarray:
    """Wide-abrasion mask computed on the ~WORK_SIZE px copy (where its widths are tuned), at img's size."""
    from photorepair.scratch_wide import wide_abrasion_mask
    g = img @ np.array([0.299, 0.587, 0.114], np.float32)
    if scale <= 1:
        return wide_abrasion_mask(g, thr=cfg.wide_threshold, min_len=cfg.wide_min_length)
    h, w = g.shape
    m = wide_abrasion_mask(_small(g, scale), thr=cfg.wide_threshold, min_len=cfg.wide_min_length)
    return (cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.3).astype(np.uint8)


def process(path: Path, args: argparse.Namespace, rel: Path = Path()) -> None:
    """rel is the photo's subfolder relative to the input folder; it is mirrored in the output folder."""
    t0 = time.time()
    name = path.stem
    def step(label: str, fname: str, img: np.ndarray, gray: bool) -> None:
        print(f"  {label:<28s} {time.time() - t0:6.1f} s", flush=True)
        if not args.no_steps:
            save_image(args.output / "steps" / rel / name / fname, img, gray)

    P.stage(1)
    P.detail("reading file")
    src, gray = load_image(path)
    orig_h, orig_w = src.shape[:2]
    print(f"{rel / path.name}: {src.shape[1]}x{src.shape[0]}, {'B&W' if gray else 'color'}")
    print(f"  device: {device_info()}")
    orig_side = max(src.shape[:2])          # the result is saved at the original scan resolution
    if not args.no_compensate:
        P.detail(f"{orig_w}x{orig_h} · subtracting the brightness of thin scratches (scan resolution)")
        src = compensate_full(src, args.max_size)
    if args.max_size and max(src.shape[:2]) > args.max_size:
        k = max(src.shape[:2]) / args.max_size
        src = _small(src, k)
        print(f"  downscaled to {src.shape[1]}x{src.shape[0]} (working size)")
    full_side = max(src.shape[:2])          # scale is computed from the whole frame (matters for --crop)
    if args.crop:
        fx, fy, fw, fh = (float(v) for v in args.crop.split(","))
        H, W = src.shape[:2]
        src = src[int(fy * H):int((fy + fh) * H), int(fx * W):int((fx + fw) * W)].copy()
        name += "_crop"
        print(f"  fragment {src.shape[1]}x{src.shape[0]}")
    img = src
    if not args.no_compensate:
        step("0c. scratch compensation", "0c_compensate.png", img, gray)

    # all settings are tuned for ~1280 px; for large scans the scale is recomputed
    scale = max(1.0, full_side / WORK_SIZE)
    if scale > 1:
        print(f"  large scan: scale x{scale:.1f}, defect detection on a {WORK_SIZE} px copy")
    scfg = ScratchConfig(line_threshold=args.scratch_threshold,
                         detect_dark=args.dark_scratches, vertical_lines=not args.no_vertical, blobs=args.blobs or args.dark_blobs, dark_blobs=args.dark_blobs,
                         destripe_threshold=args.destripe, wide=not args.no_wide,
                         trace=not args.no_trace)
    P.detail(f"{orig_w}x{orig_h} → working {img.shape[1]}x{img.shape[0]}, faint stripe removal")
    if args.destripe > 0:
        img = destripe_scaled(img, scfg, scale, args.destripe_passes)
        if scale > 1:
            for _ in range(args.destripe_passes):   # thin stripes: at the working size
                img = destripe(img, scfg)
        step("0. faint stripe removal", "0_destripe.png", img, gray)
    P.stage(2)
    P.detail("face detection (YuNet)")
    protect, skin = face_masks(img, scale=scale)
    nf = face_masks.count
    print(f"  faces found: {nf}")
    P.detail(f"faces: {nf} · scratches, stripes, dust + BOPBTL detector network")
    mask = detect_scaled(img, scfg, scale, skin)
    gsrc = img @ np.array([0.299, 0.587, 0.114], np.float32)
    P.detail(f"faces: {nf} · detector network on a ×2 copy (fine scratches)")
    p2x = None if args.no_net2x else SX.scratch_prob_2x(gsrc)
    if p2x is not None:
        mask |= SX.net_mask_2x(p2x, protect)
    P.detail(f"faces: {nf} · large spots")
    mask, _ = SX.grow_blobs(gsrc, mask)          # rims of large spots -> into the mask
    if not args.inpaint_faces:
        # never inpaint eyes, nose, mouth: detectors mistake eye highlights, teeth and
        # the mouth line for defects. The rest of the face is cleaned as usual.
        mask &= 1 - protect
        mask = keep_earrings(mask, face_masks.ears)   # earrings are not dust
    step(f"1. defect mask ({mask.mean() * 100:.1f}%)", "1_mask.png", overlay(img, mask), False)

    P.stage(3)
    P.detail(f"defects: {mask.mean() * 100:.1f}% of area")
    if not args.no_inpaint:
        img = inpaint(img, mask)
        step("2. inpainting (LaMa)", "2_inpaint.png", img, gray)

    P.stage(4)
    P.detail(f"faces: {nf} · scratches across eyes, brows, lips (no repainting)")
    if not args.no_face_lines and protect.any():
        # protected areas: no generation, just pull thin-line brightness toward the neighbors
        y, lines = SX.protected_cleanup(gsrc, img @ np.array([0.299, 0.587, 0.114], np.float32), protect, p2x)
        img = np.clip(img + (y - img @ np.array([0.299, 0.587, 0.114], np.float32))[..., None], 0, 1)
        step(f"2b. face-area lines ({int(lines.sum())} px)", "2b_facelines.png", img, gray)
        # nose and mouth (not eyes): scratches across the lips and dust specks are inpainted with a narrow mask;
        # pulling brightness alone is not enough there, dirt remains
        lower = face_masks.lower & protect
        if args.mouth_clean and lower.any():
            lm = cv2.dilate(((lines > 0) & (lower > 0)).astype(np.uint8), np.ones((3, 3), np.uint8))
            lm |= speck_mask(img, lower, scale)
            P.detail(f"faces: {nf} · mouth and nose: {int(lm.sum())} px of scratches and dust")
            if lm.any():
                img = inpaint(img, lm)
                step(f"2b. mouth and nose ({int(lm.sum())} px)", "2b_mouth.png", img, gray)

    def skin_clean(im):
        return suppress_thin_bright(im, skin, args.skin_clean, width=_odd_int(2.5 * max(1.0, scale)),
                                    tolerance=args.skin_tolerance)

    if args.skin_clean > 0 and skin.any():
        P.detail(f"faces: {nf} · thin bright scratches on skin")
        img = skin_clean(img)
        step("2a. fine scratches on skin", "2a_skin.png", img, gray)

    P.stage(5)
    done = np.zeros(img.shape[:2], np.uint8)     # pixels inpainted by the rounds so far
    ears = face_masks.ears if not args.inpaint_faces else np.zeros_like(done)
    for rnd in range(1, (args.second_pass if not args.no_inpaint else 0) + 1):
        # after a pass scratch density drops, so the texture filter no longer rejects the rest
        P.detail(f"round {rnd}: repeat detection on the cleaned image")
        g2 = img @ np.array([0.299, 0.587, 0.114], np.float32)
        _, best, _ = SX.ridge_mask(g2, 1.0, max_density=1, return_score=True)
        m2 = detect_scaled(img, replace(scfg, wide=False), scale, skin) & (1 - protect)
        m2 = SX.shape_gate(m2, line_score=cv2.dilate(best, np.ones((5, 5), np.uint8)), min_score=1.0)
        if scfg.wide:   # wide abrasions are not thin lines: they would not pass the shape gate
            m2 |= wide_scaled(img, scfg, scale) & (1 - protect)
        m2 = round_mask(m2, protect, ears)
        new = new_fraction(m2, done)
        done |= m2
        if m2.any():
            P.detail(f"round {rnd}: inpainting what was found: {m2.mean() * 100:.2f}% of area")
            img = inpaint(img, m2)
            if args.skin_clean > 0 and skin.any():
                img = skin_clean(img)
        step(f"2c. second pass, round {rnd} ({m2.mean() * 100:.2f}%)", f"2c_pass{rnd}.png", img, gray)
        if new < 0.0005:      # nothing new found (only old seams): further rounds would change nothing
            break

    P.stage(6)
    P.detail(f"background {args.denoise:.0%}, faces {args.face_denoise:.0%}")
    grain = None
    if args.denoise > 0 or args.face_denoise > 0:
        den = denoise(img, 1.0)
        # weaker on faces: full denoising turns skin into a rubber mask
        face = cv2.GaussianBlur(np.clip(protect + skin, 0, 1).astype(np.float32), (0, 0), 8 * scale)
        s = (args.face_denoise * face + args.denoise * (1 - face))[..., None]
        den = s * den + (1 - s) * img
        grain = img - den          # real grain: part of it is added back at the end
        # ...but without stripes: anything elongated along a row is leftover stripes, not grain
        g1 = grain[..., :1]
        g1 = g1 - cv2.blur(g1, (31, 1))[..., None]
        grain = np.repeat(g1, 3, axis=2)
        img = den
        step("3. denoising (SCUNet)", "3_denoise.png", img, gray)

    if args.faces:
        img, n = restore_faces(img, FaceConfig(fidelity=args.face_fidelity, blend=args.face_blend))
        step(f"4. faces (CodeFormer): {n}", "4_faces.png", img, gray)

    P.stage(7)
    P.detail("levels, local contrast, sharpening")
    if not args.no_tone:
        img = tone(img, ToneConfig(clahe_amount=args.clahe, clarity=args.clarity, sharpen=args.sharpen, scale=scale, auto_gamma=not args.no_auto_gamma))

    if grain is not None and args.grain > 0:
        img = np.clip(img + args.grain * grain, 0, 1)

    # final images go to the album (Restored/BW, /Color), at the original scan resolution;
    # a --crop fragment is a test, not a photo: it stays in the output folder
    k = orig_side / full_side
    out = img
    if k > 1.01:
        h, w = img.shape[:2]
        out = np.clip(cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_LANCZOS4), 0, 1)
    if args.crop:
        bw_path, color_path = args.output / rel / f"{name}.png", args.output / rel / f"{name}_color.png"
    else:
        bw_path = A.restored_path(args.albums, rel, name)
        color_path = A.restored_path(args.albums, rel, name, color=True)
    P.detail(f"upscaling to {out.shape[1]}x{out.shape[0]} and writing 16-bit PNG")
    save_image(bw_path, out, gray, bits=16)
    if args.color:
        P.stage(8)
        P.detail("neural network infers color, brightness and detail from the B&W version")
        save_image(color_path, colorize(out, args.saturation), False)
        print(f"  color (DDColor)               {time.time() - t0:6.1f} s")
    if args.retouch:
        ret, n = restore_faces(img.astype(np.float32), FaceConfig(fidelity=args.retouch_fidelity, blend=1.0))
        save_image(args.output / rel / f"{name}_retouch.png", ret, gray, bits=16)
        if args.color:
            save_image(args.output / rel / f"{name}_retouch_color.jpg", colorize(ret, args.saturation), False)
        print(f"  face retouch ({n})            {time.time() - t0:6.1f} s")
    save_image(args.output / rel / f"{name}_compare.jpg", side_by_side(src, img), gray)
    if not args.crop:
        A.copy_scan(path, args.albums, rel)
    print(f"  done: {bw_path}  ({time.time() - t0:.1f} s)")


def recolor(path: Path, args: argparse.Namespace, rel: Path = Path()) -> None:
    src = A.restored_path(args.albums, rel, path.stem)
    if not src.exists():
        print(f"  missing {src}: process the photo first")
        return
    img, _ = load_image(src)
    dst = A.restored_path(args.albums, rel, path.stem, color=True)
    save_image(dst, colorize(img, args.saturation), False)
    print(f"  recolored: {dst}")


def _run_one(f: Path, rel: Path, fargs: argparse.Namespace, threads: int, quiet: bool,
             queue=None, key: str = ""):
    """Process one photo (possibly in a separate process). Returns (ok, log, seconds).
    queue receives progress messages (stage, tiles) for the progress screen."""
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    set_device(fargs.device)    # also in worker processes: they start with the default (CPU)
    if queue is not None:
        P.set_hook(lambda msg: queue.put((key, msg)))
    buf = io.StringIO()
    t0 = time.time()
    ok = True
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        try:
            if fargs.recolor:
                recolor(f, fargs, rel)
            else:
                process(f, fargs, rel)
        except Exception as e:  # one broken image must not stop the whole batch
            ok = False
            print(f"  ERROR {rel / f.name}: {e}")
            traceback.print_exc(file=sys.stdout)
    P.set_hook(None)
    return ok, buf.getvalue(), time.time() - t0


def _hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60}:{sec % 60:02d}"


def _mem_free_gb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            return next(int(l.split()[1]) for l in fh if l.startswith("MemAvailable")) / 1024 ** 2
    except Exception:
        return float("nan")


class _Screen:
    """Progress screen: an overall line + a block for each photo in progress:
    stage, a bar over image tiles and a "what is happening right now" line."""

    NAME_W = 44

    def __init__(self, total: int, jobs: int, threads: int, dev: str):
        from rich.console import Console
        from rich.live import Live
        # bind to the real terminal now: with jobs == 1, _run_one redirects sys.stdout into the log buffer,
        # and a Console without its own file would draw the progress screen there
        self.console = Console(file=sys.stdout, highlight=False)
        self.total, self.done, self.failed, self.t0 = total, 0, 0, time.time()
        self.rows: dict[str, dict] = {}
        self.finished: set[str] = set()
        self.jobs, self.threads = jobs, threads
        from rich.markup import escape
        # shown on the live status line for the whole run: bright, not dimmed like the rest of it
        self.dev = (f"[bold green]GPU {escape(dev)}[/]" if dev != "cpu" else "[bold yellow]CPU[/]")
        self.live = Live(console=self.console, refresh_per_second=4, get_renderable=self.render,
                         transient=False, redirect_stdout=False, redirect_stderr=False)
        self.console.print(f"Photos: [bold]{total}[/] · in parallel: [bold]{jobs}[/] × {threads} threads "
                           f"· device: {self.dev} · logs: Out/logs/")

    def __enter__(self):
        self.live.start()
        return self

    def __exit__(self, *exc):
        self.live.stop()

    # ---- events from processing
    def event(self, key: str, msg: tuple) -> None:
        if key in self.finished:
            return
        from rich.spinner import Spinner
        row = self.rows.setdefault(key, dict(t0=time.time(), stage="starting", idx=0, n=len(P.STAGES),
                                             detail="loading neural networks", d=0, t=None, unit="",
                                             spin=Spinner("dots", style="green")))
        kind = msg[0]
        if kind == "stage":
            _, row["idx"], row["n"], row["stage"] = msg
            row.update(detail="", d=0, t=None, unit="")
        elif kind == "detail":
            row.update(detail=msg[1], d=0, t=None, unit="")
        elif kind == "sub":
            _, row["d"], row["t"], row["unit"] = msg

    def finish(self, key: str, ok: bool, sec: float, note: str = "") -> None:
        from rich.markup import escape
        self.finished.add(key)
        self.rows.pop(key, None)
        self.done += 1
        if ok:
            self.console.print(f"[green]✓[/] {escape(key)}  [dim]{sec / 60:.1f} min{(' · ' + escape(note)) if note else ''}[/]")
        else:
            self.failed += 1
            self.console.print(f"[bold red]✗ {escape(key)}  ERROR:[/] {escape(note)}")

    # ---- rendering
    def render(self):
        from rich.console import Group
        from rich.markup import escape
        from rich.progress_bar import ProgressBar
        from rich.spinner import Spinner
        from rich.table import Table
        from rich.text import Text
        el = time.time() - self.t0
        if not hasattr(self, "_spin"):
            self._spin = Spinner("dots", style="bold green")
        info = f"[bold]{self.done}[/]/{self.total} done"
        if self.done:
            info += f" · {el / self.done / 60:.1f} min/photo"
            if self.done < self.total:
                info += f" · ~{_hms(el / self.done * (self.total - self.done))} left"
        else:
            info += " · estimate after the first photo"
        load = os.getloadavg()[0]
        sysline = (f"[dim]elapsed {_hms(el)} ·[/] device: {self.dev} [dim]· CPU load {load:.1f}/{os.cpu_count()} · "
                   f"free memory {_mem_free_gb():.1f} GB[/]")
        head = Table.grid(padding=(0, 1), expand=True)
        head.add_column(width=2)
        head.add_column(no_wrap=True)
        head.add_column(ratio=1)
        head.add_column(no_wrap=True, justify="right")
        head.add_row(self._spin, "[bold]Restoration[/]",
                     ProgressBar(total=max(self.total, 1), completed=self.done), Text.from_markup(info))
        parts = [head, Text.from_markup("   " + sysline)]
        for key, r in self.rows.items():
            g = Table.grid(padding=(0, 1), expand=True)
            g.add_column(width=2)
            g.add_column(width=self.NAME_W, no_wrap=True, overflow="ellipsis")
            g.add_column(ratio=1)
            g.add_column(width=16, no_wrap=True, justify="right")
            g.add_column(width=8, no_wrap=True, justify="right")
            title = f"{escape(key)}  [cyan]{r['idx']}/{r['n']}[/] [bold]{escape(r['stage'])}[/]"
            bar = (ProgressBar(total=r["t"], completed=r["d"]) if r["t"]
                   else ProgressBar(total=None, pulse=True))
            sub = f"{r['d']}/{r['t']} {r['unit']}" if r["t"] else ""
            g.add_row(r["spin"], Text.from_markup(title), bar, sub, _hms(time.time() - r["t0"]))
            parts.append(Text(""))
            parts.append(g)
            if r["detail"]:
                t = Text.from_markup(f"     [dim]└ {escape(r['detail'])}[/]", overflow="ellipsis")
                t.no_wrap = True
                parts.append(t)
        return Group(*parts)

    def summary(self) -> None:
        el = _hms(time.time() - self.t0)
        bad = f", [red]failed: {self.failed}[/]" if self.failed else ""
        self.console.print()
        self.console.print(f"[bold]Done:[/] {self.done - self.failed} of {self.total} in {el}{bad}")


def _note(log: str) -> str:
    """Short per-photo summary from the log: faces, defect area."""
    import re
    parts = []
    m = re.search(r"faces found: (\d+)", log)
    if m:
        parts.append(f"faces {m.group(1)}")
    m = re.search(r"defect mask \(([\d.]+)%\)", log)
    if m:
        parts.append(f"defects {m.group(1)}%")
    m = re.search(r"second pass, round \d+ \(([\d.]+)%\)", log)
    if m:
        parts.append(f"second pass {m.group(1)}%")
    return " · ".join(parts)


def _save_log(out: Path, rel: Path, f: Path, log: str) -> None:
    p = out / "logs" / rel / f"{f.stem}.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(log, encoding="utf-8")


def _err_line(log: str) -> str:
    lines = [l.strip() for l in log.splitlines() if l.startswith("  ERROR ")]   # only our own error lines
    return lines[-1].split(":", 1)[-1].strip() if lines else "see log"


def _auto_jobs() -> int:
    """How many photos to run in parallel. Measured on the dev machine: 4 processes x 4 threads give ~1.8x
    over one process with 16 threads (some cores are efficiency cores, and shared sync slows things down).
    The limit is memory: one photo peaks at ~5 GB (measured), so we budget 6 GB per photo."""
    try:
        with open("/proc/meminfo") as fh:
            avail = next(int(l.split()[1]) for l in fh if l.startswith("MemAvailable")) / 1024 ** 2
    except Exception:
        avail = 8.0
    return max(1, min(4, (os.cpu_count() or 4) // 4, int(avail // 6)))


def main() -> None:
    args = parse_args()
    _main(args)
    if not args.crop:
        # light previews (Preview) for everything finished, including photos done by earlier runs
        made, failed = A.update_previews(args.albums, prefix=args.preview_prefix)
        if made or failed:
            print(f"previews: {made} updated" + (f", {failed} failed" if failed else "") + f" -> {args.albums}")


def _album_rel(f: Path, input: Path) -> Path:
    """The scan's album: its subfolder in the input folder. A single file given from inside Job/In
    (./restore.sh Job/In/Wedding/080.jpg) keeps its album too."""
    base = input if input.is_dir() else Path("Job/In")
    try:
        return f.parent.resolve().relative_to(base.resolve())
    except ValueError:
        return Path()


def _main(args: argparse.Namespace) -> None:
    files = collect(args.input)
    if not files:
        sys.exit("No images to process")
    args.output.mkdir(parents=True, exist_ok=True)
    todo = []
    for f in files:
        # for a folder, only new photos; a single file is always processed
        rel = _album_rel(f, args.input)
        done = A.restored_path(args.albums, rel, f.stem)
        if args.input.is_dir() and done.exists() and not (args.force or args.recolor or args.crop):
            print(f"{rel / f.name}: already done, skipping (use --force to redo)")
            A.copy_scan(f, args.albums, rel)     # photos finished before the album layout get their scan too
            continue
        # per-photo settings: a <name>.args file next to it (e.g. "--blobs")
        fargs = args
        side = f.with_suffix(".args")
        if side.exists():
            extra = shlex.split(side.read_text(encoding="utf-8"))
            fargs = parse_args(sys.argv[1:] + extra)
            print(f"{rel / f.name}: settings from {side.name}: {' '.join(extra)}")
        todo.append((f, rel, fargs))
    if not todo:
        return
    try:
        set_device(args.device)     # check early: --device cuda without a GPU fails here, not on every photo
    except RuntimeError as e:
        sys.exit(str(e))
    # on a GPU, one photo at a time: parallel processes would each load all networks into video memory
    jobs = args.jobs or (1 if device_info() != "cpu" else _auto_jobs())
    jobs = max(1, min(jobs, len(todo)))
    threads = args.threads or max(1, (os.cpu_count() or 8) // jobs)
    if args.verbose:
        # detailed line-by-line output, one photo at a time
        for f, rel, fargs in todo:
            ok, _, _ = _run_one(f, rel, fargs, threads, quiet=False)
            if not ok and len(todo) == 1:
                sys.exit(1)
        return

    screen = _Screen(len(todo), jobs, threads, device_info())
    if jobs == 1:
        # in this same process: progress messages go straight to the screen
        with screen:
            for f, rel, fargs in todo:
                key = str(rel / f.name)
                P.set_hook(lambda msg, key=key: screen.event(key, msg))
                ok, log, sec = _run_one(f, rel, fargs, threads, True)
                _save_log(args.output, rel, f, log)
                screen.finish(key, ok, sec, _note(log) if ok else _err_line(log))
        screen.summary()
        return

    # several photos at once: each process gets its share of the cores
    # (PyTorch on 8 threads is almost as fast as on 16, so splitting the cores pays off)
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as pool, screen:
        q = manager.Queue()
        futs = {}
        for f, rel, fargs in todo:
            key = str(rel / f.name)
            futs[pool.submit(_run_one, f, rel, fargs, threads, True, q, key)] = (f, rel, key)

        def drain():
            while True:
                try:
                    k, msg = q.get_nowait()
                except queue_mod.Empty:
                    return
                screen.event(k, msg)

        pending = set(futs)
        while pending:
            drain()
            done, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            drain()
            for fut in done:
                f, rel, key = futs[fut]
                try:
                    ok, log, sec = fut.result()
                except Exception as e:      # the whole process crashed (e.g. out of memory)
                    ok, log, sec = False, f"  ERROR {key}: process crashed ({e})\n", 0.0
                _save_log(args.output, rel, f, log)
                screen.finish(key, ok, sec, _note(log) if ok else _err_line(log))
    screen.summary()


if __name__ == "__main__":
    main()
