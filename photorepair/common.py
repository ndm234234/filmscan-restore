"""Common utilities: image loading/saving, conversion, tiling."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from . import progress

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


_device = torch.device("cpu")


def set_device(name: str) -> torch.device:
    """Where the networks run: "auto" (CUDA if available, else CPU), "cpu", "cuda", "cuda:1"...
    Call before the first model is loaded: loaded models stay on the device they were moved to."""
    global _device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {name}: PyTorch sees no CUDA GPU "
                           f"(torch {torch.__version__}; for a GPU build run ./setup.sh --gpu)")
    _device = torch.device(name)
    return _device


def device() -> torch.device:
    return _device


def device_info() -> str:
    """Human-readable device name for the log and the progress screen."""
    if _device.type == "cuda":
        p = torch.cuda.get_device_properties(_device)
        return f"{_device} ({p.name}, {p.total_memory / 1024 ** 3:.0f} GB)"
    return str(_device)


def model_path(name: str) -> Path:
    p = MODELS_DIR / name
    if not p.exists():
        raise FileNotFoundError(
            f"Model file {p} not found. Run ./setup.sh to download the models."
        )
    return p


def load_image(path: Path) -> tuple[np.ndarray, bool]:
    """Returns (RGB float32 0..1, HxWx3; is_gray).

    is_gray=True if the source is black-and-white (single channel or all channels equal).
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read {path}")
    maxval = 65535.0 if img.dtype == np.uint16 else 255.0
    img = img.astype(np.float32) / maxval
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, axis=2), True
    if img.shape[2] == 4:
        img = img[..., :3]
    img = img[..., ::-1].copy()  # BGR -> RGB
    spread = np.abs(img - img.mean(axis=2, keepdims=True)).max()
    return img, bool(spread < 0.02)


def save_image(path: Path, rgb: np.ndarray, gray: bool, bits: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.clip(rgb, 0.0, 1.0)
    if bits == 16:
        out = (rgb * 65535.0 + 0.5).astype(np.uint16)
    else:
        out = (rgb * 255.0 + 0.5).astype(np.uint8)
    out = to_luma(out) if gray else out[..., ::-1]
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, out, params)
    if not ok:
        raise IOError(f"Could not write {path}")
    buf.tofile(str(path))


def to_luma(rgb: np.ndarray) -> np.ndarray:
    dtype = rgb.dtype
    y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return y.astype(dtype) if dtype != np.float32 else y


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None].to(_device)


def from_tensor(t: torch.Tensor) -> np.ndarray:
    return t[0].detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def run_tiled(fn, rgb: np.ndarray, tile: int = 512, overlap: int = 48) -> np.ndarray:
    """Applies fn (HxWx3 -> HxWx3) over overlapping tiles with smooth blending.

    Keeps heavy networks from eating all memory on large scans.
    """
    h, w = rgb.shape[:2]
    if h <= tile and w <= tile:
        return fn(rgb)
    out = np.zeros_like(rgb, dtype=np.float32)
    weight = np.zeros((h, w, 1), np.float32)
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step))
    xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)
    total, done = len(ys) * len(xs), 0
    for y in ys:
        for x in xs:
            done += 1
            if progress.active():
                progress.sub(done, total)
            elif total > 8:
                print(f"\r    tile {done}/{total}", end="", flush=True)
            y1, x1 = min(y + tile, h), min(x + tile, w)
            patch = fn(rgb[y:y1, x:x1])
            ph, pw = patch.shape[:2]
            wy = _ramp(ph, overlap, y > 0, y1 < h)
            wx = _ramp(pw, overlap, x > 0, x1 < w)
            wgt = (wy[:, None] * wx[None, :])[..., None]
            out[y:y1, x:x1] += patch * wgt
            weight[y:y1, x:x1] += wgt
    if total > 8 and not progress.active():
        print("\r" + " " * 30 + "\r", end="", flush=True)
    return out / np.maximum(weight, 1e-6)


def _ramp(n: int, overlap: int, start: bool, end: bool) -> np.ndarray:
    r = np.ones(n, np.float32)
    k = min(overlap, n // 2)
    ramp = np.linspace(0.0, 1.0, k + 2, dtype=np.float32)[1:-1]
    if start:
        r[:k] = ramp
    if end:
        r[n - k:] = ramp[::-1]
    return r
