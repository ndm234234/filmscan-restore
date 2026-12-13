"""Album layout of the finished photos: everything about one album lives in one folder.

    Job/Albums/1985 Wedding/
        Preview/BW/080.jpg      light JPEG, long side at most 3840 px (4K): open these
        Preview/Color/080.jpg
        Restored/BW/080.png   full size, 16-bit, at scan resolution: for printing
        Restored/Color/080.png
        Scans/080.tif            the original scan, never changed

The album is the scan's subfolder in Job/In; scans lying directly in Job/In go to "No album".
The names sort Preview, Restored, Scans: the light previews come first, the heavy files last.
A preview is rebuilt only when its full-size photo is newer, so running it again is cheap.

    python -m photorepair.albums [Job/Albums] [--size 3840] [--prefix]
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

VIEW = "Preview"
RESTORED = "Restored"
SCANS = "Scans"
BW = "BW"
COLOR = "Color"
NO_ALBUM = "No album"
MAX_SIDE = 3840
QUALITY = 90


def album_dir(root: Path, rel: Path) -> Path:
    """The album folder of a scan from the subfolder rel of the input folder."""
    return root / rel if rel.parts else root / NO_ALBUM


def restored_path(root: Path, rel: Path, name: str, color: bool = False) -> Path:
    return album_dir(root, rel) / RESTORED / (COLOR if color else BW) / f"{name}.png"


def copy_scan(scan: Path, root: Path, rel: Path) -> Path:
    """Copy the original scan into the album (once; again only if the scan file changed)."""
    dst = album_dir(root, rel) / SCANS / scan.name
    st = scan.stat()
    if dst.exists() and dst.stat().st_size == st.st_size and dst.stat().st_mtime >= st.st_mtime:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(scan, tmp)
    os.replace(tmp, dst)
    return dst


def make_preview(src: Path, dst: Path, max_side: int = MAX_SIDE, quality: int = QUALITY) -> None:
    img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Could not read {src}")
    if img.dtype == np.uint16:
        img = (img.astype(np.float32) / 257.0 + 0.5).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if img.ndim == 3 and _is_gray(img):
        img = img[..., 0]               # a B/W photo stored as RGB: a gray JPEG is a third smaller
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if not ok:
        raise IOError(f"Could not encode {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    buf.tofile(str(tmp))
    os.replace(tmp, dst)                # a viewer never sees a half-written file


def _is_gray(img: np.ndarray) -> bool:
    return bool(np.array_equal(img[..., 0], img[..., 1]) and np.array_equal(img[..., 1], img[..., 2]))


def update_previews(root: Path, max_side: int = MAX_SIDE, prefix: bool = False,
                    log=print) -> tuple[int, int]:
    """Bring "Preview" of every album under root up to date. Returns (made, failed)."""
    made = failed = 0
    if not root.is_dir():
        return made, failed
    for rest in sorted(root.rglob(RESTORED)):
        album = rest.parent
        if not rest.is_dir() or any(p.startswith(".") for p in album.relative_to(root).parts):
            continue
        for kind in (BW, COLOR):
            for src in sorted((rest / kind).glob("*.png")):
                stem = src.stem
                if prefix:
                    stem = f"{'-'.join(album.relative_to(root).parts)}-{stem}"
                dst = album / VIEW / kind / f"{stem}.jpg"
                if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
                    continue
                try:
                    make_preview(src, dst, max_side)
                    made += 1
                except Exception as e:  # one broken file must not stop the rest
                    failed += 1
                    log(f"  preview: {src.relative_to(root)}: {e}")
    return made, failed


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=Path("Job/Albums"),
                   help="folder with the albums (default: %(default)s)")
    p.add_argument("--size", type=int, default=MAX_SIDE, help="long side in pixels (default: %(default)s)")
    p.add_argument("--prefix", action="store_true",
                   help="start preview names with the album name (1985 Wedding-080.jpg): files sent alone stay recognisable")
    a = p.parse_args(argv)
    made, failed = update_previews(a.root, a.size, a.prefix)
    print(f"previews: {made} new, {failed} failed -> {a.root}")


if __name__ == "__main__":
    main()
