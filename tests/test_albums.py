"""Album layout: one folder per album with Preview / Restored / Scans inside."""
import os
from pathlib import Path

import cv2
import numpy as np

from photorepair.albums import album_dir, copy_scan, restored_path, update_previews


def _png(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(path))


def _read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)


def test_paths(tmp_path):
    rel = Path("1985 Wedding")
    assert restored_path(tmp_path, rel, "080") == tmp_path / "1985 Wedding" / "Restored" / "BW" / "080.png"
    assert restored_path(tmp_path, rel, "080", True).parent.name == "Color"
    assert album_dir(tmp_path, Path()) == tmp_path / "No album"


def test_previews_split_and_downscale(tmp_path):
    rel = Path("1985 Wedding")
    _png(restored_path(tmp_path, rel, "080"), np.full((5000, 3000), 30000, np.uint16))
    _png(restored_path(tmp_path, rel, "080", True), np.full((500, 300, 3), (10, 120, 200), np.uint8))
    _png(restored_path(tmp_path, Path(), "001"), np.zeros((100, 100), np.uint8))

    assert update_previews(tmp_path) == (3, 0)

    view = tmp_path / "1985 Wedding" / "Preview"
    bw = _read(view / "BW" / "080.jpg")
    assert bw.ndim == 2 and bw.shape == (3840, 2304)
    assert abs(int(bw.mean()) - 30000 // 257) <= 2
    assert _read(view / "Color" / "080.jpg").shape == (500, 300, 3)     # small images are not upscaled
    assert (tmp_path / "No album" / "Preview" / "BW" / "001.jpg").exists()


def test_only_changed_photos_are_rebuilt(tmp_path):
    src = restored_path(tmp_path, Path("A"), "001")
    _png(src, np.zeros((50, 50), np.uint8))
    assert update_previews(tmp_path) == (1, 0)
    assert update_previews(tmp_path) == (0, 0)
    t = (tmp_path / "A" / "Preview" / "BW" / "001.jpg").stat().st_mtime
    os.utime(src, (t + 10, t + 10))         # the photo was redone (--force)
    assert update_previews(tmp_path) == (1, 0)


def test_prefix_and_broken_file(tmp_path):
    rel = Path("1985 Wedding")
    _png(restored_path(tmp_path, rel, "080"), np.zeros((50, 50), np.uint8))
    restored_path(tmp_path, rel, "081").write_bytes(b"not a png")
    logs = []
    assert update_previews(tmp_path, prefix=True, log=logs.append) == (1, 1)
    assert (tmp_path / "1985 Wedding" / "Preview" / "BW" / "1985 Wedding-080.jpg").exists()
    assert len(logs) == 1


def test_scan_copied_once(tmp_path):
    scan = tmp_path / "In" / "080.tif"
    scan.parent.mkdir()
    scan.write_bytes(b"scan")
    root = tmp_path / "Albums"
    dst = copy_scan(scan, root, Path("1985 Wedding"))
    assert dst == root / "1985 Wedding" / "Scans" / "080.tif" and dst.read_bytes() == b"scan"
    t = dst.stat().st_mtime_ns
    copy_scan(scan, root, Path("1985 Wedding"))
    assert dst.stat().st_mtime_ns == t
