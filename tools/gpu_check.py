#!/usr/bin/env python3
"""GPU self-check: runs every network on the same input on CPU and on GPU, compares the outputs
and the time. Run from the repository root:  ~/.venvs/photorepair/bin/python tools/gpu_check.py [cuda:N]"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from photorepair import common
from photorepair.common import device_info, set_device


def networks(rgb: np.ndarray, mask: np.ndarray) -> dict:
    """Each network on the test input; models are reloaded for the current device."""
    from photorepair import layers, scratch_net
    from photorepair.layers import FaceConfig
    for f in (layers._lama, layers._scunet, layers._codeformer, layers._ddcolor, scratch_net._net):
        f.cache_clear()
    gray = rgb.mean(axis=2)
    return {
        "scratch detector (BOPBTL)": lambda: scratch_net._scratch_probability_whole(gray),
        "inpainting (LaMa)": lambda: layers._inpaint_one(rgb, mask),
        "denoise (SCUNet)": lambda: layers.denoise(rgb, 1.0),
        "faces (CodeFormer)": lambda: layers._codeformer()(common.to_tensor(rgb[:512, :512]) * 2 - 1,
                                                          weight=FaceConfig.fidelity)[0].float().cpu().numpy(),
        "color (DDColor)": lambda: layers.colorize(rgb),
    }


def run_all(dev: str, rgb, mask) -> tuple[dict, dict]:
    set_device(dev)
    out, sec = {}, {}
    for name, fn in networks(rgb, mask).items():
        with torch.inference_mode():
            fn()                                  # warm-up: model load, CUDA kernels
            if dev != "cpu":
                torch.cuda.synchronize()
            t = time.time()
            out[name] = np.asarray(fn(), np.float32)
            if dev != "cpu":
                torch.cuda.synchronize()
            sec[name] = time.time() - t
    return out, sec


def main() -> None:
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    try:
        set_device(dev)
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"GPU: {device_info()} · torch {torch.__version__} · CUDA {torch.version.cuda}")
    rng = np.random.default_rng(0)
    # smooth test "photo" with grain and a few scratches; 768 px so LaMa/SCUNet use real tile sizes
    yy, xx = np.mgrid[0:768, 0:768] / 768.0
    base = 0.5 + 0.3 * np.sin(6 * xx) * np.cos(4 * yy) + rng.normal(0, 0.03, (768, 768))
    rgb = np.repeat(np.clip(base, 0, 1)[..., None], 3, axis=2).astype(np.float32)
    mask = np.zeros((768, 768), np.uint8)
    mask[100:103, 50:700] = mask[400:404, 80:600] = 1
    on_gpu = common.device().type == "cuda"     # "cpu" as the argument: CPU vs CPU, to test the script itself
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(common.device())
    gpu, tg = run_all(dev, rgb, mask)
    peak = torch.cuda.max_memory_allocated(common.device()) / 1024 ** 3 if on_gpu else 0.0
    cpu, tc = run_all("cpu", rgb, mask)
    print(f"\n{'network':28s} {'max |diff|':>10s} {'CPU s':>7s} {'GPU s':>7s} {'speed-up':>8s}")
    bad = False
    for name in cpu:
        d = float(np.abs(cpu[name] - gpu[name]).max())
        bad |= d > 0.02 or not np.isfinite(d)
        print(f"{name:28s} {d:10.5f} {tc[name]:7.2f} {tg[name]:7.2f} {tc[name] / max(tg[name], 1e-6):7.1f}x")
    print(f"\npeak video memory: {peak:.1f} GB")
    print("FAIL: GPU output differs from CPU" if bad else "OK: GPU output matches CPU")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
