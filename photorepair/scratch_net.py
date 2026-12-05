"""Neural scratch detector from Microsoft "Bringing Old Photos Back to Life".

Architecture ported from
https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life (Global/detection_models)
Copyright (c) Microsoft Corporation. Licensed under the MIT License.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import progress
from .common import device, model_path


class _Downsample(nn.Module):
    """Anti-aliased downsampling (3x3 blur + stride 2)."""

    def __init__(self, channels: int):
        super().__init__()
        a = torch.tensor([1.0, 2.0, 1.0])
        filt = (a[:, None] * a[None, :])
        filt = filt / filt.sum()
        self.register_buffer("filt", filt[None, None].repeat(channels, 1, 1, 1))
        self.pad = nn.ReflectionPad2d([1, 1, 1, 1])

    def forward(self, x):
        return F.conv2d(self.pad(x), self.filt, stride=2, groups=x.shape[1])


def _conv_block(conv_num: int, cin: int, cout: int) -> nn.Sequential:
    layers = []
    for _ in range(conv_num):
        layers += [nn.ReflectionPad2d(1), nn.Conv2d(cin, cout, 3), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, True)]
        cin = cout
    return nn.Sequential(*layers)


class _ConvBlock(nn.Module):
    def __init__(self, conv_num, cin, cout):
        super().__init__()
        self.block = _conv_block(conv_num, cin, cout)

    def forward(self, x):
        return self.block(x)


class _UpBlock(nn.Module):
    def __init__(self, conv_num, cin, cout):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(mode="bilinear", scale_factor=2, align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(cin, cout, 3),
        )
        self.conv_block = _ConvBlock(conv_num, cin, cout)

    def forward(self, x, bridge):
        up = self.up(x)
        return self.conv_block(torch.cat([up, bridge], 1))


class ScratchUNet(nn.Module):
    def __init__(self, depth: int = 4, conv_num: int = 2, wf: int = 6):
        super().__init__()
        self.first = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(1, 2 ** wf, 7), nn.LeakyReLU(0.2, True))
        prev = 2 ** wf
        self.down_path = nn.ModuleList()
        self.down_sample = nn.ModuleList()
        for i in range(depth):
            self.down_sample.append(nn.Sequential(
                nn.ReflectionPad2d(1), nn.Conv2d(prev, prev, 3), nn.BatchNorm2d(prev),
                nn.LeakyReLU(0.2, True), _Downsample(prev),
            ))
            self.down_path.append(_ConvBlock(conv_num, prev, 2 ** (wf + i + 1)))
            prev = 2 ** (wf + i + 1)
        self.up_path = nn.ModuleList()
        for i in reversed(range(depth)):
            self.up_path.append(_UpBlock(conv_num, prev, 2 ** (wf + i)))
            prev = 2 ** (wf + i)
        self.last = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(prev, 1, 3))

    def forward(self, x):
        x = self.first(x)
        blocks = []
        for down, block in zip(self.down_sample, self.down_path):
            blocks.append(x)
            x = block(down(x))
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])
        return self.last(x)


@lru_cache(maxsize=1)
def _net() -> ScratchUNet:
    ck = torch.load(str(model_path("bopbtl_scratch_detection.pt")), map_location="cpu", weights_only=False)
    sd = ck.get("model_state", ck)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net = ScratchUNet()
    net.load_state_dict(sd)
    net.eval()
    return net.to(device())


_last: dict = {}


def scratch_probability(gray: np.ndarray, scale: float = 1.0) -> np.ndarray:
    key = (gray.shape, scale, float(gray[::7, ::7].sum()))
    if _last.get("key") == key:
        return _last["p"]
    p = _scratch_probability(gray, scale)
    _last.update(key=key, p=p)
    return p


def _scratch_probability(gray: np.ndarray, scale: float = 1.0, tile: int = 1280, overlap: int = 128) -> np.ndarray:
    """Like _scratch_probability_whole, but large photos are processed in overlapping tiles:
    the whole network on a 2560 px frame takes ~11 GB of memory, 1280 px tiles about 4 GB (same mask)."""
    h, w = gray.shape
    if scale != 1.0 or h * w <= tile * tile * 1.5:
        return _scratch_probability_whole(gray, scale)
    out = np.zeros((h, w), np.float32)
    step = tile - 2 * overlap
    total, done = len(range(0, h, step)) * len(range(0, w, step)), 0
    for y in range(0, h, step):
        for x in range(0, w, step):
            done += 1
            progress.sub(done, total)
            y0, x0 = max(0, y - overlap), max(0, x - overlap)
            y1, x1 = min(h, y + step + overlap), min(w, x + step + overlap)
            p = _scratch_probability_whole(gray[y0:y1, x0:x1], 1.0)
            ys, xs = min(step, h - y), min(step, w - x)
            out[y:y + ys, x:x + xs] = p[y - y0:y - y0 + ys, x - x0:x - x0 + xs]
    return out


def _scratch_probability_whole(gray: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Per-pixel "scratch" probability (HxW, 0..1).

    scale: downscale factor applied before the network (it was trained on ~256-512 px).
    """
    h, w = gray.shape
    x = torch.from_numpy(gray.astype(np.float32))[None, None].to(device()) * 2 - 1
    if scale != 1.0:
        x = F.interpolate(x, scale_factor=1 / scale, mode="bilinear", align_corners=False)
    sh, sw = x.shape[-2:]
    ph, pw = (-sh) % 16, (-sw) % 16
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.inference_mode():
        p = torch.sigmoid(_net()(x))[..., :sh, :sw]
    if scale != 1.0:
        p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
    return p[0, 0].float().cpu().numpy()
