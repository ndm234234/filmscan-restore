"""Progress reporting: current stage and progress within a stage (image tiles).

Photo processing calls stage()/sub(); if a handler is installed (set_hook),
messages are passed to it, e.g. into a queue read by the main process, which draws
the progress bars. Without a handler these functions do nothing.
"""
from __future__ import annotations

from typing import Callable

STAGES = [
    "load, destripe",
    "defect detection",
    "inpainting (LaMa)",
    "faces: lines, mouth, skin",
    "second pass",
    "denoise (SCUNet)",
    "tone, save",
    "color (DDColor)",
]

_hook: Callable | None = None


def set_hook(fn: Callable | None) -> None:
    global _hook
    _hook = fn


def active() -> bool:
    return _hook is not None


def stage(index: int, name: str | None = None) -> None:
    """index: 1-based stage number (from STAGES)."""
    if _hook:
        _hook(("stage", index, len(STAGES), name or STAGES[index - 1]))


def detail(text: str) -> None:
    """What is currently being done within the stage (shown next to the stage name)."""
    if _hook:
        _hook(("detail", text))


def sub(done: int, total: int, unit: str = "tiles") -> None:
    if _hook:
        _hook(("sub", done, total, unit))
