"""Repeat detect -> inpaint rounds on the cleaned image."""
from __future__ import annotations

import numpy as np


def round_mask(m2: np.ndarray, protect: np.ndarray, ears: np.ndarray) -> np.ndarray:
    """What a repeat round may inpaint: never the protected face parts, never the earlobe zone
    (drop earrings are elongated and look like scratches; the first pass already handled that zone)."""
    return (m2 > 0).astype(np.uint8) & (1 - (protect > 0)).astype(np.uint8) & (1 - (ears > 0)).astype(np.uint8)


def new_fraction(m2: np.ndarray, done: np.ndarray) -> float:
    """Share of the image area found in this round that has not been inpainted in earlier rounds.
    Inpainting seams are found again every round; only new pixels say a further round is worth it."""
    return float(((m2 > 0) & (done == 0)).mean())
