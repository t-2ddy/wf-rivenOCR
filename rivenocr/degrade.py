"""Controlled degradations for the sensitivity tests (eval.py --scale / --fade / --noise).

Applied to a line crop (or, for Lotus's preprocessing, to the card's text box) before any engine
sees it, in this order:

    brightness  every pixel times a factor (uniform dimming; kept for older runs)
    scale       the capture at a lower resolution: shrunk by this factor (area averaging) and
                left small, as a 1080p (0.75) or 720p (0.5) capture of a 1440p card would be
    fade        the card still fading in: every pixel blended toward the crop's background
                colour (its per-channel median, as the text covers few pixels);
                1 = fully visible, 0 = background only
    noise       Gaussian pixel noise, standard deviation in grey levels (0-255), seeded per
                image so every engine sees the same noise

The seed comes from the image's id (``stable_seed``), so a run is reproducible and every engine
is scored on identical inputs.
"""

from __future__ import annotations

import zlib

import cv2
import numpy as np


def stable_seed(key: str) -> int:
    """A seed from a string that stays the same across processes and Python runs."""
    return zlib.crc32(key.encode("utf-8"))


def scaled_size(w: int, h: int, scale: float) -> tuple[int, int]:
    return max(1, round(w * scale)), max(1, round(h * scale))


def degrade(rgb: np.ndarray, brightness: float = 1.0, scale: float = 1.0, fade: float = 1.0,
            noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """H x W x 3 uint8 -> degraded copy (smaller if scale < 1). Identity at the defaults."""
    out = rgb
    if brightness != 1.0:
        out = np.clip(out.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
    if scale != 1.0:
        h, w = out.shape[:2]
        out = cv2.resize(out, scaled_size(w, h, scale), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if fade != 1.0 or noise > 0:
        f = out.astype(np.float32)
        if fade != 1.0:
            bg = np.median(f.reshape(-1, f.shape[2]), axis=0)
            f = bg + fade * (f - bg)
        if noise > 0:
            f = f + np.random.default_rng(seed).normal(0.0, noise, f.shape).astype(np.float32)
        out = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    return out
