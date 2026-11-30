"""Classical baseline: Tesseract 5 on a line crop, with or without our preprocessing."""

from __future__ import annotations

import cv2
import numpy as np
import pytesseract


def dim(rgb: np.ndarray, brightness: float) -> np.ndarray:
    """Scale the image's intensity (robustness test: 1.0, 0.75, 0.55, 0.40)."""
    if brightness == 1.0:
        return rgb
    return np.clip(rgb.astype(np.float32) * brightness, 0, 255).astype(np.uint8)


def preprocess(rgb: np.ndarray, scale: int = 2) -> np.ndarray:
    """Dark text on white: brightest channel, upscaled, contrast-stretched, inverted.

    The text is light lilac on a dark card, so the max over RGB keeps it bright while the
    background stays dark; stretching between the median and the 99.5th percentile makes
    the result independent of overall brightness.
    """
    g = rgb.max(axis=2).astype(np.float32)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(g, 50), np.percentile(g, 99.5)
    g = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return 255 - g


def tesseract_line(rgb: np.ndarray, use_preprocess: bool = True) -> str:
    img = preprocess(rgb) if use_preprocess else rgb
    text = pytesseract.image_to_string(img, config="--psm 7")
    return " ".join(text.split())
