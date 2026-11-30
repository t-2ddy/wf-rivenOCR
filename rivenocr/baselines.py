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


# --- Windows OCR (Windows.Media.Ocr, what Lotus uses) ------------------------------------------
_win_engine = None


def _windows_engine():
    global _win_engine
    if _win_engine is None:
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine

        _win_engine = OcrEngine.try_create_from_language(Language("en-US"))
        if _win_engine is None:
            raise RuntimeError("Windows OCR has no en-US language pack (Settings > Language > English (US))")
    return _win_engine


async def _windows_read(img: np.ndarray) -> str:
    from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.storage.streams import DataWriter

    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    h, w = img.shape[:2]
    bgra = np.empty((h, w, 4), np.uint8)
    bgra[..., :3] = img[..., ::-1]
    bgra[..., 3] = 255
    writer = DataWriter()
    writer.write_bytes(bgra.tobytes())
    bitmap = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.BGRA8, w, h,
                                                    BitmapAlphaMode.PREMULTIPLIED)
    result = await _windows_engine().recognize_async(bitmap)
    return " ".join(line.text for line in result.lines)


def windows_line(img: np.ndarray, use_preprocess: bool = True) -> str:
    """Windows OCR on a line crop (RGB, or a greyscale copy that is already cleaned up)."""
    import asyncio

    if use_preprocess and img.ndim == 3:
        img = preprocess(img)
    return " ".join(asyncio.run(_windows_read(img)).split())
