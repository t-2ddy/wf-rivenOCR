"""Lotus's OCR preprocessing, ported from `src-tauri/src/overlay/screen.rs` (`ocr_variants`).

The card's text box is cleaned up four ways, each as dark text on light and doubled in size:

    0  own levels: brightness stretched between the card's background (median) and its text
       (95th-percentile pixel), from 15% to 100% of the way
    1  own levels: the 98th-percentile pixel, from 20% to 95%
    2  fixed range: brightness 40..180 stretched to white..black
    3  inverted brightness

Lotus reads all four with Windows OCR and takes a majority vote (`card::consensus`). The two
"own levels" copies follow a card that is still fading in, where the fixed range sees nothing.

The integer maths and the bilinear upscale match the Rust code exactly (checked pixel for pixel
against Lotus's output on course cards; see `tests/test_preprocess.py`).
"""

from __future__ import annotations

import numpy as np

N_VARIANTS = 4
NAMES = ("own-95", "own-98", "fixed", "inverted")


def lum(rgb: np.ndarray) -> np.ndarray:
    """Integer luma, 0-255 (Rust: `(r*299 + g*587 + b*114) / 1000`). `rgb` is H x W x 3."""
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    return (r * 299 + g * 587 + b * 114) // 1000


def stretch(v: np.ndarray, low: int, span: int) -> np.ndarray:
    """Brightness `low`..`low + span` to white..black (dark text on light)."""
    return (255 - np.clip(v - low, 0, span) * 255 // span).astype(np.uint8)


def own_levels(rgb: np.ndarray, top: int, frm: int, to: int) -> np.ndarray:
    """Stretched between the crop's own background and text levels (see module docs)."""
    v = lum(rgb)
    flat = np.sort(v, axis=None)
    if flat.size == 0:
        return (255 - v).astype(np.uint8)
    background = int(flat[flat.size // 2])
    text = int(flat[min(flat.size * top // 1000, flat.size - 1)])
    rng = max(text - background, 20)
    low = background + rng * frm // 100
    span = max(rng * (to - frm) // 100, 10)
    return stretch(v, low, span)


def _axis(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source index pairs and weights for doubling an axis of length n (half-pixel centres)."""
    f = (np.arange(2 * n, dtype=np.float32) + np.float32(0.5)) / np.float32(2.0) - np.float32(0.5)
    i0 = np.maximum(np.floor(f), 0).astype(np.int64)
    t = np.clip(f - i0.astype(np.float32), 0, 1).astype(np.float32)
    i1 = np.minimum(i0 + 1, n - 1)
    return np.minimum(i0, n - 1), i1, t


def upscale2(grey: np.ndarray) -> np.ndarray:
    """Doubles a uint8 H x W image with bilinear filtering, as Lotus's `upscale2` (f32 maths,
    edges clamped, rounded half away from zero)."""
    h, w = grey.shape
    y0, y1, ty = _axis(h)
    x0, x1, tx = _axis(w)
    g = grey.astype(np.float32)
    tx, ty = tx[None, :], ty[:, None]
    one = np.float32(1.0)
    top = g[y0][:, x0] * (one - tx) + g[y0][:, x1] * tx
    bottom = g[y1][:, x0] * (one - tx) + g[y1][:, x1] * tx
    out = top * (one - ty) + bottom * ty
    return np.floor(out + np.float32(0.5)).astype(np.uint8)


def lotus_variants(rgb: np.ndarray) -> list[np.ndarray]:
    """The four cleaned-up copies of a text box (H x W x 3 RGB) as 2H x 2W uint8 greyscale."""
    return [
        upscale2(own_levels(rgb, 950, 15, 100)),
        upscale2(own_levels(rgb, 980, 20, 95)),
        upscale2(stretch(lum(rgb), 40, 140)),
        upscale2((255 - lum(rgb)).astype(np.uint8)),
    ]


def line_crops(variants: list[np.ndarray], text_box: list[int], boxes: list[list[int]],
               pad: tuple[int, int] = (4, 3)) -> list[list[np.ndarray]]:
    """Cuts each line box (card.png pixels) out of every variant of the card's text box.

    The variants are computed once on the whole text box, as Lotus does, so their levels come
    from the whole card rather than from one line. ``pad`` (x, y, card pixels) matches the
    margin of the dataset's line crops (tools/make_splits.py). Returns ``crops[line][variant]``."""
    tx, ty = text_box[0], text_box[1]
    px, py = pad
    out = []
    for x, y, w, h in boxes:
        x0, y0 = 2 * (x - tx - px), 2 * (y - ty - py)
        x1, y1 = 2 * (x - tx + w + px), 2 * (y - ty + h + py)
        crops = []
        for v in variants:
            H, W = v.shape
            crops.append(v[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)])
        out.append(crops)
    return out


def vote(reads: list[str]) -> str:
    """Majority over the copies' reads of one line (Lotus votes per card, `card::consensus`;
    here per line, since every model is scored on the same line boxes). Blank reads don't vote;
    a tie goes to the copy listed first."""
    counts: dict[str, int] = {}
    for r in reads:
        if r.strip():
            counts[r] = counts.get(r, 0) + 1
    return max(counts, key=lambda r: (counts[r], -reads.index(r)), default="")
