"""Where a riven card sits on screen, and cheap pixel tests on it.

Ported from Lotus (`src-tauri/src/overlay/screen.rs`). Positions are fractions of a 16:9
area centred in the game window: the game keeps its UI in that area on wider screens.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    x: float
    y: float
    w: float
    h: float

    def on(self, win_x: int, win_y: int, win_w: int, win_h: int) -> tuple[int, int, int, int]:
        """Screen rectangle (x, y, w, h) of this region over a game window's client area."""
        area_w = min(win_w, win_h * 16 / 9)
        area_h = min(win_h, win_w * 9 / 16)
        ox, oy = (win_w - area_w) / 2, (win_h - area_h) / 2
        return (
            win_x + round(ox + self.x * area_w),
            win_y + round(oy + self.y * area_h),
            round(self.w * area_w),
            round(self.h * area_h),
        )


# The chat-link card's text block (title, stats, MR bar): what Lotus reads (INSPECT_CARD).
CARD_TEXT = Region(0.425, 0.41, 0.15, 0.24)
# The whole card with a small margin (art, frame, text): what the dataset saves.
CARD_FULL = Region(0.422, 0.33, 0.156, 0.355)


def text_box_in_card(win_w: int, win_h: int) -> tuple[int, int, int, int]:
    """CARD_TEXT as (x, y, w, h) inside a CARD_FULL crop of a window this size."""
    fx, fy, _, _ = CARD_FULL.on(0, 0, win_w, win_h)
    tx, ty, tw, th = CARD_TEXT.on(0, 0, win_w, win_h)
    return tx - fx, ty - fy, tw, th


def lilac_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels coloured like riven text (lilac). `rgb` is H x W x 3, uint8."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return (r > 120) & (b > 150) & (g < r) & (b > g + 20)


def lilac_fraction(rgb: np.ndarray) -> float:
    """Share of lilac pixels (every second pixel sampled). Riven card text areas measure about
    9-10%; game backgrounds and other menus 0%. Under 3% means no card."""
    return float(lilac_mask(rgb[::2, ::2]).mean()) if rgb.size else 0.0


def has_card(rgb: np.ndarray) -> bool:
    return lilac_fraction(rgb) >= 0.03


def grey_thumb(rgb: np.ndarray, w: int = 64, h: int = 48) -> np.ndarray:
    """A small greyscale copy (block means), for telling whether the card is still changing."""
    grey = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    ys = np.linspace(0, grey.shape[0], h + 1).astype(int)
    xs = np.linspace(0, grey.shape[1], w + 1).astype(int)
    return np.array([[grey[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(w)] for i in range(h)], dtype=np.float32)


def text_signature(rgb: np.ndarray, w: int = 64, h: int = 48) -> np.ndarray:
    """Where the lilac text is: the lilac share of each cell of a w x h grid, as uint8 (0-255).

    Tells the same card apart from a different one. Measured on Lotus's 70 screenshots
    (2026-11-19): captures of the same card differ by 0.002-0.006 (`signature_distance`), the
    closest two different cards by 0.021. A 1 px shift costs 0.012, 90% brightness 0.012.
    (A greyscale dHash didn't work: noise in the dark background flipped ~5% of its bits.)"""
    mask = lilac_mask(rgb).astype(np.float32)
    ys = np.linspace(0, mask.shape[0], h + 1).astype(int)
    xs = np.linspace(0, mask.shape[1], w + 1).astype(int)
    cells = np.array([[mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean() for j in range(w)] for i in range(h)])
    return np.round(cells * 255).astype(np.uint8)


def signature_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean difference of two text signatures, 0 (same) to 1."""
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255)
