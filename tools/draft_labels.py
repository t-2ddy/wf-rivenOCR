"""Draft labels for captured cards with Tesseract, for tools/review_labels.py to correct.

For every capture in data/raw/<id>/ without a draft.json (or all of them with --force),
reads the card's text box and writes draft.json:

    {"engine": "tesseract 5.4.0", "lines": [{"text": "+97.6% Multishot",
      "raw": "+97.6% Multishot", "box": [x, y, w, h], "conf": 92.0}, ...]}

Boxes are in card.png pixels. The footer (MR / rerolls) and card-art noise above the
title are dropped. Stat names are snapped to the known stat list, so most drafts only
need the numbers checked.

    python tools/draft_labels.py data/raw
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image

from rivenocr.labels import FOOTER_RE, clean_line, fix_wraps, match_stat, repair_draft, split_value, title_start
from rivenocr.screen import lilac_mask

SCALE = 2
FOOTER_FROM = 0.77  # lines starting below this fraction of the card height are the footer (MR, rerolls)
MAX_GAP = 7  # px between characters when widening a box (word spaces are ~8+)
INNER = (0.15, 0.85)  # card width fraction inside the frame


def prepare(rgb: np.ndarray) -> np.ndarray:
    """Dark text on white, 2x upscaled, contrast-stretched on the brightest channel."""
    g = rgb.max(axis=2).astype(np.float32)
    g = cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(g, 50), np.percentile(g, 99.5)
    g = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return 255 - g


def read_lines(card: np.ndarray, text_box: list[int]) -> list[dict]:
    x0, y0, w, h = text_box
    img = prepare(card[y0:y0 + h, x0:x0 + w])
    d = pytesseract.image_to_data(img, config="--psm 6", output_type=pytesseract.Output.DICT)
    groups: dict[tuple, list[int]] = {}
    for i, t in enumerate(d["text"]):
        if t.strip():
            groups.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)

    lines = []
    for idx in groups.values():
        # drop low-confidence junk words at the line's edges (icons, frame bits)
        while idx and float(d["conf"][idx[0]]) < 30 and not any(c.isdigit() for c in d["text"][idx[0]]):
            idx = idx[1:]
        while idx and float(d["conf"][idx[-1]]) < 30 and len(d["text"][idx[-1]]) <= 2:
            idx = idx[:-1]
        if not idx:
            continue
        lx = min(d["left"][i] for i in idx)
        ly = min(d["top"][i] for i in idx)
        rx = max(d["left"][i] + d["width"][i] for i in idx)
        ry = max(d["top"][i] + d["height"][i] for i in idx)
        raw = " ".join(d["text"][i] for i in idx)
        conf = float(np.mean([float(d["conf"][i]) for i in idx]))
        box = [x0 + lx // SCALE, y0 + ly // SCALE, (rx - lx + SCALE - 1) // SCALE, (ry - ly + SCALE - 1) // SCALE]
        lines.append({"raw": raw, "box": box, "conf": round(conf, 1)})
    lines.sort(key=lambda l: l["box"][1])

    card_h = card.shape[0]
    lines = [l for l in lines if l["box"][1] < FOOTER_FROM * card_h and not FOOTER_RE.search(l["raw"])]
    # A box much taller than a text line has swallowed footer bits below it (usually the
    # curse line): keep its top, at a normal line height.
    heights = [l["box"][3] for l in lines if l["conf"] >= 60] or [l["box"][3] for l in lines]
    line_h = float(np.median(heights)) if heights else 0
    for l in lines:
        if line_h and l["box"][3] > 1.4 * line_h:
            l["box"][3] = round(1.25 * line_h)

    texts = fix_wraps([clean_line(l["raw"]) for l in lines])
    # footer leftovers after the last stat: unparsed, low-confidence ("<Mouni2 1", "4")
    while (len(texts) > 1 and lines[-1]["conf"] < 60 and not split_value(texts[-1])
           and not match_stat(texts[-1], 70)):
        lines, texts = lines[:-1], texts[:-1]
    first = title_start(texts)  # anything above the title is card art
    lines, texts = lines[first:], texts[first:]
    texts = repair_draft(texts)  # guessed signs and misread names, from the roll rules
    mask = lilac_mask(card)
    for l, t in zip(lines, texts):
        l["text"] = t
        l["box"] = widen_box(mask, l["box"])
    return [{"text": l["text"], "raw": l["raw"], "box": l["box"], "conf": l["conf"]} for l in lines]


def widen_box(mask: np.ndarray, box: list[int]) -> list[int]:
    """Grow a line box sideways over text Tesseract left out (often a leading "-" or digit).

    Walks outward from each edge across columns holding text pixels, allowing gaps up to
    MAX_GAP px (the space between characters), and never into the card frame.
    """
    x, y, w, h = box
    cols = mask[y:y + h].sum(axis=0) > 0
    lo, hi = int(INNER[0] * mask.shape[1]), int(INNER[1] * mask.shape[1])
    inside = np.flatnonzero(cols[lo:hi]) + lo
    if not len(inside):
        return box
    # first pull edges that reach onto the frame back to the outermost text column
    left = max(x, int(inside[0]))
    right = min(x + w - 1, int(inside[-1]))
    i, gap = left - 1, 0
    while i >= lo and gap <= MAX_GAP:
        gap = 0 if cols[i] else gap + 1
        if cols[i]:
            left = i
        i -= 1
    i, gap = right + 1, 0
    while i < hi and gap <= MAX_GAP:
        gap = 0 if cols[i] else gap + 1
        if cols[i]:
            right = i
        i += 1
    return [left, y, right - left + 1, h]


def draft_one(folder: str) -> tuple[str, int]:
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    card = np.array(Image.open(folder / "card.png").convert("RGB"))
    lines = read_lines(card, meta["text_box"])
    out = {"engine": f"tesseract {pytesseract.get_tesseract_version()}", "lines": lines}
    (folder / "draft.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return folder.name, len(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, nargs="?", default=Path("data/raw"))
    ap.add_argument("--force", action="store_true", help="redo captures that already have a draft")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    todo = sorted(
        str(p.parent) for p in args.raw.glob("*/card.png")
        if args.force or not (p.parent / "draft.json").exists()
    )
    if not todo:
        print("nothing to draft (use --force to redo)")
        return 0
    counts = []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, (name, k) in enumerate(pool.map(draft_one, todo), 1):
            counts.append(k)
            print(f"\r{n}/{len(todo)} drafted", end="", flush=True)
    print()
    few = sum(k < 3 for k in counts)
    print(f"done: {len(todo)} drafts, {np.mean(counts):.1f} lines per card; {few} with < 3 lines (check those first)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
