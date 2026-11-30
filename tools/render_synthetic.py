"""Render synthetic riven cards and cut their text lines, for pretraining the recognisers.

    python tools/render_synthetic.py --count 50000
    python tools/render_synthetic.py --count 200 --out data/synthetic_preview --preview

Each synthetic card is laid out like a real one and the lines are cut the same way as the
real line crops (tools/make_splits.py), so neighbouring lines and the card frame show at the
crop edges just as they do in real data:

- **Text**: a plausible riven: 2-3 positives and at most one negative (listed last), stat
  names drawn evenly from all 54 (so the 8 stats never seen in real data get as many lines as
  any other), values drawn from the training labels' values for that unit and sign with some
  jitter, the riven name spelled from the positives' name parts, any of the 846 weapon names.
- **Look**: Roboto (the game's UI font, SIL OFL, assets/fonts/) at the measured sizes (title
  29-30 px, stats 24 px at 2560x1440), the measured text colour (172, 131, 213) with a soft
  shadow, centred, wrapped like the game wraps (titles after the hyphen, stats between words).
- **Background**: the text box of a real *training* card with its text painted out (only
  inside the line boxes, so the card frame at the edges stays).
- **Element icons**: cut from real *training* lines (found by hue), placed before the element
  name. Electricity's icon is a lightning bolt in the text colour, so it is drawn instead;
  Magnetic and Radiation (never seen in real data) borrow another element's icon.

Only training-split cards feed the assets, so nothing from val/test leaks into pretraining.

Writes <out>/lines/<n>.png and <out>/lines.jsonl (line_id, path, text, kind, card), and
<out>/assets/ (backgrounds and icons, rebuilt with --rebuild-assets).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from rivenocr.labels import expected_names, split_value, stat_names, stat_unit, vocab

ROOT = Path(__file__).resolve().parent.parent
FONT = ROOT / "assets" / "fonts" / "Roboto[wdth,wght].ttf"
TEXT_RGB = (172, 131, 213)
TITLE_PX = (28.5, 30.5)
STAT_PX = (23.5, 24.5)
PITCH_TITLE = 33.0  # title line to the next line, px
PITCH_STAT = 27.5
BOTTOM_BASELINE = 282.0  # baseline of the last line, text-box pixels
MAX_W = 286  # wider lines wrap (the widest real line box is 280 px)
PAD_X, PAD_Y = 4, 3  # as tools/make_splits.py
ELEMENTS = {"Viral", "Heat", "Cold", "Toxin", "Electricity", "Blast", "Corrosive", "Gas", "Magnetic",
            "Radiation", "Impact", "Puncture", "Slash"}
LILAC_HUE = 135  # OpenCV hue (0-180) of the text colour


# --- assets from the training split ------------------------------------------------------------

def train_rows(data: Path) -> list[dict]:
    split = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (data / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r["status"] == "ok" and split["cards"].get(split["captures"].get(r["capture_id"])) == "train"]


def icon_span(rgb: np.ndarray) -> tuple[int, int] | None:
    """Columns of the element icon in a stat line: the widest run of columns holding pixels
    whose hue is far from the text's lilac (or that are bright and grey)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(int)
    dh = np.minimum(abs(hsv[..., 0] - LILAC_HUE), 180 - abs(hsv[..., 0] - LILAC_HUE))
    icon = ((dh > 12) & (hsv[..., 1] > 60) & (hsv[..., 2] > 70)) | ((hsv[..., 1] < 40) & (hsv[..., 2] > 150))
    cnt = icon.sum(0)
    runs, x = [], 0
    while x < len(cnt):
        if cnt[x] >= 2:
            s = x
            while x < len(cnt) and cnt[x] >= 1:
                x += 1
            runs.append((int(cnt[s:x].sum()), s, x))
        x += 1
    if not runs:
        return None
    _, s, e = max(runs)
    return (s, e) if 10 <= e - s <= 40 else None


def build_assets(data: Path, raw: Path, out: Path) -> None:
    rows = train_rows(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "icons").mkdir(exist_ok=True)
    backgrounds, values = [], collections.defaultdict(list)
    icons = collections.defaultdict(int)
    for r in rows:
        folder = raw / r["capture_id"]
        card = np.array(Image.open(folder / "card.png").convert("RGB"))
        x, y, w, h = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["text_box"]
        box = card[y:y + h, x:x + w]
        # paint the text out: anything clearly brighter than the dark panel, grown a little
        grey = box.max(axis=2).astype(int)
        bright = grey > np.median(grey) + 25
        inside = np.zeros_like(bright)
        for l in r["lines"]:
            if l.get("box"):
                bx, by, bw, bh = l["box"]
                inside[max(by - y - 4, 0):by - y + bh + 4, max(bx - x - 6, 0):bx - x + bw + 6] = True
        mask = cv2.dilate((bright & inside).astype(np.uint8), np.ones((5, 5), np.uint8))
        backgrounds.append(cv2.inpaint(box, mask, 5, cv2.INPAINT_TELEA))
        # values per unit and sign, for drawing realistic numbers
        for s in r["stats"]:
            low = s["value"] < 1 if s["unit"] == "x" else s["value"] < 0
            values[f"{s['unit']}{'-' if low else '+'}"].append(abs(s["value"]))
        # icons, from the line itself (card pixels) at most 6 per element
        for l in r["lines"]:
            sv = split_value(l["text"])
            if not sv or sv[1] not in ELEMENTS or sv[1] == "Electricity" or not l.get("box") or icons[sv[1]] >= 6:
                continue
            bx, by, bw, bh = l["box"]
            line = card[by:by + bh, bx:bx + bw]
            span = icon_span(line)
            if span:
                Image.fromarray(line[:, span[0]:span[1]]).save(out / "icons" / f"{sv[1]}_{icons[sv[1]]}.png")
                icons[sv[1]] += 1
    np.savez_compressed(out / "backgrounds.npz", *backgrounds)
    (out / "values.json").write_text(json.dumps(values), encoding="utf-8")
    print(f"assets: {len(backgrounds)} backgrounds, icons {dict(icons)} -> {out}")


# --- one card ----------------------------------------------------------------------------------

class Renderer:
    def __init__(self, assets: Path, seed: int):
        self.rng = random.Random(seed)
        bg = np.load(assets / "backgrounds.npz")
        self.backgrounds = [bg[k] for k in bg.files]
        self.values = json.loads((assets / "values.json").read_text(encoding="utf-8"))
        self.icons = collections.defaultdict(list)
        for p in sorted((assets / "icons").glob("*.png")):
            self.icons[p.stem.rsplit("_", 1)[0]].append(np.array(Image.open(p).convert("RGB")))
        self.all_icons = [i for v in self.icons.values() for i in v]
        self.stats = [s for s in vocab()["stats"]]
        charset = set((ROOT / "rivenocr" / "charset.txt").read_text(encoding="utf-8").rstrip("\n"))
        self.weapons = sorted(w for w in set(vocab()["weapons"].values()) if set(w) <= charset)
        self.fonts: dict[float, ImageFont.FreeTypeFont] = {}

    def font(self, px: float) -> ImageFont.FreeTypeFont:
        px = round(px * 2) / 2
        if px not in self.fonts:
            self.fonts[px] = ImageFont.truetype(str(FONT), px)
        return self.fonts[px]

    # text ------------------------------------------------------------------------------------
    def value(self, name: str, negative: bool) -> str:
        unit = stat_unit(name)
        pool = self.values.get(f"{unit}{'-' if negative else '+'}") or self.values.get(f"{unit}+") or [50.0]
        v = self.rng.choice(pool) * self.rng.uniform(0.75, 1.25)
        if unit == "x":
            v = self.rng.choice(pool) + self.rng.uniform(-0.08, 0.08)
            v = min(max(v, 0.45 if negative else 1.01), 0.99 if negative else 1.65)
            return f"x{v:.2f}"
        decimals = 1 if self.rng.random() < 0.85 or v < 1.5 else 0
        v = round(max(v, 0.1), decimals)
        num = f"{v:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{v:.0f}"
        return f"{'-' if negative else '+'}{num}{'s' if unit == 's' else '%' if unit == '%' else ''}"

    def card_text(self) -> tuple[str, list[tuple[str, str]]]:
        """(title, [(value, stat name), ...]) for a plausible riven."""
        rng = self.rng
        for _ in range(50):
            n_pos, n_neg = rng.choice([2, 3]), rng.random() < 0.6
            names = rng.sample(stat_names(), n_pos + n_neg)
            pos, neg = names[:n_pos], names[n_pos:]
            infos = {s["name"]: s for s in self.stats}
            if any(infos[n]["curse_only"] for n in pos):
                continue
            stats = []
            for n in pos:
                # Weapon Recoil's good roll is shown negative
                stats.append((self.value(n, negative=infos[n]["inverted"] and stat_unit(n) != "x"), n))
            for n in neg:
                stats.append((self.value(n, negative=not infos[n]["inverted"] or stat_unit(n) == "x"), n))
            # positives as is_curse() sees them (Weapon Recoil's good roll is negative)
            parsed = [{"name": n, "unit": stat_unit(n),
                       "value": 1.5 if stat_unit(n) == "x" else -1.0 if infos[n]["inverted"] else 1.0} for n in pos]
            riven = rng.choice(expected_names(parsed) or ["Critatis"])
            return f"{rng.choice(self.weapons)} {riven}", stats
        raise RuntimeError("no valid riven drawn")

    def wrap(self, text: str, font, hyphen: bool) -> list[str]:
        """Split into lines no wider than MAX_W: after a hyphen (titles) or between words."""
        if font.getlength(text) <= MAX_W:
            return [text]
        cuts = [i + 1 for i, c in enumerate(text) if c == "-"] if hyphen else []
        cuts += [i for i, c in enumerate(text) if c == " "]
        fits = [c for c in sorted(set(cuts)) if font.getlength(text[:c].rstrip()) <= MAX_W]
        if not fits:
            return [text]
        c = fits[-1]
        return [text[:c].rstrip()] + self.wrap(text[c:].lstrip(), font, hyphen)

    # drawing ---------------------------------------------------------------------------------
    def render(self) -> tuple[np.ndarray, list[dict]]:
        rng = self.rng
        bg = self.backgrounds[rng.randrange(len(self.backgrounds))].copy()
        H, W = bg.shape[:2]
        title, stats = self.card_text()
        tf, sf = self.font(rng.uniform(*TITLE_PX)), self.font(rng.uniform(*STAT_PX))

        # physical lines: (text shown, label text, font, icon or None, pitch to next)
        phys = []
        for t in self.wrap(title, tf, hyphen=True):
            phys.append([t, t, tf, None, PITCH_TITLE])
        phys[-1][4] = PITCH_TITLE + rng.uniform(-1, 1)
        for value, name in stats:
            icon = None
            if name == "Electricity":
                icon = "bolt"
            elif name in ELEMENTS and self.all_icons:
                pool = self.icons.get(name) or self.all_icons
                icon = pool[rng.randrange(len(pool))]
            parts = self.wrap(f"{value} {name}", sf, hyphen=False)
            for i, p in enumerate(parts):
                phys.append([p, p, sf, icon if i == 0 else None, PITCH_STAT + rng.uniform(-0.7, 0.7)])

        layer = Image.new("L", (W, H), 0)  # text coverage
        draw = ImageDraw.Draw(layer)
        icons_at = []
        # the block is anchored at the bottom (real cards: last line ends at y = 287 in the text
        # box whatever the line count; more lines push the title up over the art)
        y = BOTTOM_BASELINE + rng.uniform(-1.5, 1.5) - sum(p[4] for p in phys[:-1])
        cx = W / 2 + rng.uniform(-1.5, 1.5)
        boxes = []
        for text, label, font, icon, pitch in phys:
            if icon is not None:
                value, rest = text.split(" ", 1)
                gap = font.getlength(" ")
                iw = int(font.size * 0.62) if isinstance(icon, str) else icon.shape[1]
                total = font.getlength(value) + gap + iw + 1 + font.getlength(rest)
                x0 = cx - total / 2
                draw.text((x0, y), value, font=font, fill=255, anchor="ls")
                ix = x0 + font.getlength(value) + gap
                draw.text((ix + iw + 1, y), rest, font=font, fill=255, anchor="ls")
                if isinstance(icon, str):  # lightning bolt, drawn as text
                    h_, w_, top = font.size * 0.78, iw, y - font.size * 0.74
                    pts = [(0.62, 0), (0.18, 0.56), (0.48, 0.56), (0.30, 1.0), (0.85, 0.40), (0.55, 0.40), (0.78, 0)]
                    draw.polygon([(ix + px * w_, top + py * h_) for px, py in pts], fill=255)
                else:
                    icons_at.append((icon, int(round(ix)), int(round(y - font.size * 0.86))))
            else:
                total = font.getlength(text)
                draw.text((cx - total / 2, y), text, font=font, fill=255, anchor="ls")
            asc, desc = font.getmetrics()
            boxes.append((label, cx - total / 2, y - font.size * 0.75, total, font))
            y += pitch

        # composite: shadow, then text colour, then icons
        a = np.asarray(layer, np.float32) / 255
        shadow = np.asarray(layer.filter(ImageFilter.GaussianBlur(1.0)), np.float32) / 255
        shadow = np.roll(shadow, (1, 1), axis=(0, 1)) * rng.uniform(0.5, 0.8)
        img = bg.astype(np.float32) * (1 - shadow[..., None])
        img = img * (1 - a[..., None]) + np.array(TEXT_RGB, np.float32) * a[..., None]
        img = np.clip(img, 0, 255).astype(np.uint8)
        for icon, ix, iy in icons_at:
            ih, iw = icon.shape[:2]
            if 0 <= iy and iy + ih <= H and 0 <= ix and ix + iw <= W:
                img[iy:iy + ih, ix:ix + iw] = icon

        # tight boxes from the ink of each line (text + its icon), then crops as the real data
        ink = (a > 0.25)
        lines = []
        texts = [b[0] for b in boxes]
        for n, (label, x0, ytop, total, font) in enumerate(boxes):
            band_top = int(ytop - font.size * 0.25)
            band_bot = int(ytop + font.size * 1.05)
            band = np.zeros_like(ink)
            band[max(band_top, 0):band_bot, max(int(x0) - 2, 0):int(x0 + total) + 3] = True
            ys, xs = np.nonzero(ink & band)
            if not len(xs):
                continue
            bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            crop = img[max(by0 - PAD_Y, 0):min(by1 + PAD_Y, H), max(bx0 - PAD_X, 0):min(bx1 + PAD_X, W)]
            kind = "stat" if split_value(label) else ("wrap" if any(split_value(t) for t in texts[:n]) else "title")
            lines.append({"text": label, "kind": kind, "crop": crop})
        return img, lines


# --- driver -------------------------------------------------------------------------------------

def _render_chunk(job: tuple[str, str, int, int, int]) -> list[dict]:
    assets, out, seed, first, n_cards = job
    r = Renderer(Path(assets), seed)
    out = Path(out)
    rows = []
    for c in range(first, first + n_cards):
        _, lines = r.render()
        for k, l in enumerate(lines):
            line_id = f"s{c:06d}_{k}"
            Image.fromarray(l["crop"]).save(out / "lines" / f"{line_id}.png")
            rows.append({"line_id": line_id, "path": f"lines/{line_id}.png", "text": l["text"],
                         "kind": l["kind"], "card": c})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=50000, help="number of lines (about 5 per card)")
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rebuild-assets", action="store_true")
    ap.add_argument("--preview", action="store_true", help="also save a few whole cards")
    args = ap.parse_args()

    assets = args.out / "assets"
    if args.rebuild_assets or not (assets / "backgrounds.npz").exists():
        build_assets(args.data, args.raw, assets)
    (args.out / "lines").mkdir(parents=True, exist_ok=True)
    for old in (args.out / "lines").glob("*.png"):
        old.unlink()

    n_cards = max(1, round(args.count / 5.2))
    per = max(1, n_cards // (args.workers * 4))
    jobs = [(str(assets), str(args.out), args.seed * 100003 + i, i * per, min(per, n_cards - i * per))
            for i in range((n_cards + per - 1) // per)]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for n, part in enumerate(pool.map(_render_chunk, jobs), 1):
            rows += part
            print(f"\r{n}/{len(jobs)} chunks, {len(rows)} lines", end="", flush=True)
    print()
    (args.out / "lines.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    names = collections.Counter(split_value(r["text"])[1] for r in rows if r["kind"] == "stat" and split_value(r["text"]))
    kinds = collections.Counter(r["kind"] for r in rows)
    print(f"{len(rows)} lines from {n_cards} cards -> {args.out}  kinds {dict(kinds)}")
    print(f"stat names: {len(names)} distinct, fewest {min(names.values()) if names else 0} lines, most {max(names.values()) if names else 0}")
    if args.preview:
        r = Renderer(assets, args.seed + 7)
        for i in range(6):
            img, _ = r.render()
            Image.fromarray(img).save(args.out / f"preview_card_{i}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
