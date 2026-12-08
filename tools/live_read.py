"""Read riven cards in game with the trained models: open a riven link in chat, see its stats.

    python tools/live_read.py                                   # fine-tuned PARSeq + Tesseract
    python tools/live_read.py --model runs/parseq/best.pt --model runs/crnn/best.pt
    python tools/live_read.py --save data/live                  # also keep each card (for labelling later)
    python tools/live_read.py --cards data/raw --limit 5        # offline: saved captures, no game needed

A demo and smoke test, not an evaluation: nothing is written to runs/ and no score goes in the
report. It uses the same trigger as tools/capture_cards.py (the game's live log, read-only; quit
Lotus, AlecaFrame and DebugView first) and the same screenshot of the card once it has faded in.
Then, per card:

1. Line boxes: Tesseract finds the text lines in the card's text box, exactly as
   tools/draft_labels.py does for the drafts. A line Tesseract misses is never read by anything,
   so this step, not the models, is where a live read is most likely to go wrong.
2. Each line is cut out with the dataset's margin (tools/make_splits.py) and read raw by every
   model, then by Tesseract line by line (the eval baseline, our cleanup), each followed by the
   rules post-processor, the setting val chose for every model.
3. The card is printed per reader (title + stats) and lines where readers disagree are marked.

Offline (--cards), captures that have a reviewed label in data/labels.jsonl or
data/regression_labels.jsonl are also checked against it, and each card's split is shown: the
models were trained on the train split, so only val / test / regression cards are fair checks.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from capture_cards import (  # noqa: E402
    FIRST_LOOK, GAME_EXE, GIVE_UP, MIN_SETTLE, OPENED_WINDOW, POLL_EVERY, STILL,
    LogFeed, beep, find_game_window, find_pid, grab, make_dpi_aware, parse, u32,
)
from draft_labels import read_lines  # noqa: E402
from rivenocr.labels import parse_card, weapon_name  # noqa: E402
from rivenocr.postprocess import postprocess  # noqa: E402
from rivenocr.screen import CARD_FULL, CARD_TEXT, grey_thumb, has_card, text_box_in_card  # noqa: E402

PAD_X, PAD_Y = 4, 3  # the dataset's margin around each line box (tools/make_splits.py)
DEFAULT_MODEL = "runs/parseq/best.pt"


# ---------------------------------------------------------------------------------------------
# Reading one card


@dataclass
class Reader:
    name: str
    read: callable  # list of RGB line crops -> list of raw strings


def model_reader(ckpt: str) -> Reader:
    import eval as ev  # the repo's eval.py: same loading and decoding as the reported runs

    model, ds, device, _ = ev.load_model(ckpt)
    name = Path(ckpt).parent.name
    return Reader(f"{name} ({device.type})", lambda crops: ev.model_reads(model, ds, device, crops))


def tesseract_reader() -> Reader:
    from rivenocr.baselines import tesseract_line

    return Reader("tesseract", lambda crops: [tesseract_line(c) for c in crops])


def line_crops(card: np.ndarray, boxes: list[list[int]]) -> list[np.ndarray]:
    h, w = card.shape[:2]
    return [np.ascontiguousarray(card[max(0, y - PAD_Y):min(h, y + bh + PAD_Y), max(0, x - PAD_X):min(w, x + bw + PAD_X)])
            for x, y, bw, bh in boxes]


def fmt_stat(s: dict) -> str:
    v = s["value"]
    if s["unit"] == "x":
        return f"x{v:g} {s['name']}"
    return f"{v:+g}{s['unit']} {s['name']}"


def card_lines(card: dict) -> list[str]:
    return [card["title"]] + [fmt_stat(s) for s in card["stats"]]


def read_card(card: np.ndarray, text_box: list[int], readers: list[Reader]) -> tuple[list[dict], dict]:
    """(boxes found, {reader name: (parsed card, ms)})."""
    t0 = time.perf_counter()
    found = read_lines(card, text_box)
    find_ms = (time.perf_counter() - t0) * 1000
    crops = line_crops(card, [l["box"] for l in found])
    out = {}
    for r in readers:
        t0 = time.perf_counter()
        raw = r.read(crops) if crops else []
        ms = (time.perf_counter() - t0) * 1000
        out[r.name] = (parse_card(postprocess(raw, "rules")), ms)
    out["_find_ms"] = find_ms
    return found, out


def show(header: str, found: list[dict], reads: dict, truth: dict | None = None) -> None:
    names = [k for k in reads if not k.startswith("_")]
    print(f"\n{header}")
    print(f"  {len(found)} lines found by Tesseract in {reads['_find_ms']:.0f} ms")
    if not found:
        print("  nothing to read (card not fully visible, or the text box is off for this resolution?)")
        return
    rows = {n: card_lines(reads[n][0]) for n in names}
    if truth:
        rows["label"] = card_lines(truth)
    width = max(len(n) for n in rows)
    depth = max(len(v) for v in rows.values())
    for i in range(depth):
        cells = {n: (v[i] if i < len(v) else "") for n, v in rows.items()}
        if len(set(cells.values())) == 1:  # everyone agrees: one row
            print(f"    {'all' if len(rows) > 1 else names[0]:<{width}}  {cells[names[0]]}")
            continue
        for j, (n, text) in enumerate(cells.items()):
            print(f"  {'!' if j == 0 else ' '} {n:<{width}}  {text}")
    times = ", ".join(f"{n} {reads[n][1]:.0f} ms" for n in names)
    print(f"  reading: {times}")
    if truth:
        for n in names:
            ok = card_lines(reads[n][0]) == card_lines(truth)
            print(f"  {n}: {'matches the label' if ok else 'differs from the label'}")


# ---------------------------------------------------------------------------------------------
# Offline: saved captures


def load_truth() -> dict[str, dict]:
    truth = {}
    for f in (ROOT / "data" / "labels.jsonl", ROOT / "data" / "regression_labels.jsonl"):
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("status", "ok") == "ok" and "stats" in r:
                        truth[r["capture_id"]] = {"title": r.get("title", ""), "stats": r["stats"]}
    return truth


def run_offline(folder: Path, limit: int, readers: list[Reader]) -> int:
    cards = sorted(folder.glob("*/card.png"))[:limit or None]
    if not cards:
        print(f"no */card.png under {folder}")
        return 1
    truth = load_truth()
    splits_file = ROOT / "data" / "splits.json"
    split_of = {}
    if splits_file.exists():
        sp = json.loads(splits_file.read_text(encoding="utf-8"))
        split_of = {cap: sp["cards"].get(card, "?") for cap, card in sp.get("captures", {}).items()}
    agree = checked = 0
    for p in cards:
        meta = json.loads(p.with_name("meta.json").read_text(encoding="utf-8"))
        card = np.array(Image.open(p).convert("RGB"))
        found, reads = read_card(card, meta["text_box"], readers)
        t = truth.get(meta["capture_id"])
        split = split_of.get(meta["capture_id"])
        show(f"{meta['capture_id']}  {meta.get('riven_type', '')}" + (f"  [{split} split]" if split else ""),
             found, reads, t)
        if t:
            checked += 1
            agree += card_lines(reads[readers[0].name][0]) == card_lines(t)
    if checked:
        print(f"\n{readers[0].name}: {agree}/{checked} labelled cards read exactly "
              "(through Tesseract's line boxes, so not comparable to the report's numbers)")
    return 0


# ---------------------------------------------------------------------------------------------
# Live: the game


@dataclass
class Look:
    riven_type: str
    weapon: str | None
    started: float
    next_at: float
    last_thumb: np.ndarray | None = None


def run_live(args, readers: list[Reader]) -> int:
    make_dpi_aware()
    save_dir = Path(args.save) if args.save else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    print("Open riven links in chat. Ctrl+C to stop.\n")

    import mss

    feed = LogFeed()
    feed.start()
    sct = mss.mss()
    level, opened_at = 0, 0.0
    pending: tuple[float, str] | None = None
    weapon: tuple[float, str] | None = None
    look: Look | None = None
    game = None
    last_status, checked_game, n_read = "", 0.0, 0

    def status(text: str) -> None:
        nonlocal last_status
        if text != last_status:
            print(text)
            last_status = text

    def start(riven_type: str, now: float) -> None:
        nonlocal look
        w = weapon[1] if weapon and now - weapon[0] < 3 else None
        look = Look(riven_type, w, now, now + FIRST_LOOK)

    try:
        while True:
            now = time.monotonic()
            if now - checked_game > 2:
                checked_game = now
                feed.game_pid = find_pid(GAME_EXE)
                game = find_game_window(feed.game_pid) if feed.game_pid else None
                if feed.state == "busy":
                    status("Another program is reading the game log (Lotus, AlecaFrame or DebugView?). Quit it; retrying...")
                elif feed.state.startswith("error"):
                    status(f"Log feed {feed.state}; retrying...")
                elif not feed.game_pid:
                    status("Waiting for Warframe to start...")
                elif not game:
                    status("Waiting for the Warframe window...")
                elif feed.state == "listening":
                    status(f"Listening. Game window {game.width}x{game.height}.")

            lines = []
            try:
                lines.append(feed.lines.get(timeout=0.03))
                while len(lines) < 1000:
                    lines.append(feed.lines.get_nowait())
            except queue.Empty:
                pass
            for line in lines:
                if not (event := parse(line)):
                    continue
                kind, value = event
                if kind == "weapon":
                    weapon = (now, value)
                elif kind == "hudvis":
                    if value < level:
                        if look:
                            print("  card closed before it settled")
                        look, pending = None, None
                    else:
                        opened_at = now
                        if pending and now - pending[0] < OPENED_WINDOW:
                            start(pending[1], now)
                            pending = None
                    level = value
                elif kind == "riven":
                    if level > 0 or now - opened_at < OPENED_WINDOW:
                        start(value, now)
                    else:
                        pending = (now, value)

            if not (look and game and now >= look.next_at):
                continue
            look.next_at = now + POLL_EVERY
            if now - look.started > GIVE_UP:
                print(f"  no settled card after {GIVE_UP:.0f} s")
                look = None
                continue
            if u32.GetForegroundWindow() != game.hwnd:
                continue
            full_rect = CARD_FULL.on(game.x, game.y, game.width, game.height)
            text_rect = CARD_TEXT.on(game.x, game.y, game.width, game.height)
            img = grab(sct, full_rect)
            tx, ty = text_rect[0] - full_rect[0], text_rect[1] - full_rect[1]
            text = img[ty:ty + text_rect[3], tx:tx + text_rect[2]]
            if not has_card(text):
                look.last_thumb = None
                continue
            thumb = grey_thumb(text)
            still = look.last_thumb is not None and float(np.abs(thumb - look.last_thumb).mean()) < STILL
            look.last_thumb = thumb
            if not (still and now - look.started >= MIN_SETTLE):
                continue

            size = (game.width, game.height)
            box = list(text_box_in_card(*size))
            settle_ms = round((now - look.started) * 1000)
            found, reads = read_card(img, box, readers)
            n_read += 1
            beep(args.quiet)
            weapon_label = weapon_name(look.weapon) or look.weapon or "weapon unknown"
            show(f"#{n_read}  {look.riven_type}  ({weapon_label}, {size[0]}x{size[1]}, settled {settle_ms} ms)",
                 found, reads)
            if save_dir:
                capture_id = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
                folder = save_dir / capture_id
                folder.mkdir(parents=True)
                Image.fromarray(img).save(folder / "card.png")
                meta = {"capture_id": capture_id, "source": "chat-link", "riven_type": look.riven_type,
                        "weapon": look.weapon, "game_size": list(size), "card_rect": list(full_rect),
                        "text_box": box, "settle_ms": settle_ms,
                        "live_reads": {n: reads[n][0] for n in reads if not n.startswith("_")}}
                (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                print(f"  saved to {folder}")
            look = None
    except KeyboardInterrupt:
        print(f"\nStopped. {n_read} cards read.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", help=f"checkpoint to read with (repeatable; default {DEFAULT_MODEL})")
    ap.add_argument("--no-tesseract", action="store_true", help="don't also read with the Tesseract baseline")
    ap.add_argument("--cards", type=Path, help="offline: read saved captures under this folder instead of the game")
    ap.add_argument("--limit", type=int, default=0, help="offline: at most this many cards")
    ap.add_argument("--save", help="live: also save each card here (card.png + meta.json, capture layout)")
    ap.add_argument("--quiet", action="store_true", help="no beep per card")
    args = ap.parse_args()

    readers = []
    for ckpt in args.model or [DEFAULT_MODEL]:
        path = Path(ckpt) if Path(ckpt).is_absolute() else ROOT / ckpt
        if not path.exists():
            print(f"checkpoint not found: {path} (train it first, see README)")
            return 1
        print(f"loading {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ...")
        readers.append(model_reader(str(path)))
    if not args.no_tesseract:
        readers.append(tesseract_reader())

    if args.cards:
        return run_offline(args.cards, args.limit, readers)
    return run_live(args, readers)


if __name__ == "__main__":
    sys.exit(main())
