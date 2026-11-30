"""Review drafted labels: each card beside its draft text, fix what's wrong, accept.

    python tools/review_labels.py data/raw

Opens at the first card not yet reviewed. Line N of the text matches box N on the card
(the highlighted box follows the cursor). To drop a line, blank it rather than deleting it,
so the boxes stay matched. If a box misses part of its line (a cut-off "-" or digit), put
the cursor on that line and drag a new box over the text on the card. If a whole line is
missing (half of a wrapped title), put the cursor on the line above it, press Ctrl+I, type
the text, and drag its box.

    Ctrl+Enter   accept and go to the next card (press twice to accept despite a warning)
    Ctrl+I       insert a missing line below the cursor (then drag its box)
    Ctrl+B       mark the card unusable (cut off, covered, not a riven) and go on
    Page Down    skip without saving        Page Up   back one card
    Esc          quit (everything accepted so far is already saved)

Writes data/labels.jsonl (one card per line, rewritten on every save).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import font as tkfont

from PIL import Image, ImageTk

from rivenocr.labels import (card_problems, expected_names, fix_faction, is_curse, name_fits, parse_card,
                             roll_pattern, same_card, stat_names, weapon_name)

ZOOM = 1.5
BG, FG, DIM, BAD, OK, BOX, HI = "#16161d", "#e4e2f0", "#8a87a0", "#ff6b6b", "#7ee0a1", "#6c63ff", "#ffd166"


class Labels:
    """data/labels.jsonl as a dict keyed by capture_id, saved atomically."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[str, dict] = {}
        self.reload()

    def reload(self) -> None:
        rows: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    rows[row["capture_id"]] = row
        self.rows = rows

    def save(self, row: dict) -> None:
        self.reload()  # keep edits made to the file outside this window
        self.rows[row["capture_id"]] = row
        self.write()

    def write(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows.values()), encoding="utf-8")
        tmp.replace(self.path)

    def upgrade(self, raw: Path) -> int:
        """Bring reviewed rows up to the current drafts and rules; returns rows changed.

        Boxes come from the current draft when the reviewer didn't redraw any and the line
        count still matches (box fixes reach cards reviewed earlier). Faction lines are
        normalised to multipliers. The reviewer's text is otherwise left alone.
        """
        changed = 0
        for row in self.rows.values():
            before = json.dumps(row)
            lines = row.get("lines") or []
            draft_path = raw / row["capture_id"] / "draft.json"
            if lines and not row.get("boxes_redrawn") and draft_path.exists():
                draft = json.loads(draft_path.read_text(encoding="utf-8"))["lines"]
                if len(draft) == len(lines) and all(l.get("box") for l in lines):
                    for l, d in zip(lines, draft):
                        l["box"] = d["box"]
            for l in lines:
                l["text"] = fix_faction(l["text"])
            if lines and row.get("status") == "ok":
                card = parse_card([l["text"] for l in lines])
                row["title"], row["stats"] = card["title"], card["stats"]
            changed += json.dumps(row) != before
        if changed:
            self.write()
        return changed


class Review:
    def __init__(self, root: tk.Tk, captures: list[Path], labels: Labels, start: int):
        self.root, self.captures, self.labels, self.i = root, captures, labels, start
        self.names = set(stat_names())
        self.warned = False
        root.title("Riven label review")
        root.configure(bg=BG)

        self.mono = tkfont.Font(family="Consolas", size=15)
        ui = tkfont.Font(family="Segoe UI", size=11)
        # The card and the editor share one canvas so each text line can sit level with
        # its box on the card.
        self.canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.canvas.pack(padx=12, pady=12)
        self.header = tk.Label(self.canvas, bg=BG, fg=DIM, font=ui, anchor="w", justify="left")
        self.text = tk.Text(self.canvas, bg="#20202b", fg=FG, insertbackground=FG, font=self.mono,
                            relief="flat", padx=8, pady=0, undo=True, wrap="none")
        self.below = tk.Frame(self.canvas, bg=BG)
        self.preview = tk.Label(self.below, bg=BG, fg=FG, font=ui, anchor="nw", justify="left")
        self.preview.pack(fill="x")
        self.status = tk.Label(self.below, bg=BG, fg=DIM, font=ui, anchor="w", justify="left", wraplength=440)
        self.status.pack(fill="x", pady=(8, 0))
        tk.Label(self.below, bg=BG, fg=DIM, font=ui, justify="left", text=(
            "Ctrl+Enter accept · Ctrl+B unusable · PgDn skip · PgUp back · Esc quit\n"
            "Blank a line to drop it; don't delete lines (keeps boxes matched)\n"
            "Box misses text? Cursor on that line, then drag a new box on the card\n"
            "Line missing? Ctrl+I on the line above it, type it, drag its box")).pack(fill="x", pady=(8, 0))

        self.text.bind("<Control-Return>", self.accept)
        self.text.bind("<Control-b>", self.unusable)
        self.text.bind("<Control-i>", self.insert_line)
        root.bind("<Next>", lambda e: self.go(1))
        root.bind("<Prior>", lambda e: self.go(-1))
        root.bind("<Escape>", lambda e: root.destroy())
        self.text.bind("<<Modified>>", self.changed)
        for ev in ("<KeyRelease>", "<ButtonRelease-1>"):
            self.text.bind(ev, lambda e: self.highlight(), add="+")
        self.canvas.bind("<ButtonPress-1>", self.drag_start)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.drag_end)
        self.drag = None
        self.load()

    # --- loading and drawing -------------------------------------------------------
    def load(self) -> None:
        if self.i >= len(self.captures):
            self.finish()
            return
        folder = self.captures[self.i]
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        draft = json.loads((folder / "draft.json").read_text(encoding="utf-8"))
        self.draft_lines = [l["text"] for l in draft["lines"]]
        saved = self.labels.rows.get(folder.name)
        if saved and saved.get("lines") is not None:
            lines = [l["text"] for l in saved["lines"]]
            self.boxes = [l["box"] for l in saved["lines"]] if all(l.get("box") for l in saved["lines"]) \
                else [l["box"] for l in draft["lines"]]
        else:
            lines, self.boxes = self.draft_lines, [l["box"] for l in draft["lines"]]

        img = Image.open(folder / "card.png").convert("RGB")
        self.photo = ImageTk.PhotoImage(img.resize((round(img.width * ZOOM), round(img.height * ZOOM)), Image.LANCZOS))
        pw, ph = self.photo.width(), self.photo.height()
        self.card_size = (img.width, img.height)
        self.boxes = [list(b) for b in self.boxes]
        self.redrawn = 0
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.draw_boxes()

        # editor to the right of the card, its top level with the first box
        tx, tw = pw + 16, 460
        ls = self.mono.metrics("linespace")
        self.text_top = self.boxes[0][1] * ZOOM - 8 if self.boxes else 0.45 * ph
        last = max((y + h) * ZOOM for _, y, _, h in self.boxes) if self.boxes else self.text_top + 6 * ls
        text_h = int(last - self.text_top + 8 + 2 * ls)  # room for a couple of extra lines
        self.canvas.create_window(tx, 0, window=self.header, anchor="nw", width=tw)
        self.canvas.create_window(tx, self.text_top, window=self.text, anchor="nw", width=tw, height=text_h)
        self.canvas.create_window(tx, self.text_top + text_h + 10, window=self.below, anchor="nw", width=tw)
        self.root.update_idletasks()
        need = self.text_top + text_h + 10 + self.below.winfo_reqheight()
        self.canvas.config(width=tx + tw, height=max(ph, need))

        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n".join(lines))
        self.align()
        self.text.edit_reset()
        self.text.edit_modified(False)
        self.text.mark_set("insert", "1.0")
        self.text.focus_set()
        self.warned = False
        self.started = time.monotonic()

        weapon = weapon_name(self.meta.get("weapon")) or "unknown weapon"
        done = sum(1 for c in self.captures if c.name in self.labels.rows)
        state = f" · already reviewed ({saved['status']})" if saved else ""
        self.header.config(text=f"{self.i + 1}/{len(self.captures)} · {folder.name} · {weapon}{state}\n"
                                f"{done} reviewed so far")
        self.status.config(text="", fg=DIM)
        self.refresh()
        self.highlight()

    def draw_boxes(self) -> None:
        self.canvas.delete("box")
        self.box_ids = []
        for n, b in enumerate(self.boxes, 1):
            if b is None:  # inserted line waiting for its box
                self.box_ids.append(None)
                continue
            x, y, w, h = b
            r = self.canvas.create_rectangle(x * ZOOM - 3, y * ZOOM - 2, (x + w) * ZOOM + 3, (y + h) * ZOOM + 2,
                                             outline=BOX, width=1, tags="box")
            self.canvas.create_text(x * ZOOM - 8, (y + h / 2) * ZOOM, text=str(n), fill=BOX, anchor="e",
                                    font=("Segoe UI", 9), tags="box")
            self.box_ids.append(r)

    # --- redrawing a box by dragging on the card ---------------------------------------
    def drag_start(self, e) -> None:
        cw, ch = self.card_size
        if e.x >= cw * ZOOM or e.y >= ch * ZOOM:
            self.drag = None
            return
        self.drag = (e.x, e.y)
        self.canvas.delete("drag")
        self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline=OK, width=2, tags="drag")

    def drag_move(self, e) -> None:
        if self.drag:
            self.canvas.coords("drag", *self.drag, e.x, e.y)

    def drag_end(self, e) -> None:
        if not self.drag:
            return
        (x0, y0), self.drag = self.drag, None
        self.canvas.delete("drag")
        cw, ch = self.card_size
        x1, x2 = sorted((x0 / ZOOM, e.x / ZOOM))
        y1, y2 = sorted((y0 / ZOOM, e.y / ZOOM))
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(cw, x2), min(ch, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return  # a click, not a drag
        line = int(self.text.index("insert").split(".")[0]) - 1
        box = [round(x1), round(y1), round(x2 - x1), round(y2 - y1)]
        if line < len(self.boxes):
            self.boxes[line] = box
        elif line == len(self.boxes):
            self.boxes.append(box)  # a line Tesseract missed entirely
        else:
            self.status.config(text="Put the cursor on the line this box belongs to first.", fg=BAD)
            return
        self.redrawn += 1
        self.draw_boxes()
        self.align()
        self.refresh()
        self.highlight()
        self.status.config(text=f"Box {line + 1} redrawn.", fg=OK)
        self.text.focus_set()

    def insert_line(self, _=None) -> str:
        """Ctrl+I: a new line below the cursor, with an empty box slot so the rest stay matched."""
        line = int(self.text.index("insert").split(".")[0]) - 1
        if line >= len(self.boxes):
            self.status.config(text="Ctrl+I works on lines that have boxes; just add text below.", fg=BAD)
            return "break"
        self.boxes.insert(line + 1, None)
        self.text.insert(f"{line + 1}.0 lineend", "\n")
        self.text.mark_set("insert", f"{line + 2}.0")
        self.draw_boxes()
        self.align()
        self.refresh()
        self.highlight()
        self.status.config(text=f"Line {line + 2} added: type its text, then drag its box on the card.", fg=OK)
        return "break"

    def align(self) -> None:
        """Space the editor's lines so line N sits level with box N on the card."""
        ls = self.mono.metrics("linespace")
        for tag in self.text.tag_names():
            if tag.startswith("l"):
                self.text.tag_delete(tag)
        cur = 0.0
        n_lines = int(self.text.index("end-1c").split(".")[0])
        for n, b in enumerate(self.boxes[:n_lines]):
            if b is None:  # no box yet: let the line sit right below the previous one
                self.text.update_idletasks()
                info = self.text.dlineinfo(f"{n + 1}.0")
                cur = info[1] + info[3] if info else cur + ls
                continue
            _, y, _, h = b
            want = (y + h / 2) * ZOOM - self.text_top  # centre of box n, in editor pixels
            gap = max(0, round(want - ls / 2 - cur))
            tag = f"l{n}"
            self.text.tag_add(tag, f"{n + 1}.0", f"{n + 1}.0 lineend +1c")  # +1c: works on blank lines too
            self.text.tag_config(tag, spacing1=gap)
            # measure where the line really landed and correct (Tk's line height isn't
            # exactly the font's linespace, so estimates drift line by line)
            self.text.update_idletasks()
            info = self.text.dlineinfo(f"{n + 1}.0")
            if info:
                top, height = info[1], info[3]
                centre = top + gap + (height - gap) / 2
                gap = max(0, gap + round(want - centre))
                self.text.tag_config(tag, spacing1=gap)
                self.text.update_idletasks()
                info = self.text.dlineinfo(f"{n + 1}.0")
                cur = info[1] + info[3] if info else cur
            else:
                cur += gap + ls

    def lines(self) -> list[str]:
        return self.text.get("1.0", "end-1c").split("\n")

    def changed(self, _=None) -> None:
        if self.text.edit_modified():
            self.text.edit_modified(False)
            self.align()
            self.warned = False
            self.refresh()

    def problems(self, card: dict, lines: list[str]) -> list[str]:
        out = []
        if not card["title"]:
            out.append("no title")
        if not 1 <= len(card["stats"]) <= 4:
            out.append(f"{len(card['stats'])} stats")
        for s in card["stats"]:
            if s["name"] not in self.names:
                out.append(f"unknown stat name '{s['name']}'")
        if len(lines) != len(self.boxes):
            out.append(f"{len(lines)} lines but {len(self.boxes)} boxes (boxes won't be saved)")
        missing = [str(n + 1) for n, b in enumerate(self.boxes[:len(lines)]) if b is None]
        if missing:
            out.append(f"line {', '.join(missing)} has no box yet: cursor on it, drag one on the card")
        out += card_problems(card)
        truth = self.meta.get("truth")
        if truth and not same_card(card, parse_card(truth)):
            out.append("differs from Lotus's truth (shown above)")
        return out

    def refresh(self) -> None:
        lines = self.lines()
        card = parse_card(lines)
        rows = []
        if self.meta.get("truth"):
            rows += ["Lotus's truth (hand-checked):", *(f"  {t}" for t in self.meta["truth"]), ""]
        rows.append(f"title   {card['title']}")
        for s in card["stats"]:
            mark = "" if s["name"] in self.names else "   ← not a known stat"
            unit = s["unit"]
            v = f"x{s['value']:g}" if unit == "x" else f"{s['value']:+g}{unit}"
            rows.append(f"{v:>10}  {s['name']}  ({'negative' if is_curse(s) else 'positive'}){mark}")
        if card["stats"]:
            fits = name_fits(card["title"], card["stats"])
            rows.append(f"\nroll {roll_pattern(card['stats'])}" + (" · name matches stats" if fits else ""))
            if fits is False and expected_names(card["stats"]):
                rows.append("stats spell: " + " / ".join(expected_names(card["stats"])[:3]))
        probs = self.problems(card, lines)
        if probs:
            rows.append("\n" + "\n".join(f"⚠ {p}" for p in probs))
        self.preview.config(text="\n".join(rows), fg=BAD if probs else FG)

    def highlight(self) -> None:
        line = int(self.text.index("insert").split(".")[0]) - 1
        for n, r in enumerate(self.box_ids):
            if r is None:
                continue
            self.canvas.itemconfig(r, outline=HI if n == line else BOX, width=2 if n == line else 1)

    # --- actions ---------------------------------------------------------------------
    def row(self, status: str) -> dict:
        folder = self.captures[self.i]
        lines = self.lines()
        keep_boxes = len(lines) == len(self.boxes) and all(b is not None for b in self.boxes)
        kept = [{"text": fix_faction(t.strip()), "box": self.boxes[n] if keep_boxes else None}
                for n, t in enumerate(lines) if t.strip()]
        card = parse_card([l["text"] for l in kept])
        changed = sum(a.strip() != b for a, b in zip(lines, self.draft_lines)) + abs(len(lines) - len(self.draft_lines))
        return {
            "capture_id": folder.name,
            "card_id": folder.name,  # captures of the same card are grouped by tools/make_splits.py
            "riven_type": self.meta.get("riven_type"),
            "weapon": weapon_name(self.meta.get("weapon")),
            "title": card["title"],
            "stats": card["stats"],
            "lines": kept,
            "game_size": self.meta.get("game_size"),
            "label_source": "review",
            "source": self.meta.get("source", "chat-link"),
            "checked": True,
            "status": status,
            "draft_lines_changed": changed,
            "boxes_redrawn": self.redrawn,
            "review_s": round(time.monotonic() - self.started, 1),
            "reviewed_at": datetime.now().isoformat(timespec="seconds"),
        }

    def accept(self, _=None) -> str:
        lines = self.lines()
        probs = self.problems(parse_card(lines), lines)
        if probs and not self.warned:
            self.warned = True
            self.status.config(text="Check: " + "; ".join(probs) + ". Ctrl+Enter again to save anyway.", fg=BAD)
            return "break"
        self.labels.save(self.row("ok"))
        self.go(1)
        return "break"

    def unusable(self, _=None) -> str:
        self.labels.save(self.row("unusable"))
        self.go(1)
        return "break"

    def go(self, step: int) -> str:
        self.i = max(0, self.i + step)
        self.load()
        return "break"

    def finish(self) -> None:
        rows = [r for r in self.labels.rows.values() if r["status"] == "ok"]
        times = sorted(r["review_s"] for r in rows) or [0]
        self.canvas.delete("all")
        self.text.delete("1.0", "end")
        self.header.config(text="All cards reviewed.")
        self.preview.config(fg=OK, text=(
            f"{len(rows)} accepted, {len(self.labels.rows) - len(rows)} unusable\n"
            f"median review time {times[len(times) // 2]:.1f} s\n"
            f"drafts accepted unchanged: {sum(r['draft_lines_changed'] == 0 for r in rows)}"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, nargs="?", default=Path("data/raw"))
    ap.add_argument("--labels", type=Path, default=Path("data/labels.jsonl"))
    ap.add_argument("--start", help="capture_id to open first (default: first card not yet reviewed)")
    ap.add_argument("--recheck", action="store_true",
                    help="go through only reviewed cards that break the riven roll rules")
    args = ap.parse_args()

    captures = sorted(p.parent for p in args.raw.glob("*/draft.json"))
    if not captures:
        print(f"no drafts in {args.raw}: run python tools/draft_labels.py {args.raw} first")
        return 1
    missing = sum(1 for p in args.raw.glob("*/card.png") if not (p.parent / "draft.json").exists())
    if missing:
        print(f"note: {missing} captures have no draft yet and are left out (run draft_labels.py)")

    labels = Labels(args.labels)
    fixed = labels.upgrade(args.raw)
    if fixed:
        print(f"updated {fixed} reviewed cards to the current boxes and rules")
    if args.recheck:
        captures = [c for c in captures if c.name in labels.rows and labels.rows[c.name]["status"] == "ok"
                    and card_problems(labels.rows[c.name])]
        print(f"{len(captures)} reviewed cards break the roll rules")
        if not captures:
            return 0
        start = 0
    elif args.start:
        start = next((n for n, c in enumerate(captures) if c.name == args.start), 0)
    else:
        start = next((n for n, c in enumerate(captures) if c.name not in labels.rows), len(captures))

    root = tk.Tk()
    Review(root, captures, labels, start)
    root.mainloop()
    ok = sum(r["status"] == "ok" for r in labels.rows.values())
    print(f"{len(labels.rows)}/{len(captures)} reviewed ({ok} accepted) -> {args.labels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
