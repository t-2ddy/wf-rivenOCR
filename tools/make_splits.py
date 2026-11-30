"""Split cards into train / val / test by card (never by image) and cut the line crops.

    python tools/make_splits.py --seed 0

Captures showing the same riven (same title and stats) are grouped under one card_id, so a
card never lands in two splits. The split is stratified by riven type (rifle, melee, ...).

Lotus's regression screenshots (tools/import_regression.py), once reviewed, go into a fourth,
test-only split "regression"; the script checks none of them is also a course card.

Writes
    data/splits.json        seed, ratios, card_id -> split, capture_id -> card_id
    data/lines/<split>/     one PNG per text line, cut from card.png with a small margin
    data/lines/lines.jsonl  line_id, card_id, capture_id, split, path, text, kind, box,
                            card (its card.png) and text_box (for Lotus's preprocessing)
    runs/dataset/stat_coverage.csv   cards per stat name per split, all 54 names
and prints the split sizes and the stat-name coverage.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

from rivenocr.labels import split_value, stat_names, stat_unit

PAD_X, PAD_Y = 4, 3  # margin around each line box, card pixels
SPLITS = ("train", "val", "test")
REGRESSION = "regression"


def card_key(row: dict) -> str:
    return json.dumps([row["title"].lower(), [(s["value"], s["unit"], s["name"]) for s in row["stats"]]])


def assign(cards: dict[str, dict], ratios: list[float], seed: int) -> dict[str, str]:
    """card_id -> split, stratified by riven type."""
    by_type: dict[str, list[str]] = collections.defaultdict(list)
    for cid, row in sorted(cards.items()):
        by_type[row.get("riven_type") or "?"].append(cid)
    rng = random.Random(seed)
    out = {}
    for _, ids in sorted(by_type.items()):
        rng.shuffle(ids)
        n_train = round(len(ids) * ratios[0])
        n_val = round(len(ids) * ratios[1])
        for i, cid in enumerate(ids):
            out[cid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return out


def line_kind(texts: list[str], i: int) -> str:
    if split_value(texts[i]):
        return "stat"
    return "wrap" if any(split_value(t) for t in texts[:i]) else "title"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratios", default="0.6,0.2,0.2")
    ap.add_argument("--labels", type=Path, default=Path("data/labels.jsonl"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--regression-labels", type=Path, default=Path("data/regression_labels.jsonl"))
    ap.add_argument("--regression-raw", type=Path, default=Path("data/regression"))
    ap.add_argument("--coverage", type=Path, default=Path("runs/dataset/stat_coverage.csv"))
    args = ap.parse_args()
    ratios = [float(r) for r in args.ratios.split(",")]
    assert len(ratios) == 3 and abs(sum(ratios) - 1) < 1e-6, "--ratios needs three numbers summing to 1"

    rows = [json.loads(l) for l in args.labels.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r["status"] == "ok" and r.get("checked")]

    # group captures of the same card; the earliest capture names the card
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["capture_id"]):
        groups[card_key(r)].append(r)
    capture_to_card = {}
    cards = {}
    for members in groups.values():
        cid = members[0]["capture_id"]
        cards[cid] = members[0]
        for m in members:
            capture_to_card[m["capture_id"]] = cid
    split_of = assign(cards, ratios, args.seed)
    raw_of = {r["capture_id"]: args.raw for r in rows}

    # Lotus's regression cards: test only, grouped the same way, never also a course card
    reg_rows = []
    if args.regression_labels.exists():
        reg_rows = [json.loads(l) for l in args.regression_labels.read_text(encoding="utf-8").splitlines() if l.strip()]
        reg_rows = [r for r in reg_rows if r["status"] == "ok" and r.get("checked")]
        course_keys = set(groups)
        reg_groups: dict[str, list[dict]] = collections.defaultdict(list)
        for r in sorted(reg_rows, key=lambda r: r["capture_id"]):
            assert card_key(r) not in course_keys, f"{r['capture_id']} is also a course card"
            reg_groups[card_key(r)].append(r)
        for members in reg_groups.values():
            cid = members[0]["capture_id"]
            split_of[cid] = REGRESSION
            for m in members:
                capture_to_card[m["capture_id"]] = cid
                raw_of[m["capture_id"]] = args.regression_raw
        rows = rows + reg_rows
    splits = SPLITS + ((REGRESSION,) if reg_rows else ())

    # the gate: no card in two splits (true by construction, checked anyway)
    seen: dict[str, str] = {}
    for cap, cid in capture_to_card.items():
        s = split_of[cid]
        assert seen.setdefault(cid, s) == s, f"card {cid} is in two splits"

    (args.out / "splits.json").write_text(json.dumps({
        "seed": args.seed, "ratios": ratios, "cards": split_of, "captures": capture_to_card,
    }, indent=1), encoding="utf-8")

    lines_dir = args.out / "lines"
    if lines_dir.exists():
        shutil.rmtree(lines_dir)
    for s in splits:
        (lines_dir / s).mkdir(parents=True)
    records = []
    for r in rows:
        cid = capture_to_card[r["capture_id"]]
        split = split_of[cid]
        card_path = raw_of[r["capture_id"]] / r["capture_id"] / "card.png"
        card = Image.open(card_path).convert("RGB")
        text_box = json.loads(card_path.with_name("meta.json").read_text(encoding="utf-8"))["text_box"]
        texts = [l["text"] for l in r["lines"]]
        for n, l in enumerate(r["lines"]):
            x, y, w, h = l["box"]
            crop = card.crop((max(0, x - PAD_X), max(0, y - PAD_Y),
                              min(card.width, x + w + PAD_X), min(card.height, y + h + PAD_Y)))
            line_id = f"{r['capture_id']}_{n}"
            path = lines_dir / split / f"{line_id}.png"
            crop.save(path)
            records.append({"line_id": line_id, "card_id": cid, "capture_id": r["capture_id"], "split": split,
                            "path": path.relative_to(args.out).as_posix(), "text": l["text"],
                            "kind": line_kind(texts, n), "box": l["box"], "riven_type": r.get("riven_type"),
                            "card": card_path.relative_to(args.out).as_posix(), "text_box": text_box})
    (lines_dir / "lines.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records),
                                           encoding="utf-8")

    # --- report ---------------------------------------------------------------------------
    n_cards = collections.Counter(split_of.values())
    n_caps = collections.Counter(split_of[capture_to_card[r["capture_id"]]] for r in rows)
    n_lines = collections.Counter(x["split"] for x in records)
    print(f"{len(rows)} captures -> {len(cards)} cards ({len(rows) - len(cards)} repeat captures grouped)")
    print(f"{'':11}{'cards':>7}{'captures':>10}{'lines':>8}")
    for s in splits:
        print(f"{s:11}{n_cards[s]:>7}{n_caps[s]:>10}{n_lines[s]:>8}")

    cover = {s: collections.Counter() for s in splits}
    for r in rows:
        for st in r["stats"]:
            cover[split_of[capture_to_card[r["capture_id"]]]][st["name"]] += 1
    print("\nstat coverage (cards per split)")
    print(f"{'stat':42}" + "".join(f"{s[:5]:>6}" for s in splits))
    for name in stat_names():
        c = [cover[s][name] for s in splits]
        if any(c):
            print(f"{name:42}" + "".join(f"{v:>6}" for v in c))
    args.coverage.parent.mkdir(parents=True, exist_ok=True)
    with args.coverage.open("w", encoding="utf-8", newline="") as f:
        f.write("stat,unit," + ",".join(splits) + ",total\n")
        for name in stat_names():
            c = [cover[s][name] for s in splits]
            f.write(f"{name},{stat_unit(name)}," + ",".join(map(str, c)) + f",{sum(c)}\n")
    print(f"(all {len(stat_names())} names -> {args.coverage})")
    absent = [n for n in stat_names() if not any(cover[s][n] for s in splits)]
    eval_only = [n for n in stat_names() if not cover["train"][n] and any(cover[s][n] for s in splits[1:])]
    print(f"\nnever seen ({len(absent)}): {', '.join(absent)}")
    print(f"in val/test but not train ({len(eval_only)}): {', '.join(eval_only) or 'none'}")
    print("(synthetic lines cover these; report them as 'unseen in real training data')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
