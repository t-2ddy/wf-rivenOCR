"""Import Lotus's riven-card regression screenshots as an extra, test-only set.

    python tools/import_regression.py                      # ../wf-companion/fixtures/riven-cards
    python tools/review_labels.py data/regression --labels data/regression_labels.jsonl
    python tools/make_splits.py                            # cuts the lines into split "regression"

Lotus's set (`fixtures/riven-cards/cards.json`) has 70 full-screen screenshots, each with the
card's stats checked by hand (riven name, stat tags and the numbers as shown). They were used
to tune Lotus's pipeline, so they are a dev set for Lotus, and for this project a second test
set from a different capture source (AlecaFrame screenshots, October 2026).

For every screenshot this writes data/regression/<id>/ in the same layout as a capture
(card.png cut at the chat-link card's position, meta.json, draft.json from
tools/draft_labels.py), with Lotus's truth in meta.json["truth"] as the lines the card shows.
The review tool shows that truth and warns where the text differs from it. Then it prints
which drafts already agree with the truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from rivenocr.labels import match_stat, parse_card, same_card
from rivenocr.screen import CARD_FULL, text_box_in_card

sys.path.insert(0, str(Path(__file__).parent))
from draft_labels import draft_one  # noqa: E402

DEFAULT_FIXTURES = Path(__file__).resolve().parents[2] / "wf-companion" / "fixtures" / "riven-cards"
DEFAULT_RIVENS = Path(__file__).resolve().parents[2] / "wf-companion" / "src-tauri" / "data" / "rivens.json"


def fmt_value(v: float) -> str:
    return f"{v:+.1f}".rstrip("0").rstrip(".")


def truth_lines(case: dict, rivens: dict) -> tuple[list[str] | None, str]:
    """The card's lines as shown (title, then stats), or None and why when Lotus's truth is
    incomplete (a stat nobody could read, or one Lotus's data doesn't have)."""
    stats = rivens["types"].get(case["type"], {}).get("stats", {})
    lines = [case["expect"]["title"]]
    for tag, value in case["expect"]["stats"]:
        if value is None:
            return None, f"{tag}: number unread in Lotus's truth"
        label = stats.get(tag, {}).get("label")
        if label is None:
            return None, f"{tag}: not in Lotus's stat data"
        unit = "%" if "|val|%" in label else ""
        hit = match_stat(label.replace("|val|%", "").replace("|val|", "").strip())
        if hit is None:
            return None, f"{tag}: label {label!r} matches no known stat name"
        name = hit[0]
        if "Damage to" in name:  # faction stats are multipliers ("x0.58 Damage to Grineer")
            lines.append(f"x{abs(value):.2f} {name}")
        else:
            lines.append(f"{fmt_value(value)}{unit} {name}")
    return lines, ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES, help="Lotus's fixtures/riven-cards")
    ap.add_argument("--rivens", type=Path, default=DEFAULT_RIVENS, help="Lotus's src-tauri/data/rivens.json")
    ap.add_argument("--out", type=Path, default=Path("data/regression"))
    ap.add_argument("--force", action="store_true", help="redo screenshots already imported")
    args = ap.parse_args()

    cases = [c for c in json.loads((args.fixtures / "cards.json").read_text(encoding="utf-8")) if c.get("image")]
    rivens = json.loads(args.rivens.read_text(encoding="utf-8"))
    agree, differ, incomplete = [], [], []
    for n, case in enumerate(cases, 1):
        folder = args.out / case["id"]
        if args.force or not (folder / "draft.json").exists():
            shot = Image.open(args.fixtures / case["image"]).convert("RGB")
            rect = CARD_FULL.on(0, 0, shot.width, shot.height)
            folder.mkdir(parents=True, exist_ok=True)
            shot.crop((rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3])).save(folder / "card.png")
            truth, why = truth_lines(case, rivens)
            meta = {
                "capture_id": case["id"], "source": "lotus-regression", "image": case["image"],
                "riven_type": case["type"], "weapon": case.get("weapon"),
                "game_size": [shot.width, shot.height], "card_rect": list(rect),
                "text_box": list(text_box_in_card(shot.width, shot.height)),
                "truth": truth, "truth_note": why or None,
            }
            (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            draft_one(str(folder))
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        draft = json.loads((folder / "draft.json").read_text(encoding="utf-8"))
        if meta["truth"] is None:
            incomplete.append((case["id"], meta["truth_note"]))
        elif same_card(parse_card([l["text"] for l in draft["lines"]]), parse_card(meta["truth"])):
            agree.append(case["id"])
        else:
            differ.append((case["id"], [l["text"] for l in draft["lines"]], meta["truth"]))
        print(f"\r{n}/{len(cases)} imported", end="", flush=True)
    print()

    print(f"{len(cases)} screenshots -> {args.out}")
    print(f"  draft agrees with Lotus's truth: {len(agree)}")
    print(f"  draft differs:                   {len(differ)}")
    for cid, got, want in differ:
        print(f"    {cid}\n      draft {got}\n      truth {want}")
    print(f"  truth incomplete:                {len(incomplete)}")
    for cid, why in incomplete:
        print(f"    {cid}: {why}")
    print(f"\nnext: python tools/review_labels.py {args.out} --labels data/regression_labels.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
