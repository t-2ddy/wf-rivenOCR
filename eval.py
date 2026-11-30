"""Evaluate a trained model or a classical baseline on a split's line crops.

    python eval.py --baseline tesseract --split test
    python eval.py --baseline tesseract --split test --no-preprocess --postprocess none
    python eval.py --baseline tesseract --split test --brightness 0.55
    python eval.py --model runs/crnn/best.pt --split test

Every model reads the same ground-truth line crops (data/lines/), so the comparison is about
recognition, not detection. Predictions are regrouped per card for the card-level scores.

Writes runs/eval/<name>/metrics.json and predictions.jsonl, and prints a summary.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from rivenocr.baselines import dim, tesseract_line
from rivenocr.metrics import score
from rivenocr.postprocess import LEVELS, postprocess

DATA = Path("data")


def _tesseract_job(job: tuple[str, bool, float]) -> str:
    path, pre, brightness = job
    rgb = dim(np.array(Image.open(DATA / path).convert("RGB")), brightness)
    return tesseract_line(rgb, pre)


def run_name(args) -> str:
    src = args.baseline or Path(args.model).parent.name
    parts = [src, args.split]
    if args.baseline == "tesseract" and args.no_preprocess:
        parts.append("raw")
    parts.append(f"post-{args.postprocess}")
    if args.brightness != 1.0:
        parts.append(f"b{round(args.brightness * 100)}")
    return "_".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="checkpoint from train.py")
    src.add_argument("--baseline", choices=["tesseract"], help="classical baseline")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--postprocess", default="rules", choices=LEVELS,
                    help="ablation: none, snap (stat names), rules (+ riven roll rules)")
    ap.add_argument("--no-preprocess", action="store_true", help="Tesseract on the raw crop")
    ap.add_argument("--brightness", type=float, default=1.0, help="dim crops to this level (robustness test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    args = ap.parse_args()

    if args.model:
        raise NotImplementedError("model evaluation arrives with train.py (stage 3)")

    lines = [json.loads(l) for l in (DATA / "lines" / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l["split"] == args.split]
    if not lines:
        print(f"no lines in split '{args.split}': run tools/make_splits.py first")
        return 1

    t0 = time.time()
    jobs = [(l["path"], not args.no_preprocess, args.brightness) for l in lines]
    with ProcessPoolExecutor(args.workers) as pool:
        raw = list(pool.map(_tesseract_job, jobs, chunksize=8))
    secs = time.time() - t0

    # post-process per card, in line order
    for l, r in zip(lines, raw):
        l["raw_pred"] = r
        l["n"] = int(l["line_id"].rsplit("_", 1)[1])
    by_card = collections.defaultdict(list)
    for l in lines:
        by_card[l["capture_id"]].append(l)
    for card in by_card.values():
        card.sort(key=lambda x: x["n"])
        for l, p in zip(card, postprocess([x["raw_pred"] for x in card], args.postprocess)):
            l["pred"] = p

    m = score(lines)
    m.update({"name": run_name(args), "split": args.split, "baseline": args.baseline,
              "preprocess": not args.no_preprocess, "postprocess": args.postprocess,
              "brightness": args.brightness, "seconds": round(secs, 1),
              "ms_per_line": round(1000 * secs / len(lines), 1)})
    out = args.out / m["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (out / "predictions.jsonl").write_text(
        "".join(json.dumps({k: l[k] for k in ("line_id", "capture_id", "kind", "text", "raw_pred", "pred")},
                           ensure_ascii=False) + "\n" for l in lines), encoding="utf-8")

    print(f"{m['name']}: {m['lines']} lines, {m['cards']} cards, {m['ms_per_line']} ms/line")
    print(f"  CER {m['cer']:.4f}  line exact {m['line_exact']:.3f}  stat exact {m['stat_exact']:.3f}  "
          f"title exact {m['title_exact']:.3f}  card exact {m['card_exact']:.3f}")
    print("  by kind: " + "  ".join(f"{k} CER {v['cer']:.3f} ({v['lines']})" for k, v in m["by_kind"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
