"""Evaluate a trained model or a classical baseline on a split's line crops.

    python eval.py --baseline tesseract --split test
    python eval.py --baseline tesseract --split test --no-preprocess --postprocess none
    python eval.py --baseline tesseract --split test --prep lotus     # Lotus's 4 copies + vote
    python eval.py --baseline tesseract --split test --prep lotus2    # one of those copies
    python eval.py --baseline tesseract --split regression            # Lotus's 70 screenshots
    python eval.py --baseline tesseract --split test --brightness 0.55
    python eval.py --baseline windows --split test --prep lotus       # Windows OCR, as Lotus runs it
    python eval.py --model runs/crnn/best.pt --split test --postprocess all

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

from rivenocr.baselines import dim, tesseract_line, windows_line
from rivenocr.metrics import score
from rivenocr.postprocess import LEVELS, postprocess
from rivenocr.preprocess import N_VARIANTS, line_crops, lotus_variants, vote

DATA = Path("data")
SPLITS = ("train", "val", "test", "regression")
# simple: our own cleanup (brightest channel, 2x, stretched); raw: the crop as captured;
# lotus: Lotus's four cleaned-up copies, read separately and majority-voted; lotusN: copy N only
PREPS = ("simple", "raw", "lotus") + tuple(f"lotus{i}" for i in range(N_VARIANTS))


ENGINES = {"tesseract": tesseract_line, "windows": windows_line}


def _line_job(job: tuple[str, str, bool, float]) -> str:
    engine, path, pre, brightness = job
    rgb = dim(np.array(Image.open(DATA / path).convert("RGB")), brightness)
    return ENGINES[engine](rgb, pre)


def _lotus_job(job: tuple[str, str, list[int], list[list[int]], float]) -> list[list[str]]:
    """One card: Lotus's copies of its text box, every line read from each. [line][copy]."""
    engine, card_path, text_box, boxes, brightness = job
    card = dim(np.array(Image.open(DATA / card_path).convert("RGB")), brightness)
    x, y, w, h = text_box
    crops = line_crops(lotus_variants(card[y:y + h, x:x + w]), text_box, boxes)
    return [[ENGINES[engine](c, use_preprocess=False) for c in copies] for copies in crops]


def card_source(line: dict) -> tuple[str, list[int]]:
    """The line's card.png (relative to data/) and the card's text box."""
    path = line.get("card") or f"raw/{line['capture_id']}/card.png"
    box = line.get("text_box")
    if box is None:
        box = json.loads((DATA / path).with_name("meta.json").read_text(encoding="utf-8"))["text_box"]
    return path, box


def model_reads(ckpt_path: str, lines: list[dict], brightness: float, batch: int = 256) -> list[str]:
    """A train.py checkpoint's greedy reads of the line crops (GPU if there is one)."""
    import torch

    from rivenocr.charset import Charset
    from rivenocr.data import LineDataset, collate
    from rivenocr.models import build

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, charset = ck["config"], Charset(ck["charset"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(cfg, len(charset)).to(device).eval()
    model.load_state_dict(ck["model"])
    m = cfg["model"]
    ds = LineDataset([], charset, m.get("img_height", 32), m.get("max_width", 512))
    out = []
    with torch.no_grad():
        for i in range(0, len(lines), batch):
            items = []
            for k, l in enumerate(lines[i:i + batch]):
                rgb = dim(np.array(Image.open(DATA / l["path"]).convert("RGB")), brightness)
                items.append((ds.image(rgb), l["text"], k))
            x, widths, _, _ = collate(items)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x.to(device))
            lens = model.out_lengths(widths)
            out += [charset.decode_ctc(ids[: lens[k]]) for k, ids in enumerate(logits.argmax(2).cpu())]
    return out


def run_name(args) -> str:
    src = args.baseline or Path(args.model).parent.name
    parts = [src, args.split]
    if args.baseline and args.prep != "simple":
        parts.append(args.prep)
    parts.append(f"post-{args.postprocess}")
    if args.brightness != 1.0:
        parts.append(f"b{round(args.brightness * 100)}")
    return "_".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="checkpoint from train.py")
    src.add_argument("--baseline", choices=sorted(ENGINES), help="classical baseline")
    ap.add_argument("--split", default="test", choices=SPLITS)
    ap.add_argument("--postprocess", default="rules", choices=LEVELS + ("all",),
                    help="ablation: none, snap (stat names), rules (+ riven roll rules); "
                         "all = one run per level from the same reads")
    ap.add_argument("--prep", default="simple", choices=PREPS,
                    help="Tesseract's input: simple (ours), raw, lotus (4 copies + vote), lotusN (copy N)")
    ap.add_argument("--no-preprocess", action="store_true", help="same as --prep raw")
    ap.add_argument("--brightness", type=float, default=1.0, help="dim crops to this level (robustness test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    args = ap.parse_args()

    if args.no_preprocess:
        args.prep = "raw"

    lines = [json.loads(l) for l in (DATA / "lines" / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l["split"] == args.split]
    if not lines:
        print(f"no lines in split '{args.split}': run tools/make_splits.py first")
        return 1

    t0 = time.time()
    if args.model:
        raw = model_reads(args.model, lines, args.brightness)
    elif args.prep.startswith("lotus"):
        cards = collections.defaultdict(list)
        for l in lines:
            cards[card_source(l)[0]].append(l)
        jobs = [(args.baseline, path, card_source(ls[0])[1], [l["box"] for l in ls], args.brightness)
                for path, ls in cards.items()]
        with ProcessPoolExecutor(args.workers) as pool:
            for ls, reads in zip(cards.values(), pool.map(_lotus_job, jobs, chunksize=2)):
                for l, r in zip(ls, reads):
                    l["copies"] = r
        pick = vote if args.prep == "lotus" else (lambda r, i=int(args.prep[5:]): r[i])
        raw = [pick(l["copies"]) for l in lines]
    else:
        jobs = [(args.baseline, l["path"], args.prep != "raw", args.brightness) for l in lines]
        with ProcessPoolExecutor(args.workers) as pool:
            raw = list(pool.map(_line_job, jobs, chunksize=8))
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
    for level in LEVELS if args.postprocess == "all" else (args.postprocess,):
        args.postprocess = level
        write_run(args, lines, by_card, secs)
    return 0


def write_run(args, lines: list[dict], by_card: dict, secs: float) -> None:
    for card in by_card.values():
        for l, p in zip(card, postprocess([x["raw_pred"] for x in card], args.postprocess)):
            l["pred"] = p

    m = score(lines)
    m.update({"name": run_name(args), "split": args.split, "baseline": args.baseline, "model": args.model,
              "preprocess": args.prep, "postprocess": args.postprocess,
              "brightness": args.brightness, "seconds": round(secs, 1),
              "ms_per_line": round(1000 * secs / len(lines), 1)})
    out = args.out / m["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (out / "predictions.jsonl").write_text(
        "".join(json.dumps({k: l[k] for k in ("line_id", "capture_id", "kind", "text", "raw_pred", "pred", "copies")
                            if k in l},
                           ensure_ascii=False) + "\n" for l in lines), encoding="utf-8")

    print(f"{m['name']}: {m['lines']} lines, {m['cards']} cards, {m['ms_per_line']} ms/line")
    print(f"  CER {m['cer']:.4f}  line exact {m['line_exact']:.3f}  stat exact {m['stat_exact']:.3f}  "
          f"title exact {m['title_exact']:.3f}  card exact {m['card_exact']:.3f}")
    print("  by kind: " + "  ".join(f"{k} CER {v['cer']:.3f} ({v['lines']})" for k, v in m["by_kind"].items()))


if __name__ == "__main__":
    sys.exit(main())
