"""Evaluate a trained model or a classical baseline on a split's line crops.

    python eval.py --baseline tesseract --split test
    python eval.py --baseline tesseract --split test --no-preprocess --postprocess none
    python eval.py --baseline tesseract --split test --prep lotus     # Lotus's 4 copies + vote
    python eval.py --baseline tesseract --split test --prep lotus2    # one of those copies
    python eval.py --baseline tesseract --split regression            # Lotus's 70 screenshots
    python eval.py --baseline windows --split test --prep lotus       # Windows OCR, as Lotus runs it
    python eval.py --model runs/crnn/best.pt --split test --postprocess all
    python eval.py --model runs/crnn/best.pt --split test --prep lotus  # the model on Lotus's copies + vote
    python eval.py --model runs/crnn/best.pt --split test --scale 0.5   # sensitivity: half resolution
    python eval.py --model runs/crnn/best.pt --split test --fade 0.3    # card 30% faded in
    python eval.py --model runs/crnn/best.pt --split test --noise 20    # Gaussian noise, sigma 20

Every model reads the same ground-truth line crops (data/lines/), so the comparison is about
recognition, not detection. Predictions are regrouped per card for the card-level scores.
Degradations (rivenocr/degrade.py) are seeded per line (per card for Lotus's copies), so every
engine sees identical inputs.

Timing (ms/line) covers reading the crops from disk, preprocessing and recognition. Baselines
run in ``--workers`` CPU processes; models run in batches of 256 on the GPU, model loading
excluded.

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

from rivenocr.baselines import tesseract_line, windows_line
from rivenocr.degrade import degrade, stable_seed
from rivenocr.metrics import score
from rivenocr.postprocess import LEVELS, postprocess
from rivenocr.preprocess import N_VARIANTS, line_crops, lotus_variants, vote

DATA = Path("data")
SPLITS = ("train", "val", "test", "regression")
# simple: our own cleanup (brightest channel, 2x, stretched; Tesseract/Windows only); raw: the crop
# as captured (what the models always read); lotus: Lotus's four cleaned-up copies, read separately
# and majority-voted; lotusN: copy N only
PREPS = ("simple", "raw", "lotus") + tuple(f"lotus{i}" for i in range(N_VARIANTS))
LINE_PAD = (4, 3)  # margin of the dataset's line crops, card pixels (tools/make_splits.py)


ENGINES = {"tesseract": tesseract_line, "windows": windows_line}


def load_line(path: str, line_id: str, deg: dict) -> np.ndarray:
    """A line crop, degraded (identity at the defaults)."""
    return degrade(np.array(Image.open(DATA / path).convert("RGB")), **deg, seed=stable_seed(line_id))


def card_copies(card_path: str, text_box: list[int], boxes: list[list[int]], deg: dict) -> list[list[np.ndarray]]:
    """Lotus's four copies of the card's (degraded) text box, cut into lines: ``[line][copy]``,
    greyscale, dark text on light, 2x."""
    card = np.array(Image.open(DATA / card_path).convert("RGB"))
    x, y, w, h = text_box
    box = degrade(card[y:y + h, x:x + w], **deg, seed=stable_seed(card_path))
    pad = LINE_PAD
    s = deg.get("scale", 1.0)
    if s != 1.0:  # the text box is smaller now: scale the coordinates with it
        text_box = [round(v * s) for v in text_box]
        boxes = [[round(v * s) for v in b] for b in boxes]
        pad = (round(LINE_PAD[0] * s), round(LINE_PAD[1] * s))
    return line_crops(lotus_variants(box), text_box, boxes, pad)


def _line_job(job: tuple[str, str, str, bool, dict]) -> str:
    engine, path, line_id, pre, deg = job
    return ENGINES[engine](load_line(path, line_id, deg), pre)


def _copies_job(job: tuple[str | None, str, list[int], list[list[int]], dict]):
    """One card: every line read from each of Lotus's copies (``[line][copy]`` strings), or, with
    no engine (models), the copies themselves."""
    engine, card_path, text_box, boxes, deg = job
    crops = card_copies(card_path, text_box, boxes, deg)
    if engine is None:
        return crops
    return [[ENGINES[engine](c, use_preprocess=False) for c in copies] for copies in crops]


def card_source(line: dict) -> tuple[str, list[int]]:
    """The line's card.png (relative to data/) and the card's text box."""
    path = line.get("card") or f"raw/{line['capture_id']}/card.png"
    box = line.get("text_box")
    if box is None:
        box = json.loads((DATA / path).with_name("meta.json").read_text(encoding="utf-8"))["text_box"]
    return path, box


def copies_by_card(lines: list[dict], engine: str | None, deg: dict, workers: int) -> None:
    """Sets ``l["_copies"]`` on every line: Lotus's copies (engine None) or one engine's reads of them."""
    cards = collections.defaultdict(list)
    for l in lines:
        cards[card_source(l)[0]].append(l)
    jobs = [(engine, path, card_source(ls[0])[1], [l["box"] for l in ls], deg) for path, ls in cards.items()]
    with ProcessPoolExecutor(workers) as pool:
        for ls, out in zip(cards.values(), pool.map(_copies_job, jobs, chunksize=2)):
            for l, o in zip(ls, out):
                l["_copies"] = o


def grey_to_rgb(g: np.ndarray) -> np.ndarray:
    """One of Lotus's copies (dark text on light) as the models expect it: light text on dark, 3 channels."""
    return np.repeat((255 - g)[..., None], 3, axis=2)


def load_model(ckpt_path: str):
    """(model, line dataset for its input size, device, checkpoint config)."""
    import torch

    from rivenocr.charset import Charset
    from rivenocr.data import LineDataset
    from rivenocr.models import build, input_size

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, charset = ck["config"], Charset(ck["charset"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(cfg, charset).to(device).eval()
    model.load_state_dict(ck["model"])
    height, fixed = input_size(cfg)
    ds = LineDataset([], charset, height, cfg["model"].get("max_width", 512), fixed_width=fixed)
    model_reads(model, ds, device, [np.zeros((40, 400, 3), np.uint8)] * 8)  # warm-up: CUDA init isn't timed
    return model, ds, device, cfg


def model_reads(model, ds, device, images: list[np.ndarray], batch: int = 256) -> list[str]:
    """A model's reads of RGB line images: greedy CTC for the CRNN, autoregressive + one refinement
    pass for PARSeq (each model's ``decode``)."""
    import torch

    from rivenocr.data import collate

    out = []
    with torch.no_grad():
        for i in range(0, len(images), batch):
            x, widths, _, _ = collate([(ds.image(im), "", k) for k, im in enumerate(images[i:i + batch])])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out += model.decode(x.to(device), widths)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out


def run_name(args) -> str:
    src = args.baseline or Path(args.model).parent.name
    parts = [src, args.split]
    if args.prep != ("simple" if args.baseline else "raw"):
        parts.append(args.prep)
    parts.append(f"post-{args.postprocess}")
    if args.brightness != 1.0:
        parts.append(f"b{round(args.brightness * 100)}")
    if args.scale != 1.0:
        parts.append(f"s{round(args.scale * 100)}")
    if args.fade != 1.0:
        parts.append(f"f{round(args.fade * 100)}")
    if args.noise:
        parts.append(f"n{args.noise:g}")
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
    ap.add_argument("--prep", default=None, choices=PREPS,
                    help="input: simple (our cleanup; baselines' default), raw (models' default), "
                         "lotus (4 copies + vote), lotusN (copy N)")
    ap.add_argument("--no-preprocess", action="store_true", help="same as --prep raw")
    ap.add_argument("--brightness", type=float, default=1.0, help="dim crops to this level (uniform; robustness)")
    ap.add_argument("--scale", type=float, default=1.0, help="sensitivity: capture resolution (0.75, 0.5)")
    ap.add_argument("--fade", type=float, default=1.0,
                    help="sensitivity: blend toward the background, 1 = fully faded in")
    ap.add_argument("--noise", type=float, default=0.0, help="sensitivity: Gaussian noise sigma, grey levels")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    args = ap.parse_args()

    if args.no_preprocess:
        args.prep = "raw"
    if args.prep is None:
        args.prep = "simple" if args.baseline else "raw"
    if args.model and args.prep == "simple":
        ap.error("--prep simple is Tesseract/Windows preprocessing; models read raw crops or Lotus's copies")
    deg = {"brightness": args.brightness, "scale": args.scale, "fade": args.fade, "noise": args.noise}

    lines = [json.loads(l) for l in (DATA / "lines" / "lines.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l["split"] == args.split]
    if not lines:
        print(f"no lines in split '{args.split}': run tools/make_splits.py first")
        return 1

    lotus = args.prep.startswith("lotus")
    info: dict = {}
    if args.model:
        model, ds, device, cfg = load_model(args.model)
        info = {"model_seed": cfg.get("seed"), "model_config": str(Path(args.model).parent / "config.json"),
                "train_lines": cfg["data"].get("real_lines_used")}
        t0 = time.time()
        if lotus:
            copies_by_card(lines, None, deg, args.workers)
            which = range(N_VARIANTS) if args.prep == "lotus" else [int(args.prep[5:])]
            flat = [grey_to_rgb(l["_copies"][i]) for l in lines for i in which]
            reads = model_reads(model, ds, device, flat)
            k = len(which)
            for j, l in enumerate(lines):
                l["copies"] = reads[j * k:(j + 1) * k]
            raw = [vote(l["copies"]) if args.prep == "lotus" else l["copies"][0] for l in lines]
        else:
            raw = model_reads(model, ds, device, [load_line(l["path"], l["line_id"], deg) for l in lines])
    elif lotus:
        t0 = time.time()
        copies_by_card(lines, args.baseline, deg, args.workers)
        for l in lines:
            l["copies"] = l.pop("_copies")
        raw = [vote(l["copies"]) if args.prep == "lotus" else l["copies"][int(args.prep[5:])] for l in lines]
    else:
        t0 = time.time()
        jobs = [(args.baseline, l["path"], l["line_id"], args.prep != "raw", deg) for l in lines]
        with ProcessPoolExecutor(args.workers) as pool:
            raw = list(pool.map(_line_job, jobs, chunksize=8))
    secs = time.time() - t0
    for l in lines:
        l.pop("_copies", None)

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
        write_run(args, lines, by_card, secs, info)
    return 0


def write_run(args, lines: list[dict], by_card: dict, secs: float, info: dict) -> None:
    for card in by_card.values():
        for l, p in zip(card, postprocess([x["raw_pred"] for x in card], args.postprocess)):
            l["pred"] = p

    m = score(lines)
    m.update({"name": run_name(args), "split": args.split, "baseline": args.baseline, "model": args.model,
              "preprocess": args.prep, "postprocess": args.postprocess,
              "brightness": args.brightness, "scale": args.scale, "fade": args.fade, "noise": args.noise,
              "noise_seed": "crc32 of the line id (card path for Lotus's copies)" if args.noise else None,
              "seconds": round(secs, 1), "ms_per_line": round(1000 * secs / len(lines), 1),
              "workers": None if args.model else args.workers, **info,
              "command": "python eval.py " + " ".join(sys.argv[1:])})
    out = args.out / m["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (out / "predictions.jsonl").write_text(
        "".join(json.dumps({k: l[k] for k in ("line_id", "capture_id", "card_id", "kind", "text", "raw_pred",
                                              "pred", "copies")
                            if k in l},
                           ensure_ascii=False) + "\n" for l in lines), encoding="utf-8")

    print(f"{m['name']}: {m['lines']} lines, {m['cards']} cards, {m['ms_per_line']} ms/line")
    print(f"  CER {m['cer']:.4f}  line exact {m['line_exact']:.3f}  stat exact {m['stat_exact']:.3f}  "
          f"title exact {m['title_exact']:.3f}  card exact {m['card_exact']:.3f}")
    print("  by kind: " + "  ".join(f"{k} CER {v['cer']:.3f} ({v['lines']})" for k, v in m["by_kind"].items()))


if __name__ == "__main__":
    sys.exit(main())
