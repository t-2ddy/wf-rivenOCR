"""Trains a text-line recognizer from a config.

    python train.py --config configs/crnn.yaml                 # synthetic pretrain -> real fine-tune
    python train.py --config configs/crnn_real.yaml            # ablation: real lines only
    python train.py --config configs/crnn_synth.yaml           # ablation: synthetic lines only
    python train.py --config configs/crnn.yaml --overfit 50    # sanity check: memorise 50 lines
    python train.py --config configs/parseq.yaml               # pretrained PARSeq, fine-tuned
    python train.py --config configs/parseq.yaml --zero-shot   # pretrained PARSeq as released, val only
    python train.py --config configs/crnn.yaml --real-lines 500  # data-size ablation: ~500 real lines

Each stage in the config trains on its data (``synthetic``, ``real`` = data/lines train split, or
``mixed`` = batches split between the two by ``synthetic_ratio``, ``steps_per_epoch`` batches per
epoch) and checks the real validation split after every epoch. A config without ``stages`` (PARSeq)
is one ``finetune`` stage built from its ``epochs`` / ``lr`` / ``warmup_steps``. Early stopping watches validation CER
(raw model output, no post-processing); each stage keeps its best weights and the next stage
starts from them.

``--real-lines N`` (data-size ablation) keeps whole real training cards, in an order shuffled by the
seed, up to N lines (``subsample_by_card``: the subsets are nested), and repeats them so an epoch
still holds as many lines as the full set: every size gets the same number of optimiser steps, only
the variety of real lines changes. The run is named ``<name>_n<N>``.

Writes runs/<name>/: config.json, metrics.jsonl (one row per epoch: stage, train loss,
val loss, val CER, val line exact, lr, seconds, lines trained on), best.pt (best val CER over all stages),
last.pt, and train.log.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from rivenocr.charset import Charset
from rivenocr.data import LineDataset, MixedBatches, collate, load_records, repeat_to, subsample_by_card
from rivenocr.metrics import cer
from rivenocr.models import build, input_size, n_params
from rivenocr.utils import ROOT, load_config, run_dir, set_seed


def dataset(records, charset, cfg, augment: bool, seed: int) -> LineDataset:
    height, fixed = input_size(cfg)
    return LineDataset(records, charset, height, cfg["model"].get("max_width", 512),
                       cfg.get("augment") if augment else None, seed, fixed_width=fixed)


def loader(data: dict, kind: str, charset, cfg, train: bool, workers: int, seed: int, augment: bool = True,
           steps: int | None = None) -> DataLoader:
    common = dict(num_workers=workers, collate_fn=collate, persistent_workers=workers > 0, pin_memory=True)
    bs = cfg["train"]["batch_size"]
    if kind == "mixed":  # real + synthetic in every batch
        ds = ConcatDataset([dataset(data["real"], charset, cfg, augment, seed),
                            dataset(data["synthetic"], charset, cfg, augment, seed + 1)])
        sampler = MixedBatches(len(data["real"]), len(data["synthetic"]), bs, cfg["data"]["synthetic_ratio"],
                               steps, seed)
        return DataLoader(ds, batch_sampler=sampler, **common)
    ds = dataset(data[kind], charset, cfg, train and augment, seed)
    return DataLoader(ds, batch_size=bs, shuffle=train, drop_last=False, **common)


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def evaluate(model, dl, device) -> dict:
    model.eval()
    loss_sum = n = edits = chars = exact = 0
    preds = {}
    for x, widths, texts, idx in dl:
        x = x.to(device, non_blocking=True)
        with amp(device):
            loss_sum += model.loss(x, widths, texts).item() * len(texts)
            decoded = model.decode(x, widths)
        n += len(texts)
        for k, p in enumerate(decoded):
            e, c = cer(p, texts[k])
            edits, chars, exact = edits + e, chars + c, exact + (p == texts[k])
            preds[idx[k]] = p
    return {"loss": loss_sum / max(n, 1), "cer": edits / max(chars, 1), "line_exact": exact / max(n, 1), "preds": preds}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config in configs/")
    p.add_argument("--seed", type=int, help="overrides the config's seed")
    p.add_argument("--overfit", type=int, metavar="N",
                   help="sanity check: train and validate on the same N real training lines, no augmentation")
    p.add_argument("--zero-shot", action="store_true",
                   help="no training: score the released pretrained weights on val and save them as best.pt")
    p.add_argument("--real-lines", type=int, metavar="N",
                   help="data-size ablation: train on whole real cards up to N lines (seeded, nested subsets)")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    if "stages" not in tcfg:  # one fine-tuning stage (PARSeq configs)
        tcfg["stages"] = [{"name": "finetune", "data": "mixed" if cfg["data"].get("synthetic_ratio") else "real",
                           "epochs": tcfg["epochs"], "lr": tcfg["lr"], "warmup_steps": tcfg.get("warmup_steps"),
                           "steps_per_epoch": tcfg.get("steps_per_epoch")}]
    if args.zero_shot:
        assert cfg["model"].get("pretrained"), "--zero-shot needs a model with pretrained weights"
        cfg["model"]["zero_shot"] = True
        cfg["name"] = f"{cfg['name']}_zeroshot"
        cfg["out"] = f"{cfg['out']}_zeroshot"
        tcfg["stages"] = []
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}_s{args.seed}"
        cfg["out"] = f"{cfg['out']}_s{args.seed}"
    if args.overfit:
        cfg["name"] = f"{cfg['name']}_overfit{args.overfit}"
        cfg["out"] = f"{cfg['out']}_overfit{args.overfit}"
        tcfg["stages"] = [{"name": "overfit", "data": "real", "epochs": 2000, "lr": tcfg.get("overfit_lr", 1e-3)}]
        tcfg["early_stop_patience"] = 10 ** 6
    real_train = load_records(ROOT / cfg["data"]["real"], "train")
    real_val = load_records(ROOT / cfg["data"]["real"], "val")
    if args.real_lines:
        assert not args.overfit, "--real-lines and --overfit don't mix"
        full = len(real_train)
        real_train = subsample_by_card(real_train, args.real_lines, cfg["seed"])
        cfg["name"] = f"{cfg['name']}_n{args.real_lines}"
        cfg["out"] = f"{cfg['out']}_n{args.real_lines}"
        cfg["data"].update({"real_lines": args.real_lines, "real_lines_used": len(real_train),
                            "real_cards_used": len({r["card_id"] for r in real_train}),
                            "real_lines_full": full, "subsample_seed": cfg["seed"]})
        real_train = repeat_to(real_train, full)
    set_seed(cfg["seed"])
    out = run_dir(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    charset = Charset.load(ROOT / cfg["data"]["charset"])
    if args.overfit:
        real_train = real_train[: args.overfit]
        real_val = real_train
    data = {"real": real_train}
    if any(s["data"] in ("synthetic", "mixed") for s in tcfg["stages"]):
        data["synthetic"] = load_records(ROOT / cfg["data"]["synthetic"])
    val_dl = loader({"val": real_val}, "val", charset, cfg, False, min(args.workers, 2), cfg["seed"])

    model = build(cfg, charset, pretrained=True).to(device)
    log = open(out / "train.log", "a", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"run {cfg['name']} -> {out}  ({n_params(model) / 1e6:.2f} M params, {device})")
    if args.real_lines:
        say(f"data-size ablation: {cfg['data']['real_lines_used']} real lines from {cfg['data']['real_cards_used']} "
            f"cards (of {cfg['data']['real_lines_full']}), repeated to {len(real_train)} per pass")
    say(f"data: real train {len(real_train)} lines, val {len(real_val)}"
        + (f", synthetic {len(data['synthetic'])}" if "synthetic" in data else ""))
    lens = {k: max(len(r["text"]) for r in v) for k, v in [("real train", real_train), ("val", real_val)]
            + ([("synthetic", data["synthetic"])] if "synthetic" in data else [])}
    say("longest label: " + ", ".join(f"{k} {v}" for k, v in lens.items()))
    cap = getattr(model, "max_label_length", None)
    if cap and not args.zero_shot and max(lens.values()) > cap:
        raise SystemExit(f"labels up to {max(lens.values())} characters but the model reads at most {cap}: "
                         "raise model.max_label_length")
    metrics_file = open(out / "metrics.jsonl", "w", encoding="utf-8")
    best_cer = math.inf
    t_start = time.time()
    if args.zero_shot:
        v = evaluate(model, val_dl, device)
        row = {"stage": "zero_shot", "epoch": 0, "train_loss": None, "val_loss": v["loss"], "val_cer": v["cer"],
               "val_line_exact": v["line_exact"], "lr": 0.0, "seconds": round(time.time() - t_start, 1)}
        metrics_file.write(json.dumps(row) + "\n")
        torch.save({"model": model.state_dict(), "config": cfg, "charset": charset.chars, "stage": "zero_shot",
                    "epoch": 0, "val_cer": v["cer"]}, out / "best.pt")
        say(f"[zero_shot] val {v['loss']:.4f}  CER {v['cer']:.4f}  exact {v['line_exact']:.3f} -> {out / 'best.pt'}")
        return
    for stage in tcfg["stages"]:
        dl = loader(data, stage["data"], charset, cfg, True, args.workers, cfg["seed"], augment=not args.overfit,
                    steps=stage.get("steps_per_epoch"))
        opt = torch.optim.AdamW(model.parameters(), lr=stage["lr"], weight_decay=tcfg.get("weight_decay", 0))
        total = stage["epochs"] * len(dl)
        warm = stage.get("warmup_steps") or min(500, total // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        stage_best, stage_state, bad = math.inf, None, 0
        for epoch in range(1, stage["epochs"] + 1):
            model.train()
            t0, loss_sum, n = time.time(), 0.0, 0
            for x, widths, texts, _ in dl:
                x = x.to(device, non_blocking=True)
                with amp(device):
                    loss = model.loss(x, widths, texts)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 5.0))
                opt.step()
                sched.step()
                loss_sum += loss.item() * len(texts)
                n += len(texts)
            v = evaluate(model, val_dl, device)
            row = {"stage": stage["name"], "epoch": epoch, "train_loss": loss_sum / n, "val_loss": v["loss"],
                   "val_cer": v["cer"], "val_line_exact": v["line_exact"], "lr": sched.get_last_lr()[0],
                   "seconds": round(time.time() - t0, 1), "train_lines": n}
            metrics_file.write(json.dumps(row) + "\n")
            metrics_file.flush()
            flag = ""
            if v["cer"] < stage_best:
                stage_best, bad, flag = v["cer"], 0, " *"
                stage_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                if v["cer"] < best_cer:
                    best_cer = v["cer"]
                    torch.save({"model": model.state_dict(), "config": cfg, "charset": charset.chars,
                                "stage": stage["name"], "epoch": epoch, "val_cer": v["cer"]}, out / "best.pt")
            else:
                bad += 1
            say(f"[{stage['name']}] epoch {epoch:3d}  train {row['train_loss']:.4f}  val {v['loss']:.4f}  "
                f"CER {v['cer']:.4f}  exact {v['line_exact']:.3f}  {row['seconds']}s{flag}")
            if bad >= tcfg.get("early_stop_patience", 10 ** 6):
                say(f"[{stage['name']}] early stop: no val CER gain for {bad} epochs (best {stage_best:.4f})")
                break
            if args.overfit and v["cer"] == 0 and v["line_exact"] == 1:
                say(f"[overfit] memorised all {len(real_train)} lines at epoch {epoch}")
                break
        model.load_state_dict(stage_state)  # next stage starts from this stage's best
    torch.save({"model": model.state_dict(), "config": cfg, "charset": charset.chars}, out / "last.pt")
    say(f"done in {(time.time() - t_start) / 60:.1f} min; best val CER {best_cer:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
