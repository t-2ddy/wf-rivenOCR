"""Trains a text-line recognizer from a config.

    python train.py --config configs/crnn.yaml                 # synthetic pretrain -> real fine-tune
    python train.py --config configs/crnn_real.yaml            # ablation: real lines only
    python train.py --config configs/crnn_synth.yaml           # ablation: synthetic lines only
    python train.py --config configs/crnn.yaml --overfit 50    # sanity check: memorise 50 lines

Each stage in the config trains on its data (``synthetic`` or ``real`` = data/lines train split)
and checks the real validation split after every epoch. Early stopping watches validation CER
(raw model output, no post-processing); each stage keeps its best weights and the next stage
starts from them.

Writes runs/<name>/: config.json, metrics.jsonl (one row per epoch: stage, train loss,
val loss, val CER, val line exact, lr, seconds), best.pt (best val CER over all stages),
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
from torch.utils.data import DataLoader

from rivenocr.charset import Charset
from rivenocr.data import LineDataset, collate, load_records
from rivenocr.metrics import cer
from rivenocr.models import build, n_params
from rivenocr.utils import ROOT, load_config, run_dir, set_seed


def loader(records, charset, cfg, train: bool, workers: int, seed: int, augment: bool = True) -> DataLoader:
    m = cfg["model"]
    ds = LineDataset(records, charset, m.get("img_height", 32), m.get("max_width", 512),
                     cfg.get("augment") if (train and augment) else None, seed)
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=train, num_workers=workers,
                      collate_fn=collate, persistent_workers=workers > 0, pin_memory=True,
                      drop_last=False)


def ctc_loss(model, logits, widths, texts, charset, ctc) -> torch.Tensor:
    log_probs = logits.float().log_softmax(2).transpose(0, 1)  # T x N x C
    in_lens = model.out_lengths(widths).clamp(max=logits.shape[1])
    targets = [torch.tensor(charset.encode(t), dtype=torch.long) for t in texts]
    tgt_lens = torch.tensor([len(t) for t in targets])
    return ctc(log_probs, torch.cat(targets), in_lens, tgt_lens)


@torch.no_grad()
def evaluate(model, dl, charset, ctc, device) -> dict:
    model.eval()
    loss_sum = n = edits = chars = exact = 0
    preds = {}
    for x, widths, texts, idx in dl:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        loss_sum += ctc_loss(model, logits, widths, texts, charset, ctc).item() * len(texts)
        n += len(texts)
        lens = model.out_lengths(widths)
        for k, ids in enumerate(logits.argmax(2).cpu()):
            p = charset.decode_ctc(ids[: lens[k]])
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
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}_s{args.seed}"
        cfg["out"] = f"{cfg['out']}_s{args.seed}"
    if args.overfit:
        cfg["name"] = f"{cfg['name']}_overfit{args.overfit}"
        cfg["out"] = f"{cfg['out']}_overfit{args.overfit}"
        cfg["train"]["stages"] = [{"name": "overfit", "data": "real", "epochs": 2000, "lr": 1e-3}]
        cfg["train"]["early_stop_patience"] = 10 ** 6
    set_seed(cfg["seed"])
    out = run_dir(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    charset = Charset.load(ROOT / cfg["data"]["charset"])
    real_train = load_records(ROOT / cfg["data"]["real"], "train")
    real_val = load_records(ROOT / cfg["data"]["real"], "val")
    if args.overfit:
        real_train = real_train[: args.overfit]
        real_val = real_train
    data = {"real": real_train}
    if any(s["data"] == "synthetic" for s in cfg["train"]["stages"]):
        data["synthetic"] = load_records(ROOT / cfg["data"]["synthetic"])
    val_dl = loader(real_val, charset, cfg, False, min(args.workers, 2), cfg["seed"])

    model = build(cfg, len(charset)).to(device)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    log = open(out / "train.log", "a", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"run {cfg['name']} -> {out}  ({n_params(model) / 1e6:.2f} M params, {device})")
    say(f"data: real train {len(real_train)} lines, val {len(real_val)}"
        + (f", synthetic {len(data['synthetic'])}" if "synthetic" in data else ""))
    metrics_file = open(out / "metrics.jsonl", "w", encoding="utf-8")
    best_cer = math.inf
    tcfg = cfg["train"]
    t_start = time.time()
    for stage in tcfg["stages"]:
        dl = loader(data[stage["data"]], charset, cfg, True, args.workers, cfg["seed"], augment=not args.overfit)
        opt = torch.optim.AdamW(model.parameters(), lr=stage["lr"], weight_decay=tcfg.get("weight_decay", 0))
        total = stage["epochs"] * len(dl)
        warm = min(500, total // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        stage_best, stage_state, bad = math.inf, None, 0
        for epoch in range(1, stage["epochs"] + 1):
            model.train()
            t0, loss_sum, n = time.time(), 0.0, 0
            for x, widths, texts, _ in dl:
                x = x.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(x)
                loss = ctc_loss(model, logits, widths, texts, charset, ctc)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 5.0))
                opt.step()
                sched.step()
                loss_sum += loss.item() * len(texts)
                n += len(texts)
            v = evaluate(model, val_dl, charset, ctc, device)
            row = {"stage": stage["name"], "epoch": epoch, "train_loss": loss_sum / n, "val_loss": v["loss"],
                   "val_cer": v["cer"], "val_line_exact": v["line_exact"], "lr": sched.get_last_lr()[0],
                   "seconds": round(time.time() - t0, 1)}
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
