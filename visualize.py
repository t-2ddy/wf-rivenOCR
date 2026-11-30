"""Builds the report's figures and tables from finished runs.

    python visualize.py --runs runs/ --out figures/

Produces (so far):
    curves_<run>.png         training / validation loss and validation CER per epoch, with
                             stage boundaries (synthetic pretrain -> real fine-tune)
    curves_compare.png       validation CER of every run on one plot (the data ablation); runs with
                             one row (zero-shot PARSeq) are drawn as dashed reference lines
    results_<split>.csv/.md  every evaluated setting on a split (runs/eval/*/metrics.json)

Every number comes from a run folder; nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def training_runs(runs: Path) -> dict[str, list[dict]]:
    out = {}
    for f in sorted(runs.glob("*/metrics.jsonl")):
        rows = read_jsonl(f)
        if rows and "overfit" not in f.parent.name:
            out[f.parent.name] = rows
    return out


def plot_curves(name: str, rows: list[dict], out: Path) -> None:
    x = list(range(1, len(rows) + 1))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    a.plot(x, [r["train_loss"] for r in rows], label="train loss")
    a.plot(x, [r["val_loss"] for r in rows], label="val loss")
    a.set_yscale("log")
    a.set_xlabel("epoch (all stages)")
    a.set_ylabel("loss (CRNN: CTC, PARSeq: PLM CE)")
    b.plot(x, [100 * r["val_cer"] for r in rows], color="C2", label="val CER")
    b.set_xlabel("epoch (all stages)")
    b.set_ylabel("val CER (%)")
    b.set_yscale("log")
    for ax in (a, b):
        for i in range(1, len(rows)):  # stage boundaries
            if rows[i]["stage"] != rows[i - 1]["stage"]:
                ax.axvline(i + 0.5, color="grey", ls="--", lw=0.8)
                ax.text(i + 1, ax.get_ylim()[1], rows[i]["stage"], va="top", fontsize=8, color="grey")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(name)
    fig.savefig(out / f"curves_{name}.png", dpi=150)
    plt.close(fig)


def plot_compare(runs: dict[str, list[dict]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
    for name, rows in runs.items():
        if len(rows) == 1:  # no training (zero-shot): a reference level
            ax.axhline(100 * rows[0]["val_cer"], ls="--", lw=1, color="grey", label=name)
        else:
            ax.plot(range(1, len(rows) + 1), [100 * r["val_cer"] for r in rows], label=name)
    ax.set_xlabel("epoch (all stages)")
    ax.set_ylabel("val CER (%)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(out / "curves_compare.png", dpi=150)
    plt.close(fig)


COLS = [("cer", "CER %", 100), ("line_exact", "line exact %", 100), ("stat_exact", "stat exact %", 100),
        ("title_exact", "title exact %", 100), ("card_exact", "card exact %", 100), ("ms_per_line", "ms/line", 1)]


def results_tables(runs: Path, out: Path) -> None:
    by_split: dict[str, list[dict]] = {}
    for f in sorted((runs / "eval").glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        by_split.setdefault(m["split"], []).append(m)
    for split, ms in by_split.items():
        ms.sort(key=lambda m: (m.get("baseline") or "~" + (m.get("model") or ""), str(m.get("preprocess")),
                               m["postprocess"], m.get("brightness", 1)))
        head = ["run", "input", "post", "brightness"] + [c[1] for c in COLS]
        rows = []
        for m in ms:
            src = m.get("baseline") or Path(m.get("model") or m["name"]).parent.name
            prep = m["preprocess"] if m.get("baseline") else "-"
            rows.append([src, str(prep), m["postprocess"], f"{m.get('brightness', 1):g}"]
                        + [f"{m[k] * s:.2f}" if s == 100 else f"{m[k]:.1f}" for k, _, s in COLS])
        (out / f"results_{split}.csv").write_text("\n".join(",".join(r) for r in [head] + rows) + "\n", encoding="utf-8")
        md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
        (out / f"results_{split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = training_runs(args.runs)
    for name, rows in runs.items():
        if len(rows) > 1:
            plot_curves(name, rows, args.out)
    if runs:
        plot_compare(runs, args.out)
    results_tables(args.runs, args.out)
    print(f"{len(runs)} training runs, results tables -> {args.out}")


if __name__ == "__main__":
    main()
