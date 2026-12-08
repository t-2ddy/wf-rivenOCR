"""Builds every figure and table in the report from finished runs, in one command:

    python visualize.py --runs runs/ --out figures/

Every number comes from a run folder (runs/<model>/ for training, runs/eval/<name>/metrics.json
and predictions.jsonl for scores); nothing is typed in by hand. Settings shown as a system's "best"
(input and post-processing level) are chosen on **val** only: highest whole-card accuracy, then
lowest CER, then the simpler setting. Tables come as .md (reading), .csv and .tex (booktabs
tabular, for \\input in the report).

Figures
    curves_<run>.png              loss and val CER per epoch, stage boundaries marked
    curves_compare.png            val CER against training lines seen, the main runs
    sensitivity_<split>.png       card accuracy and CER against resolution, fade-in (+ noise), noise
    datasize.png                  CER and card accuracy against real training lines (CRNN, PARSeq)
    cards_correct_<split>.png     which system reads which card right (whole card), all cards
    card_examples_<split>.png     the cards the systems disagree on most, with every wrong line
    failures_<split>.png          failure cases with their cause (report/failure_causes.yaml)
    failure_cards.png             the same cases as cards: the real card beside the card as the system read it

Tables
    table_main_<split>            every system at its val-chosen setting
    table_postprocess_<split>     ablation: none / snap / rules
    table_prep_<split>            ablation: raw, our cleanup, each of Lotus's copies, 4 copies + vote
    table_sensitivity_<split>     the sensitivity sweeps as numbers
    table_datasize                data-size ablation (pooled over seeds)
    table_seeds                   the main trained models over seeds
    table_per_stat_<split>        exact match per stat name; rare stats (< 5 training cards) apart
    sensitivity_probe_val.md      the val probe the fade/noise levels were chosen from
    failures_<split>.md           every line a main system gets wrong (after post-processing)
    results_<split>.csv/.md       every evaluated setting, unfiltered
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 200, "savefig.bbox": "tight"})

DATA = Path("data")
CLEAN = (1.0, 1.0, 1.0, 0.0)  # brightness, scale, fade, noise: no degradation
RARE = 5  # a stat seen on fewer training cards than this is "rare"
LEVELS = ("none", "snap", "rules")

LABEL = {
    "tesseract": "Tesseract 5",
    "windows": "Windows OCR",
    "crnn_synth": "CRNN, synthetic only",
    "crnn_real": "CRNN, real only",
    "crnn": "CRNN, synthetic → real",
    "parseq_zeroshot": "PARSeq, zero-shot",
    "parseq": "PARSeq, fine-tuned",
    "lotus_app": "Lotus app (Windows OCR, full pipeline)",
}
MAIN = ["tesseract", "windows", "crnn_synth", "crnn_real", "crnn", "parseq_zeroshot", "parseq"]
TRAINED = ["crnn", "crnn_real", "crnn_synth", "parseq", "parseq_zeroshot"]
COLOR = {"tesseract": "#1f77b4", "windows": "#9467bd", "crnn_synth": "#bcbd22", "crnn_real": "#ff7f0e",
         "crnn": "#d62728", "parseq_zeroshot": "#7f7f7f", "parseq": "#2ca02c"}
PREP_LABEL = {"raw": "raw crop", "simple": "our cleanup", "lotus": "4 copies + vote", "lotus0": "copy 0 (own-95)",
              "lotus1": "copy 1 (own-98)", "lotus2": "copy 2 (fixed)", "lotus3": "copy 3 (inverted)"}
PREPS = ["raw", "simple", "lotus0", "lotus1", "lotus2", "lotus3", "lotus"]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(x, digits=1) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}"


# -- tables ------------------------------------------------------------------------------------
def _tex_escape(s: str) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("→", r"$\rightarrow$"), ("±", r"$\pm$"), ("σ", r"$\sigma$"), ("–", "--"), ("≥", r"$\geq$"),
                 ("<", r"$<$")]:
        s = s.replace(a, b)
    return s


def write_table(out: Path, name: str, head: list[str], rows: list[list], note: str = "") -> None:
    """name.md (with the note under it), name.csv and name.tex (booktabs tabular; rows that are a
    single string become a \\midrule section label)."""
    rows = [r if isinstance(r, str) else [str(c) for c in r] for r in rows]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        md.append(f"| **{r}** |" + " |" * (len(head) - 1) if isinstance(r, str) else "| " + " | ".join(r) + " |")
    (out / f"{name}.md").write_text("\n".join(md) + ("\n\n" + note if note else "") + "\n", encoding="utf-8")
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in rows:
            w.writerow([r] if isinstance(r, str) else r)
    tex = [r"\begin{tabular}{l" + "r" * (len(head) - 1) + "}", r"\toprule",
           " & ".join(_tex_escape(h) for h in head) + r" \\", r"\midrule"]
    for r in rows:
        if isinstance(r, str):
            tex += [r"\midrule", rf"\multicolumn{{{len(head)}}}{{l}}{{\emph{{{_tex_escape(r)}}}}} \\"]
        else:
            tex.append(" & ".join(_tex_escape(c) for c in r) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


# -- loading runs ------------------------------------------------------------------------------
class Evals:
    """Every runs/eval/*/metrics.json, indexed by (source, split, input, post-processing, degradation)."""

    def __init__(self, runs: Path):
        self.ms = []
        for f in sorted((runs / "eval").glob("*/metrics.json")):
            m = json.loads(f.read_text(encoding="utf-8"))
            m["src"] = m.get("baseline") or Path(m.get("model") or m["name"]).parent.name
            for k, v in (("brightness", 1.0), ("scale", 1.0), ("fade", 1.0), ("noise", 0.0)):
                m[k] = float(m.get(k, v) if m.get(k) is not None else v)
            if not m.get("baseline") and m["preprocess"] == "simple":  # model runs before 'raw' was the name
                m["preprocess"] = "raw"
            m["cond"] = (m["brightness"], m["scale"], m["fade"], m["noise"])
            m["dir"] = f.parent
            self.ms.append(m)
        self.idx = {(m["src"], m["split"], m["preprocess"], m["postprocess"], m["cond"]): m for m in self.ms}

    def get(self, src, split, prep, post, cond=CLEAN):
        return self.idx.get((src, split, prep, post, cond))

    def choice(self, src: str, preps: list[str] | None = None) -> tuple[str, str] | None:
        """The (input, post-processing level) val picks for a system."""
        c = [m for m in self.ms if m["src"] == src and m["split"] == "val" and m["cond"] == CLEAN
             and (preps is None or m["preprocess"] in preps)]
        if not c:
            return None
        best = max(c, key=lambda m: (round(m["card_exact"], 9), -round(m["cer"], 9), -LEVELS.index(m["postprocess"]),
                                     m["preprocess"] in ("raw", "simple")))
        return best["preprocess"], best["postprocess"]

    def splits(self) -> list[str]:
        return sorted({m["split"] for m in self.ms}, key=["val", "test", "regression", "train"].index)


def line_index() -> dict[str, dict]:
    """line_id -> its record in data/lines/lines.jsonl (crop path, card, text box), if the data is here."""
    f = DATA / "lines" / "lines.jsonl"
    return {r["line_id"]: r for r in read_jsonl(f)} if f.exists() else {}


def predictions(m: dict) -> list[dict]:
    rows = read_jsonl(m["dir"] / "predictions.jsonl")
    for r in rows:
        r["n"] = int(r["line_id"].rsplit("_", 1)[1])
    return rows


def card_correct(rows: list[dict]) -> dict[str, bool]:
    """capture_id -> whole card right (title and every stat), as rivenocr.metrics.score counts it."""
    from rivenocr.metrics import score

    cards = collections.defaultdict(list)
    for r in rows:
        cards[r["capture_id"]].append(r)
    return {cid: score(ls)["card_exact"] == 1.0 for cid, ls in cards.items()}


def lotus_app_misses(runs: Path) -> list[str] | None:
    """Capture ids Lotus's full Windows OCR pipeline got wrong (its regression test log), or None."""
    f = runs / "eval" / "windows-ocr_lotus-pipeline" / "course_cards.log"
    if not f.exists():
        return None
    return sorted(set(re.findall(r"MISS (\S+?):", f.read_text(encoding="utf-8", errors="replace"))))


# -- training curves ---------------------------------------------------------------------------
def training_runs(runs: Path) -> dict[str, list[dict]]:
    out = {}
    for f in sorted(runs.glob("*/metrics.jsonl")):
        rows = read_jsonl(f)
        if rows and "overfit" not in f.parent.name:
            out[f.parent.name] = rows
    return out


def lines_per_epoch(run: Path, rows: list[dict]) -> list[int]:
    """Training lines behind each epoch row: logged since Stage 5, else from the config and train.log."""
    if all("train_lines" in r for r in rows):
        return [r["train_lines"] for r in rows]
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    found = re.findall(r"data: real train (\d+) lines, val \d+(?:, synthetic (\d+))?",
                       (run / "train.log").read_text(encoding="utf-8"))
    real, synth = int(found[-1][0]), int(found[-1][1] or 0)
    stages = {s["name"]: s for s in cfg["train"].get("stages", [])}
    out = []
    for r in rows:
        s = stages.get(r["stage"], {"data": "none"})
        out.append(synth if s["data"] == "synthetic" else real if s["data"] == "real" else
                   s["steps_per_epoch"] * cfg["train"]["batch_size"] if s["data"] == "mixed" else 0)
    return out


def log_axis(ax, axis="y") -> None:
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def plot_curves(name: str, rows: list[dict], out: Path) -> None:
    x = list(range(1, len(rows) + 1))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.6), constrained_layout=True)
    loss = "CTC loss" if name.startswith("crnn") else "PLM cross-entropy"
    a.plot(x, [r["train_loss"] for r in rows], label="train")
    a.plot(x, [r["val_loss"] for r in rows], label="val")
    a.set_ylabel(loss)
    b.plot(x, [100 * r["val_cer"] for r in rows], color="C2", label="val CER")
    b.set_ylabel("val CER (%)")
    best = int(np.argmin([r["val_cer"] for r in rows]))
    b.plot(best + 1, 100 * rows[best]["val_cer"], "o", color="C2", ms=4, label="best (kept)")
    for ax in (a, b):
        log_axis(ax)
        ax.set_xlabel("epoch")
        for i in range(1, len(rows)):  # stage boundaries
            if rows[i]["stage"] != rows[i - 1]["stage"]:
                ax.axvline(i + 0.5, color="grey", ls="--", lw=0.8)
                ax.annotate(rows[i]["stage"].replace("_", " "), (i + 1, 1), xycoords=("data", "axes fraction"),
                            va="top", fontsize=7, color="grey")
        ax.grid(alpha=0.3, which="both")
        ax.legend(loc="lower left", fontsize=7)
    fig.suptitle(LABEL.get(name, name.replace("_", " ")), fontsize=9)
    fig.savefig(out / f"curves_{name}.png")
    plt.close(fig)


def plot_compare(runs_dir: Path, runs: dict[str, list[dict]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 2.9), constrained_layout=True)
    for name in TRAINED:
        rows = runs.get(name)
        if not rows:
            continue
        if len(rows) == 1:  # no training (zero-shot): a reference level
            ax.axhline(100 * rows[0]["val_cer"], ls="--", lw=1, color=COLOR[name], label=LABEL[name])
            continue
        seen = np.cumsum(lines_per_epoch(runs_dir / name, rows)) / 1000
        ax.plot(seen, [100 * r["val_cer"] for r in rows], color=COLOR[name], label=LABEL[name], lw=1.3)
    log_axis(ax)
    log_axis(ax, "x")
    ax.set_xlabel("training lines seen (thousands)")
    ax.set_ylabel("val CER (%)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.savefig(out / "curves_compare.png")
    plt.close(fig)


# -- result tables -----------------------------------------------------------------------------
DUMP_COLS = [("cer", "CER %", 100), ("line_exact", "line exact %", 100), ("stat_exact", "stat exact %", 100),
             ("title_exact", "title exact %", 100), ("card_exact", "card exact %", 100), ("ms_per_line", "ms/line", 1)]


def results_dump(ev: Evals, out: Path) -> None:
    """Every evaluated setting per split, unfiltered."""
    for split in ev.splits():
        ms = sorted((m for m in ev.ms if m["split"] == split),
                    key=lambda m: (m.get("baseline") or "~" + m["src"], m["preprocess"], m["postprocess"], m["cond"]))
        head = ["run", "input", "post", "scale", "fade", "noise"] + [c[1] for c in DUMP_COLS]
        rows = [[m["src"], m["preprocess"], m["postprocess"], f"{m['scale']:g}", f"{m['fade']:g}", f"{m['noise']:g}"]
                + [f"{m[k] * s:.2f}" if s == 100 else f"{m[k]:.1f}" for k, _, s in DUMP_COLS] for m in ms]
        (out / f"results_{split}.csv").write_text("\n".join(",".join(r) for r in [head] + rows) + "\n",
                                                  encoding="utf-8")
        md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
        (out / f"results_{split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main_tables(ev: Evals, runs: Path, out: Path) -> None:
    misses = lotus_app_misses(runs)
    for split in ("test", "regression", "val"):
        head = ["System", "Input", "Post", "CER raw %", "CER %", "Line %", "Stat %", "Title %", "Card raw %",
                "Card %", "ms/line"]
        rows = []
        for src in MAIN:
            ch = ev.choice(src)
            if not ch:
                continue
            prep, post = ch
            m, r = ev.get(src, split, prep, post), ev.get(src, split, prep, "none")
            if not m or not r:
                continue
            rows.append([LABEL[src], PREP_LABEL[prep], post, pct(r["cer"], 2), pct(m["cer"], 2), pct(m["line_exact"]),
                         pct(m["stat_exact"]), pct(m["title_exact"]), pct(r["card_exact"]), pct(m["card_exact"]),
                         f"{m['ms_per_line']:.1f}"])
        if not rows:
            continue
        note = ("Input and post-processing level chosen on val (card accuracy, then CER). 'raw' columns: the same "
                "input with no post-processing. Baselines: wall time over 8 CPU processes; models: GPU, batches of "
                "256, model loading excluded; both include reading the crops.")
        if split == "test" and misses is not None:
            m = ev.get("crnn", "test", "raw", "none")
            if m:
                test_ids = {p["capture_id"] for p in predictions(m)}
                ok = len(test_ids) - len(set(misses) & test_ids)
                rows.append([LABEL["lotus_app"], "4 copies + vote", "Lotus", "–", "–", "–", "–", "–", "–",
                             pct(ok / len(test_ids)), "–"])
                note += (f" Lotus app: its own line finding and roll-range checks on the same test cards "
                         f"({ok}/{len(test_ids)}), scored by Lotus's regression test, not line by line.")
        if split == "regression":
            note += " Regression: 70 screenshots of 44 cards; card scores count screenshots."
        write_table(out, f"table_main_{split}", head, rows, note)


def postprocess_tables(ev: Evals, out: Path) -> None:
    for split in ("test", "regression", "val"):
        head = ["System", "Input"] + [f"CER % {l}" for l in LEVELS] + [f"Card % {l}" for l in LEVELS]
        rows = []
        for src in MAIN:
            ch = ev.choice(src)
            if not ch:
                continue
            ms = [ev.get(src, split, ch[0], l) for l in LEVELS]
            if all(ms):
                rows.append([LABEL[src], PREP_LABEL[ch[0]]] + [pct(m["cer"], 2) for m in ms]
                            + [pct(m["card_exact"]) for m in ms])
        if rows:
            write_table(out, f"table_postprocess_{split}", head, rows,
                        "none: raw output; snap: stat names snapped to the 54 known names, units completed; "
                        "rules: + wrapped lines joined and the riven roll rules. Input as chosen on val.")


def prep_tables(ev: Evals, out: Path) -> None:
    for split in ("test", "regression", "val"):
        head = ["System"] + [PREP_LABEL[p] for p in PREPS]
        rows = []
        for src in ("tesseract", "windows", "crnn", "parseq"):
            ch = ev.choice(src)
            if not ch:
                continue
            post = ch[1]
            cells = []
            for p in PREPS:
                m = ev.get(src, split, p, post)
                star = "*" if p == ch[0] else ""
                cells.append(f"{pct(m['card_exact'])} ({pct(m['cer'], 2)}){star}" if m else "–")
            if any(c != "–" for c in cells):
                rows.append([f"{LABEL[src]} ({post})"] + cells)
        if rows:
            write_table(out, f"table_prep_{split}", head, rows,
                        "Card accuracy % (CER %) at each system's val-chosen post-processing level; * = the input "
                        "val chooses. Our cleanup is Tesseract/Windows preprocessing (models read raw crops). "
                        "Lotus's copies are greyscale, contrast-stretched, 2x; models read them inverted back to "
                        "light-on-dark. Vote: majority over the four copies' reads, per line.")


# -- sensitivity -------------------------------------------------------------------------------
SWEEPS = [
    ("resolution", "resolution (% of 1440p)", [(100, (1.0, 1.0, 1.0, 0.0)), (75, (1.0, 0.75, 1.0, 0.0)),
                                                        (50, (1.0, 0.5, 1.0, 0.0))]),
    ("fade", "fraction faded in (+ noise σ 10)",
     [(f, (1.0, 1.0, f, 10.0)) for f in (1.0, 0.5, 0.3, 0.2, 0.1)]),
    ("noise", "noise σ (grey levels)", [(n, (1.0, 1.0, 1.0, float(n))) for n in (0, 10, 20, 40, 60)]),
]


def sensitivity_engines(ev: Evals) -> list[tuple[str, str, str, str, dict]]:
    """(source, input, post, label, line style): each system at its val choice, plus the baselines on
    raw crops / our cleanup and on Lotus's four copies + vote."""
    out = []
    for src in MAIN:
        ch = ev.choice(src)
        if not ch:
            continue
        prep, post = ch
        out.append((src, prep, post, LABEL[src] + (f", {PREP_LABEL[prep]}" if src in ("tesseract", "windows") else ""),
                    {"color": COLOR[src], "ls": "-", "marker": "o"}))
        if src in ("tesseract", "windows"):
            for p, ls, mk in (("raw" if src == "tesseract" else "simple", ":", "s"), ("lotus", "--", "^")):
                if p != prep:
                    out.append((src, p, post, f"{LABEL[src]}, {PREP_LABEL[p]}", {"color": COLOR[src], "ls": ls,
                                                                                    "marker": mk}))
    return out


def sensitivity(ev: Evals, out: Path, split: str = "test") -> None:
    engines = sensitivity_engines(ev)
    if not any(ev.get(s, split, p, post, (1.0, 0.5, 1.0, 0.0)) for s, p, post, _, _ in engines):
        return
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), constrained_layout=True, sharey="row")
    head, rows_card, rows_cer = ["System"], [], []
    for key, title, pts in SWEEPS:
        short = {"resolution": "res. %", "fade": "fade (σ 10)", "noise": "noise σ"}[key]
        head += [f"{short} {x:g}" for x, _ in pts]
    for src, prep, post, label, style in engines:
        rc, rr = [label], [label]
        for j, (_, title, pts) in enumerate(SWEEPS):
            xs, card, cer = [], [], []
            for x, cond in pts:
                m = ev.get(src, split, prep, post, cond)
                rc.append(pct(m["card_exact"]) if m else "–")
                rr.append(pct(m["cer"], 2) if m else "–")
                if m:
                    xs.append(x)
                    card.append(100 * m["card_exact"])
                    cer.append(max(100 * m["cer"], 0.01))
            axes[0, j].plot(xs, card, label=label, ms=3, lw=1.1, **style)
            axes[1, j].plot(xs, cer, ms=3, lw=1.1, **style)
        rows_card.append(rc)
        rows_cer.append(rr)
    for j, (key, title, pts) in enumerate(SWEEPS):
        for i in (0, 1):
            ax = axes[i, j]
            ax.grid(alpha=0.3, which="both")
            ax.set_xticks([x for x, _ in pts])
            if key != "noise":
                ax.invert_xaxis()
        log_axis(axes[1, j])
        axes[1, j].set_xlabel(title)
    axes[0, 0].set_ylabel(f"card accuracy (%), {split}")
    axes[1, 0].set_ylabel(f"CER (%), {split}; 0 drawn at 0.01")
    axes[1, 1].set_xscale("linear")
    axes[1, 1].set_xticks([1.0, 0.5, 0.3, 0.2, 0.1])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=7, frameon=False)
    fig.savefig(out / f"sensitivity_{split}.png")
    plt.close(fig)
    write_table(out, f"table_sensitivity_{split}", head, ["card accuracy %"] + rows_card + ["CER %"] + rows_cer,
                "Each system at its val-chosen post-processing level. Resolution: crops shrunk (area) and read "
                "small. Fade: blended toward the crop's median colour, with Gaussian noise σ = 10. Noise seeded per "
                "line, identical for every system. Levels chosen on val (sensitivity_probe_val.md).")


def probe_table(runs: Path, out: Path) -> None:
    """The val probe that fixed the fade and noise levels (runs/eval_probe/)."""
    files = sorted((runs / "eval_probe").glob("*/metrics.json"))
    if not files:
        return
    cells = collections.defaultdict(dict)
    conds = set()
    for f in files:
        m = json.loads(f.read_text(encoding="utf-8"))
        if m["postprocess"] != "rules":
            continue
        src = m.get("baseline") or Path(m["model"]).parent.name
        name = LABEL.get(src, src) + (f", {PREP_LABEL[m['preprocess']]}" if m.get("baseline") else "")
        c = (m.get("fade", 1.0), m.get("noise", 0.0))
        conds.add(c)
        cells[name][c] = f"{pct(m['card_exact'])} ({pct(m['cer'], 2)})"
    conds = sorted(conds, key=lambda c: (c[1] == 0 and c[0] == 1, c[1], -c[0]))
    head = ["System (val, rules)"] + [f"fade {f:g} noise {n:g}" for f, n in conds]
    rows = [[k] + [v.get(c, "–") for c in conds] for k, v in sorted(cells.items())]
    write_table(out, "sensitivity_probe_val", head, rows,
                "Card accuracy % (CER %) on val. Fade alone barely changes anything (every engine stretches "
                "contrast), so the fade sweep adds noise σ = 10; levels 0.5-0.1 and σ 10-60 span 'no effect' "
                "to 'most engines fail'.")


# -- data size ---------------------------------------------------------------------------------
def real_lines_used(run: Path) -> tuple[int, int | None]:
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    d = cfg["data"]
    if "real_lines_used" in d:
        return d["real_lines_used"], d.get("real_cards_used")
    stages = cfg["train"].get("stages", [])
    if stages and all(s["data"] == "synthetic" for s in stages):
        return 0, 0
    found = re.findall(r"data: real train (\d+) lines", (run / "train.log").read_text(encoding="utf-8"))
    return int(found[-1]), None


def run_family(runs: Path, base: str) -> dict[str, dict[int, str]]:
    """Runs of one config across seeds and data sizes: {size: {seed: run name}}, size "all" or "n<N>"."""
    out: dict[str, dict[int, str]] = collections.defaultdict(dict)
    pat = re.compile(rf"{re.escape(base)}(?:_s(\d+))?(?:_n(\d+))?")
    for p in runs.iterdir():
        m = pat.fullmatch(p.name)
        if m and p.is_dir() and (p / "best.pt").exists():
            out[f"n{m[2]}" if m[2] else "all"][int(m[1] or 0)] = p.name
    return out


def mean_sd(xs: list[float], digits: int) -> str:
    xs = [100 * x for x in xs]
    if len(xs) == 1:
        return f"{xs[0]:.{digits}f}"
    return f"{np.mean(xs):.{digits}f} ± {np.std(xs, ddof=1):.{digits}f}"


def datasize(ev: Evals, runs: Path, out: Path, lines: dict) -> None:
    """Data-size ablation, pooled over seeds (mean, min-max bars)."""
    full_cards = len({r["card_id"] for r in lines.values() if r["split"] == "train"}) or None
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.7), constrained_layout=True)
    head = ["Model", "Real lines", "Real cards", "Seeds", "val CER raw %", "val card %", "test CER raw %", "test card %"]
    rows = []
    for base in ("crnn", "parseq"):
        post = (ev.choice(base) or ("raw", "rules"))[1]
        fams = run_family(runs, base)
        if base == "crnn":
            fams["zero"] = run_family(runs, "crnn_synth").get("all", {})
        pts = []
        for size, seeds in fams.items():
            got = []
            for seed, name in sorted(seeds.items()):
                ms = {s: (ev.get(name, s, "raw", "none"), ev.get(name, s, "raw", post)) for s in ("val", "test")}
                if all(all(v) for v in ms.values()):
                    got.append((real_lines_used(runs / name), ms))
            if got:
                n = round(np.mean([g[0][0] for g in got]))
                cards = [g[0][1] if g[0][1] is not None else (full_cards if g[0][0] else 0) for g in got]
                pts.append((n, cards, [g[1] for g in got]))
        pts.sort(key=lambda p: p[0])
        if not pts:
            continue
        name = LABEL[base].split(",")[0]
        for n, cards, mss in pts:
            c = [x for x in cards if x is not None]
            rows.append([name + (" (synthetic only)" if n == 0 else ""), n,
                         f"{np.mean(c):.0f}" if c else "–", len(mss)]
                        + [mean_sd([m[s][k]["cer" if k == 0 else "card_exact"] for m in mss], 2 if k == 0 else 1)
                           for s in ("val", "test") for k in (0, 1)])
        for split, ls in (("test", "-"), ("val", "--")):
            xs = [max(p[0], 30) for p in pts]  # 0 real lines drawn at the left edge of the log axis
            for ax, k, key in ((a, 0, "cer"), (b, 1, "card_exact")):
                vals = [[100 * m[split][k][key] for m in p[2]] for p in pts]
                mean = np.array([np.mean(v) for v in vals])
                err = np.array([[mu - min(v), max(v) - mu] for mu, v in zip(mean, vals)]).T
                ax.errorbar(xs, np.maximum(mean, 0.005) if key == "cer" else mean, yerr=err, ls=ls, marker="o",
                            ms=3, lw=1.1, capsize=2, color=COLOR[base], label=f"{name}, {split}")
    if not rows:
        plt.close(fig)
        return
    for ax in (a, b):
        log_axis(ax, "x")
        ax.set_xticks([30, 100, 250, 500, 1000], ["0", "100", "250", "500", "1000"])
        ax.set_xlabel("real training lines (whole cards)")
        ax.grid(alpha=0.3, which="both")
    log_axis(a)
    a.set_ylabel("CER (%), raw output")
    b.set_ylabel("card accuracy (%), post-processed")
    b.legend(fontsize=7)
    fig.savefig(out / "datasize.png")
    plt.close(fig)
    write_table(out, "table_datasize", head, rows,
                "Real training lines: whole cards in an order shuffled by the seed (nested within a seed); every "
                "size gets the same number of optimiser steps (the subset is repeated to the full set's epoch "
                "size). CRNN: synthetic pretrain, then real fine-tune; 0 real lines = synthetic only. PARSeq: 50/50 "
                "real/synthetic batches. Mean ± standard deviation over seeds (each seed also draws its own cards); "
                "figure bars: min-max. Card accuracy at the val-chosen post-processing level (rules). With one seed per point, a difference "
                "of one or two cards (1.2-2.6 points) is within run-to-run noise, not a trend.")


def seed_table(ev: Evals, runs: Path, out: Path) -> None:
    """The main trained models across seeds (full data): how much of a difference is noise."""
    head = ["Model", "Seeds", "val CER raw %", "val card %", "test CER raw %", "test CER %", "test card raw %",
            "test card %", "test cards right, per seed"]
    rows = []
    for base in ("crnn_synth", "crnn", "parseq"):
        seeds = run_family(runs, base).get("all", {})
        post = (ev.choice(base) or ("raw", "rules"))[1]
        got = []
        for seed, name in sorted(seeds.items()):
            ms = [ev.get(name, "val", "raw", "none"), ev.get(name, "val", "raw", post),
                  ev.get(name, "test", "raw", "none"), ev.get(name, "test", "raw", post)]
            if all(ms):
                got.append((seed, ms))
        if len(got) < 2:
            continue
        per_seed = ", ".join(f"s{seed}: {round(ms[3]['card_exact'] * ms[3]['cards'])}/{ms[3]['cards']}"
                             for seed, ms in got)
        rows.append([LABEL[base], len(got), mean_sd([m[0]["cer"] for _, m in got], 2),
                     mean_sd([m[1]["card_exact"] for _, m in got], 1), mean_sd([m[2]["cer"] for _, m in got], 2),
                     mean_sd([m[3]["cer"] for _, m in got], 2), mean_sd([m[2]["card_exact"] for _, m in got], 1),
                     mean_sd([m[3]["card_exact"] for _, m in got], 1), per_seed])
    if rows:
        write_table(out, "table_seeds", head, rows,
                    "Same config, different seeds (initialisation, batch order, augmentation). Mean ± standard "
                    "deviation. The main tables report seed 0, the run whose settings were chosen.")


# -- per stat ----------------------------------------------------------------------------------
def per_stat(ev: Evals, runs: Path, out: Path) -> None:
    cov_f = runs / "dataset" / "stat_coverage.csv"
    if not cov_f.exists():
        return
    cov = {r["stat"]: r for r in csv.DictReader(cov_f.open(encoding="utf-8"))}
    systems = [s for s in MAIN if ev.choice(s)]
    for split in ("test", "regression"):
        ms = {s: ev.get(s, split, *ev.choice(s)) for s in systems}
        ms = {s: m for s, m in ms.items() if m}
        if not ms:
            continue
        names = sorted({k for m in ms.values() for k in m["per_stat"]},
                       key=lambda k: (-int(cov.get(k, {}).get("train", 0)), k))
        head = ["Stat", "train cards", f"{split} n"] + [LABEL[s] for s in ms]
        frequent, rare = [], []
        pooled = {grp: {s: [0, 0] for s in ms} for grp in ("frequent", "rare")}
        for k in names:
            n_train = int(cov.get(k, {}).get("train", 0))
            n = next(m["per_stat"][k]["n"] for m in ms.values() if k in m["per_stat"])
            grp = "rare" if n_train < RARE else "frequent"
            row = [k, n_train, n]
            for s, m in ms.items():
                e = m["per_stat"].get(k)
                row.append(pct(e["exact"]) if e else "–")
                if e:
                    pooled[grp][s][0] += round(e["exact"] * e["n"])
                    pooled[grp][s][1] += e["n"]
            (rare if grp == "rare" else frequent).append(row)
        summary = []
        for grp, label in (("frequent", f"all frequent stats (≥ {RARE} train cards)"),
                           ("rare", f"all rare stats (< {RARE} train cards)")):
            n = max(v[1] for v in pooled[grp].values())
            summary.append([label, "", n] + [pct(v[0] / v[1]) if v[1] else "–" for v in pooled[grp].values()])
        unseen = sorted(k for k, r in cov.items() if int(r["train"]) == 0)
        in_split = [k for k in unseen if int(cov[k].get(split, 0) or 0) > 0]
        note = (f"Exact match per stat (value, unit and name) at each system's val-chosen setting; n counts stat "
                f"lines in {split}. {len(unseen)} stat names never occur on a real training card "
                f"({', '.join(unseen)}); {len(in_split)} of them occur in {split}"
                + (f" ({', '.join(in_split)})" if in_split else "") + ", so the synthetic lines' coverage of them "
                "can't be measured on real cards here.")
        write_table(out, f"table_per_stat_{split}", head,
                    ["summary"] + summary + [f"frequent stats (≥ {RARE} training cards)"] + frequent
                    + [f"rare stats (< {RARE} training cards)"] + rare, note)


# -- qualitative -------------------------------------------------------------------------------
def chosen_predictions(ev: Evals, split: str) -> dict[str, list[dict]]:
    out = {}
    for s in MAIN:
        ch = ev.choice(s)
        m = ev.get(s, split, *ch) if ch else None
        if m:
            out[s] = predictions(m)
    return out


def text_box_image(rec: dict) -> np.ndarray | None:
    path = DATA / (rec.get("card") or f"raw/{rec['capture_id']}/card.png")
    if not path.exists():
        return None
    x, y, w, h = rec["text_box"]
    return np.array(Image.open(path).convert("RGB"))[y:y + h, x:x + w]


def cards_grid(ev: Evals, runs: Path, out: Path, split: str, lines: dict) -> None:
    preds = chosen_predictions(ev, split)
    if not preds:
        return
    correct = {s: card_correct(p) for s, p in preds.items()}
    cards = sorted(next(iter(correct.values())))
    rows = list(preds)
    misses = lotus_app_misses(runs) if split == "test" else None
    if misses is not None:
        correct["lotus_app"] = {c: c not in misses for c in cards}
        rows.append("lotus_app")
    n_right = {c: sum(correct[s][c] for s in rows if s != "parseq_zeroshot") for c in cards}
    cards.sort(key=lambda c: (-n_right[c], c))
    grid = np.array([[correct[s][c] for c in cards] for s in rows], float)
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(rows) + 0.7), constrained_layout=True)
    ax.imshow(grid, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#e8a39b", "#7fbf7f"]), vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_yticks(range(len(rows)), [f"{LABEL[s]}  ({int(grid[i].sum())}/{len(cards)})" for i, s in enumerate(rows)])
    ax.set_xticks([])
    ax.set_xlabel(f"{split} cards ({len(cards)}), sorted by how many systems read them right "
                  "(green: whole card right after post-processing)")
    ax.set_xticks(np.arange(-0.5, len(cards)), minor=True)
    ax.grid(which="minor", color="white", lw=0.3)
    ax.tick_params(which="minor", length=0)
    fig.savefig(out / f"cards_correct_{split}.png")
    plt.close(fig)

    # the cards the systems disagree on most, every wrong line shown
    if not lines:
        return
    judged = [s for s in rows if s not in ("parseq_zeroshot", "lotus_app")]
    disagree = sorted(cards, key=lambda c: (-min(sum(correct[s][c] for s in judged),
                                                 sum(not correct[s][c] for s in judged)), c))[:6]
    by_card = {s: collections.defaultdict(list) for s in preds}
    for s, p in preds.items():
        for r in p:
            by_card[s][r["capture_id"]].append(r)
    fig = plt.figure(figsize=(7.2, 1.55 * len(disagree)), constrained_layout=True)
    sub = fig.subfigures(len(disagree), 1)
    for sf, cid in zip(np.atleast_1d(sub), disagree):
        ax_img, ax_txt = sf.subplots(1, 2, width_ratios=[1, 2.1])
        any_line = by_card[judged[0]][cid][0]["line_id"]
        img = text_box_image(lines[any_line])
        if img is not None:
            ax_img.imshow(img)
        ax_img.set_axis_off()
        ax_img.set_title(cid, fontsize=6.5, loc="left")
        txt = []
        for s in judged:
            ls = sorted(by_card[s][cid], key=lambda r: r["n"])
            wrong = [r for r in ls if r["pred"] != r["text"]]
            mark = "✓" if correct[s][cid] else "✗"
            body = "; ".join(f"“{r['pred']}” for “{r['text']}”" for r in wrong[:2]) or "all lines right"
            if len(wrong) > 2:
                body += f" (+{len(wrong) - 2})"
            txt.append(f"{mark} {LABEL[s]}: {body}")
        ax_txt.text(0, 1, "\n".join(txt), va="top", ha="left", fontsize=6.3, family="DejaVu Sans", wrap=True)
        ax_txt.set_axis_off()
    fig.savefig(out / f"card_examples_{split}.png")
    plt.close(fig)


def failures(ev: Evals, out: Path, split: str, lines: dict, causes_file: Path) -> None:
    preds = chosen_predictions(ev, split)
    shown = [s for s in preds if s != "parseq_zeroshot"]
    if not shown:
        return
    by_line = {s: {r["line_id"]: r for r in p} for s, p in preds.items()}
    any_s = shown[0]
    wrong = [lid for lid in by_line[any_s] if any(by_line[s][lid]["pred"] != by_line[s][lid]["text"] for s in shown)]
    wrong.sort(key=lambda lid: (-sum(by_line[s][lid]["pred"] != by_line[s][lid]["text"] for s in shown
                                     if s.startswith(("crnn", "parseq"))), lid))
    head = ["line", "kind", "truth"] + [LABEL[s] for s in shown]
    rows = [[lid, by_line[any_s][lid]["kind"], f"`{by_line[any_s][lid]['text']}`"]
            + ["·" if by_line[s][lid]["pred"] == by_line[s][lid]["text"] else f"`{by_line[s][lid]['pred']}`"
               for s in shown] for lid in wrong]
    counts = ", ".join(f"{LABEL[s]} {sum(by_line[s][l]['pred'] != by_line[s][l]['text'] for l in by_line[s])}"
                       for s in shown)
    md = [f"# Lines read wrong on {split} (after each system's val-chosen post-processing)", "",
          f"Wrong lines: {counts}. `·` = right. Sorted by how many learned models miss the line.", "",
          "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    (out / f"failures_{split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # the figure: cases with a written cause
    import yaml

    cases = []
    if causes_file.exists():
        cases = [c for c in (yaml.safe_load(causes_file.read_text(encoding="utf-8")) or [])
                 if c.get("split", "test") == split and c["line_id"] in by_line[any_s]]
    if not cases or not lines:
        return
    import textwrap

    fig = plt.figure(figsize=(7.2, 1.05 * len(cases)), constrained_layout=True)
    sub = np.atleast_1d(fig.subfigures(len(cases), 1))
    for sf, case in zip(sub, cases):
        lid = case["line_id"]
        ax_img, ax_txt = sf.subplots(1, 2, width_ratios=[1, 1.9])
        rec = lines.get(lid)
        if rec and (DATA / rec["path"]).exists():
            ax_img.imshow(np.array(Image.open(DATA / rec["path"]).convert("RGB")))
        ax_img.set_axis_off()
        ax_img.set_title(f"{case.get('label', '')}  {lid}".strip(), fontsize=6.5, loc="left")
        wrong_by = [s for s in shown if by_line[s][lid]["pred"] != by_line[s][lid]["text"]]
        txt = [f"truth: “{by_line[any_s][lid]['text']}”"]
        txt += [f"{LABEL[s]}: “{by_line[s][lid]['pred']}”" for s in wrong_by]
        txt.append(f"right: {', '.join(LABEL[s] for s in shown if s not in wrong_by) or 'none'}")
        txt.append("cause: " + case["cause"])
        ax_txt.text(0, 1, "\n".join(txt), va="top", ha="left", fontsize=6.3, wrap=True)
        ax_txt.set_axis_off()
    fig.savefig(out / f"failures_{split}.png")
    plt.close(fig)


CARD_FONT = Path("assets/fonts/Roboto[wdth,wght].ttf")
CARD_PX = {"title": 29.5, "stat": 24.0, "wrap": 24.0}  # game text sizes on the 384 px text box (render_synthetic)
MISREAD_RGB = (255, 96, 80)


def remade_card(rec_by_line: dict, rows: list[dict]) -> tuple[np.ndarray, np.ndarray] | None:
    """The card's text box as it is, and the same box with every misread line painted out and
    the system's read drawn in its place (same font and size as the game, in red, boxed)."""
    import cv2
    from PIL import ImageDraw, ImageFont

    recs = [rec_by_line.get(r["line_id"]) for r in rows]
    if not recs or any(r is None for r in recs):
        return None
    path = DATA / recs[0]["card"]
    if not path.exists():
        return None
    tx, ty, tw, th = recs[0]["text_box"]
    real = np.array(Image.open(path).convert("RGB"))[ty:ty + th, tx:tx + tw]
    mask = np.zeros(real.shape[:2], np.uint8)
    grey = real.max(axis=2).astype(int)
    bright = grey > np.median(grey) + 25
    wrong = [(r, rec) for r, rec in zip(rows, recs) if r["pred"] != r["text"]]
    for _, rec in wrong:
        bx, by, bw, bh = rec["box"]
        y0, y1, x0, x1 = max(by - ty - 4, 0), by - ty + bh + 4, max(bx - tx - 6, 0), bx - tx + bw + 6
        mask[y0:y1, x0:x1] = bright[y0:y1, x0:x1]
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    for r, rec in zip(rows, recs):  # never touch a line that was read right
        if r["pred"] == r["text"]:
            bx, by, bw, bh = rec["box"]
            mask[max(by - ty - 1, 0):by - ty + bh + 1, max(bx - tx - 1, 0):bx - tx + bw + 1] = 0
    img = Image.fromarray(cv2.inpaint(real, mask, 5, cv2.INPAINT_TELEA))
    draw = ImageDraw.Draw(img)
    for r, rec in wrong:
        bx, by, bw, bh = rec["box"]
        bx, by = bx - tx, by - ty
        font = ImageFont.truetype(str(CARD_FONT), CARD_PX.get(rec["kind"], 24.0))
        top = font.getbbox(r["text"], anchor="ls")[1]  # line box top = the true text's ink top
        base = by - top
        w = font.getlength(r["pred"]) if r["pred"] else 0
        if r["pred"]:
            draw.text((bx + bw / 2 - w / 2, base), r["pred"], font=font, fill=MISREAD_RGB, anchor="ls")
        x0, x1 = min(bx, bx + bw / 2 - w / 2), max(bx + bw, bx + bw / 2 + w / 2)
        draw.rectangle([x0 - 3, by - 3, x1 + 2, by + bh + 2], outline=MISREAD_RGB, width=1)
    # crop to the text lines (the art above them says nothing about the read)
    ys = [rec["box"][1] - ty for rec in recs] + [rec["box"][1] - ty + rec["box"][3] for rec in recs]
    y0, y1 = max(min(ys) - 10, 0), min(max(ys) + 10, th)
    return real[y0:y1], np.array(img)[y0:y1]


def failure_cards(ev: Evals, out: Path, lines: dict, causes_file: Path) -> None:
    """figures/failure_cards.png: every case in report/failure_causes.yaml as the card it was
    and the card the system read, misread lines redrawn in red."""
    import yaml

    if not causes_file.exists() or not lines:
        return
    cases = [c for c in (yaml.safe_load(causes_file.read_text(encoding="utf-8")) or []) if c.get("system")]
    preds = {s: chosen_predictions(ev, s) for s in {c.get("split", "test") for c in cases}}
    panels = []
    for c in cases:
        p = preds[c.get("split", "test")].get(c["system"])
        if not p:
            continue
        cid = lines[c["line_id"]]["capture_id"] if c["line_id"] in lines else None
        rows = sorted((r for r in p if r["capture_id"] == cid), key=lambda r: r["n"])
        pair = remade_card(lines, rows)
        if pair:
            panels.append((c, rows, pair))
    if not panels:
        return
    cols = 2
    n_rows = (len(panels) + cols - 1) // cols
    fig = plt.figure(figsize=(7.2, 1.6 * n_rows), constrained_layout=True)
    subs = np.atleast_1d(fig.subfigures(n_rows, cols, wspace=0.04, hspace=0.04)).ravel()
    for sf, (c, rows, (real, read)) in zip(subs, panels):
        axs = sf.subplot_mosaic([["real", "read"], ["note", "note"]], height_ratios=[1, 0.5],
                                gridspec_kw={"wspace": 0.03, "hspace": 0.02})
        ax_real, ax_read = axs["real"], axs["read"]
        for ax, im, t in ((ax_real, real, "card"), (ax_read, read, f"read by {LABEL[c['system']]}")):
            ax.imshow(im, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(t, fontsize=6.5, loc="left", pad=2)
        split = c.get("split", "test")
        sf.suptitle(f"{c.get('label', '')} {split} card {rows[0]['capture_id']}".strip(), fontsize=7,
                    x=0.01, ha="left", fontweight="bold")
        diff = [f"“{r['text']}” → “{r['pred']}”" for r in rows if r["pred"] != r["text"]]
        note = "\n".join(diff) + "\n" + " ".join(str(c.get("short", "")).split())
        axs["note"].text(0, 1, note, va="top", ha="left", fontsize=6.2, transform=axs["note"].transAxes)
        axs["note"].set_axis_off()
    for sf in subs[len(panels):]:
        sf.set_visible(False)
    fig.savefig(out / "failure_cards.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--causes", type=Path, default=Path("report/failure_causes.yaml"),
                   help="failure cases to draw, each with its cause (line_id, cause, optional split/label)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = training_runs(args.runs)
    for name, rows in runs.items():
        if len(rows) > 1:
            plot_curves(name, rows, args.out)
    if runs:
        plot_compare(args.runs, runs, args.out)

    ev = Evals(args.runs)
    lines = line_index()
    results_dump(ev, args.out)
    main_tables(ev, args.runs, args.out)
    postprocess_tables(ev, args.out)
    prep_tables(ev, args.out)
    sensitivity(ev, args.out)
    probe_table(args.runs, args.out)
    datasize(ev, args.runs, args.out, lines)
    seed_table(ev, args.runs, args.out)
    per_stat(ev, args.runs, args.out)
    for split in ("test", "regression"):
        cards_grid(ev, args.runs, args.out, split, lines)
        failures(ev, args.out, split, lines, args.causes)
    failure_cards(ev, args.out, lines, args.causes)
    chosen = ", ".join(f"{s}: {'/'.join(ev.choice(s))}" for s in MAIN if ev.choice(s))
    print(f"{len(runs)} training runs, {len(ev.ms)} evaluations -> {args.out}\nval choices: {chosen}")


if __name__ == "__main__":
    main()
