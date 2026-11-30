"""Scores for line predictions: CER and exact match per line, per-stat and whole-card accuracy."""

from __future__ import annotations

import collections

from rapidfuzz.distance import Levenshtein

from rivenocr.labels import parse_card


def cer(pred: str, truth: str) -> tuple[int, int]:
    """(edit distance, reference length): sum both over a set, then divide."""
    return Levenshtein.distance(pred, truth), len(truth)


def _same_stat(a: dict, b: dict) -> bool:
    return a["name"] == b["name"] and a["unit"] == b["unit"] and abs(a["value"] - b["value"]) < 1e-6


def score(items: list[dict]) -> dict:
    """``items``: one per line with keys capture_id, n (line index), kind, text, pred.

    Line-level: CER (micro-averaged) and exact-match rate, overall and per line kind.
    Card-level (lines regrouped per capture, in order): per-stat exact match (value, unit
    and name all right, in the right position) and whole-card accuracy (title + all stats).
    """
    out: dict = {}
    edits = chars = exact = 0
    by_kind = collections.defaultdict(lambda: [0, 0, 0, 0])  # edits, chars, exact, lines
    for it in items:
        e, c = cer(it["pred"], it["text"])
        edits, chars, exact = edits + e, chars + c, exact + (it["pred"] == it["text"])
        k = by_kind[it["kind"]]
        k[0] += e; k[1] += c; k[2] += it["pred"] == it["text"]; k[3] += 1
    out["lines"] = len(items)
    out["cer"] = edits / max(chars, 1)
    out["line_exact"] = exact / max(len(items), 1)
    out["by_kind"] = {kind: {"cer": v[0] / max(v[1], 1), "line_exact": v[2] / v[3], "lines": v[3]}
                      for kind, v in sorted(by_kind.items())}

    cards = collections.defaultdict(list)
    for it in items:
        cards[it["capture_id"]].append(it)
    stats_ok = stats_total = cards_ok = titles_ok = 0
    per_stat = collections.defaultdict(lambda: [0, 0])
    for lines in cards.values():
        lines.sort(key=lambda x: x["n"])
        truth = parse_card([x["text"] for x in lines])
        pred = parse_card([x["pred"] for x in lines])
        good = [i < len(pred["stats"]) and _same_stat(pred["stats"][i], s) for i, s in enumerate(truth["stats"])]
        for s, g in zip(truth["stats"], good):
            per_stat[s["name"]][0] += g
            per_stat[s["name"]][1] += 1
        stats_ok += sum(good)
        stats_total += len(good)
        title_ok = pred["title"] == truth["title"]
        titles_ok += title_ok
        cards_ok += title_ok and all(good) and len(pred["stats"]) == len(truth["stats"])
    out["cards"] = len(cards)
    out["stat_exact"] = stats_ok / max(stats_total, 1)
    out["title_exact"] = titles_ok / max(len(cards), 1)
    out["card_exact"] = cards_ok / max(len(cards), 1)
    out["per_stat"] = {k: {"exact": v[0] / v[1], "n": v[1]} for k, v in sorted(per_stat.items())}
    return out
