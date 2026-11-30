"""Domain-aware post-processing of a card's predicted lines (the ablation in the report).

Levels, each including the one before:
    none    raw recogniser output
    snap    per line: stat names snapped to the 54 known names, units completed, faction
            stats written as multipliers
    rules   per card: wrapped names joined/split correctly, then the riven roll rules
            (2-3 positives, 0-1 negative listed last, name spelled by the positives) fix a
            sign or a riven name when exactly one fix makes the card consistent
"""

from __future__ import annotations

from rivenocr.labels import clean_line, fix_wraps, repair_draft

LEVELS = ("none", "snap", "rules")


def postprocess(lines: list[str], level: str = "rules") -> list[str]:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    if level == "none":
        return list(lines)
    out = [clean_line(t) if t.strip() else t for t in lines]
    if level == "snap":
        return out
    return repair_draft(fix_wraps(out))
