"""Riven card text: vocabulary, line cleanup and parsing lines into a title + stats.

Shared by the label tools and the post-processor. The vocabulary (stat names and weapon
names) is exported from Lotus's data file into ``rivenocr/data/riven_vocab.json``.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz, process

VOCAB_PATH = Path(__file__).parent / "data" / "riven_vocab.json"

# "+97.6%", "-52.2 %", "x0.97", "+8s", "+2.7" at the start of a stat line (after junk).
VALUE_RE = re.compile(r"(?P<sign>[+\-–]|[xX×])?\s*(?P<num>\d+(?:[.,]\d+)?)\s*(?P<unit>%|s(?=\s))?")
FOOTER_RE = re.compile(r"\bMR\s*\d", re.I)


@lru_cache(maxsize=1)
def vocab() -> dict:
    return json.loads(VOCAB_PATH.read_text(encoding="utf-8"))


def stat_names() -> list[str]:
    return [s["name"] for s in vocab()["stats"]]


def stat_unit(name: str) -> str:
    for s in vocab()["stats"]:
        if s["name"] == name:
            return s["unit"]
    return ""


def weapon_name(path: str | None) -> str | None:
    return vocab()["weapons"].get(path) if path else None


def _variants(text: str) -> list[str]:
    """``text`` with icon junk trimmed in the ways OCR usually leaves it."""
    text = re.sub(r"^[^A-Za-z(]+", "", text).strip()
    words = text.split()
    while words and len(words[-1]) <= 2 and not re.fullmatch(r"x\d|for|to", words[-1], re.I):
        words = words[:-1]  # trailing frame bits: "Impact }", "Heat C"
    base = " ".join(words)
    out = [text, base]
    if len(base) > 3:
        out.append(re.sub(r"^[^A-Za-z(]+", "", base[1:]))  # icon read as a letter: "Almpact", "A&Heat"
    return [v for v in dict.fromkeys(out) if len(v) >= 3]


def match_stat(text: str, cutoff: float = 80) -> tuple[str, float] | None:
    """Closest stat name to ``text`` (icon junk and case ignored), or None."""
    best = None
    for v in _variants(text):
        hit = process.extractOne(v, stat_names(), scorer=fuzz.ratio, processor=str.lower, score_cutoff=cutoff)
        if hit and (not best or hit[1] > best[1]):
            best = (hit[0], hit[1])
    return best


def split_value(line: str) -> tuple[str, str] | None:
    """('+97.6%', 'Multishot') for a stat line, None if the line has no leading value."""
    m = VALUE_RE.search(line)
    if not m or m.start() > 6:  # allow a few junk characters (icons) before the value
        return None
    lead = m.start("sign") if m["sign"] else m.start("num")
    if lead > 0 and line[lead - 1].isalnum() and m["sign"] not in ("x", "X", "×"):
        return None  # part of a word, like the "-52" in the weapon name "Ax-52"
    sign = m["sign"]
    if sign is None:
        # the curse line's red arrow often swallows the "-"; only accept a bare number
        # when it is clearly a value ("78.7%"), and draft it as a curse for review
        if not (m["unit"] == "%" or "." in m["num"]) or not line[m.end():].strip():
            return None
        sign = "-"
    if sign in "xX×" and not re.fullmatch(r"\d+[.,]\d+", m["num"]):
        return None  # "(x2 for Heavy Attacks)" is a wrapped name, not a value
    sign = "x" if sign in "xX×" else ("-" if sign in "-–" else "+")
    num = m["num"].replace(",", ".")
    value = f"{sign}{num}{m['unit'] or ''}"
    return value, line[m.end():].strip()


def clean_line(text: str) -> str:
    """Canonical form of one stat line if it parses, otherwise the text stripped."""
    text = fix_number(" ".join(text.split()))
    sv = split_value(text)
    if not sv:
        return text
    value, rest = sv
    hit = match_stat(rest)
    name = hit[0] if hit else re.sub(r"^[^A-Za-z(]+", "", rest)
    if hit:
        # a name that wraps onto the next line ("Fire Rate (x2 for" / "Bows)"): keep only the
        # words this line holds, spelled as in the known name
        words, k = hit[0].split(), len(rest.split())
        if k < len(words):
            head = " ".join(words[:k])
            if fuzz.ratio(rest.lower(), head.lower()) > fuzz.ratio(rest.lower(), hit[0].lower()):
                name = head
    if stat_unit(name) == "x":
        # faction damage is always printed as a multiplier ("x0.59"); a "-" or "+" here is
        # the curse arrow or a misread "x"
        value = "x" + value.lstrip("x+-%")
    elif not value.startswith("x") and stat_unit(name) == "%" and not value.endswith("%"):
        value += "%"
    return f"{value} {name}".strip()


def fix_wraps(lines: list[str]) -> list[str]:
    """Canonicalize stat names that wrap onto a second line ('-43.4% Magazine' / 'Capacity')."""
    out = list(lines)
    for i in range(len(out) - 1):
        sv = split_value(out[i])
        if not sv or split_value(out[i + 1]):
            continue
        value, head = sv
        tail = re.sub(r"^[^A-Za-z(]+", "", out[i + 1]).strip()
        if not tail:
            continue
        joined = match_stat(f"{head} {tail}", 0)
        if joined and joined[1] >= 80:
            words = joined[0].split()
            n = max(1, min(len(words) - 1, len(head.split())))
            out[i], out[i + 1] = f"{value} {' '.join(words[:n])}", " ".join(words[n:])
    return out


def title_start(texts: list[str]) -> int:
    """Index of the first title line: card-art noise above the title is dropped.

    The title sits directly above the first stat. It takes the line above as well when its
    top line is a lone word ("acricron", "Magnacron") or the line above ends in a hyphen.
    """
    first_stat = next((i for i, t in enumerate(texts) if split_value(t)), len(texts))
    start = max(first_stat - 1, 0)
    while start > 0 and first_stat - start < 3:
        top, above = texts[start].strip(), texts[start - 1].strip()
        if " " in top and not above.endswith("-"):
            break
        start -= 1
    return start


def parse_card(lines: list[str]) -> dict:
    """Physical lines (footer excluded) -> {'title': str, 'stats': [{value, unit, name}]}."""
    title_parts: list[str] = []
    stats: list[dict] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        sv = split_value(line)
        if sv:
            value, name = sv
            unit = "x" if value.startswith("x") else "%" if value.endswith("%") else "s" if value.endswith("s") else ""
            num = float(value.strip("x+%s").replace("-", "") or 0)
            if value.startswith("-"):
                num = -num
            stats.append({"value": num, "unit": unit, "name": name})
        elif stats:  # continuation of a wrapped stat name
            stats[-1]["name"] = f"{stats[-1]['name']} {line}".strip()
        else:
            if title_parts and title_parts[-1].endswith("-"):
                title_parts[-1] += line
            else:
                title_parts.append(line)
    for s in stats:
        if stat_unit(s["name"]) == "x":  # multiplier whatever sign was typed (see clean_line)
            s["unit"], s["value"] = "x", abs(s["value"])
    return {"title": " ".join(title_parts), "stats": stats}


def is_curse(stat: dict) -> bool:
    """True for the negative roll: a multiplier below 1, or a value below 0."""
    return stat["value"] < 1 if stat["unit"] == "x" else stat["value"] < 0


def fix_faction(line: str) -> str:
    """'-0.59 Damage to Infested' -> 'x0.59 Damage to Infested'; other lines unchanged."""
    sv = split_value(line)
    if sv:
        hit = match_stat(sv[1])
        if hit and stat_unit(hit[0]) == "x":
            return clean_line(line)
    return line


# --- roll structure ----------------------------------------------------------------------
# A riven has 2 or 3 positives and 0 or 1 negative (2p0n, 2p1n, 3p0n, 3p1n). The negative
# is listed last. Weapon Recoil is inverted (its good roll is shown as "-"), and some stats
# only ever roll as the negative.
VALID_PATTERNS = {"2p0n", "2p1n", "3p0n", "3p1n"}


def stat_info(name: str) -> dict | None:
    return next((s for s in vocab()["stats"] if s["name"] == name), None)


def is_curse(stat: dict) -> bool:
    """True for the negative roll, using the card's sign and the stat's direction."""
    info = stat_info(stat["name"]) or {}
    if info.get("curse_only"):
        return True
    if stat["unit"] == "x":
        return stat["value"] < 1
    if info.get("inverted"):
        return stat["value"] > 0
    return stat["value"] < 0


def roll_pattern(stats: list[dict]) -> str:
    n = sum(is_curse(s) for s in stats)
    return f"{len(stats) - n}p{n}n"


def name_fits(title: str, stats: list[dict]) -> bool | None:
    """Does the riven name (last word of the title) spell out the positives' name parts?

    2 positives: prefix + suffix ("Magnacron"); 3: prefix-prefix + suffix ("Crita-acriata").
    None when it can't be judged (unknown stat, wrong number of positives).
    """
    from itertools import permutations

    buffs = [stat_info(s["name"]) for s in stats if not is_curse(s)]
    if not title or not 2 <= len(buffs) <= 3 or any(b is None for b in buffs):
        return None
    word = title.split()[-1].lower().replace("-", "")
    for perm in permutations(buffs):
        if "".join(b["prefix"] for b in perm[:-1]) + perm[-1]["suffix"] == word:
            return True
    return False


def card_problems(card: dict) -> list[str]:
    """Roll-structure problems in a parsed card (empty when it looks like a real riven)."""
    stats = card["stats"]
    if not stats:
        return []
    out = []
    pattern = roll_pattern(stats)
    if pattern not in VALID_PATTERNS:
        out.append(f"roll pattern {pattern} (expected 2-3 positives, 0-1 negative)")
    curses = [i for i, s in enumerate(stats) if is_curse(s)]
    if len(curses) == 1 and curses[0] != len(stats) - 1:
        out.append(f"negative '{stats[curses[0]]['name']}' isn't the last stat (check its sign)")
    if name_fits(card["title"], stats) is False:
        out.append("riven name doesn't match the positive stats (check title, signs, names)")
    return out


def expected_names(stats: list[dict]) -> list[str]:
    """Riven names the positives could spell ("Crita-acriata", "Magnacron"), any order."""
    from itertools import permutations

    buffs = [stat_info(s["name"]) for s in stats if not is_curse(s)]
    if not 2 <= len(buffs) <= 3 or any(b is None or b["curse_only"] for b in buffs):
        return []
    out = []
    for perm in permutations(buffs):
        pre = [b["prefix"] for b in perm[:-1]]
        word = pre[0].capitalize() + ("-" + pre[1] if len(pre) > 1 else "") + perm[-1]["suffix"]
        out.append(word)
    return list(dict.fromkeys(out))


def repair_draft(texts: list[str]) -> list[str]:
    """Use the roll rules to fix a draft: a guessed sign, then a misread riven name.

    Signs: if flipping exactly one stat's +/- makes the card a valid riven whose name
    fits, flip it. Name: if the stats are consistent and the riven name is within two
    edits of a name they spell, use that spelling. Drafts only; the reviewer confirms.
    """
    from rapidfuzz.distance import Levenshtein

    def ok(ts):
        return not card_problems(parse_card(ts))

    texts = list(texts)
    if not ok(texts):
        fixes = []
        for i, t in enumerate(texts):
            m = re.match(r"([+\-])(\d)", t)
            if m and split_value(t):
                flipped = texts[:i] + [("-" if m[1] == "+" else "+") + t[1:]] + texts[i + 1:]
                if ok(flipped):
                    fixes.append(flipped)
        if len(fixes) == 1:
            texts = fixes[0]

    card = parse_card(texts)
    if name_fits(card["title"], card["stats"]) is False and roll_pattern(card["stats"]) in VALID_PATTERNS:
        word = card["title"].split()[-1]
        best = min(expected_names(card["stats"]), key=lambda n: Levenshtein.distance(n.lower(), word.lower()),
                   default=None)
        if best and Levenshtein.distance(best.lower(), word.lower()) <= 2:
            for i in range(len(texts) - 1, -1, -1):  # the title line holding the riven name
                if word in texts[i]:
                    texts[i] = texts[i][: texts[i].rindex(word)] + best + texts[i][texts[i].rindex(word) + len(word):]
                    break
    return texts


def fix_number(text: str) -> str:
    """Rejoin a stat value OCR split apart: '+92 8%', '+99. 4%', '+144,.7%', '+1 19.3%'.

    Values on a card have at most one decimal place, so a lone digit right before the %
    after a gap is the decimal; a gap inside digits that already have a decimal point
    is a split integer part.
    """
    text = re.sub(r"(\d)\s*[.,]\s*[.,]?\s*(\d)", r"\1.\2", text)  # 99. 4 / 144,.7 / 3,4
    text = re.sub(r"(\d) (\d)(?=\s*%)", r"\1.\2", text)  # 92 8%
    text = re.sub(r"(\d) (\d+\.\d)", r"\1\2", text)  # 1 19.3%
    return text


def same_card(a: dict, b: dict) -> bool:
    """Two parsed cards show the same title and stats (values equal to the shown decimal)."""
    if a["title"].lower() != b["title"].lower() or len(a["stats"]) != len(b["stats"]):
        return False
    return all(x["name"] == y["name"] and x["unit"] == y["unit"] and abs(x["value"] - y["value"]) < 0.051
               for x, y in zip(a["stats"], b["stats"]))
