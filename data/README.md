# Dataset layout

Nothing in this folder except this file is committed. The released dataset (card crops +
labels only) will be linked here.

```
data/
  raw/                  captures from the Lotus hotkey, one folder per capture
    <capture_id>/
      card.png          card crop
      draft.json        Lotus's reading (draft label) + OCR word/line boxes
      meta.json         resolution, UI scale, brightness, source, inventory match
  labels.jsonl          reviewed labels, one card per line (see below)
  splits.json           card_id -> train / val / test (split by card, never by image)
  lines/                text-line crops cut from the cards
    train/ val/ test/
    lines.jsonl         line_id, card_id, split, path, text
  synthetic/            rendered training lines
    lines.jsonl
  lotus-regression/     the 70 screenshots + cards.json from Lotus (test only)
```

## Label format (`labels.jsonl`)

```json
{"card_id": "c0001", "capture_ids": ["2026-11-19_201455", "2026-11-19_201622"],
 "weapon": "Torid", "title": "Torid Visicron",
 "stats": [{"value": 290.5, "unit": "%", "name": "Damage"},
           {"value": 250.0, "unit": "%", "name": "Critical Chance"},
           {"value": -32.7, "unit": "%", "name": "Magazine Capacity"}],
 "label_source": "inventory", "checked": true}
```

- `card_id` groups every capture of the same riven; splits use it.
- `label_source`: `inventory` (exact, from the game's inventory data) or `review` (hand-corrected draft).
- `checked`: true once a person has verified it. Every test card must be checked.

## Sources

- Riven links in in-game trade chat
- Our own rivens and rerolls (labels from inventory data)
- A second capture of each card at another resolution or UI scale
