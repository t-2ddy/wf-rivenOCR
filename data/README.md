# Dataset layout

Nothing in this folder except this file is committed. The released dataset (card crops +
labels only) will be linked here.

```
data/
  raw/                  captures from tools/capture_cards.py, one folder per capture
    <capture_id>/
      card.png          whole-card crop (no chat, no player names)
      meta.json         riven type, weapon, game resolution, card rect, text box in the crop
      text_signature.npy  where the lilac text is (spots duplicates)
      draft.json        Tesseract draft text + line boxes (tools/draft_labels.py)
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

One row per capture, written by `tools/review_labels.py`:

```json
{"capture_id": "2026-11-19_224801_186", "card_id": "2026-11-19_224801_186",
 "riven_type": "LotusRifleRandomModRare", "weapon": "Latron Prime",
 "title": "Latron Cari-satitis",
 "stats": [{"value": 97.6, "unit": "%", "name": "Multishot"},
           {"value": 110.5, "unit": "%", "name": "Viral"},
           {"value": 128.5, "unit": "%", "name": "Critical Damage"},
           {"value": -52.2, "unit": "%", "name": "Zoom"}],
 "lines": [{"text": "Latron Cari-satitis", "box": [77, 267, 247, 27]}, ...],
 "game_size": [2560, 1440], "label_source": "review", "checked": true, "status": "ok",
 "draft_lines_changed": 0, "review_s": 6.2, "reviewed_at": "2026-11-20T14:02:11"}
```

- `lines` are the physical text lines on the card with their box in `card.png` pixels
  (`box` is null if lines were added or removed during review). Line crops come from these.
- `unit`: `%`, `x` (faction damage multiplier), `s` (seconds) or empty (Punch Through, Range, Initial Combo).
- `card_id` starts equal to `capture_id`; `tools/make_splits.py` groups captures of the same card.
- `status`: `ok` or `unusable` (cut off, covered). Unusable rows are kept out of every split.
- `draft_lines_changed` and `review_s` feed the report (how good the Tesseract drafts were, review cost).

## Sources

- Riven links in in-game trade chat, captured with `python tools/capture_cards.py`
- A second capture of each card at another resolution or UI scale
