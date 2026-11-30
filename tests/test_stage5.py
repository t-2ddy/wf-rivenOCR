"""Sensitivity degradations (rivenocr/degrade.py) and the data-size subsampling (rivenocr/data.py)."""

import numpy as np

from rivenocr.data import repeat_to, subsample_by_card
from rivenocr.degrade import degrade, stable_seed


def _card(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((40, 200, 3), (30, 25, 40), np.uint8)  # dark card background
    img[12:28, 20:180] = (200, 180, 230)  # one bright "text" bar
    return np.clip(img + rng.integers(0, 3, img.shape), 0, 255).astype(np.uint8)


def test_identity_at_defaults():
    img = _card()
    assert np.array_equal(degrade(img), img)


def test_scale_shrinks():
    assert degrade(_card(), scale=0.5).shape == (20, 100, 3)
    assert degrade(_card(), scale=0.75).shape == (30, 150, 3)


def test_fade_moves_toward_background_and_keeps_it():
    img = _card()
    bg = np.median(img.reshape(-1, 3), axis=0)
    out = degrade(img, fade=0.25).astype(float)
    text_before, text_after = img[20, 100].astype(float), out[20, 100]
    assert np.all(np.abs(text_after - bg) < 0.3 * np.abs(text_before - bg) + 1)
    assert np.all(np.abs(out[2, 2] - img[2, 2]) <= 2)  # background pixels (jitter of 2) stay put
    assert np.all(degrade(img, fade=0.0) == np.rint(bg).astype(np.uint8))


def test_noise_is_seeded():
    img = _card()
    a, b = degrade(img, noise=10, seed=stable_seed("x_1")), degrade(img, noise=10, seed=stable_seed("x_1"))
    c = degrade(img, noise=10, seed=stable_seed("x_2"))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert 5 < np.std(a.astype(float) - img) < 15


def _records():
    return [{"card_id": f"c{c:03d}", "line_id": f"c{c:03d}_{i}"} for c in range(60) for i in range(3 + c % 4)]


def test_subsample_keeps_whole_cards_and_is_nested():
    recs = _records()
    small, big = subsample_by_card(recs, 50, seed=0), subsample_by_card(recs, 120, seed=0)
    assert len(small) <= 50 and len(big) <= 120 and len(big) > 100
    by_card = {}
    for r in recs:
        by_card.setdefault(r["card_id"], []).append(r)
    for sub in (small, big):
        for cid in {r["card_id"] for r in sub}:
            assert sum(r["card_id"] == cid for r in sub) == len(by_card[cid])  # whole cards only
    assert {r["card_id"] for r in small} <= {r["card_id"] for r in big}  # nested
    assert subsample_by_card(recs, 50, seed=0) == small  # seeded
    assert subsample_by_card(recs, 50, seed=1) != small


def test_repeat_to_full_epoch():
    recs = _records()[:7]
    out = repeat_to(recs, 30)
    assert len(out) == 30 and out[:7] == recs and out[7] is recs[0]
