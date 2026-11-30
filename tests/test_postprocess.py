"""Post-processing must leave correct card text unchanged at every level."""

import pytest

from rivenocr.postprocess import LEVELS, postprocess

CARDS = [
    ["Latron Cari-satitis", "+97.6% Multishot", "+110.5% Viral", "+128.5% Critical Damage", "-52.2% Zoom"],
    ["Paris Prime Crita-satitis", "+102.8% Fire Rate (x2 for", "Bows)", "+90.1% Critical Chance",
     "+60.3% Multishot", "-53.2% Ammo Maximum"],
    ["Ballistica Cali-", "acricron", "+80.2% Critical Chance", "+70.4% Magazine", "Capacity", "x0.57 Damage to Infested"],
    ["Tak & Lug Loctitio", "+2.4 Range", "+1.3s Combo Duration", "-6.7% Chance to Gain", "Combo Count"],
]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("card", CARDS)
def test_truth_is_a_fixed_point(level, card):
    assert postprocess(card, level) == card


def test_snap_fixes_ocr_slips():
    assert postprocess(["+104.6 % Multichot"], "snap") == ["+104.6% Multishot"]
