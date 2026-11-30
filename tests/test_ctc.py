"""CTC decoding and batch padding."""

import torch

from rivenocr.charset import Charset
from rivenocr.data import WIDTH_STEP, collate


def test_decode_merges_repeats_and_drops_blanks():
    cs = Charset.load()
    ids = cs.encode("+97.6% Zoom")
    # each character twice, a blank between characters, so "oo" survives as two o's
    seq = [i for c in ids for i in (c, c, 0)]
    assert cs.decode_ctc(seq) == "+97.6% Zoom"


def test_every_label_character_is_in_the_charset():
    cs = Charset.load()
    assert cs.encode("Tak & Lug Loctitio") and len(cs.encode("x0.57 Damage to Infested")) == len("x0.57 Damage to Infested")


def test_collate_pads_to_a_width_step():
    batch = [(torch.zeros(3, 32, 70), "a", 0), (torch.zeros(3, 32, 33), "b", 1)]
    x, widths, texts, idx = collate(batch)
    assert x.shape[3] % WIDTH_STEP == 0 and x.shape[3] >= 70
    assert widths.tolist() == [70, 33] and texts == ["a", "b"]
