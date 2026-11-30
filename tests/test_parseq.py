"""PARSeq port: attention masks, pretrained-weight mapping, the shared loss/decode interface,
and the mixed real/synthetic batches. Small models, CPU, no download."""

import torch

from rivenocr.charset import Charset
from rivenocr.data import MixedBatches
from rivenocr.parseq import PRETRAINED_CHARSET, PARSeq

SMALL = dict(embed_dim=48, enc_depth=1, enc_heads=2, dec_heads=2)


def upstream_masks(perm):
    """strhub's generate_attn_masks, verbatim apart from the device."""
    sz = perm.shape[0]
    mask = torch.zeros((sz, sz))
    for i in range(sz):
        mask[perm[i], perm[i + 1:]] = float("-inf")
    content = mask[:-1, :-1].clone()
    mask[torch.eye(sz, dtype=torch.bool)] = float("-inf")
    return content, mask[1:, :-1]


def test_masks_match_upstream():
    model = PARSeq(Charset.load(), **SMALL)
    tgt = model.encode_text(["+97.6% Zoom", "x0.57 Damage"], "cpu")
    for perm in model.gen_perms(tgt):
        c, q = model.perm_masks(perm)
        uc, uq = upstream_masks(perm)
        assert torch.equal(c, uc.isinf()) and torch.equal(q, uq.isinf())


def test_perms_start_left_to_right_then_mirrored():
    model = PARSeq(Charset.load(), **SMALL)
    tgt = model.encode_text(["abcdefgh"], "cpu")
    perms = model.gen_perms(tgt)
    n = tgt.shape[1] - 2
    assert perms.shape == (6, n + 2)
    assert perms[0].tolist() == list(range(n + 2))
    assert perms[1].tolist() == [0, n + 1] + list(range(n, 0, -1))  # upstream: <eos> first, then right-to-left


def test_pretrained_rows_are_mapped_to_our_charset():
    old = PARSeq(Charset(PRETRAINED_CHARSET), img_size=(32, 128), max_label_length=25, **SMALL)
    sd = old.state_dict()
    ours = Charset.load()
    model = PARSeq(ours, img_size=(32, 256), max_label_length=64, **SMALL)
    missing = model.load_pretrained(sd)
    assert missing == [" "]
    i_old, i_new = PRETRAINED_CHARSET.index("&") + 1, ours.index["&"]
    assert torch.equal(model.head.weight[i_new], sd["head.weight"][i_old])
    assert torch.equal(model.text_embed.embedding.weight[i_new], sd["text_embed.embedding.weight"][i_old])
    assert torch.equal(model.head.weight[0], sd["head.weight"][0])  # <eos>
    assert torch.equal(model.text_embed.embedding.weight[model.bos_id],
                       sd["text_embed.embedding.weight"][len(PRETRAINED_CHARSET) + 1])
    assert torch.equal(model.pos_queries[:, :26], sd["pos_queries"])
    assert model.encoder.pos_embed.shape[1] == 8 * 32

    zs = PARSeq(ours, img_size=(32, 128), max_label_length=25, zero_shot=True, **SMALL)
    zs.load_pretrained(sd)
    assert zs.head.bias[ours.index[" "]] < -1e3  # never predicts a character it was not trained on


def test_loss_and_decode_run():
    model = PARSeq(Charset.load(), max_label_length=16, **SMALL)
    x = torch.randn(2, 3, 32, 256)
    model.train()
    loss = model.loss(x, None, ["+97.6% Zoom", "-12%"])
    loss.backward()
    assert torch.isfinite(loss)
    model.eval()
    out = model.decode(x)
    assert len(out) == 2 and all(isinstance(s, str) and len(s) <= 16 for s in out)


def test_mixed_batches_split_and_cover():
    s = MixedBatches(n_a=10, n_b=100, batch=8, ratio_b=0.5, steps=5, seed=0)
    batches = list(s)
    assert len(batches) == 5 and all(len(b) == 8 for b in batches)
    a = [i for b in batches for i in b if i < 10]
    assert len(a) == 20 and set(a) == set(range(10))  # two full passes over the small set
    assert all(sum(i >= 10 for i in b) == 4 for b in batches)
