"""PARSeq (Bautista & Atienza, ECCV 2022): a pretrained scene-text recogniser, fine-tuned here.

A ViT encoder turns the line image (resized to a fixed 32 x W) into patch features; a one-layer
transformer decoder reads them with *position queries* and predicts the text one character at a
time. Training uses permutation language modelling: each batch is decoded under several random
character orders (plus left-to-right and right-to-left), so the same weights can decode
autoregressively and then refine their own output with full context (cloze mask).

The architecture, permutation sampling, attention masks and decoding follow the authors' code
(https://github.com/baudm/parseq, Apache-2.0, ``strhub/models/parseq``) so their released
checkpoint loads key for key. It is re-written here without pytorch-lightning / hydra / torch.hub,
which aren't needed to train or run the model. Our changes:

* the alphabet is ours (``rivenocr/charset.txt``): rows of the output head and of the character
  embedding are copied from the pretrained model for every character it knows; the one it lacks
  (space: it was trained on single words) starts from a fresh init;
* the input is 32 x 256 instead of 32 x 128 (riven lines are long: a 128 px wide stat line
  leaves ~3 px per character), the encoder's position embedding is resampled to the new grid;
* up to 32 characters instead of 25: the extra position queries start from a fresh init;
* masks are built with tensor ops instead of a Python loop over positions.

``zero_shot=True`` keeps the pretrained geometry (32 x 128, 25 characters) and switches off the
characters the checkpoint doesn't know, so it reads exactly as released, restricted to our alphabet.
"""

from __future__ import annotations

import math
from itertools import permutations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rivenocr.charset import Charset

WEIGHTS_URL = "https://github.com/baudm/parseq/releases/download/v1.0.0/parseq-bb5792a6.pt"
# alphabet of the released checkpoints (configs/charset/94_full.yaml upstream): head row i+1 = char i
PRETRAINED_CHARSET = ("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                      "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
PRETRAINED_IMG = (32, 128)
PRETRAINED_MAX_LEN = 25
PATCH = (4, 8)


class DecoderLayer(nn.Module):
    """Pre-LN transformer decoder layer with two streams: position queries and content (context)."""

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_c = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def stream(self, tgt, tgt_norm, tgt_kv, memory, mask, key_padding_mask):
        tgt = tgt + self.dropout1(self.self_attn(tgt_norm, tgt_kv, tgt_kv, attn_mask=mask,
                                                 key_padding_mask=key_padding_mask, need_weights=False)[0])
        tgt = tgt + self.dropout2(self.cross_attn(self.norm1(tgt), memory, memory, need_weights=False)[0])
        return tgt + self.dropout3(self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(tgt))))))

    def forward(self, query, content, memory, query_mask, content_mask, key_padding_mask, update_content: bool):
        query_norm, content_norm = self.norm_q(query), self.norm_c(content)
        query = self.stream(query, query_norm, content_norm, memory, query_mask, key_padding_mask)
        if update_content:
            content = self.stream(content, content_norm, content_norm, memory, content_mask, key_padding_mask)
        return query, content


class Decoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, depth: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(d_model, nhead, dim_ff, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query, content, memory, query_mask=None, content_mask=None, key_padding_mask=None):
        for i, layer in enumerate(self.layers):
            query, content = layer(query, content, memory, query_mask, content_mask, key_padding_mask,
                                   update_content=i < len(self.layers) - 1)
        return self.norm(query)


class TokenEmbedding(nn.Module):
    def __init__(self, n_tokens: int, dim: int):
        super().__init__()
        self.embedding = nn.Embedding(n_tokens, dim)
        self.dim = dim

    def forward(self, tokens):
        return math.sqrt(self.dim) * self.embedding(tokens)


class PARSeq(nn.Module):
    """PARSeq-S. Tokens: 0 = <eos>, 1..n = our characters (same ids as Charset.encode), n+1 = <bos>,
    n+2 = <pad>. The head predicts <eos> and the characters (never <bos>/<pad>)."""

    def __init__(self, charset: Charset, img_size=(32, 256), max_label_length: int = 64, embed_dim: int = 384,
                 enc_depth: int = 12, enc_heads: int = 6, dec_depth: int = 1, dec_heads: int = 12,
                 mlp_ratio: int = 4, dropout: float = 0.1, refine_iters: int = 1, max_gen_perms: int = 6,
                 zero_shot: bool = False):
        super().__init__()
        from timm.models.vision_transformer import VisionTransformer

        self.charset = charset
        self.img_size = tuple(img_size)
        self.max_label_length = max_label_length
        self.refine_iters = refine_iters
        self.max_gen_perms = max_gen_perms
        self.zero_shot = zero_shot
        n = len(charset.chars)
        self.eos_id, self.bos_id, self.pad_id = 0, n + 1, n + 2
        self.encoder = VisionTransformer(img_size=self.img_size, patch_size=PATCH, embed_dim=embed_dim,
                                         depth=enc_depth, num_heads=enc_heads, mlp_ratio=mlp_ratio, qkv_bias=True,
                                         num_classes=0, global_pool="", class_token=False)
        self.decoder = Decoder(embed_dim, dec_heads, embed_dim * mlp_ratio, dec_depth, dropout)
        self.head = nn.Linear(embed_dim, n + 1)
        self.text_embed = TokenEmbedding(n + 3, embed_dim)
        self.pos_queries = nn.Parameter(torch.empty(1, max_label_length + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        self.rng = np.random.default_rng(0)
        nn.init.trunc_normal_(self.pos_queries, std=0.02)
        for m in [self.head, self.text_embed.embedding, *self.decoder.modules()]:
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    # -- pretrained weights -------------------------------------------------------------------
    def load_pretrained(self, state: dict | None = None) -> list[str]:
        """Copies the released checkpoint in, mapped to our alphabet and geometry. Returns the
        characters of ours it had no row for."""
        from timm.layers import resample_abs_pos_embed

        if state is None:
            state = torch.hub.load_state_dict_from_url(WEIGHTS_URL, map_location="cpu", check_hash=True,
                                                       weights_only=True)
        old = {c: i + 1 for i, c in enumerate(PRETRAINED_CHARSET)}
        old_eos, old_bos, old_pad = 0, len(PRETRAINED_CHARSET) + 1, len(PRETRAINED_CHARSET) + 2
        missing = [c for c in self.charset.chars if c not in old]
        own = self.state_dict()
        new = {k: v for k, v in state.items() if k not in ("head.weight", "head.bias", "text_embed.embedding.weight",
                                                            "pos_queries", "encoder.pos_embed")}
        grid_old = [s // p for s, p in zip(PRETRAINED_IMG, PATCH)]
        grid_new = [s // p for s, p in zip(self.img_size, PATCH)]
        new["encoder.pos_embed"] = (state["encoder.pos_embed"] if grid_old == grid_new else
                                    resample_abs_pos_embed(state["encoder.pos_embed"], grid_new, grid_old,
                                                           num_prefix_tokens=0))
        pq = own["pos_queries"].clone()
        k = min(pq.shape[1], state["pos_queries"].shape[1])
        pq[:, :k] = state["pos_queries"][:, :k]
        new["pos_queries"] = pq
        hw, hb, emb = own["head.weight"].clone(), own["head.bias"].clone(), own["text_embed.embedding.weight"].clone()
        rows = [(0, old_eos)] + [(i + 1, old[c]) for i, c in enumerate(self.charset.chars) if c in old]
        for r_new, r_old in rows:
            hw[r_new], hb[r_new] = state["head.weight"][r_old], state["head.bias"][r_old]
            emb[r_new] = state["text_embed.embedding.weight"][r_old]
        emb[self.bos_id] = state["text_embed.embedding.weight"][old_bos]
        emb[self.pad_id] = state["text_embed.embedding.weight"][old_pad]
        if self.zero_shot:  # characters the checkpoint never predicts stay unpredictable
            for c in missing:
                i = self.charset.index[c]
                hw[i], hb[i] = 0.0, -1e4
        new.update({"head.weight": hw, "head.bias": hb, "text_embed.embedding.weight": emb})
        self.load_state_dict(new, strict=True)
        return missing

    # -- core -----------------------------------------------------------------------------------
    def decoder_pass(self, tgt, memory, tgt_mask=None, tgt_padding_mask=None, tgt_query=None, tgt_query_mask=None):
        N, L = tgt.shape
        null_ctx = self.text_embed(tgt[:, :1])  # <bos>: the empty context, no position
        tgt_emb = self.pos_queries[:, :L - 1] + self.text_embed(tgt[:, 1:])
        tgt_emb = self.dropout(torch.cat([null_ctx, tgt_emb], dim=1))
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :L].expand(N, -1, -1)
        return self.decoder(self.dropout(tgt_query), tgt_emb, memory, tgt_query_mask, tgt_mask, tgt_padding_mask)

    def encode_text(self, texts: list[str], device) -> torch.Tensor:
        ids = [[self.bos_id] + self.charset.encode(t)[: self.max_label_length] + [self.eos_id] for t in texts]
        L = max(len(i) for i in ids)
        return torch.tensor([i + [self.pad_id] * (L - len(i)) for i in ids], device=device)

    def gen_perms(self, tgt: torch.Tensor) -> torch.Tensor:
        """K/2 character orders and their mirrors; the first two are left-to-right and right-to-left."""
        n_chars = tgt.shape[1] - 2
        dev = tgt.device
        if n_chars == 1:
            return torch.arange(3, device=dev).unsqueeze(0)
        perms = [torch.arange(n_chars, device=dev)]
        max_perms = math.factorial(n_chars) // 2
        n_gen = min(self.max_gen_perms // 2, max_perms)
        if n_chars < 5:
            selector = [0, 3, 4, 6, 9, 10, 12, 16, 17, 18, 19, 21] if n_chars == 4 else list(range(max_perms))
            pool = torch.as_tensor(list(permutations(range(n_chars), n_chars)), device=dev)[selector][1:]
            perms = torch.stack(perms)
            if len(pool):
                i = self.rng.choice(len(pool), size=n_gen - len(perms), replace=False)
                perms = torch.cat([perms, pool[i]])
        else:
            perms += [torch.randperm(n_chars, device=dev) for _ in range(n_gen - 1)]
            perms = torch.stack(perms)
        perms = torch.stack([perms, perms.flip(-1)]).transpose(0, 1).reshape(-1, n_chars)
        bos = perms.new_zeros((len(perms), 1))
        eos = perms.new_full((len(perms), 1), n_chars + 1)
        perms = torch.cat([bos, perms + 1, eos], dim=1)
        if len(perms) > 1:  # right-to-left, <eos> first (null context: learns <eos> without left context)
            perms[1, 1:] = n_chars + 1 - torch.arange(n_chars + 1, device=dev)
        return perms

    @staticmethod
    def perm_masks(perm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Boolean masks (True = can't attend): a position sees only what comes before it in the order."""
        sz = perm.shape[0]
        rank = torch.empty_like(perm)
        rank[perm] = torch.arange(sz, device=perm.device)
        mask = rank.unsqueeze(0) > rank.unsqueeze(1)  # [query, key]: key comes later in the order
        content = mask[:-1, :-1]
        query = (mask | torch.eye(sz, dtype=torch.bool, device=perm.device))[1:, :-1]
        return content, query

    # -- common interface (train.py / eval.py) -------------------------------------------------
    def loss(self, x: torch.Tensor, widths: torch.Tensor, texts: list[str]) -> torch.Tensor:
        """Permutation language modelling loss (cross entropy averaged over the K orders)."""
        tgt = self.encode_text(texts, x.device)
        memory = self.encoder.forward_features(x)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        pad_mask = (tgt_in == self.pad_id) | (tgt_in == self.eos_id)
        loss, numel = 0.0, 0
        n = (tgt_out != self.pad_id).sum().item()
        for i, perm in enumerate(self.gen_perms(tgt) if self.training else [torch.arange(tgt.shape[1], device=x.device)]):
            content_mask, query_mask = self.perm_masks(perm)
            out = self.decoder_pass(tgt_in, memory, content_mask, pad_mask, tgt_query_mask=query_mask)
            logits = self.head(out).float().flatten(end_dim=1)
            loss = loss + n * F.cross_entropy(logits, tgt_out.flatten(), ignore_index=self.pad_id)
            numel += n
            if i == 1:  # after the two "canonical" orders, <eos> isn't predicted again
                tgt_out = torch.where(tgt_out == self.eos_id, self.pad_id, tgt_out)
                n = (tgt_out != self.pad_id).sum().item()
        return loss / numel

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Greedy autoregressive decoding, then ``refine_iters`` cloze refinements. N x steps x classes."""
        bs, dev = x.shape[0], x.device
        steps = self.max_label_length + 1
        memory = self.encoder.forward_features(x)
        pos_queries = self.pos_queries[:, :steps].expand(bs, -1, -1)
        tgt_mask = query_mask = torch.triu(torch.ones(steps, steps, dtype=torch.bool, device=dev), 1)
        tgt_in = torch.full((bs, steps), self.pad_id, dtype=torch.long, device=dev)
        tgt_in[:, 0] = self.bos_id
        logits = []
        for i in range(steps):
            j = i + 1
            out = self.decoder_pass(tgt_in[:, :j], memory, tgt_mask[:j, :j], tgt_query=pos_queries[:, i:j],
                                    tgt_query_mask=query_mask[i:j, :j])
            p = self.head(out)
            logits.append(p)
            if j < steps:
                tgt_in[:, j] = p.squeeze(1).argmax(-1)
                if (tgt_in == self.eos_id).any(dim=-1).all():
                    break
        logits = torch.cat(logits, dim=1)
        if self.refine_iters:
            query_mask = query_mask.clone()
            query_mask[torch.triu(torch.ones(steps, steps, dtype=torch.bool, device=dev), 2)] = False
            bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=dev)
            for _ in range(self.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
                pad = (tgt_in == self.eos_id).int().cumsum(-1) > 0
                L = tgt_in.shape[1]
                out = self.decoder_pass(tgt_in, memory, tgt_mask[:L, :L], pad, pos_queries[:, :L],
                                        query_mask[:L, :L])
                logits = self.head(out)
        return logits

    @torch.no_grad()
    def decode(self, x: torch.Tensor, widths: torch.Tensor | None = None) -> list[str]:
        out = []
        for ids in self.logits(x).argmax(-1).cpu().tolist():
            s = []
            for i in ids:
                if i == self.eos_id:
                    break
                s.append(self.charset.chars[i - 1])
            out.append("".join(s[: self.max_label_length]))
        return out
