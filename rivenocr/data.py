"""Line-crop datasets for training: real lines (data/lines) and synthetic lines (data/synthetic).

Every crop is resized to a fixed height keeping its aspect ratio (CRNN) or stretched to one fixed
size (PARSeq, as it was pretrained); a batch is padded on the right to its widest crop. Augmentations (training only, from the config's ``augment`` block) imitate
what changes between captures: brightness (a card still fading in), resolution (scale down and
back up), blur, JPEG compression and a pixel or two of misplacement.
"""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from rivenocr.charset import Charset


def load_records(root: str | Path, split: str | None = None) -> list[dict]:
    """lines.jsonl rows of a real split (data/lines) or of the synthetic set (split=None)."""
    root = Path(root)
    rows = [json.loads(l) for l in (root / "lines.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    base = root.parent if split is not None else root  # real paths are relative to data/
    for r in rows:
        r["file"] = str(base / r["path"])
    return rows


def subsample_by_card(records: list[dict], n_lines: int, seed: int) -> list[dict]:
    """Whole cards, in an order shuffled by ``seed``, added while the total stays within ``n_lines``
    (at least one card). Nested: a smaller ``n_lines`` with the same seed keeps a subset of the cards."""
    cards: dict[str, list[dict]] = {}
    for r in records:
        cards.setdefault(r["card_id"], []).append(r)
    ids = sorted(cards)
    random.Random(seed).shuffle(ids)
    out: list[dict] = []
    for cid in ids:
        if out and len(out) + len(cards[cid]) > n_lines:
            break
        out += cards[cid]
    return out


def repeat_to(records: list[dict], n: int) -> list[dict]:
    """The records repeated (in order) to length ``n``: a subsampled set keeps the full set's epoch size."""
    k = -(-n // max(len(records), 1))
    return (records * k)[:n]


class Augment:
    def __init__(self, cfg: dict | None, rng: random.Random):
        self.cfg = cfg or {}
        self.rng = rng

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        c, rng = self.cfg, self.rng
        if "scale" in c:  # resolution: down and back up
            s = rng.uniform(*c["scale"])
            if s < 1:
                h, w = rgb.shape[:2]
                small = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
                rgb = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if "shift" in c:  # box misplaced by a pixel or two
            m = c["shift"]
            dx, dy = rng.randint(-m, m), rng.randint(-m, m)
            rgb = np.roll(rgb, (dy, dx), axis=(0, 1))
        if "blur_sigma" in c:
            sigma = rng.uniform(*c["blur_sigma"])
            if sigma > 0.2:
                rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
        if "brightness" in c:
            rgb = np.clip(rgb.astype(np.float32) * rng.uniform(*c["brightness"]), 0, 255).astype(np.uint8)
        if "jpeg_quality" in c:
            q = rng.randint(*c["jpeg_quality"])
            if q < 100:
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="JPEG", quality=q)
                rgb = np.array(Image.open(buf).convert("RGB"))
        return rgb


class LineDataset(Dataset):
    def __init__(self, records: list[dict], charset: Charset, height: int = 32, max_width: int = 512,
                 augment: dict | None = None, seed: int = 0, fixed_width: int | None = None):
        self.records, self.charset = records, charset
        self.height, self.max_width, self.fixed_width = height, max_width, fixed_width
        self.augment_cfg, self.seed = augment, seed
        self._aug = None

    def __len__(self) -> int:
        return len(self.records)

    def image(self, rgb: np.ndarray) -> torch.Tensor:
        h, w = rgb.shape[:2]
        nw = self.fixed_width or min(self.max_width, max(8, round(w * self.height / h)))
        rgb = cv2.resize(rgb, (nw, self.height), interpolation=cv2.INTER_AREA if h > self.height else cv2.INTER_LINEAR)
        return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(127.5).sub_(1.0)

    def __getitem__(self, i: int):
        r = self.records[i]
        rgb = np.array(Image.open(r["file"]).convert("RGB"))
        if self.augment_cfg:
            if self._aug is None:  # one generator per worker process
                info = torch.utils.data.get_worker_info()
                self._aug = Augment(self.augment_cfg, random.Random(self.seed * 1000 + (info.id if info else 0)))
            rgb = self._aug(rgb)
        return self.image(rgb), r["text"], i


class MixedBatches(Sampler):
    """Batch indices into ConcatDataset([a, b]): every batch takes ``round(batch * ratio_b)`` items
    from b and the rest from a, each drawn from its own reshuffled pass. ``steps`` batches per epoch."""

    def __init__(self, n_a: int, n_b: int, batch: int, ratio_b: float, steps: int, seed: int = 0):
        self.n_a, self.n_b, self.steps = n_a, n_b, steps
        self.k_b = round(batch * ratio_b)
        self.k_a = batch - self.k_b
        self.gen = torch.Generator().manual_seed(seed)
        self._a, self._b = iter(()), iter(())

    def _take(self, which: str, k: int) -> list[int]:
        out = []
        while len(out) < k:
            try:
                out.append(next(getattr(self, which)))
            except StopIteration:  # start a fresh shuffled pass
                n = self.n_a if which == "_a" else self.n_b
                setattr(self, which, iter(torch.randperm(n, generator=self.gen).tolist()))
        return out

    def __iter__(self):
        for _ in range(self.steps):
            yield self._take("_a", self.k_a) + [self.n_a + i for i in self._take("_b", self.k_b)]

    def __len__(self) -> int:
        return self.steps


WIDTH_STEP = 32  # batches are padded to a multiple of this, so the GPU sees few distinct shapes


def collate(batch):
    imgs, texts, idx = zip(*batch)
    width = -(-max(im.shape[2] for im in imgs) // WIDTH_STEP) * WIDTH_STEP
    out = torch.full((len(imgs), 3, imgs[0].shape[1], width), -1.0)  # pad with black
    for k, im in enumerate(imgs):
        out[k, :, :, :im.shape[2]] = im
    widths = torch.tensor([im.shape[2] for im in imgs])
    return out, widths, list(texts), list(idx)
