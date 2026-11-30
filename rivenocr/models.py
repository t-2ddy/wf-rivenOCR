"""Text-line recognisers.

CRNN (Shi, Bai & Yao, 2015): a VGG-style CNN turns a 32 px tall line into a sequence of
feature columns (one per 4 px of width), a 2-layer BiLSTM reads the sequence, and a linear
layer scores every character (plus the CTC blank) at every column. Trained with CTC loss,
decoded greedily. Written from scratch for this project.

PARSeq (pretrained, fine-tuned) lives in rivenocr/parseq.py. Both share one interface, which
train.py and eval.py use:

    model.loss(x, widths, texts) -> scalar training loss for a padded batch
    model.decode(x, widths)      -> list of predicted strings
"""

from __future__ import annotations

import torch
from torch import nn

from rivenocr.charset import Charset


def _conv(cin: int, cout: int, bn: bool = True) -> list[nn.Module]:
    layers: list[nn.Module] = [nn.Conv2d(cin, cout, 3, padding=1, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU(inplace=True))
    return layers


class CRNN(nn.Module):
    def __init__(self, charset: Charset, img_height: int = 32, hidden: int = 256, in_ch: int = 3):
        super().__init__()
        self.charset = charset
        n_classes = len(charset)  # characters + the CTC blank
        assert img_height == 32, "the CNN below collapses exactly 32 px of height"
        self.cnn = nn.Sequential(
            *_conv(in_ch, 64), nn.MaxPool2d(2, 2),                       # 16 x W/2
            *_conv(64, 128), nn.MaxPool2d(2, 2),                         # 8 x W/4
            *_conv(128, 256), *_conv(256, 256), nn.MaxPool2d((2, 1)),    # 4 x W/4
            *_conv(256, 512), *_conv(512, 512), nn.MaxPool2d((2, 1)),    # 2 x W/4
            nn.Conv2d(512, 512, (2, 1), bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),  # 1 x W/4
        )
        self.rnn = nn.LSTM(512, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.head = nn.Linear(2 * hidden, n_classes)

    @staticmethod
    def out_lengths(widths: torch.Tensor) -> torch.Tensor:
        """Sequence length the CNN produces for each input width (two 2x poolings)."""
        return widths // 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: N x 3 x 32 x W -> logits N x T x classes, T = W // 4."""
        f = self.cnn(x).squeeze(2).transpose(1, 2)  # N x T x 512
        f, _ = self.rnn(f)
        return self.head(f)

    def loss(self, x: torch.Tensor, widths: torch.Tensor, texts: list[str]) -> torch.Tensor:
        logits = self(x)
        log_probs = logits.float().log_softmax(2).transpose(0, 1)  # T x N x C
        in_lens = self.out_lengths(widths).clamp(max=logits.shape[1])
        targets = [torch.tensor(self.charset.encode(t), dtype=torch.long) for t in texts]
        tgt_lens = torch.tensor([len(t) for t in targets])
        return nn.functional.ctc_loss(log_probs, torch.cat(targets), in_lens, tgt_lens, blank=0, zero_infinity=True)

    @torch.no_grad()
    def decode(self, x: torch.Tensor, widths: torch.Tensor) -> list[str]:
        """Greedy CTC over each line's own columns (padding ignored)."""
        logits = self(x)
        lens = self.out_lengths(widths)
        return [self.charset.decode_ctc(ids[: lens[k]]) for k, ids in enumerate(logits.argmax(2).cpu())]


def build(cfg: dict, charset: Charset, pretrained: bool = False) -> nn.Module:
    """The config's model. pretrained=True loads released weights where the model has them
    (PARSeq); checkpoints of ours are loaded by the caller with load_state_dict."""
    m = cfg["model"]
    if m["kind"] == "crnn":
        return CRNN(charset, m.get("img_height", 32), m.get("hidden", 256))
    if m["kind"] == "parseq":
        from rivenocr.parseq import PRETRAINED_IMG, PRETRAINED_MAX_LEN, PARSeq

        zs = m.get("zero_shot", False)
        model = PARSeq(charset, PRETRAINED_IMG if zs else m.get("img_size", (32, 256)),
                       PRETRAINED_MAX_LEN if zs else m.get("max_label_length", 64),
                       refine_iters=m.get("refine_iters", 1), zero_shot=zs)
        if pretrained and m.get("pretrained"):
            missing = model.load_pretrained()
            print(f"loaded pretrained PARSeq; new rows for {missing!r}" + (" (switched off: zero-shot)" if zs else ""))
        return model
    raise ValueError(f"unknown model kind {m['kind']!r}")


def input_size(cfg: dict) -> tuple[int, int | None]:
    """(height, fixed width or None). CRNN keeps each line's aspect ratio; PARSeq stretches every
    line to one size, as it was pretrained."""
    m = cfg["model"]
    if m["kind"] == "parseq":
        h, w = (32, 128) if m.get("zero_shot") else m.get("img_size", (32, 256))
        return h, w
    return m.get("img_height", 32), None


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
