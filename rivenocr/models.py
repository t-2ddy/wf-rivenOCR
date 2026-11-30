"""Text-line recognisers.

CRNN (Shi, Bai & Yao, 2015): a VGG-style CNN turns a 32 px tall line into a sequence of
feature columns (one per 4 px of width), a 2-layer BiLSTM reads the sequence, and a linear
layer scores every character (plus the CTC blank) at every column. Trained with CTC loss,
decoded greedily. Written from scratch for this project.
"""

from __future__ import annotations

import torch
from torch import nn


def _conv(cin: int, cout: int, bn: bool = True) -> list[nn.Module]:
    layers: list[nn.Module] = [nn.Conv2d(cin, cout, 3, padding=1, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU(inplace=True))
    return layers


class CRNN(nn.Module):
    def __init__(self, n_classes: int, img_height: int = 32, hidden: int = 256, in_ch: int = 3):
        super().__init__()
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


def build(cfg: dict, n_classes: int) -> nn.Module:
    m = cfg["model"]
    if m["kind"] == "crnn":
        return CRNN(n_classes, m.get("img_height", 32), m.get("hidden", 256))
    raise ValueError(f"unknown model kind {m['kind']!r}")


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
