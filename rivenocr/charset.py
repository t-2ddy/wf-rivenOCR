"""The recognisers' alphabet: rivenocr/charset.txt, with index 0 kept for the CTC blank."""

from __future__ import annotations

from pathlib import Path

DEFAULT = Path(__file__).parent / "charset.txt"


class Charset:
    def __init__(self, chars: str):
        assert len(set(chars)) == len(chars), "charset has repeated characters"
        self.chars = chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}  # 0 = blank

    @classmethod
    def load(cls, path: str | Path = DEFAULT) -> "Charset":
        return cls(Path(path).read_text(encoding="utf-8").rstrip("\n"))

    def __len__(self) -> int:
        return len(self.chars) + 1  # with the blank

    def encode(self, text: str) -> list[int]:
        """Characters outside the charset are dropped (none in our labels)."""
        return [self.index[c] for c in text if c in self.index]

    def decode_ctc(self, ids) -> str:
        """Greedy CTC: merge repeats, drop blanks."""
        out, prev = [], 0
        for i in ids:
            i = int(i)
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)
