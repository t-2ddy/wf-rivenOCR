"""The Python port of Lotus's preprocessing gives the same pixels as the Rust original."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from rivenocr.preprocess import lotus_variants

FIX = Path(__file__).parent / "fixtures"


def test_matches_lotus_pixel_for_pixel():
    rgb = np.array(Image.open(FIX / "lotus_text_box.png").convert("RGB"))
    want = json.loads((FIX / "lotus_variants_sha256.json").read_text())["variants"]
    for i, v in enumerate(lotus_variants(rgb)):
        w = want[str(i)]
        assert v.shape == (w["height"], w["width"])
        assert hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() == w["sha256"], f"variant {i}"
