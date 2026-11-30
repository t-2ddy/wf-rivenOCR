"""Evaluates a trained model or a classical baseline on a data split.

    python eval.py --model runs/crnn/best.pt --split test
    python eval.py --baseline tesseract --split test
    python eval.py --baseline tesseract --split test --no-postprocess --brightness 0.55

Writes CER, per-stat exact match and whole-card accuracy to runs/eval/<name>.json.
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="checkpoint from train.py")
    src.add_argument("--baseline", choices=["tesseract", "lotus"], help="classical baseline")
    p.add_argument("--split", default="test", choices=["train", "val", "test", "lotus-regression"])
    p.add_argument("--no-postprocess", action="store_true", help="ablation: skip stat-name matching and number fixes")
    p.add_argument("--brightness", type=float, default=1.0, help="dim cards to this level (robustness test)")
    args = p.parse_args()

    raise NotImplementedError(f"evaluation is not written yet ({args})")


if __name__ == "__main__":
    main()
