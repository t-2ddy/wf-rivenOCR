"""Splits cards into train / val / test by card_id (never by image) and cuts line crops.

    python tools/make_splits.py --seed 0
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--ratios', default='0.6,0.2,0.2')
    args = p.parse_args()

    raise NotImplementedError(f"make_splits.py is not written yet ({args})")


if __name__ == "__main__":
    main()
