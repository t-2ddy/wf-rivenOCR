"""Shows each captured card next to its draft label for correction.

    python tools/review_labels.py data/raw

Writes reviewed labels to data/labels.jsonl. Every test card must end up checked.
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('raw', help='folder of Lotus captures')
    args = p.parse_args()

    raise NotImplementedError(f"review_labels.py is not written yet ({args})")


if __name__ == "__main__":
    main()
