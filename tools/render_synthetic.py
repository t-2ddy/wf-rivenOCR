"""Renders synthetic riven text lines (stat names, values, riven names) over card backgrounds.

    python tools/render_synthetic.py --count 50000
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--count', type=int, default=50000)
    p.add_argument('--out', default='data/synthetic')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    raise NotImplementedError(f"render_synthetic.py is not written yet ({args})")


if __name__ == "__main__":
    main()
