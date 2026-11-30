"""Builds the report's figures and tables from finished runs.

    python visualize.py --runs runs/ --out figures/

Produces: training/validation curves, sensitivity plots (brightness, training-set size),
the results table and the failure-case image grids.
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs/")
    p.add_argument("--out", default="figures/")
    args = p.parse_args()

    raise NotImplementedError(f"figures are not written yet ({args})")


if __name__ == "__main__":
    main()
