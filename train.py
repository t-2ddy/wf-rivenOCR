"""Trains a text-line recognizer from a config.

    python train.py --config configs/crnn.yaml
"""

import argparse

from rivenocr.utils import load_config, run_dir, set_seed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config in configs/")
    p.add_argument("--seed", type=int, help="overrides the config's seed")
    args = p.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    set_seed(config["seed"])
    out = run_dir(config)
    print(f"Run '{config['name']}' -> {out}")

    raise NotImplementedError(f"training for model kind '{config['model']['kind']}' is not written yet")


if __name__ == "__main__":
    main()
