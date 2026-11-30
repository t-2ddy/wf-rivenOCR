#!/usr/bin/env bash
# Every classical baseline setting on one split: engine x input, each scored with all three
# post-processing levels.
#   bash scripts/baselines.sh test            (or: regression, val)
#   OUT=runs/eval_x ENGINES=windows bash scripts/baselines.sh regression
set -euo pipefail
split=${1:-test}
out=${OUT:-runs/eval}
py=${PYTHON:-venv/Scripts/python}
for engine in ${ENGINES:-tesseract windows}; do
  for prep in raw simple lotus lotus0 lotus1 lotus2 lotus3; do
    "$py" eval.py --baseline "$engine" --split "$split" --prep "$prep" --postprocess all --out "$out" | grep -v "by kind"
  done
done
