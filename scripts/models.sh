#!/usr/bin/env bash
# Every trained model on val, test and regression (raw crops, all three post-processing levels),
# then the CRNN and PARSeq on Lotus's preprocessed copies (one copy each, and four + vote).
#   bash scripts/models.sh            (or: bash scripts/models.sh val test)
# Run with the GPU otherwise idle: ms/line is part of the results table.
set -euo pipefail
py=${PYTHON:-venv/Scripts/python}
out=${OUT:-runs/eval}
splits=${*:-val test regression}
for split in $splits; do
  for m in crnn crnn_real crnn_synth parseq parseq_zeroshot; do
    "$py" eval.py --model "runs/$m/best.pt" --split "$split" --postprocess all --out "$out" | grep -v "by kind"
  done
  for m in crnn parseq; do
    for prep in lotus lotus0 lotus1 lotus2 lotus3; do
      "$py" eval.py --model "runs/$m/best.pt" --split "$split" --prep "$prep" --postprocess all --out "$out" | grep -v "by kind"
    done
  done
done
