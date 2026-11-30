#!/usr/bin/env bash
# Data-size ablation: the CRNN (synthetic -> real) and PARSeq (50/50 real/synthetic) trained on
# 250 / 500 / 1,000 real lines (whole cards, seed 0, nested subsets), then scored on val and test.
# "All" is the main runs (runs/crnn, runs/parseq); 0 real lines is runs/crnn_synth.
#   bash scripts/datasize.sh                 (~45 min on an RTX 5070 Ti)
# Each training run logs to runs/<name>.stdout.log.
set -euo pipefail
py=${PYTHON:-venv/Scripts/python}
out=${OUT:-runs/eval}
for cfg in crnn parseq; do
  for n in ${SIZES:-250 500 1000}; do
    name="${cfg}_n${n}"
    if [ ! -f "runs/$name/last.pt" ]; then
      # train.py can exit non-zero after it has finished (a CUDA teardown quirk on Windows, exit 127):
      # a run counts as done when its last.pt exists
      "$py" train.py --config "configs/$cfg.yaml" --real-lines "$n" > "runs/$name.stdout.log" 2>&1 || true
      [ -f "runs/$name/last.pt" ] || { echo "training $name failed: see runs/$name.stdout.log"; exit 1; }
    fi
    for split in val test; do
      "$py" eval.py --model "runs/$name/best.pt" --split "$split" --postprocess all --out "$out"
    done
  done
done
