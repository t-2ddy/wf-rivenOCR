#!/usr/bin/env bash
# Extra seeds for the data-size ablation (and with it a second and third run of the main CRNN and
# PARSeq): train.py --seed S changes the initialisation, the batch order, the augmentation and, with
# --real-lines, which cards are kept. Runs are named <model>_s<S> and <model>_s<S>_n<N>; each is scored
# on val and test. Seed 0 is scripts/datasize.sh and the main runs. crnn_synth (0 real lines) gets
# full runs only.
#   bash scripts/seeds.sh                    (seeds 1 and 2: ~2 h on an RTX 5070 Ti)
#   SEEDS=3 MODELS=parseq bash scripts/seeds.sh
set -euo pipefail
py=${PYTHON:-venv/Scripts/python}
out=${OUT:-runs/eval}
for seed in ${SEEDS:-1 2}; do
  for cfg in ${MODELS:-crnn parseq crnn_synth}; do
    sizes=${SIZES:-250 500 1000 all}
    if [ "$cfg" = crnn_synth ]; then sizes=all; fi
    for n in $sizes; do
      if [ "$n" = all ]; then name="${cfg}_s${seed}"; extra=(); else name="${cfg}_s${seed}_n${n}"; extra=(--real-lines "$n"); fi
      if [ ! -f "runs/$name/last.pt" ]; then
        # train.py can exit non-zero after finishing (CUDA teardown quirk on Windows): check last.pt
        "$py" train.py --config "configs/$cfg.yaml" --seed "$seed" "${extra[@]}" > "runs/$name.stdout.log" 2>&1 || true
        [ -f "runs/$name/last.pt" ] || { echo "training $name failed: see runs/$name.stdout.log"; exit 1; }
      fi
      for split in val test; do
        "$py" eval.py --model "runs/$name/best.pt" --split "$split" --postprocess all --out "$out"
      done
    done
  done
done
