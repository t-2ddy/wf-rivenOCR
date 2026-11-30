#!/usr/bin/env bash
# Sensitivity: every engine on one split under three one-factor sweeps (all post-processing levels):
#   resolution  --scale 0.75, 0.5           (1440p card captured at 1080p / 720p)
#   fade-in     --fade 0.5 .. 0.1 --noise 10  (card blended toward its background, under capture noise:
#                                             fade alone changes little, every engine stretches contrast)
#   noise       --noise 10 .. 60              (Gaussian, sigma in grey levels)
# The undegraded point is the plain run (scripts/models.sh, scripts/baselines.sh).
# The fade and noise levels were chosen on val with a probe (runs/eval_probe/, figures/sensitivity_probe_val.md),
# then fixed for test:
#   bash scripts/sensitivity.sh test
#   SCALES="" FADES="0.5 0.2" NOISES="" OUT=runs/eval_probe bash scripts/sensitivity.sh val     (a probe)
set -euo pipefail
split=${1:-test}
py=${PYTHON:-venv/Scripts/python}
out=${OUT:-runs/eval}
scales=${SCALES-0.75 0.5}
fades=${FADES-0.5 0.3 0.2 0.1}
fade_noise=${FADE_NOISE-10}
noises=${NOISES-10 20 40 60}
models=${MODELS-crnn crnn_real crnn_synth parseq parseq_zeroshot}
# engine:prep -- Tesseract as chosen on val (lotus2), raw, and Lotus's four copies + vote; Windows the same way
baselines=${BASELINES-tesseract:lotus2 tesseract:raw tesseract:lotus windows:simple windows:lotus}

conds=()
for s in $scales; do conds+=("--scale $s"); done
for f in $fades; do conds+=("--fade $f --noise $fade_noise"); done
for n in $noises; do conds+=("--noise $n"); done

for c in "${conds[@]}"; do
  for m in $models; do
    "$py" eval.py --model "runs/$m/best.pt" --split "$split" $c --postprocess all --out "$out"
  done
  for b in $baselines; do
    "$py" eval.py --baseline "${b%%:*}" --prep "${b##*:}" --split "$split" $c --postprocess all --out "$out"
  done
done
