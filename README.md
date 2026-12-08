# wf-rivenOCR

Reading riven mod cards from Warframe screenshots: classical OCR against learned text
recognizers, with and without domain-aware post-processing.

Final project for *Visual Perception and Learning*. The capture side lives in the
[Lotus companion app](https://github.com/t-2ddy/Lotus-Warframe-Companion-App); this repo
holds the dataset tools, training, evaluation and the report.

Schedule, stages and gates: [`PLAN.md`](PLAN.md).

## What is compared

| Model | Kind | Notes |
| --- | --- | --- |
| Tesseract 5 | Classical baseline | Raw crop, our preprocessing, or Lotus's four copies + vote |
| Windows OCR | Classical baseline | What Lotus uses; same inputs as Tesseract (Windows only) |
| CRNN (CNN + BiLSTM + CTC) | Deep, from scratch | Pretrained on synthetic lines, fine-tuned on real ones |
| PARSeq | Deep, pretrained | Released scene-text weights, fine-tuned on real + synthetic lines (50/50 batches); zero-shot as a reference |

Every model's output goes through the same post-processor (stat-name matching and
number fixes), which is switched on and off as an ablation.

**Metrics:** character error rate (CER), exact match per stat (rare stats apart), whole-card
accuracy and ms per line; sensitivity to capture resolution (100 / 75 / 50%), a card still
fading in (under capture noise) and pixel noise; accuracy against the number of real training
lines. Every system's input and post-processing level is chosen on val; test and the
regression screenshots are only scored.

## Setup

Requires Windows or Linux, Python 3.12+, and an NVIDIA GPU for training. Evaluation also
runs on CPU.

```powershell
py -m venv venv
venv\Scripts\activate
# RTX 50-series (Blackwell) needs PyTorch 2.7+ built for CUDA 12.8 or later:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
python scripts/check_cuda.py
```

To reproduce the exact versions used for the report instead:
`pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128`

Tesseract is a separate install: on Windows use the UB Mannheim build and make sure
`tesseract` is on `PATH`.

## Data

The dataset is not in git. See [`data/README.md`](data/README.md) for the layout and how
to get it. In short:

1. Capture cards in game: `python tools/capture_cards.py`, then open riven links in chat.
   Quit Lotus/AlecaFrame/DebugView first (only one program can read the game's log).
2. Draft and review labels: `python tools/draft_labels.py data/raw`, then
   `python tools/review_labels.py data/raw`
3. Optional second test set, Lotus's regression screenshots:
   `python tools/import_regression.py`, then
   `python tools/review_labels.py data/regression --labels data/regression_labels.jsonl`
4. Build the split (by card, never by image), the line crops and the stat coverage table:
   `python tools/make_splits.py --seed 0`
5. Render synthetic lines: `python tools/render_synthetic.py --count 50000`

## Reproducing the results

```powershell
python train.py --config configs/crnn.yaml --overfit 50   # sanity check: memorises 50 lines
python train.py --config configs/crnn.yaml          # synthetic pretrain -> real fine-tune (~10 min)
python train.py --config configs/crnn_real.yaml     # ablation: real lines only
python train.py --config configs/crnn_synth.yaml    # ablation: synthetic lines only
python train.py --config configs/parseq.yaml --overfit 50 # sanity check for PARSeq too
python train.py --config configs/parseq.yaml --zero-shot  # released PARSeq weights, no training (reference)
python train.py --config configs/parseq.yaml        # fine-tune PARSeq on real + synthetic lines
python eval.py --model runs/crnn/best.pt --split test --postprocess all
python eval.py --model runs/parseq/best.pt --split test --postprocess all
python eval.py --baseline tesseract --split test --prep raw
python eval.py --baseline windows --split test --prep lotus
python eval.py --baseline tesseract --split regression --prep raw
python eval.py --model runs/crnn/best.pt --split test --scale 0.5   # sensitivity: 720p-sized crops
python -m pytest tests          # Lotus preprocessing port, CTC decoding, PARSeq port, post-processor, Stage 5
python visualize.py --runs runs/ --out figures/
```

Every experiment in the report, as scripts (Git Bash on Windows; each eval scores all three
post-processing levels):

```bash
bash scripts/baselines.sh val          # Tesseract / Windows OCR x every input (also: test, regression)
bash scripts/models.sh                 # every trained model on val, test, regression (+ Lotus's copies)
bash scripts/datasize.sh               # CRNN and PARSeq on 250 / 500 / 1,000 real lines (~45 min)
# bash scripts/seeds.sh                # optional, not run for the report: seeds 1 and 2 (~2 h)
bash scripts/sensitivity.sh test       # resolution, fade-in + noise, noise (levels chosen on val)
python visualize.py                    # every table and figure in figures/
```

`visualize.py` picks each system's input and post-processing level on val, then writes the
results tables (`table_*.md/.csv/.tex`), the sensitivity, data-size and training-curve plots, the
card grid and the failure cases (causes in `report/failure_causes.yaml`).

PARSeq is our port of the authors' model code (`rivenocr/parseq.py`, no pytorch-lightning
needed); its released weights (91 MB) are downloaded to the torch hub cache on first use.

Every run writes its config, seed, metrics per epoch and checkpoints to `runs/<name>/`.
`runs/eval/<name>/metrics.json` records the eval command, the checkpoint (whose run folder holds
the config and seed) and the degradation settings.

## Trying it in game

`tools/live_read.py` reads riven cards live with the trained models. It is a demo, not an
evaluation, and writes nothing to `runs/`. Quit Lotus/AlecaFrame/DebugView, start the game, then:

```powershell
python tools/live_read.py                                         # fine-tuned PARSeq + Tesseract
python tools/live_read.py --model runs/parseq/best.pt --model runs/crnn/best.pt
python tools/live_read.py --save data/live                        # also keep each card
python tools/live_read.py --cards data/regression                 # offline, against the labels
```

Open riven links in chat. Each card is read once it has faded in, using the same trigger as
`capture_cards.py`. Tesseract finds the line boxes, as in the drafts, and every reader reads
the crops with the rules post-processor. Lines where the readers disagree are marked `!`.
Unlike `eval.py`, which scores ground-truth line crops, a line the box finder misses or adds
counts here.

## Layout

```
assets/fonts/   Roboto (SIL OFL), the game's UI font, for synthetic lines
configs/        training configs (one per model / experiment)
data/           dataset (not in git), see data/README.md
rivenocr/       shared library code: data loading, models, metrics, post-processing
tools/          dataset tools: capture, drafts, label review, regression import, splits, synthetic rendering;
                live_read.py reads cards in game with the trained models
tests/          checks (Lotus preprocessing port, CTC, PARSeq masks, post-processor, degradations, subsampling)
scripts/        setup check and the experiment scripts (baselines, models, datasize, seeds, sensitivity)
train.py        training entry point
eval.py         evaluation entry point (models and baselines)
visualize.py    figures and tables for the report
report/         LaTeX report; failure_causes.yaml (the failure cases and their causes)
runs/           training outputs (not in git)
figures/        generated figures (not in git)
```

## Data policy

Only card crops and their text labels are released. No account data, inventory data,
logs or player names. Capture is screenshot-only: nothing reads or modifies game memory.

Warframe and riven mods are property of Digital Extremes. This is a non-commercial
research project.
