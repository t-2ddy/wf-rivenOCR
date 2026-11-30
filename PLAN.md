# Master plan

**Target finish:** Tue 25 Nov 2026 · **Checkup:** Fri 20 Nov · **Course deadline:** Mon 7 Dec

Each stage ends with a **gate**: a list of checks that must all pass before the next stage
starts. If a gate fails, fix it or take the stage's fallback. Don't skip ahead: every later
stage depends on the one before.

Checkup writeup: https://claude.ai/artifact/Qav6p8Jy9BSenT8vAeXYf3

---

## Stage 0: Environment (Wed 18 Nov)

**Goal:** a repo and GPU setup that can train.

- [x] `venv` created; PyTorch installed from the cu128 index; `pip install -r requirements.txt`; `pip install -e .`
- [x] Tesseract installed and on `PATH`
- [x] First commit pushed (license still undecided)

**Gate**

- [x] `python scripts/check_cuda.py` passes on the RTX 5070 Ti (torch 2.11.0+cu128, compute 12.0, 15.9 GB)
- [x] `tesseract --version` works (5.4.0; pytesseract finds it)
- [x] `requirements.lock.txt` frozen and committed

**Fallback:** if a package won't install on Python 3.14, install Python 3.12 and rebuild the venv.

---

## Stage 1: Capture tool + classical baselines (Wed 18 – Thu 19 Nov)

**Goal:** a way to collect labelled cards fast, and baseline numbers for the checkup.

- [ ] Lotus: capture hotkey saves `card.png`, `draft.json` (reading + OCR word/line boxes), `meta.json` (resolution, UI scale, source, inventory match) to a dataset folder
- [ ] `tools/review_labels.py`: image beside draft label, accept / fix / skip, writes `data/labels.jsonl`
- [ ] Python port of Lotus preprocessing (four contrast-stretched copies + 2× upscale)
- [ ] `eval.py --baseline tesseract` on the 70 Lotus regression screenshots
- [ ] Lotus Windows OCR results imported (138/140 images, 79/81 text, run 18 Nov)

**Gate**

- [ ] 10 test captures go hotkey → review → `labels.jsonl` with no manual file editing
- [ ] Reviewing one card takes ≤ 15 s
- [ ] Tesseract baseline numbers exist (with and without preprocessing) for the checkup

**Fallback:** if the hotkey isn't ready by Thursday evening, capture with Lotus's existing overlay debug BMPs and label from scratch in the review tool.

---

## Stage 2: Dataset (Thu 19 – Fri 20 Nov)

**Goal:** a labelled, split, line-cropped dataset.

| Target | Minimum |
| --- | --- |
| 250 unique cards | 150 |
| 2 captures per card (second resolution or UI scale) | 1 |
| ≈ 2,500 line crops | ≈ 900 |

- [ ] Collect from trade-chat riven links, own rivens, rerolls
- [ ] `tools/make_splits.py`: 60/20/20 **by card_id**; Lotus regression set goes to test only
- [ ] Line crops cut from reviewed boxes
- [ ] Every test card hand-checked (`checked: true`)
- [ ] Checkup writeup submitted (Fri 20 Nov), with Stage 1 baseline numbers

**Gate**

- [ ] No `card_id` appears in two splits (script asserts it)
- [ ] 100% of test labels checked
- [ ] Stat coverage table printed: every stat name appears at least once in train
- [ ] Baselines re-run on the new test split

**Fallback:** below 150 cards by Friday night, keep collecting Saturday morning and shorten Stage 4.

---

## Stage 3: Synthetic data + CRNN (Fri 20 – Sun 22 Nov)

**Goal:** a from-scratch model with training curves.

- [ ] `tools/render_synthetic.py`: 50k lines from stat names, value ranges, riven name parts, game font size/colour, real card backgrounds, even sampling across stat names
- [ ] CRNN (CNN + BiLSTM + CTC) in `rivenocr/`, written by us
- [ ] Train: synthetic pretrain → real fine-tune; log train/val loss and val CER per epoch
- [ ] Synthetic-only vs. real-only vs. both (first ablation)

**Gate**

- [ ] Training curves saved; no divergence; val CER stops improving before the last epoch (early stopping fired)
- [ ] CRNN beats raw Tesseract on val CER
- [ ] A sanity check: model overfits 50 lines to ~0 CER (proves the pipeline is wired right)

**Fallback:** if synthetic lines don't help, report that as a finding and train on real lines with heavy augmentation.

---

## Stage 4: PARSeq fine-tune (Sun 22 – Mon 23 Nov)

**Goal:** the strong pretrained model.

- [ ] Load pretrained PARSeq, map our charset, fine-tune on real + synthetic (50/50 batches)
- [ ] Log the same curves and metrics as CRNN

**Gate**

- [ ] Fine-tuned PARSeq beats zero-shot PARSeq on val CER
- [ ] Checkpoints and curves saved under `runs/parseq/`

**Fallback:** if PARSeq won't install or train by Monday noon, substitute TrOCR-small from Hugging Face; if that also fails, the project stands on CRNN vs. classical.

---

## Stage 5: Experiments (Mon 23 – Tue 24 Nov)

**Goal:** all four result types the guide asks for.

- [ ] **Quantitative comparison:** all models on the test split, best settings: CER, per-stat exact match, whole-card accuracy
- [ ] **Ablation:** post-processor on/off; one vs. four preprocessed copies; majority vote on/off
- [ ] **Sensitivity:** brightness 100 / 75 / 55 / 40%; real training lines 250 / 500 / 1,000 / all
- [ ] **Convergence curves:** from Stages 3–4
- [ ] **Qualitative:** grid of cards each model gets right/wrong; 5+ failure cases with a stated cause
- [ ] Per-stat accuracy (rare stats reported separately)

**Gate**

- [ ] `python visualize.py` regenerates every figure and table from `runs/` in one command
- [ ] Every number in the tables traces to a run folder with its config and seed

---

## Stage 6: Report + release (Tue 24 – Wed 25 Nov)

**Goal:** a submittable project.

- [ ] Report in the course LaTeX template, ≤ 8 pages: Abstract (150–300 words), Introduction, Related Work (5+ papers: CRNN, PARSeq, TrOCR, Tesseract, a scene-text survey or DBNet/EAST), Method, Experiments, Conclusion + future work, References
- [ ] README reproduces every table
- [ ] Dataset release (card crops + labels only, no names or account data)

**Gate (definition of done)**

- [ ] Fresh clone in a new folder → setup → `eval.py` reproduces the test table
- [ ] Training, evaluation and visualization are separate scripts
- [ ] Report has all four result types + ablation table + failure analysis
- [ ] Read-through done at least a day after drafting (can fall in the buffer)

---

## Stage 7: Buffer + stretch goals (Thu 26 Nov – Sun 6 Dec)

First absorb any slip from Stages 0–6. Only then, in this order:

1. More cards, toward 400 (tighter test numbers, better data-size curve)
2. A second seed per model (mean ± spread)
3. Clean-machine check of `eval.py` on Colab
4. Learned card detector vs. the colour detector (otherwise: future work)

**Submit by Mon 7 Dec.** Lotus integration of the model waits until after submission.

---

## Status log

| Date | Stage | Note |
| --- | --- | --- |
| 18 Nov | 0 | Repo skeleton created; Lotus baseline run: 138/140 images, 79/81 text (dev set) |
| 19 Nov | 0 | Gate passed: CUDA check, Tesseract 5.4.0, lock file frozen |
