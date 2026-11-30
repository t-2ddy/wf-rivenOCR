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

Capture is a standalone tool, not part of Lotus: `tools/capture_cards.py` listens to the game's
live log (like Lotus) and saves every riven card opened from a **chat link** once it has faded
in. It prints a running count against the goal. Quit Lotus / AlecaFrame / DebugView while it
runs: only one program can read the game's log channel.

- [x] `tools/capture_cards.py`: chat-link trigger (`PopulateInfo->…/Randomized/` + `HudVis`), waits for the fade-in, saves `card.png` + `meta.json` (riven type, weapon, resolution, text box) + `text_signature.npy`; skips the same card at the same resolution; counts saved / duplicates / missed (dry-run tested 19 Nov on Lotus screenshots + real log lines)
- [x] `tools/draft_labels.py`: Tesseract on each card's text box → `draft.json` (draft text + line boxes); drops footer and card-art noise, snaps stat names to the 54 known names (`rivenocr/labels.py`). 400 cards in 13 s; 386/400 parse into a clean title + stats
- [x] `tools/review_labels.py`: card with numbered line boxes beside the editable draft, live parse preview, warns on unknown stat names; accept / unusable / skip; writes `data/labels.jsonl` with review time per card
- [x] Python port of Lotus preprocessing (four contrast-stretched copies + 2× upscale): `rivenocr/preprocess.py`, pixel-identical to Lotus (`tests/test_preprocess.py`); `eval.py --prep lotus` (vote) / `lotus0`–`lotus3` (one copy)
- [x] `eval.py` on the 70 Lotus regression screenshots: imported (`tools/import_regression.py`), all 70 reviewed (median 3.2 s, 3 drafts fixed, all match Lotus's truth) → split `regression`: 44 cards, 70 screenshots, 376 lines. Best: Tesseract raw + rules, stat 100%, card 98.6%; Windows OCR best (lotus + rules) card 70.0%
- [x] Windows OCR: as a line-level baseline in `eval.py --baseline windows` (Python winrt), and Lotus's full pipeline on the course cards: 399/400 (test 77/78), `runs/eval/windows-ocr_lotus-pipeline/`. Lotus regression run 18 Nov: 138/140 images, 79/81 text

**Gate**

- [x] Live test in game: chat-link cards save fully faded in (400 unique collected by 20 Nov). Duplicate skip and mod/reroll screens never confirmed separately
- [x] 10 captures go capture → draft → review → `labels.jsonl` with no manual file editing (all 400 did)
- [x] Reviewing one card takes ≤ 15 s (median 5.0 s; 369/400 drafts accepted unchanged)
- [x] Tesseract baseline numbers exist (with and without preprocessing) for the checkup: `runs/eval/`

**Fallback:** if the log trigger misbehaves live, run with `--verbose` to see what the game logs; as a last resort, capture with Lotus's existing overlay debug BMPs.

---

## Stage 2: Dataset (Thu 19 – Fri 20 Nov)

**Goal:** a labelled, split, line-cropped dataset.

| Target | Minimum |
| --- | --- |
| 250 unique cards (**400 collected**) | 150 |
| 2 captures per card (second resolution or UI scale) | 1 |
| ≈ 2,500 line crops | ≈ 900 |

- [x] Collect with `python tools/capture_cards.py` from trade-chat riven links (chat links only): 400 unique, all at 2560×1440, 149 weapons
- [ ] ~~Second setting~~ skipped: one capture per card (the minimum). Resolution robustness is tested by rescaling crops instead
- [x] `tools/draft_labels.py` then `tools/review_labels.py` on every capture; `--recheck` on roll-rule violations (11 label errors fixed) + 5 wrapped-title capitals fixed 20 Nov
- [x] `tools/make_splits.py`: 60/20/20 **by card_id**, stratified by riven type: 239 / 79 / 78 cards (4 repeat captures grouped). Lotus regression set still to add (test only)
- [x] Line crops cut from reviewed boxes: 1,260 / 425 / 410 lines
- [x] Every card hand-checked (`checked: true`): with chat links only, no label comes from inventory data, so review covers all of them (≈ 250 × 10 s ≈ 45 min)
- [ ] Checkup writeup submitted (Fri 20 Nov), with Stage 1 baseline numbers

**Gate**

- [x] No `card_id` appears in two splits (script asserts it)
- [x] 100% of test labels checked
- [x] Stat coverage table: `runs/dataset/stat_coverage.csv` (written by `make_splits.py`). 45 of 54 stat names in train; 8 never seen (Damage to Orokin, Damage to Techrot, Parry Angle, Heavy Attack Wind Up Speed, Magazine Reloaded/s when Holstered, Magnetic, Melee Damage on Heavy Attack, Radiation), Damage to Scaldra only in val → synthetic lines must cover them
- [x] Baselines re-run on the new test split

**Fallback:** below 150 cards by Friday night, keep collecting Saturday morning and shorten Stage 4.

---

## Stage 3: Synthetic data + CRNN (Fri 20 – Sun 22 Nov)

**Goal:** a from-scratch model with training curves.

- [x] `tools/render_synthetic.py`: 50,742 lines from 9,615 whole rendered cards (Roboto at measured sizes, measured text colour, train-card backgrounds with text painted out, element icons cut from train lines, bottom-anchored layout and game-style wrapping); stat names drawn evenly (the 9 unseen-in-train stats get ~510–600 lines each)
- [x] CRNN (VGG CNN + 2-layer BiLSTM + CTC, 8.2 M params) in `rivenocr/models.py`, written by us
- [x] Train: synthetic pretrain → real fine-tune; `runs/<name>/metrics.jsonl` per epoch; `visualize.py` draws the curves
- [x] Synthetic-only vs. real-only vs. both: val CER (raw output) 0.94% / 0.27% / **0.14%**; card exact 78.3% / 88.0% / **97.6%** (one seed each)

**Gate**

- [x] Training curves saved (`figures/curves_*.png`); no divergence; early stopping fired in every stage
- [x] CRNN beats raw Tesseract on val CER: 0.14% vs 2.94% raw (Tesseract with all post-processing: 0.26%)
- [x] Sanity check: memorised 50 lines to 0 CER at epoch 232 (`--overfit 50`)

**Fallback:** if synthetic lines don't help, report that as a finding and train on real lines with heavy augmentation.

---

## Stage 4: PARSeq fine-tune (Sun 22 – Mon 23 Nov)

**Goal:** the strong pretrained model.

- [x] Load pretrained PARSeq, map our charset, fine-tune on real + synthetic (50/50 batches): own port of the authors' model (`rivenocr/parseq.py`, no lightning/hydra) loads the released `parseq-bb5792a6.pt` key for key; head/embedding rows copied for 73 of our 74 symbols (space is new); input 32×256 (position embedding resampled from 32×128), up to 32 characters
- [x] Log the same curves and metrics as CRNN (`metrics.jsonl`, `figures/curves_parseq.png`); models share `loss` / `decode`, so `train.py` and `eval.py --model` handle both
- [x] Sanity check: memorised 50 lines at epoch 199 (`--overfit 50`, lr 1e-4)

**Gate**

- [x] Fine-tuned PARSeq beats zero-shot PARSeq on val CER: 0.19% vs 9.31% (raw output)
- [x] Checkpoints and curves saved under `runs/parseq/` (zero-shot reference: `runs/parseq_zeroshot/`)

**Fallback:** if PARSeq won't install or train by Monday noon, substitute TrOCR-small from Hugging Face; if that also fails, the project stands on CRNN vs. classical.

---

## Stage 5: Experiments (Mon 23 – Tue 24 Nov; done 30 Nov)

**Goal:** all four result types the guide asks for.

Rule: every setting (input, post-processing level, sensitivity levels) is chosen on **val**; test and
regression are only scored. `visualize.py` makes the choice (card accuracy, then CER, then the simpler
setting) and every table states it.

- [x] **Quantitative comparison:** all models + baselines on test and regression at their val-chosen settings: CER (raw and post-processed), line / stat / title / card exact, ms/line (`figures/table_main_<split>`; `scripts/models.sh`, `scripts/baselines.sh val`)
- [x] **Ablation:** post-processor none / snap / rules (`table_postprocess_<split>`); raw vs our cleanup vs each of Lotus's 4 copies vs 4 copies + vote, for Tesseract, Windows OCR **and** the CRNN / PARSeq (models read the copies inverted back to light-on-dark; `table_prep_<split>`)
- [x] **Sensitivity:** ~~uniform brightness~~ → resolution 100 / 75 / 50%, fade-in 1–0.1 under noise σ 10, noise σ 0–60, all engines on test (`eval.py --scale/--fade/--noise`, `scripts/sensitivity.sh`, `sensitivity_test.png`); fade/noise levels picked by a val probe (`runs/eval_probe/`, `sensitivity_probe_val.md`). Data size: real lines 0 / 250 / 500 / 1,000 / all for CRNN and PARSeq (`train.py --real-lines`, whole cards, seeded, nested, same steps; `scripts/datasize.sh`, `datasize.png`, `table_datasize`). One seed per point (`scripts/seeds.sh` exists, not run)
- [x] **Convergence curves:** `curves_<run>.png` (best epoch marked, readable log axes), `curves_compare.png` against training lines seen
- [x] **Qualitative:** `cards_correct_<split>.png` (every card × system), `card_examples_<split>.png` (the 6 most disputed cards, every wrong line), `failures_<split>.png` (8 cases, cause each, in `report/failure_causes.yaml`), `failures_<split>.md` (every wrong line)
- [x] Per-stat accuracy (`table_per_stat_<split>`); rare stats (< 5 training cards) pooled and listed apart. The 9 names never on a real training card don't occur in test or regression either: not measurable on real cards (limitation in the report)

**Gate**

- [x] `python visualize.py` regenerates every figure and table from `runs/` in one command (~10 s)
- [x] Every number in the tables traces to a run folder: `runs/eval/<name>/metrics.json` (eval command, settings, checkpoint; model seed + config in `runs/<model>/config.json`); Lotus app row from `runs/eval/windows-ocr_lotus-pipeline/course_cards.log`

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
| 19 Nov | 1 | Capture switched from a Lotus hotkey to standalone `tools/capture_cards.py` (chat links only); dry run passes; duplicate threshold measured on Lotus screenshots (same card 0.002–0.006, different ≥ 0.021) |
| 19 Nov | 1 | Live test: 10 chat links → 10 distinct cards saved at 2560×1440, all complete and fully faded in (settle 0.7–3.4 s); duplicate skip and mod/reroll screens not yet checked live |
| 20 Nov | 1–2 | 400 unique cards captured (2560×1440; rifle 165, melee 99, pistol 72, shotgun 53, other 11). `draft_labels.py` + `review_labels.py` built; drafts for all 400 |
| 20 Nov | 2 | All 400 labelled (5.0 s median). Roll-rule checks (2–3 positives, 0–1 negative last, name spelled by positives) caught 16 label errors, fixed. Split 239/79/78 cards. Tesseract test: raw CER 3.1%, card exact 29.5% → with roll-rule post-processing CER 0.09%, card exact 93.6%. Caveat: labels were drafted with Tesseract + the same rules |
| 30 Nov | 1–2 | Loose ends. Lotus preprocessing ported (pixel-identical). Baseline grid on test (`scripts/baselines.sh test`): best Tesseract = raw crop + rules (CER 0.09%, stat 98.6%, card 93.6%); Lotus's 4 copies + vote don't help Tesseract (card 83.3%; vote ≈ copy 0). Windows OCR line-level: best card 64.1% (simple + rules); its errors (icons read as letters, `%` → `0/0`, split numbers) aren't handled by our post-processor, which was written around Tesseract's errors. Lotus's full Windows OCR pipeline: test 77/78 cards (scored by Lotus: roll-range fixes, unread numbers pass). Regression screenshots imported, awaiting review |
| 30 Nov | 1–2 | Regression set reviewed (70/70 match Lotus's truth) and evaluated with `scripts/baselines.sh regression`. Card scores there count screenshots (70), not distinct cards (44) |
| 30 Nov | 1–2 | Decision: Windows OCR is reported as is (post-processor not adapted to its errors); the report explains why it trails Tesseract at line level while Lotus's full pipeline reads 77/78 test cards |
| 30 Nov | 3 | Stage 3 done. Synthetic renderer, CRNN, train/eval/visualize. Val: CRNN (synth → real) CER 0.14%, card exact 97.6% raw, 98.8% with rules; real only 0.27% / 88.0%; synthetic only 0.94% / 78.3%. Fixed a post-processor bug: "snap" completed the first half of a wrapped stat name ("Fire Rate (x2 for" → "… Bows)"), hurting every engine's snap numbers; correct text is now unchanged at every level (`tests/test_postprocess.py`). All evals re-run. Test split not yet scored for the CRNN (Stage 5) |
| 30 Nov | 4 | Stage 4 done (val only). PARSeq-S ported without lightning (masks checked against upstream in `tests/test_parseq.py`). Zero-shot (released weights, 32×128, no space symbol): CER 9.31% raw, line exact 7.5%, card 0%; post-processing lifts stat exact to 90% but titles stay 0% (no spaces), and "rules" mangles wrapped lines (wrap CER 42%). Fine-tuned (32×256, 50/50 real/synthetic, 250 steps × 64 per epoch, lr 1e-4, augmentation same as CRNN): best at epoch 2, early stop at 7, 3.1 min. Val CER 0.19% raw / 0.08% rules; card exact 98.8% raw and with rules (CRNN: 97.6% / 98.8%). Val CER flat at 0.19% (3 lines wrong) from epoch 2 on while val loss slowly rose: val is saturated, the test split has to separate CRNN and PARSeq. 10 ms/line vs CRNN 5 ms. Augment `scale` changed from [0.9, 1.1] (a no-op above 1) to the CRNN's [0.5, 1.0] |
| 30 Nov | 5 | Stage 5 done. Val choices: Tesseract **copy 2 (fixed) + rules** (90.4% val cards vs raw 89.2%: one card), Windows our cleanup + rules, every model raw + rules. So the main test row for Tesseract is 83.3% cards / CER 0.26%, not raw + rules' 93.6% (chosen on test before; now only in the ablation table). Test cards, post-processed: PARSeq fine-tuned **78/78** (CER 0.00%), CRNN synth→real 76/78 (0.03%), synth only 72, real only 70, Tesseract 65, Windows 50, PARSeq zero-shot 0; Lotus app 77/78. Regression: PARSeq 100%, CRNN 98.6%, Tesseract 97.1%, Windows 65.7%. Models 0.5–1.0 ms/line on GPU vs Tesseract 58 (8 CPU processes) |
| 30 Nov | 5 | Ablations: rules never lower test card accuracy (Tesseract 24→83%, CRNN 94→97%, PARSeq 100→100%; snap alone can: PARSeq 96%); Lotus's 4 copies + vote never beat the best single input; on the copies the CRNN collapses (test cards 97→47%), PARSeq holds (99–100%). Sensitivity (test): Windows OCR fails below full resolution (64→9→0% cards at 75/50%); the rest within ~5 points, except the synthetic-only CRNN (92→77% at 50%); fade under noise σ 10 breaks Tesseract at 0.2 (8–40% cards), the real-only CRNN at 0.3 and the synth→real CRNN at 0.1, PARSeq keeps 59% at 0.1; noise σ 60: PARSeq 95%, CRNN 54%, Tesseract ≤ 14%. Fade alone changes nothing (contrast stretching), hence the noise. Data size: CRNN synth only 92% test cards, 97–100% from 244 real lines on; PARSeq 99–100% at every size: 1–2 card swings are noise (one seed) |
| 30 Nov | 5 | Found: `train.py` exits 127 after a successful CRNN run (CUDA teardown on Windows); scripts now check `last.pt`. Post-processor limits documented as failure cases, not fixed: wrap re-split by a misread head's word count (PARSeq regression line CER 0.15% → 0.73% with rules, cards still 100%), no value-range check (Tesseract's minus read as 7 → "-739.5%"), '%' completed but not 's' (Combo Duration) |

