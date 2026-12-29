# E2 — Paired preprocessing test on BUS-BRA (same checkpoints, with and without CLAHE)

## Why
Section V-J of the article compares five checkpoints on BUS-BRA with and without the CLAHE used to build the
training images (paired, n = 5), which is too few to establish a change of the variance between runs. E2 repeats this
comparison with more runs. The **same checkpoints** are evaluated under each preprocessing, so that every difference in
level, dispersion or ranking is attributable to the preprocessing alone.

## Code
`e2_notebook_cell.py`, appended as the last cell of the notebook and run in an evaluation-only
session per checkpoint (`CKPT_TAG_OVERRIDE = "<run tag>"`, `SKIP_TRAIN_IF_CKPT = True`). It reuses
the notebook's own `eval_external` (BUS-BRA pairing, empty-mask exclusion, patient identifiers),
`seg_counts`, `aggregate_dice`, `_empirical` (zero-shot CRC FNR with the checkpoint's own λ),
`crc_degradation` (recalibration with k target images, split by patient) and
`uncertainty_scores` (deferral score), with the checkpoint's own validation threshold. Variants:

| variant | images given to the network |
|---|---|
| `raw` | as distributed (used for the 23 runs evaluated without CLAHE) |
| `clahe` | CLAHE clip 2.0, 8×8 tiles: the preprocessing of `breast_bus_q1` (same code as `clahe_copy`, cell B of `audit-uclm-fix-*`) |
| `histmatch` | alternative normalisation: global histogram matching to the pooled grey-level histogram of the BUSI training images (monotone, global, no local equalisation) |
| `clahe_clip1`, `clahe_clip4` | optional: sensitivity to the clip limit |

Output per checkpoint: `e2_<run tag>.json` (mean and aggregate Dice, empty predictions, HD95,
zero-shot FNR and region area at the internal λ, deferral ρ, recalibration curve, per-image Dice
with names and patient identifiers).

## Pre-specified analysis (`e2_analysis.py --rows <dir>`)
Unit = checkpoint; variants paired within checkpoint.
1. **Level:** paired differences of mean external Dice (primary `clahe − raw`; then
   `histmatch − raw`, `clahe − histmatch`), t and bootstrap CIs, Wilcoxon, exact sign-flip p; Holm
   over the three contrasts. Same for the zero-shot FNR.
2. **Dispersion (primary question):** SD across checkpoints per variant; Pitman–Morgan
   test for equal variances of paired samples (correlation between X+Y and X−Y, t with n−2 df);
   bootstrap CI of the SD ratio; Holm over the three ratios.
3. **Rankings:** Spearman between internal and external Dice for each variant, and between variants.
4. **Guarantee:** number of checkpoints whose zero-shot FNR exceeds α = 0.10, per variant.
5. **Per-image:** within each checkpoint, paired per-image Dice differences with a patient-cluster
   bootstrap CI (BUS-BRA has several images per patient).

## Pilot on existing data (`python -I -X utf8 e2_analysis.py`; `results/e2_pilot_runs5.json`)
The five audit models of `data/runs5.json` were already evaluated on BUS-BRA both ways (models 1–2 are
checkpoints of two of the 29 runs, 3–5 newer-stack runs), i.e. a paired n = 5:

| | raw | CLAHE |
|---|---|---|
| external Dice, mean ± SD (range) | 63.47 ± 3.59 (60.22–69.48) | 77.21 ± 0.97 (75.92–78.64) |
| zero-shot FNR, mean ± SD | 0.1340 ± 0.0521 | 0.0463 ± 0.0140 |
| checkpoints with FNR > 0.10 | 3 of 5 | 0 of 5 |
| Spearman internal vs external Dice | −0.7 | 0.3 |

Paired difference CLAHE − raw: +13.74 Dice points (95% t CI 9.03–18.45; bootstrap 10.48–16.64;
paired t p = 0.00126; exact sign-flip p = 0.0625, the smallest attainable with n = 5); zero-shot FNR
−0.0877 (−0.1392 to −0.0362). SD ratio raw/CLAHE 3.70 (bootstrap CI 0.87–23.46), correlation of the two
variants across checkpoints −0.08, Pitman–Morgan t(3) = 2.98, p = 0.0588. The same checkpoints are
ranked independently under the two preprocessings (Spearman 0.00). This is the
comparison of Table 10 of the article; five checkpoints cannot establish a change of variance.

## Sample size (`results/e2_power.json`, Monte Carlo, 20,000 replicates, two-sided 0.05)
Power of the Pitman–Morgan test (correlation between variants 0 / 0.5):

| SD ratio | n = 5 | 8 | 10 | 15 | 23 | 29 |
|---|---|---|---|---|---|---|
| 1.5 | 0.09/0.11 | 0.16/0.19 | 0.20/0.25 | 0.30/0.38 | 0.45/0.56 | 0.55/0.67 |
| 2 | 0.18/0.23 | 0.37/0.46 | 0.48/0.59 | 0.70/0.80 | 0.88/0.95 | 0.95/0.98 |
| 3 | 0.41/0.50 | 0.75/0.84 | 0.87/0.93 | 0.98/0.99 | 1.00/1.00 | 1.00/1.00 |
| 4 | 0.61/0.69 | 0.92/0.95 | 0.97/0.99 | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 |

Ten checkpoints detect a 3-fold SD ratio with power 0.87–0.93; detecting a 2-fold ratio needs about 15
(0.70–0.80) to 23 (0.88–0.95). Recommended: at least 10 checkpoints
of new runs, because the weights of 27 of the 29 runs of the article were not retained.

## Cost
Evaluation only: at most 2.97 h per checkpoint (median duration of the five evaluation-only audit
notebooks, which also run MC dropout, external classification and other audits), i.e. at most 30
GPU-h for 10 checkpoints; the E3 map export can be run in the same session.

## What it settles
Whether the increase of run-to-run dispersion and the internal–external rank decoupling are
caused by the preprocessing mismatch (paired design, no run-selection confound), whether a global
intensity normalisation recovers the aligned-preprocessing behaviour, and whether the zero-shot
conformal guarantee holds once preprocessing is aligned.
