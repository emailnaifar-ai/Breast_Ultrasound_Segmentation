# E4 — Multi-split design: group-aware splits, notebook patch and variance-component model

## 1. Splits (`e4_make_splits.py`, already run; files in `splits/`)

* Source: `../data/groups_tau10.json` (near-duplicate groups at perceptual-hash Hamming distance
  ≤ 10; 647 lesion images in 508 groups). `benign (395)` is excluded, as in every notebook (near-duplicate
  of test image `benign (411)`, purged by `cross_split_audit`), leaving 646 images
  (436 benign, 210 malignant), as in the article.
* Each near-duplicate group goes to one subset only. Sizes equal the article's: train 444, val 101,
  test 101, with 33 malignant images in test and in val (label targets counted on images, so the six
  groups with conflicting labels are handled exactly).
* Split k uses `numpy.random.default_rng([20261204, k])`; groups are shuffled and each goes to
  test if it fits the per-label targets, else to val, else to train. Re-running the script
  reproduces the files byte for byte (checked).
* Checks written to `splits/splits_summary.json`: 0 groups crossing subsets in every split (60 cross
  the article's split once benign (395) is excluded); exact sizes and label counts; the share of
  images belonging to multi-member groups per subset; pairwise Jaccard overlap of the five test
  sets (mean 0.080, range 0.052–0.110); 372 of the 646 images are tested in at least one split; the
  number of each split's test images that come from the article's test/val/train sets; a sha256 of
  each split's name lists.
* Not stratified by lesion size (masks are not part of the released data folder); label only.

## 2. Notebook patch

### 2.1 Cell 2 — configuration (after `FOLDS_TO_RUN = [0]`)

Before:
```python
CV_MODE      = False
N_FOLDS      = 5
FOLDS_TO_RUN = [0]          # une session Kaggle par bloc ; [0,1,2,3,4] si le
                            # temps le permet. Les caches se cumulent sur disque.
```
After:
```python
CV_MODE      = False
N_FOLDS      = 5
FOLDS_TO_RUN = [0]          # une session Kaggle par bloc ; [0,1,2,3,4] si le
                            # temps le permet. Les caches se cumulent sur disque.
# [E4] group-aware split read from proposed_experiments/splits/split_<k>.json (None = paper split)
SPLIT_FILE   = None
```

### 2.2 Cell 2 — manifest entries (last entries of `MANIFEST = {...}`)

```python
    # ---- [E4] 5 group-aware splits x 5 runs (seeds 42..46) ----
    **{f"split{k}_s{s}": dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=s,
                              SPLIT_FILE=f"split_{k}.json", **_ALL_ON)
       for k in range(5) for s in range(42, 47)},
```
`RUN_NAME` becomes `v63_split{k}_s{seed}_resnet34_384_s{seed}`, which `e4_variance_components.py`
parses to recover split and run.

### 2.3 Cell 4 — data loaders

Before:
```python
if CV_MODE:
    POOLED_RECS = build_pooled_records()
    FOLD_ID, STRATA = stratified_folds(POOLED_RECS, N_FOLDS)
```
After:
```python
if SPLIT_FILE:
    # [E4] the three subsets are drawn from the pooled 646 images (PURGE excluded)
    import glob
    _sp_path = SPLIT_FILE if os.path.isabs(SPLIT_FILE) else next(iter(
        glob.glob(f"/kaggle/input/**/splits/{SPLIT_FILE}", recursive=True)), None)
    assert _sp_path, f"[E4] {SPLIT_FILE} not found under /kaggle/input (attach proposed_experiments)"
    _sp = json.load(open(_sp_path))
    POOLED_RECS = build_pooled_records()                    # also used by the fingerprint cell (4bis)
    _byname = {r[0]: r for r in POOLED_RECS}
    _miss = [x for s in ("train", "val", "test") for x in _sp[s] if x not in _byname]
    assert not _miss, f"[E4] {len(_miss)} images of {SPLIT_FILE} not found, e.g. {_miss[:3]}"
    assert len(_byname) == sum(len(_sp[s]) for s in ("train", "val", "test")), "[E4] split does not cover the pooled set"
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds = make_loaders(
        [_byname[x] for x in _sp["train"]], [_byname[x] for x in _sp["val"]], [_byname[x] for x in _sp["test"]])
    print(f"  [E4] split {_sp['split_id']} ({_sp['sha256'][:12]}): "
          f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")
elif CV_MODE:
    POOLED_RECS = build_pooled_records()
    FOLD_ID, STRATA = stratified_folds(POOLED_RECS, N_FOLDS)
```
(the rest of the `CV_MODE` block and the `else:` block are unchanged). `build_pooled_records`,
`make_loaders` and `PooledBUSDataset` already exist in the notebook.
Note: `_train_eval_view()` (hard mining, off in the main configuration) builds the training view
from `TRAIN_IMG`; for a hard-mining configuration in split mode replace its body by
`return PooledBUSDataset(train_ds.records, label_dict, val_transform)`.

Every other cell is unchanged: calibration on the split's 101 validation images, evaluation on its
101 test images, `test_results.json` written as usual. Appending `e3_notebook_cell.py` also exports
the probability maps (E3 can then be run within each split).

## 3. Variance-component model (`e4_variance_components.py`)

Balanced one-way random effects, runs nested in splits: Y_sr = μ + S_s + e_r(s), with
σ²_split (training set + validation set + test set drawn together) and σ²_run (training
nondeterminism + seed). ANOVA estimators (truncated at zero, equal to REML for balanced data),
exact chi-square CI for σ_run, Satterthwaite and parametric-bootstrap CIs for σ_split, exact F
interval for the intraclass correlation, F test of a split effect. Because each split has its own
test set, σ²_split includes test sampling; its expected size mean(s²_img)/101 (per-image SD of the
Dice within runs) is subtracted to give the split effect beyond test sampling. Outcomes: Dice,
aggregate Dice, HD95, AUC, ECE before/after temperature, CRC λ and realised FNR.

Design study (`python -I -X utf8 e4_variance_components.py`, `results/e4_design_and_selftest.json`),
with σ_run = 0.95 and the test-sampling SE of 2.33 Dice points (per-image SD 23.46 / √101):
* power of the F test for a split effect in the 5×5 design: 0.341 if σ_split = 0.5, 0.779 if 1.0,
  0.984 if σ_split equals the test-sampling SE;
* precision: for σ_split = 2.33, the 5–95% range of the estimate is 0.92–3.67 (five splits give a
  coarse σ_split; the exact chi-square CI of σ_run has coverage 0.942–0.953 in all scenarios);
* the Satterthwaite interval for σ_split under-covers when σ_split is small (0.594 at σ_split = 0,
  0.715 at 0.5): report the parametric-bootstrap interval and the ICC interval as well;
* same 25 runs allocated as 8×3 or 12×2: power 0.993 for σ_split = 2.33 (5×5: 0.984);
  25×1 cannot separate σ_split from σ_run.
Self-test on 2,000 simulated 5×5 studies with σ_split = 2.0 and σ_run = 0.95: mean estimates of
the variances 4.08 (true 4.00) and 0.899 (true 0.9025); coverage 0.9505 (σ_run), 0.9665 (σ_split,
Satterthwaite), 0.9505 (ICC).

## 4. Cost

25 runs; 136 GPU-h at the median observed run length (5.42 h per notebook), 208 GPU-h if every run
trains 180 epochs (`results/cost_estimates.json`).
