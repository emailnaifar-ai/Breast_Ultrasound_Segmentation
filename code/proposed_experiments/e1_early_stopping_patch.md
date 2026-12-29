# E1 — Early-stopping intervention: notebook patch, design and pre-specified analysis

Target code: the retraining notebook exported as `train_and_evaluate.py` (identical training and
evaluation cells in the 29 runs). The code blocks below can be found by text search.
Files of this kit used here: `e1_es_rules.py` (rules, shadow manager, replay; pure Python),
`e1_notebook_cells.py` (evaluation cell), `e1_analysis.py` (sample size and analysis),
`e3_notebook_cell.py` (optional map export), `tests/mock_notebook_harness.py` (offline check).

## 1. What the current rule does (read from `train_model` and `get_phase`)

* `get_phase(epoch)` (0-indexed epoch): phase 1 for `epoch < PHASE1_END = 50`, phase 2 for
  `epoch < PHASE2_END = 90`, phase 3 afterwards (printed epochs 1–50, 51–90, 91–180).
* After every epoch, `quick_validate` returns the validation Dice (1 TTA view, best threshold of a
  0.10–0.90 grid) and AUC. A new best Dice saves `best_seg_*.pth` (`"SEG"`); in phase ≥ 2 a new
  best AUC saves `best_cls_*.pth` (`"CLS"`); a new best combined score saves `best_combined_*.pth`
  (`"CMB"`, which does **not** reset patience).
* `es_counter` is held at 0 while `phase == 1 and epoch < PHASE1_END - 1`, then reset to 0 by any SEG
  or CLS record, else incremented; training stops when `es_counter >= ES_PATIENCE = 30`.
* The scheduler is `CosineAnnealingWarmRestarts(T_0=40)` stepped with `epoch + 1`, so the learning
  rate restarts at printed epochs 41, 81, 121 and 161; phase 3 starts at printed epoch 91.

Replay of this rule on the per-epoch logs of the 35 existing runs (`python -I -X utf8 e1_es_rules.py`,
output `results/e1_replay_existing_logs.json`) reproduces the observed stopping epoch of all 35
runs (10 runs have 16 epoch lines missing from the saved outputs; all assignments of those lines
consistent with the observed stop were enumerated, and the conclusions below do not depend on
them). In the 13 early-regime runs, the last patience reset happened at printed epochs 58–68 and
the run stopped exactly 30 epochs later; that last reset came from a SEG record in 9 runs, a CLS
record in 3 and both in 1. In the 16 late runs, the last reset came from a CLS (AUC) record in 9
runs and from a SEG record in 7: the classification criterion is what keeps a majority of late
runs alive. Each alternative rule would have changed the stopping epoch of: fixed180 13/13 early
and 15/16 late runs; reset_at_phase_boundary 11/13 and 7/16; min_one_phase3_cycle 13/13 and 11/16.
None of the alternatives can stop earlier than `patience` on the same trajectory.

## 2. The four rules (`ES_MODE`)

| ES_MODE | definition (printed epochs) |
|---|---|
| `patience` | current rule, unchanged (above). |
| `fixed180` | never stop early: 180 epochs; checkpoint = best validation Dice over the run, as now. |
| `reset_at_phase_boundary` | `patience`, plus the counter is set to 0 at the first epoch of each phase (51 and 91). Earliest stop after a phase-3 start without records: epoch 121. |
| `min_one_phase3_cycle` | `patience`, but stopping is disabled before epoch `PHASE2_END + ES_LR_CYCLE = 90 + 40 = 130` (phase 3 start plus one 40-epoch cosine cycle); the counter keeps running, so a run whose patience expired earlier stops at 130 unless a record occurs in between. |

Every epoch also logs **which task reset patience** (`SEG`, `CLS`, `SEG+CLS`, or nothing; `|BOUNDARY`
for a phase-boundary reset), the counter of each rule, the validation Dice/AUC and the learning
rate, in `es_log_<run>.json`; the epoch line printed by the notebook gains `es=<counter> <reset_by>`.

**Shadow rules.** Because the rules only differ in *when* training stops, and the checkpoint a
rule would keep is the best checkpoint saved *up to* its stopping epoch, a single run trained with
`ES_MODE="fixed180"` and `ES_SHADOW=True` yields the four conditions on the same trajectory: when a
shadow rule fires, the current `best_seg/best_cls/best_combined` files are copied into
`CKPT_DIR/es_<rule>/`. This is exact (same process, same GPU nondeterminism), costs no extra GPU
time beyond training to 180 epochs, and turns the comparison into a **paired** one. It answers the
question left open in the article: if continuing an early-stopped trajectory raises its test Dice,
early stopping *truncates* useful training; if not, the early stop only *flags* a less favourable
trajectory.

## 3. Patch

### 3.1 Cell 2 — hyper-parameters

Before:
```python
EPOCHS          = 180
LR              = 1.5e-4
ENCODER_LR_MULT = 0.2
ALPHA_CAM       = 0.30
ES_PATIENCE     = 30
```
After:
```python
EPOCHS          = 180
LR              = 1.5e-4
ENCODER_LR_MULT = 0.2
ALPHA_CAM       = 0.30
ES_PATIENCE     = 30
# [E1] early-stopping intervention (proposed_experiments/e1_early_stopping_patch.md)
ES_MODE         = "patience"   # "patience" | "fixed180" | "reset_at_phase_boundary" | "min_one_phase3_cycle"
ES_SHADOW       = False        # True: also run the other rules as shadows and snapshot their checkpoints
ES_LR_CYCLE     = 40           # = T_0 of CosineAnnealingWarmRestarts; min_one_phase3_cycle: no stop before 90 + 40 = 130
```
These names must exist before the manifest is applied (unknown manifest keys raise an
assertion), which is the case here.

### 3.2 Cell 2 — manifest entries (last entries of `MANIFEST = {...}`)

Before:
```python
    # ---- Tableau 1 : validation croisee ----
    **{f"cv{k}": dict(CV_MODE=True, FOLDS_TO_RUN=[k], **_ALL_ON) for k in range(5)},
}
```
After:
```python
    # ---- Tableau 1 : validation croisee ----
    **{f"cv{k}": dict(CV_MODE=True, FOLDS_TO_RUN=[k], **_ALL_ON) for k in range(5)},
    # ---- [E1] shadow design: one 180-epoch trajectory yields the four rules (paired) ----
    # block A: seed 42 (as the 29 runs; differences = GPU nondeterminism only), replicates r1..r18
    **{f"es_s42_r{k}": dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=42,
                            ES_MODE="fixed180", ES_SHADOW=True, **_ALL_ON) for k in range(1, 19)},
    # block B: seeds 43..50
    **{f"es_s{s}": dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=s,
                        ES_MODE="fixed180", ES_SHADOW=True, **_ALL_ON) for s in range(43, 51)},
    # ---- [E1-bis] independent arms, only if separately trained arms are required ----
    **{f"es_{m}_s{s}": dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=s, ES_MODE=m, ES_SHADOW=False, **_ALL_ON)
       for m in ("patience", "fixed180", "reset_at_phase_boundary", "min_one_phase3_cycle")
       for s in range(43, 51)},
}
```
A session is launched by setting `EXPERIMENT = "es_s42_r1"`; `RUN_NAME` then contains
the experiment name, so replicates never overwrite each other.

### 3.3 Cell 2 — import of the rules module (end of cell 2)

Attach the `proposed_experiments` folder as a Kaggle dataset, then add:
```python
# [E1] stopping rules (pure Python, no torch); never shadows the notebook's get_phase
import sys, glob
_e1 = glob.glob("/kaggle/input/**/e1_es_rules.py", recursive=True) + glob.glob("/kaggle/working/e1_es_rules.py")
assert _e1, "[E1] attach the proposed_experiments dataset (e1_es_rules.py not found)"
sys.path.insert(0, os.path.dirname(_e1[0]))
from e1_es_rules import ShadowStopping, copy_snapshot_files, ES_MODES as ES_MODES_ALL
```

### 3.4 Cell 9 — `train_model`, initialisation

Before:
```python
    best = {"dice": 0.0, "auc": 0.0, "acc": 0.0, "combined": 0.0}
    es_counter = 0
```
After:
```python
    best = {"dice": 0.0, "auc": 0.0, "acc": 0.0, "combined": 0.0}
    es_counter = 0
    # [E1] active rule + shadows; snapshots copy best_* into CKPT_DIR/es_<rule>/
    ES = ShadowStopping(active=ES_MODE, modes=(ES_MODES_ALL if ES_SHADOW else (ES_MODE,)),
                        snapshot=(lambda m: copy_snapshot_files(CKPT_DIR, run_name, m)) if ES_SHADOW else None,
                        patience=ES_PATIENCE, phase1_end=PHASE1_END, phase2_end=PHASE2_END,
                        lr_cycle=ES_LR_CYCLE, max_epochs=epochs)
    ES_LOG = []
```

### 3.5 Cell 9 — `train_model`, stopping decision

Before:
```python
        # [F4] Filet : ne pas compter l'early stopping pendant le warm-up
        #      encodeur (Phase 1), ou seul le critere Dice peut progresser.
        if phase == 1 and epoch < PHASE1_END - 1:
            es_counter = 0
        else:
            es_counter = 0 if improved else es_counter + 1
        if verbose:
            print(f"{epoch+1:>4} P{phase}  {t_dice:.3f}  {v_dice:.3f}  {v_auc:.4f}  "
                  f"{v_acc:5.1f}%  {v_f1:.3f}  {v_ece:.4f}  {kl_w:.4f}  thr={v_thr:.2f}  "
                  f"{kendall.weights_str(last_area):<26} "
                  f"{optimizer.param_groups[0]['lr']:.1e}  {'+'.join(saved)}")

        if es_counter >= ES_PATIENCE:
            if verbose:
                print(f"\nEarly stop ep {epoch+1} ({ES_PATIENCE} epochs sans record)")
            break
```
After:
```python
        # [F4] Filet : ne pas compter l'early stopping pendant le warm-up
        #      encodeur (Phase 1), ou seul le critere Dice peut progresser.
        if phase == 1 and epoch < PHASE1_END - 1:
            es_counter = 0
        else:
            es_counter = 0 if improved else es_counter + 1
        # [E1] every rule sees the same record flags; the active rule decides the break
        _stop = ES.update(epoch, phase, "SEG" in saved, "CLS" in saved)
        _act = ES.rules[ES_MODE]
        assert ES_MODE != "patience" or _act.counter == es_counter    # regression check of the old rule
        ES_LOG.append({"epoch": epoch + 1, "phase": phase, "val_dice": float(v_dice), "val_auc": float(v_auc),
                       "seg_record": "SEG" in saved, "cls_record": "CLS" in saved,
                       "reset_by": _act.log[-1]["reset_by"],
                       "counters": {m: r.counter for m, r in ES.rules.items()},
                       "lr": float(optimizer.param_groups[0]["lr"])})
        if verbose:
            print(f"{epoch+1:>4} P{phase}  {t_dice:.3f}  {v_dice:.3f}  {v_auc:.4f}  "
                  f"{v_acc:5.1f}%  {v_f1:.3f}  {v_ece:.4f}  {kl_w:.4f}  thr={v_thr:.2f}  "
                  f"{kendall.weights_str(last_area):<26} "
                  f"{optimizer.param_groups[0]['lr']:.1e}  {'+'.join(saved)}"
                  f"  es={_act.counter:>2} {_act.log[-1]['reset_by']}")

        if _stop:
            if verbose:
                print(f"\nEarly stop ep {epoch+1} [ES_MODE={ES_MODE}] "
                      f"(last reset ep {_act.last_reset_epoch} by {_act.last_reset_by or '-'})")
            break
```

### 3.6 Cell 9 — `train_model`, after the epoch loop (insert before `# [D3] Finalisation SWA`)

```python
    # [E1] close the rules (a rule that never fired is censored if training broke before EPOCHS)
    _last = epoch + 1
    ES_SUMMARY = ES.finalize(_last)
    with open(f"{CKPT_DIR}/es_log_{run_name}.json", "w") as _f:
        json.dump({"es_mode": ES_MODE, "shadow": bool(ES_SHADOW), "stopped_at": _last,
                   "rules": ES_SUMMARY, "epochs": ES_LOG}, _f, indent=1)
    best["stop_epoch"] = _last
    best["es_rules"] = ES_SUMMARY
```
(`json` and `CKPT_DIR` are already defined in the notebook; `run_name` is the argument of
`train_model`, equal to `RUN_TAG` in normal sessions, which is the tag the evaluation cell reads.)

### 3.7 Last cell — evaluation of each rule

Append `e3_notebook_cell.py` (optional, exports the probability maps for E3) and then
`e1_notebook_cells.py` as the last cells. For each rule, the cell re-runs, with the notebook's own
functions, the validation-side choices of the article (checkpoint by validation Dice at 0.50, head,
threshold, temperature by NLL, CRC λ on the 101 validation images, α = 0.10) and writes
`results_<RUN_NAME>/e1_rows_<RUN_NAME>.json` with stop epoch, checkpoint epoch, test Dice,
aggregate Dice, HD95, failures, AUC, ECE before/after temperature, CRC λ, realised FNR, region
area, lesion coverage and the α-table, plus per-image Dice. The main notebook cells (8 onwards)
keep evaluating the `fixed180` checkpoints as before.

**Offline check.** `python -I -X utf8 tests/mock_notebook_harness.py --src <train_and_evaluate.py>` runs the
patched loop logic, `e3_notebook_cell.py` and `e1_notebook_cells.py` against the notebook's own
numpy functions (extracted verbatim with `ast`) and synthetic stand-ins for the network, and checks
that the E3 analysis recomputes the λ of each rule exactly (output: `tests/mock_harness_output.txt`).

## 4. Design

* **Conditions:** the four rules, evaluated on every trajectory (shadow design).
* **Block A (seed 42):** 8 trajectories minimum, as the 29 runs (differences = GPU nondeterminism
  only). Pre-specified extension: continue adding seed-42 trajectories, up to 18, until at least 8
  of them stop early (printed epoch ≤ 98) under the `patience` shadow. The decision uses only the
  stopping epoch of the patience shadow, which is known before any test outcome is computed, so it
  does not inflate the type I error. At the observed rate (13/29) about 17.8 trajectories are needed
  on average for 8 early ones.
* **Block B (seeds 43–50):** 8 trajectories, one per seed, to check that the effect is not specific to
  seed 42 (the six out-of-sample runs of the article all stopped late, so the early rate may be lower
  with other seeds).
* Same split (444/101/101), same code and hyper-parameters; only `ES_MODE`, `ES_SHADOW`, `SEED` vary.
* **Alternative (separately trained arms):** 4 rules × 8 runs at seeds 43–50
  (`es_<rule>_s<seed>` entries); the analysis script detects unpaired data and switches to Welch
  and Brown–Forsythe. The sample-size section shows why this is the weaker design.

## 5. Outcomes and pre-specified analysis (`e1_analysis.py --rows <dir>`)

* **Primary outcome:** test per-image Dice (%). **Secondary:** ECE after temperature, CRC realised
  FNR, CRC region area and CRC λ (α = 0.10). Also reported: stopping and checkpoint epochs, last
  reset task, HD95, AUC, failures.
* **Primary hypothesis (mechanism):** on trajectories that stop early under `patience`, Δ =
  Dice(`fixed180`) − Dice(`patience`) on the same trajectory; paired t-test, two-sided α = 0.05,
  95% t and bootstrap CIs (10,000 resamples), exact sign-flip test as sensitivity analysis.
  Reading, fixed in advance: *truncation* if the 95% CI of Δ on early trajectories lies above 0;
  *flag* if its upper bound lies below half the regime gap (0.64 Dice points, half of 80.38 − 79.10);
  otherwise undetermined.
* **Secondary contrasts:** each alternative rule vs `patience` over all trajectories (paired),
  Holm-adjusted over the three rules within each outcome; Δ on late trajectories (expected ≈ 0) and
  the early-minus-late difference (Welch); results per block and pooled.
* **Variance:** SD across trajectories of each rule vs `patience`, Pitman–Morgan test for paired
  variances and bootstrap CI of the SD ratio. Descriptive: the design is not powered for it.
* No outcome-dependent exclusion. Censored rules cannot occur in the shadow design (training always
  reaches 180 epochs); in the independent-arms fallback all arms are analysed as trained.

## 6. Sample size (σ_r = 0.95 Dice points; output of `e1_analysis.py`, `results/e1_power.json`)

Inputs read from the 29 runs: σ_r = 0.947 (0.95 used), 13/29 early (p = 0.448), regime means 79.10
and 80.38 (gap 1.28), pooled within-regime SD 0.70.

* **Independent arms, 8 runs per arm:** minimum detectable difference 1.33 Dice points (normal
  approximation, 2.80 σ_r √(2/8)) or 1.43 (exact t, df 14); 1.72 with a Bonferroni split over the
  three contrasts. If the regime effect is entirely due to truncation, removing early stops shifts
  the mean by p_early × gap = 0.57 points, which needs 44 runs per arm (176 runs for four arms) for
  80% power; detecting the full 1.28-point gap would need 10 per arm. Monte-Carlo power of the
  4×8 design for the predicted shift: 0.232 for the mean (Welch) and 0.080 for the variance
  reduction (Brown–Forsythe); 0.454/0.166 with 16 per arm and 0.772/0.367 with 32. Minimum
  detectable differences for the secondary outcomes with 8 runs per arm: ECE 0.031, FNR 0.0125,
  region area 0.57 points, λ 0.21.
* **Shadow design (paired):** with the early-trajectory difference equal to the full gap and the SD
  of paired differences between 0.70 (within-regime SD) and 0.99 (0.70 √2, conservative), the exact
  power of the primary early-subgroup test is 0.88–0.99 with 8 early trajectories (0.71–0.94 with
  6, 0.43–0.68 with 4); for half the gap it is 0.35–0.60 with 8 and 0.53–0.82 with 12. The
  all-trajectory paired test (Monte Carlo, p_early = 0.448, SD 0.99) has power 0.452 with 16
  trajectories and 0.780 with 32 for `fixed180` (type I error 0.048–0.051 under the null).
* **Decision:** 8 seed-42 trajectories alone give about 3.6 early ones (power 0.36 in the Monte
  Carlo); hence the pre-specified extension of block A to at least 8 early trajectories (≤ 18
  runs). Planned total: 16 runs (minimum) to 26 runs (extended).

## 7. Cost (`cost_from_logs.py`, `results/cost_estimates.json`)

Measured on the 35 executed notebooks: 136 s per epoch (median; IQR 130–138), hence 6.80 h for
180 epochs, plus 1.51 h median evaluation overhead in fully timed notebooks: 8.32 h per shadow run,
within one Kaggle session. Shadow design: 133 GPU-h for 16 runs, 216 GPU-h for 26 runs.
Independent arms 4×8: at most 266 GPU-h.
