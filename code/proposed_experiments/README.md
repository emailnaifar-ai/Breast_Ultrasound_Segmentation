# Proposed experiments E1 to E5

These experiments need GPU training or the evaluation of stored checkpoints. **None of them has been run with the network of the article.** Reduced
forms of E1, E3, E4, and E5 were run with two standard networks on a CPU (`../replication/`); E2 has not been run. The folder contains, for
E1 to E4, the notebook patches or cells, the analysis scripts, the sample-size calculations (E1, E2, and E4), and tests on mock data (for E2, a run
on the existing results of the five models of Table 10 of the article), and for E5 the design and the analysis script. All scripts need only `numpy`, `scipy`, and `matplotlib` and use fixed seeds:
`python -X utf8 <script>` from this folder.

| Experiment | Question | Files | Cost (GPU-hours) |
|---|---|---|---|
| E1 Early stopping | Does stopping truncate useful training? | `e1_early_stopping_patch.md`, `e1_es_rules.py`, `e1_notebook_cells.py`, `e1_analysis.py` | 133 to 216 (16 to 26 runs of 180 epochs) |
| E2 Preprocessing | Does the CLAHE mismatch cause the external dispersion? | `e2_preprocessing_plan.md`, `e2_notebook_cell.py`, `e2_analysis.py` | about 3 per checkpoint |
| E3 Conformal validity | How much of the variation of the FNR, area, and threshold comes from training, calibration sampling, and test sampling? Are retrained maps monotone transforms of each other? | `e3_notebook_cell.py`, `e3_nested_crc_analysis.py`, `e3_synthetic_test/`, `patient_disjoint_crc.py` | re-evaluation only |
| E4 Splits | Do the results hold on group-aware splits? | `e4_make_splits.py`, `splits/`, `e4_multisplit_patch.md`, `e4_variance_components.py` | 136 to 208 (25 runs) |
| E5 Seeds and architectures | How much variance comes from the seed, and what depends on the network? | `e5_seed_architecture_plan.md`, `e5_analysis.py` | about 75 (20 runs) |

Costs come from the cell timestamps of the 35 executed training notebooks (`cost_from_logs.py`, `results/cost_estimates.json`): median 4.26 h
for the training cell and 5.42 h for the whole notebook. The script needs the original notebooks and is provided for reference.

## Running order

1. Attach this folder to the session (it provides `e1_es_rules.py` and `splits/`).
2. Apply the patches of `e1_early_stopping_patch.md` and `e4_multisplit_patch.md` to the training notebook.
3. Append `e3_notebook_cell.py`, then `e1_notebook_cells.py` (E1 sessions), as last cells. For stored checkpoints, append
   `e3_notebook_cell.py` and `e2_notebook_cell.py`.
4. Download the exported rows and maps and run `e1_analysis.py --rows`, `e2_analysis.py --rows`, `e3_nested_crc_analysis.py --maps`,
   `e4_variance_components.py --results`, and `e5_analysis.py --rows`.

`e3_nested_crc_analysis.py --maps` expects a folder with the maps of one network on one split.

`tests/mock_notebook_harness.py` runs the E1 and E3 notebook cells offline with the numpy functions of the training code
(`--src ../training/train_and_evaluate.py`).
