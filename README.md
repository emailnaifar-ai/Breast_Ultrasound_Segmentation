# Run-to-Run Repeatability of Overlap, Calibration, and Conformal Risk Control Metrics for Lesion-Conditioned Breast Ultrasound Segmentation

Code, logs, and derived data of the article by O. Jarray, S. Masmoudi, I. Bouzida, and O. Naifar.

One multi-task network was trained 29 times on BUSI with the same code, data split, seed, and hyperparameters. This
repository contains the training code, the text logs of the runs, the parser that extracts the per-run values, and the
scripts that compute the tables and figures of the article from these values. A compact replication with two standard U-Nets
(41 trainings on a CPU, ten seeds per network, 128 x 128 images) is in `code/replication/`; it does not retrain this network.

## Contents

| Path | Content |
|---|---|
| `code/training/train_and_evaluate.py` | Training and evaluation code with its complete configuration (export of one of the 29 notebooks) |
| `code/data/prepare_busi.py`, `near_duplicate_audit.py` | Preparation of the BUSI copy (CLAHE, union of masks, 512 x 512 pixels) with the fixed random split; computation of the near-duplicate groups |
| `code/data/split.csv` | Fixed split (444 training, 101 validation, 101 test images) and near-duplicate group of each image |
| `code/data/nbtext/`, `nbtext_other/` | Text outputs of the executed notebooks; three further trainings with other settings, not used in the article |
| `code/data/runs_extracted.json`, `per_run_metrics.csv` | Per-run values parsed from the logs (complete; main scalars) |
| `code/data/groups_tau10.json`, `paires_quasi_doublons_tau10.csv`, `test_contamination_tau10.csv` | Near-duplicate audit (64-bit DCT hash, Hamming distance at most 10): groups, image pairs, status of the test images |
| `code/data/pawlowska2023_tableB1_pairs.csv` | Published duplicate list used to assess the audit |
| `code/data/external/`, `runs5.json`, `uclm_corrige.json` | External results on BUS-BRA and BUS-UCLM; per-image test Dice of models 1, 2, 5, and 6 (see the note on external results) |
| `code/data/test_per_image_run5.npz` | Per-image class probabilities of model 5 |
| `code/results/environment.json` | Software versions, dates, and throughput recorded in the logs |
| `code/results/` | Output of the analysis scripts (JSON) |
| `code/analysis/` | Analysis modules `m0` to `m10` |
| `code/proposed_experiments/` | Protocols, notebook cells, and analysis code of the proposed experiments E1 to E5 (not run with the network of the article) |
| `code/replication/` | Compact replication: protocol, code, splits, per-run outputs, and results (reduced forms of E1, E3, E4, and E5; own README) |

## Reproducing the tables and figures

Python 3.12 with the packages of `requirements.txt`; no GPU and no image are needed for the main campaign. From the folder `code/`:

```
python -X utf8 run_all.py
```

The script parses the logs, runs every analysis of the main campaign, and writes `results/`, `../figures/`, and `../tables/`. It takes about
10 minutes with four processes. All random draws use fixed seeds.

| Article | Script | Output |
|---|---|---|
| Tables 2 and 3 | `analysis/m1_spectrum.py`, `analysis/m9_table_cells.py`, `make_tables.py` | `tables/*.tex` |
| Tables 4, 5, 7 to 9 | `analyze.py`, `analysis/m2_stopping.py`, `analysis/m6_uncertainty_bestk.py`, `analysis/m8_followups.py`, `analysis/m9_table_cells.py` | `results/*.json` |
| Table 6, Tables S4, S6, S7 | `analysis/m10_additional_analyses.py` | `results/additional_analyses.json` |
| Table 10, Fig. 10 | `analysis/m7_external_paired.py` | `figures/analysis/m7_external_paired.pdf` |
| Table 11, Tables S8 to S12 | `replication/analyze_replication_v2.py`, `replication/compare_with_main_campaign.py`, `proposed_experiments/e3_nested_crc_analysis.py` | `replication/results/` (commands in `replication/README.md`) |
| Figs. 1, 3, 4, 5, 7, 9 | `analyze.py` | `figures/jarra1.pdf`, `jarra2`, `jarra3`, `jarra4`, `jarra5`, `jarra7` |
| Fig. 2 | `figure_architecture.py` | `figures/architecture.pdf` |
| Fig. 6 | `figure_failure_gallery.py` | needs the BUSI images and stored probability maps, which are not distributed here; the published figure was assembled from the stored panels |
| Fig. 8 | `analysis/m4_conformal.py` | `figures/analysis/crc_invariance.pdf` |
| Figs. S1 to S6, Tables S1 to S3 | `analysis/m1` to `m6` | `figures/analysis/` |

## Notes on the data

* **Images.** BUSI, BUS-BRA, and BUS-UCLM are available from their original publications and are not redistributed.
* **Logs.** Messages are in French. The names of private storage accounts and some of the working notes printed by the
  notebooks were removed or shortened; other working notes remain. Some of the removed lines contained a number that the article does not
  use: an estimated Dice gain after the exclusion of masks judged wrong in a separate expert reading that is not part of this
  article (nine logs), an assumed reading time per case, and a deferral rate repeated in an example sentence. No other result
  was removed, and no number was changed.
* **Logs not used.** `nbtext_other/` contains three complete trainings with other settings: network with hard mining, seed 44
  (test Dice 81.08%); ablation configuration A0 (79.95%); an earlier version of the code (79.32%). Logs of the first
  development versions (v7 to v14) are not included.
* **Log names.** Notebook names come from the working sessions and do not describe the content. For example, the notebooks
  named `run-baseline-*` contain a run of the main network followed by a baseline, except `run-baseline-unetpp__1_`: there, an
  unusable checkpoint of the main network was loaded instead of a training (test Dice 20.82%), and only the U-Net++ training is
  used. The notebooks `audit-*` (except `audit-entrainement-*` and `audit-uclm-fix-run6-*`), `baseline-apparie-*`, and
  `run-session-finale__3_` evaluate stored checkpoints of the main network; `baseline-apparie-*` also train one other architecture each (Table S7). `per_run_metrics.csv` lists the 29 runs
  and the six further runs. Two sessions (`run-classification-externe__2_`, `run-external-seg-cls-1__1_`) ended before the
  test evaluation and are not used.
* **Environment.** The GPU model and the PyTorch, CUDA, and cuDNN versions were not logged in the main campaign. In the replication, the
  environment is stored in the file of each run.
* **Weights.** Model weights were retained for two of the 29 runs (models 1 and 2) and for model 5; they are not included.
* **Near-duplicates.** `test_contamination_tau10.csv` gives the status of the test images before the removal of benign (395) from
  the training set. After this removal, benign (411) has no near-duplicate, which gives the 69 test images without and the 32
  with a near-duplicate of the article.
* **External results.** The files and logs also contain external classification results (BUS-BRA, BUS-UCLM, UDIAT), which the
  article does not analyze. The BUS-UCLM fields of `runs5.json` come from a faulty reading of the color-coded masks and are
  replaced by `uclm_corrige.json`.
* **BUS-UCLM recalibration.** In the evaluation notebooks, the calibration draws of BUS-UCLM were grouped by the image number
  of the file name and not by patient. The corresponding values (`k > 0`) are kept in `code/data/external/` for completeness
  but are not used in the article. `code/proposed_experiments/patient_disjoint_crc.py` contains patient-disjoint draws.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their original licenses.
