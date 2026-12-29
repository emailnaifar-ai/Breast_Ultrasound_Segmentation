# E5: seed and architecture variance

**Question.** How much of the run-to-run dispersion comes from the seed, and which findings depend on the architecture?

**Status.** Not run in this form. A reduced version with two standard U-Nets (seeds 101 to 110, 128 x 128 images, CPU) is in `../replication/`.

**Design.** On the fixed split of the article:

| Group | Network | Runs | Seeds |
|---|---|---|---|
| `present_seeds` | network of the article | 10 | 101 to 110 |
| `unet_seeds` | U-Net, ResNet-34 encoder, with the same stopping rule, weight averaging, and test-time views | 10 | 101 to 110 |

The 29 seed-identical runs are the reference group. A classification head on the pooled encoder features is added to the
U-Net, so that the calibration and conformal quantities are available for both networks.

**Logging.** Each run prints the GPU model (`nvidia-smi`), the PyTorch, CUDA, and cuDNN versions, and the output of `pip freeze`,
sets the random state of the augmentation library, saves the evaluated weights, and exports the validation and test probability
maps with `e3_notebook_cell.py`.

**Outcomes.** All quantities of Tables 2 and 3 of the article for both groups; associations of Dice with the evaluated checkpoint
epoch and of AUC with the raw ECE.

**Analysis** (`e5_analysis.py --rows <csv>`; the script lists the column names). SD of each quantity with a chi-square interval; SD ratio of seed-varied to
seed-identical runs and of U-Net to the present network (F interval, Brown-Forsythe test, Holm adjustment over the quantities); Spearman correlations for the two associations in each group.

**Precision.** With ten runs, the 95% interval of an SD spans 0.69 to 1.83 times the estimate. Running `e5_analysis.py` without
arguments prints the power of the comparison for several SD ratios.

**Cost.** About 75 GPU-hours (5.4 per run of the present network, from the logged timestamps, and about 2 per U-Net run).
