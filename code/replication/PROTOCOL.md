# Compact replication: protocol fixed before the runs

Written on 28 December 2026, after the analysis of the main campaign and before any run of this replication. Pilot runs with
seed 1 on the fixed split, interrupted after two to four epochs, were used only to check that training works and to measure its duration;
they are not analyzed.

## Purpose

A reduced version of the interventions E1, E3, E4, and E5 with standard networks, small images, and a CPU. It tests whether the
main observations of the article also hold (i) when the seed varies, (ii) for standard architectures without state-space blocks,
evidential heads, or curriculum, (iii) on splits that keep near-duplicate groups on one side. It does not retrain the network of the article.

## Design

| Block | Network | Split | Seeds | Runs |
|---|---|---|---|---|
| A | U-Net with ImageNet-pretrained ResNet-18 encoder | article (444/101/101) | 101-110 | 10 |
| B | plain U-Net from random initialization | article (444/101/101) | 101-110 | 10 |
| C | as A | three group-aware splits (`group0`, `group1`, `group2`) | 101-103 | 9 |
| D | as A and as B | article | 101, repeated once each | 2 |

The seed sets the initialization of the new layers, the order of the images, the augmentation, and dropout. Block D checks that two
runs with the same seed are identical, i.e., that no computational nondeterminism remains.

Training: 128 x 128 grayscale images without CLAHE, AdamW (learning rate 0.001, encoder 0.0002, weight decay 0.0001), cosine decay, batches
of 16, binary cross-entropy + Dice + 0.5 x cross-entropy of the benign-versus-malignant head, 15 epochs for network A and 30 for network B, without early stopping.
The evaluated checkpoint has the best single-view validation Dice at threshold 0.5. Evaluation follows the article: four test-time
views, removal of components below 10% of the largest, same validation-selected parameters, same definitions of the quantities.

## Predictions derived from the main campaign

- P1. In blocks A and B, the dispersion (SD of log values) of the raw ECE is larger than that of HD95, which is larger than that of the mean Dice.
- P2. At alpha = 0.10, the CRC threshold varies much more than the region area: SD of log(threshold) larger than SD of log(area).
- P3. At matched region area, the SD of the FNR between runs is smaller than at fixed threshold (ratio below 1).
- P4. The mean Dice increases with the epoch of the evaluated checkpoint (Spearman correlation above 0).
- P5. Gross failures (Dice below 20%) recur on the same images: the number of failures per run varies less than under independent
  failures with equal probability for all images, and the failing images overlap between runs.
- P6. The raw ECE of a run on the validation images is positively correlated with its raw ECE on the test images.

Each prediction is reported as observed or not observed, separately for the two networks, with an interval; ten runs per network give
limited power, so an interval that includes the null value is reported as inconclusive.

## Further analyses fixed in advance

- E3: random calibration and evaluation partitions (`e3_nested_crc_analysis.py`, 50 partitions, same settings as in the article's protocol), variance components
  model / partition / residual, and rank equivalence between all pairs of runs of the same network. A second version uses only test images, split at random into
  halves, so that the calibration images were used neither for training nor for any selection.
- E4: variance between splits and between seeds (block C; three seeds per split).
- E1: test Dice reached by patience rules of 3 and 5 epochs and by the full training, on identical trajectories.
- ECE: paired bootstrap of the test images over the ten models of each network.
- Results for test images with and without a near-twin in the training or validation set (blocks A and B).
