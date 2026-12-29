# Addendum to the protocol of the compact replication

Written on 28 December 2026, while the runs of PROTOCOL.md were in progress, after a second check of the code and before the
results of these runs were analyzed. PROTOCOL.md, train_replication.py, analyze_replication.py, and jobs.json are unchanged
(hashes in `frozen.json`). Everything below is reported as added after the protocol.

## Pilot runs

The first pilot printed the test Dice after each epoch. The width of the plain U-Net, the decoder of the pretrained U-Net, and the number of epochs were then
reduced because of the run time only. From the second pilot on, the test Dice is computed only at validation records and is not printed.

## Corrections of the analysis (version 2)

`analyze_replication_v2.py` replaces the frozen script for the values given in the article; the output of both versions is published.
1. The binarization threshold is selected on post-processed validation masks, and the band fraction is divided by the area of the mask
   before post-processing, as in the code of the article.
2. The permutation test of P5 uses integer counts.

## Added experiment: block E (same seed, other numerical environment)

The check showed that the first training steps of the pretrained U-Net give identical losses but slightly different gradients (relative difference about
1e-6) on the two core types of the processor used (performance cores 0-3 and low-power cores 4-7). Each run of block A was executed on one core type.
In block E, each of the ten trainings of block A is repeated with the same seed, code, data, and number of threads on the other core type. The
plain U-Net gave identical results on both core types and is not repeated.

Question: how large is the variability between two trainings with the same seed, caused only by rounding differences, compared with the
variability between seeds, for one network? Analysis: one-way random-effects model with the seed as factor (ten seeds, two trainings
each); SD between trainings with the same seed, SD between seeds, and their variance ratio with an F interval. No prediction is made.

## Added analyses

Pitman-Morgan intervals for the ratios of P1 and P2; test of the first half of P5 against binomial counts; correlation of Dice with AUC and of AUC with the raw ECE;
sign of the difference between mean confidence and accuracy; all test quantities for images with and without a near-twin; sensitivity to the
near-duplicates of the published list of Pawlowska et al. that the audit missed; variance components of the test-only partitions; paired
image-sampling error of the difference between the two networks.
