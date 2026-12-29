# Compact replication with two standard networks

Reduced form of the experiments E1, E3, E4, and E5 (see `../proposed_experiments/`): 41 trainings on a CPU with 128 x 128 images. It does
**not** retrain the network of the article. Results: Section V-K of the article and Section S9 of the supplement.

The protocol, the code, and the runs of this folder were prepared with the AI assistant Claude (Anthropic) for the authors.

## Content

| File | Content |
|---|---|
| `PROTOCOL.md`, `frozen.json` | Design and predictions P1 to P6, written before the first run; SHA-256 of the protocol, the training script, the first analysis script, and the job list at that time |
| `ADDENDUM.md`, `frozen_addendum.json` | Corrections and additions decided after a check of the code and before the results were analyzed (block E, added analyses); hashes, also of the data file and the splits |
| `prepare_replication_data.py` | Builds the 128 x 128 copy of the BUSI lesion images (not distributed) |
| `splits/` | Split of the article (`article.json`) and three group-aware splits (`group0` to `group2`, the same as `../proposed_experiments/splits/split_0` to `split_2`) |
| `train_replication.py`, `jobs.json`, `jobs_x0.json`, `jobs_x1.json`, `make_jobs_x.py` | Training and prediction; job lists of the 31 runs and of the 10 added runs (block E) |
| `analyze_replication_v2.py` | Analysis used in the article |
| `analyze_replication.py` | First version, fixed before the runs, kept for comparison |
| `compare_with_main_campaign.py` | Added after the results: the ratios of P1 and P2 and the failure count of P5 for the 29 runs of the main campaign, and the images that fail in both studies |
| `runs/`, `runs_x/` | One JSON file per run: configuration, environment, log of every epoch, class logits of all validation and test images |
| `per_image/` | Per image and run: test Dice, FNR on the threshold grid (validation and test), and region area on the same grid (test) |
| `logs/` | Console logs of the workers: `worker0` and `worker_x0` used the low-power cores 4 to 7, `worker1` and `worker_x1` the performance cores 0 to 3 |
| `results/` | Output of both analysis scripts and of `../proposed_experiments/e3_nested_crc_analysis.py` for each network |

The probability maps (about 5 MB per run) are not included, because of their size and because they contain the reference masks. They can be regenerated
from the seeds; the pretrained U-Net gives identical maps only on the same type of processor core. Model weights were not kept.

## Reproducing

Python 3.12 with PyTorch 2.12.0 (CPU), torchvision 0.27.0, NumPy, SciPy, and Pillow, and the ImageNet weights of ResNet-18 from torchvision
(`resnet18-f37072fd.pth`). From this folder:

```
python prepare_replication_data.py <Dataset_BUSI_with_GT> ../data/split.csv busi128.npz
python train_replication.py --data busi128.npz --jobs jobs.json --out runs --maps maps --weights resnet18-f37072fd.pth
python train_replication.py --data busi128.npz --jobs jobs_x0.json --out runs_x --maps maps_x --weights resnet18-f37072fd.pth
python train_replication.py --data busi128.npz --jobs jobs_x1.json --out runs_x --maps maps_x --weights resnet18-f37072fd.pth
python analyze_replication_v2.py --runs runs --maps maps --runs2 runs_x --maps2 maps_x --splits splits --twins ../data/test_contamination_tau10.csv --published ../data/pawlowska2023_tableB1_pairs.csv --out results/replication_results.json
```

The comparison with the main campaign needs no map:

```
python compare_with_main_campaign.py ../data/per_run_metrics.csv ../data/runs_extracted.json results/replication_results.json results/comparison_main_campaign.json
```

`prepare_replication_data.py` writes `splits/article.json`. A run is skipped if its JSON file or its `.lock` file exists, so remove the files of `runs/`
and `runs_x/` first or write to another folder. One run takes about 8 to 20 minutes with three threads (`REP_THREADS`). For the rank analysis, put the ten maps of one network on the split of
the article (without the repeated run) in one folder and run `../proposed_experiments/e3_nested_crc_analysis.py --maps <folder> --out <folder>`.
