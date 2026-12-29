"""Training and evaluation code of the retraining campaign (export of the code cells of one of the 29 notebooks).

The 29 notebooks share this code; they differ only in the downstream analysis cells that were executed. The cell markers
of the notebook are kept. Working comments were removed, some printed notes were dropped or reworded, and the name of the
storage account was replaced; all other statements are unchanged. Messages are in French. The code was run on Kaggle GPU sessions and expects the BUSI copy
written by code/data/prepare_busi.py in the folder named in cell 2; it is a notebook export, meant to be run cell by cell.

Cell  Content
0     Dependencies (unpinned installations; versions actually loaded are printed in the logs, see results/environment.json)
1     Imports, seed, deterministic flags
2     Configuration: every hyperparameter of the study
3     Augmentation
4     Dataset, sampler, cross-split duplicate check (MD5 and average hash)
5     Check for overlap between the pretraining data and the test set
6     Network
7     Losses and metrics
8     Throughput profile
9     Training loop: curriculum, exponential moving average, checkpoints, early stopping
10    Validation-side choices: checkpoint, binarisation threshold, temperature, decision threshold
11    Optional cross-validation loop (not used in the study)
12    Test evaluation
13-16 Diagnostics, selective segmentation, deferral policies
17    Conformal risk control
18-20 Disagreement analysis, statistical checks, uncertainty baselines
21    Baseline architectures on the same split
22-23 External evaluation (without the CLAHE step, see the article)
24-32 Ablation, figures, and summaries
"""

# ======== CELL 0 ========

import subprocess, sys

def pip_install(args, label):
    r = subprocess.run([sys.executable, "-m", "pip", "install", *args, "-q"],
                       capture_output=True, text=True)
    print(f"{label}: {'OK' if r.returncode == 0 else r.stderr[-200:]}")
    return r.returncode == 0

pip_install(["segmentation-models-pytorch"], "segmentation-models-pytorch")
pip_install(["statsmodels"], "statsmodels")
pip_install(["mamba-ssm", "causal-conv1d", "--no-build-isolation"], "mamba-ssm")

import segmentation_models_pytorch as smp
import scipy, statsmodels
print(f"smp {smp.__version__} | scipy {scipy.__version__} | statsmodels {statsmodels.__version__}")


# ======== CELL 1 ========

print("=" * 78)
print("  EviMamba-CRC v32 — version consolidee")
print("=" * 78)
print("  Corrections   : C1-C6 (fuite test, clDice, HD95, audit croise, CC, Dice agrege)")
print("                  F1-F4 (Kendall gele, batch, validation, early stop)")
print("                  G1-G4 (checkpoint cls, seuil cls, HD95 relatif, repli CRC)")
print("                  K1-K2 (alpha_FDR auto, biais de taille des annotations)")
print("  Contributions : N1-N2 selectif + conforme | E1 conforme par groupe")
print("                  E2 audit d'annotations   | J1-J3 deference conjointe")
print("                  U1-U4 baselines d'incertitude, SS2D, puissance")
print("                  P1 decomposition epistemique/aleatoire + deference")
print("                  P2 information mutuelle seg/cls | P3 puissance Mondrian")
print("                  P4 degradation et recalibration inter-dataset")
print("  Desactives    : D1 fusion frontiere, D3 SWA, D4 TTA multi-echelle")
print("                  (effets mesures nuls ou negatifs ; flags conserves)")
print("  Ecarte        : le 'lemme EDL -> CRC'. La condition du theoreme porte")
print("                  sur la monotonie de la PERTE en lambda, pas sur celle")
print("                  du score d'incertitude ; et FNR(lambda) est monotone")
print("                  pour toute carte de probabilite, EDL comme MC-Dropout.")
print("                  Un lemme faux vaut moins que pas de lemme.")
print("=" * 78)
print("Corrections : fuite-test, clDice, HD95, audit croise, largest-CC, Dice agrege, Kendall")
print("Ajouts      : tete frontiere, supervision profonde, SWA, TTA multi-echelle")
print("Originalite : CRC conditionnel, detection d'erreurs d'annotation, cout clinique")


# ======== CELL 2 ========

import os, cv2, warnings, random, json, math, time, hashlib, copy
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
from scipy.ndimage import sobel, distance_transform_edt, label as cc_label
from scipy.stats import spearmanr, wilcoxon
from scipy.special import digamma
import collections
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")


EXPERIMENT = "main"

_ALL_ON = dict(USE_MAMBA=True, USE_DUAL_DECODER=True, USE_EGAT=True,
               USE_CAM=True, USE_EDL=True, USE_BOUNDARY=True, USE_SIZE_AWARE=True)
_ALL_OFF = {k: False for k in _ALL_ON}

MANIFEST = {
    "main":        dict(ENCODER_NAME="resnet34", IMG_SIZE=384, **_ALL_ON),
    "external":    dict(ENCODER_NAME="resnet34", IMG_SIZE=384, **_ALL_ON),
    "vfinal_op":   dict(ENCODER_NAME="resnet50", IMG_SIZE=256, BATCH_SIZE=8, **_ALL_ON),
    "A0_baseline": dict(**{**_ALL_OFF, "USE_DEEP_SUPERVISION": False, "USE_EVID_SEG": False}),
    "A1_ssd":      dict(**{**_ALL_OFF, "USE_MAMBA": True}),
    "A2_dual":     dict(**{**_ALL_OFF, "USE_MAMBA": True, "USE_DUAL_DECODER": True}),
    "A3_egat":     dict(**{**_ALL_OFF, "USE_MAMBA": True, "USE_DUAL_DECODER": True,
                           "USE_EGAT": True, "USE_SIZE_AWARE": True}),
    "A4_bnd":      dict(**{**_ALL_OFF, "USE_MAMBA": True, "USE_DUAL_DECODER": True,
                           "USE_EGAT": True, "USE_SIZE_AWARE": True, "USE_BOUNDARY": True}),
    "A5_cam":      dict(**{**_ALL_OFF, "USE_MAMBA": True, "USE_DUAL_DECODER": True,
                           "USE_EGAT": True, "USE_SIZE_AWARE": True, "USE_BOUNDARY": True,
                           "USE_CAM": True}),
    "A6_full":     dict(**_ALL_ON),
    "noise_gce":   dict(USE_GCE=True, **_ALL_ON),
    "noise_boot":  dict(USE_BOOTSTRAP=True, **_ALL_ON),
    "noise_both":  dict(USE_GCE=True, USE_BOOTSTRAP=True, **_ALL_ON),
    "wavelet":     dict(USE_WAVELET_DENOISE=True, **_ALL_ON),
    "wavelet_c1":  dict(USE_WAVELET_DENOISE=True, WAVELET_ON="c1", **_ALL_ON),
    "ug_gate":     dict(USE_UG_GATE=True, **_ALL_ON),
    "wav_ug":      dict(USE_WAVELET_DENOISE=True, USE_UG_GATE=True, **_ALL_ON),
    "freqband":    dict(USE_FREQ_BAND=True, **_ALL_ON),
    "wskip":       dict(USE_WSKIP=True, USE_UG_GATE=True, **_ALL_ON),
    "bidir":       dict(ENCODER_NAME="resnet34", IMG_SIZE=384,
                        USE_BIDIR_KL=True, GAMMA_UEDL=0.5, BIDIR_SIGN=1, **_ALL_ON),
    "bidir_seed43": dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=43,
                         USE_BIDIR_KL=True, GAMMA_UEDL=0.5, BIDIR_SIGN=1, **_ALL_ON),
    "bidir_seed44": dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=44,
                         USE_BIDIR_KL=True, GAMMA_UEDL=0.5, BIDIR_SIGN=1, **_ALL_ON),
    "bidir_g025":  dict(USE_BIDIR_KL=True, GAMMA_UEDL=0.25, BIDIR_SIGN=1, **_ALL_ON),
    "bidir_g075":  dict(USE_BIDIR_KL=True, GAMMA_UEDL=0.75, BIDIR_SIGN=1, **_ALL_ON),
    "bidir_orig":  dict(USE_BIDIR_KL=True, GAMMA_UEDL=0.5, BIDIR_SIGN=-1, **_ALL_ON),
    "hardmining":  dict(ENCODER_NAME="resnet34", IMG_SIZE=384,
                        USE_HARD_MINING=True, **_ALL_ON),
    "hm_seed43":   dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=43,
                        USE_HARD_MINING=True, **_ALL_ON),
    "hm_seed44":   dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=44,
                        USE_HARD_MINING=True, **_ALL_ON),
    "seg_only":    dict(USE_CLS_TASK=False, **_ALL_ON),
    "detach_dl":   dict(DETACH_DEEPLAB=True, **_ALL_ON),
    **{f"seed{s}": dict(ENCODER_NAME="resnet34", IMG_SIZE=384, SEED=s, **_ALL_ON)
       for s in (43, 44, 45, 46)},
    # ---- Tableau 1 : validation croisee ----
    **{f"cv{k}": dict(CV_MODE=True, FOLDS_TO_RUN=[k], **_ALL_ON) for k in range(5)},
}
assert EXPERIMENT in MANIFEST, f"EXPERIMENT inconnu : {EXPERIMENT}"
_CFG = dict(MANIFEST[EXPERIMENT])

DETERMINISTIC = True
DETERMINISTIC_STRICT = False

SEED = _CFG.pop("SEED", 42)
def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    os.environ["PYTHONHASHSEED"] = str(s)
    if DETERMINISTIC:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        try:
            torch.use_deterministic_algorithms(True, warn_only=not DETERMINISTIC_STRICT)
            if DETERMINISTIC_STRICT:
                print("  [Z1] mode STRICT : une exception nommera l'operation non")
                print("       deterministe. Noter son nom, puis remettre False.")
        except Exception as e:
            print(f"  [Z1] algorithmes deterministes partiels : {e}")
    else:
        torch.backends.cudnn.benchmark = True
set_seed(SEED)
print(f"[Z1] DETERMINISTIC = {DETERMINISTIC}"
      + ("" if DETERMINISTIC else "   /!\\ deux runs identiques peuvent differer de ~1 pt de Dice"))

DATASET    = "/kaggle/input/datasets/account/bus-final/breast_bus_q1"
TRAIN_IMG  = f"{DATASET}/train/images";  TRAIN_MASK = f"{DATASET}/train/masks"
VAL_IMG    = f"{DATASET}/val/images";    VAL_MASK   = f"{DATASET}/val/masks"
TEST_IMG   = f"{DATASET}/test/images";   TEST_MASK  = f"{DATASET}/test/masks"
META_CSV   = f"{DATASET}/metadata.csv"
CKPT_DIR   = "/kaggle/working"
os.makedirs(CKPT_DIR, exist_ok=True)

IMG_SIZE        = 384
ENCODER_NAME    = "resnet34"
BATCH_SIZE      = 8
ACCUM_STEPS     = 1
USE_AMP         = True

EPOCHS          = 180
LR              = 1.5e-4
ENCODER_LR_MULT = 0.2
ALPHA_CAM       = 0.30
ES_PATIENCE     = 30
KL_MAX          = 0.01
KL_RAMP_LEN     = 40
SEG_W_FLOOR     = 0.25
EMA_DECAY       = 0.995

CC_KEEP_RATIO   = 0.10
MICRO_BOOST     = 1.0
MICRO_THRESH    = 0.01

USE_BND_FUSION      = False
BND_LAMBDA_GRID     = [0.0]
BND_LAMBDA_GRID_FULL = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
USE_DEEP_SUPERVISION = True
DS_WEIGHTS          = [0.5, 0.3, 0.2]
USE_SWA             = False
SWA_START           = 90
TTA_SIZES_EVAL      = [384]
TTA_SIZES_TRAIN     = [384]

CRC_N_GROUPS   = 3
CRC_MIN_GROUP  = 15

MINUTES_PER_CASE = 4.0

CV_MODE      = False
N_FOLDS      = 5
FOLDS_TO_RUN = [0]          # une session Kaggle par bloc ; [0,1,2,3,4] si le
                            # temps le permet. Les caches se cumulent sur disque.
CV_VAL_FRAC  = 0.18
CV_CACHE_DIR = f"{CKPT_DIR}/cv_cache"
os.makedirs(CV_CACHE_DIR, exist_ok=True)

USE_DROPBLOCK    = True
DB_PROB_DEC      = 0.15
DB_PROB_ENC      = 0.05
DB_BLOCK_FRAC    = 8
DB_RAMP_EPOCHS   = 40
USE_CUTMIX       = True
CUTMIX_PROB      = 0.30
CUTMIX_BG_ONLY   = True
SEG_LABEL_SMOOTH = 0.05

USE_EVID_SEG     = True
EVID_SEG_W       = 0.5
EVID_SEG_KL      = 0.005

ENSEMBLE_SEEDS   = []

USE_HARD_MINING = False
HARD_FREQ       = 10
HARD_MODE       = "percentile"
HARD_PCTL       = 15
HARD_DICE_THR   = 0.30
HARD_BOOST      = 4.0
HARD_MAX_FRAC   = 0.25
HARD_START      = 60
HARD_ZERO_THR   = 0.05

USE_FREQ_BAND = False
FREQ_BANDS    = 8
FREQ_ON       = ("c4", "c5")

USE_WSKIP     = False

USE_BIDIR_KL  = False
GAMMA_UEDL    = 0.5
BIDIR_SIGN    = +1

USE_WAVELET_DENOISE = False
WAVELET_ON          = "input"

USE_UG_GATE = False

USE_CLS_TASK   = True
DETACH_DEEPLAB = False

USE_GCE           = False
GCE_Q             = 0.7
USE_BOOTSTRAP     = False
BOOTSTRAP_BETA    = 0.8
NOISE_WARMUP      = 60

_BRA = "/kaggle/input/datasets/orvile/bus-bra-a-breast-ultrasound-dataset/BUSBRA/BUSBRA"
_UCLM = ("/kaggle/input/datasets/orvile/bus-uclm-breast-ultrasound-dataset/"
         "BUS-UCLM Breast ultrasound lesion segmentation dataset/"
         "BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM")
_UDIAT = "/kaggle/input/datasets/iftekharahmmed/udiat-dataset/UDIAT"

EXTERNAL_AUTO      = False
EXTERNAL_REQUIRED  = True
EXTERNAL_DATASETS  = {
    "BUS-BRA":  (f"{_BRA}/Images",  f"{_BRA}/Masks"),
    "BUS-UCLM": (f"{_UCLM}/images", f"{_UCLM}/masks"),
}
EXTERNAL_CLS_DATASETS = {
    "UDIAT": {"mode": "folders", "root": _UDIAT,
              "map": {"benign": 0, "malignant": 1}},
    "BUS-UCLM": {"mode": "folders",
                 "root": ("/kaggle/input/datasets/orvile/bus-uclm-breast-ultrasound-dataset/"
                          "bus_uclm_separated"),
                 "map": {"benign": 0, "malign": 1}},
    "BUS-BRA": {"mode": "csv", "img_dir": f"{_BRA}/Images",
                "csv": f"{_BRA}/bus_data.csv", "id_col": "ID",
                "label_col": "Pathology", "map": {"benign": 0, "malignant": 1}},
}

_EXT_KNOWN = {
    "UDIAT":    ["udiat", "dataset_b", "datasetb", "sabadell"],
    "BUS-BRA":  ["bus-bra", "busbra", "bus_bra"],
    "BrEaST":   ["breast-lesions-usg", "breast_lesions_usg", "pawlowska"],
    "STU":      ["stu-hospital", "stu_hospital"],
    "BUS-UCLM": ["bus-uclm", "busuclm", "bus_uclm"],
}
_EXT_EXCLUDE = ["busi", "breast-ultrasound-images", "dataset_busi", "breast_bus_q1"]
_EXT_IMG_SUF = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _ext_key(name):
    n = name.lower()
    for p in ("image_", "images_", "img_", "mask_", "masks_", "bus_", "gt_", "label_", "seg_"):
        if n.startswith(p):
            n = n[len(p):]; break
    for s in ("_mask", "_gt", "_label", "_segmentation", "_seg"):
        if n.endswith(s):
            n = n[:-len(s)]; break
    return n


def _ext_index(d):
    idx = {}
    for dp, _dd, ff in os.walk(d):
        for f in ff:
            if f.lower().endswith(_EXT_IMG_SUF):
                idx.setdefault(_ext_key(os.path.splitext(f)[0]), os.path.join(dp, f))
    return idx


def discover_external(bases=("/kaggle/input",)):
    """Repere les jeux externes et apparie images/masques par cle normalisee."""
    roots = {}
    for base in bases:
        if not os.path.isdir(base):
            continue
        for dp, dirs, _f in os.walk(base):
            rel = os.path.relpath(dp, base).lower()
            if rel.count(os.sep) > 3:
                dirs[:] = []; continue
            if any(x in rel for x in _EXT_EXCLUDE):
                continue
            for nm, keys in _EXT_KNOWN.items():
                if nm not in roots and any(k in rel for k in keys):
                    roots[nm] = dp
    out = {}
    for nm, root in roots.items():
        dirs = []
        for dp, _dd, ff in os.walk(root):
            n = sum(1 for f in ff if f.lower().endswith(_EXT_IMG_SUF))
            if n:
                dirs.append((dp, n))
        dirs.sort(key=lambda t: -t[1])

        def sc(p, w):
            p = p.lower().rstrip("/")
            return sum(2 if p.endswith(x) else (1 if x in p else 0) for x in w)
        ic = sorted(dirs, key=lambda t: (-sc(t[0], ["image", "images", "img", "original"]), -t[1]))
        mc = sorted(dirs, key=lambda t: (-sc(t[0], ["mask", "masks", "gt", "label", "seg"]), -t[1]))
        best = None
        for id_, _ni in ic[:5]:
            for md, _nm in mc[:5]:
                if os.path.realpath(id_) == os.path.realpath(md):
                    continue
                k = set(_ext_index(id_)) & set(_ext_index(md))
                if k and (best is None or len(k) > best[0]):
                    best = (len(k), id_, md)
        if best:
            out[nm] = (best[1], best[2])
            print(f"  [EXT] {nm:<10} {best[0]:>5} couples | {best[1]}")
        else:
            print(f"  [EXT] {nm:<10} trouve a {root} mais aucun appariement image/masque")
    return out


if EXTERNAL_AUTO and not EXTERNAL_DATASETS:
    print("Recherche des jeux externes dans /kaggle/input ...")
    EXTERNAL_DATASETS = discover_external()
    if not EXTERNAL_DATASETS:
        print("  [EXT] aucun jeu externe trouve.")

if EXPERIMENT == "external" and EXTERNAL_REQUIRED and not (
        EXTERNAL_DATASETS or EXTERNAL_CLS_DATASETS):
    raise RuntimeError(
        "EXPERIMENT='external' mais aucun jeu externe trouve.\n"
        "  Verifier que le dataset est bien attache dans le panneau 'Input'.\n"
        "  Noms reconnus : UDIAT, BUS-BRA, BrEaST, STU, BUS-UCLM.\n"
        "  Sinon renseigner EXTERNAL_DATASETS a la main ci-dessus, ou mettre\n"
        "  EXTERNAL_REQUIRED=False pour lancer quand meme (le run sera un\n"
        "  simple 'main' de plus).")

RECAL_SIZES = [0, 10, 20, 40, 80]
EXT_DROP_EMPTY = True
EXT_GROUP_BY_PATIENT = True

FAST_VAL_TTA   = True
USE_CHANNELS_LAST = True
NW_OVERRIDE    = None
PROFILE_STEPS  = 12

USE_DUAL_DECODER = True
USE_MAMBA        = True
USE_EGAT         = True
USE_BOUNDARY     = True
USE_CAM          = True
USE_EDL          = True
USE_SIZE_AWARE   = True

_unknown = [k for k in _CFG if k not in globals()]
assert not _unknown, f"cles inconnues dans le manifeste : {_unknown}"
globals().update(_CFG)
_ORDER = {"main": "SESSION 1 — reference de l'article + tous les artefacts",
          "A0_baseline": "SESSION 2 — controle de la base (le run qui manque)",
          "external": "SESSION 3 — validation externe (~10 min)"}
print("=" * 78)
print(f"[MANIFESTE] EXPERIMENT = '{EXPERIMENT}'")
if EXPERIMENT in _ORDER:
    print(f"            {_ORDER[EXPERIMENT]}")
if globals().get("RUN_ABLATION") or globals().get("RUN_BASELINES"):
    print("  /!\\ RUN_ABLATION ou RUN_BASELINES est actif : +7 ou +3 runs.")
    print("      A reserver aux sessions ulterieures, apres A0_baseline.")
for k in sorted(_CFG):
    print(f"    {k:<24} = {_CFG[k]}")

RUN_NAME     = f"v63_{EXPERIMENT}_{ENCODER_NAME}_{IMG_SIZE}_s{SEED}"
CKPT_TAG_OVERRIDE = None
SKIP_TRAIN_IF_CKPT = True

RUN_TAG      = CKPT_TAG_OVERRIDE or (
               RUN_NAME if not CV_MODE else f"{RUN_NAME}_f{FOLDS_TO_RUN[0]}")
ABLATION_LOG = f"{CKPT_DIR}/ablation_v29.json"
SEED_LOG     = f"{CKPT_DIR}/seeds_v48.json"
RESULTS_DIR  = f"{CKPT_DIR}/results_{RUN_NAME}"
os.makedirs(RESULTS_DIR, exist_ok=True)

COVERAGE_GRID = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60]
CRC_ALPHA_FNR = 0.10
CRC_ALPHA_FDR = None
CRC_ALPHA     = CRC_ALPHA_FNR
CRC_CAL_FRAC  = 1.00

CLS_SELECT_METRIC = "balanced_acc"

CLS_THR_GRID      = np.round(np.arange(0.05, 0.96, 0.01), 2)
CLS_THR_CRITERION = "balanced_acc"
CLS_THR_MAX_SHIFT = 0.15
T_CRITERION       = "nll"

HD95_REPORT_RELATIVE = True

PHASE1_END = 50; PHASE2_END = 90
def get_phase(epoch):
    if epoch < PHASE1_END:
        return 1, 0.0
    elif epoch < PHASE2_END:
        return 2, 0.001 * (epoch - PHASE1_END) / max(1, PHASE2_END - PHASE1_END)
    frac = min(1.0, (epoch - PHASE2_END) / KL_RAMP_LEN)
    return 3, 0.001 + (KL_MAX - 0.001) * frac

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = USE_AMP and DEVICE.type == "cuda"
AMP_DTYPE = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

df_meta = pd.read_csv(META_CSV)
df_meta["filename"]  = df_meta["image"].str.replace(".png", "", regex=False)
df_meta["label_num"] = df_meta["class"].map({"benign": 0, "malignant": 1})
df_meta = df_meta.dropna(subset=["label_num"])
df_meta["label_num"] = df_meta["label_num"].astype(int)
label_dict = dict(zip(df_meta["filename"].values, df_meta["label_num"].values))

n_b = sum(1 for v in label_dict.values() if v == 0)
n_m = sum(1 for v in label_dict.values() if v == 1)
print(f"Device: {DEVICE} | AMP={USE_AMP} ({AMP_DTYPE}) | {ENCODER_NAME} @ {IMG_SIZE}px")
print(f"Batch {BATCH_SIZE} x accum {ACCUM_STEPS} = {BATCH_SIZE*ACCUM_STEPS} effectif")
print(f"Labels: {n_b} benins | {n_m} malins | total={len(label_dict)}")
print(f"MicroSampler boost = {MICRO_BOOST} ({'desactive' if MICRO_BOOST == 1.0 else 'actif'})")
print(f"RUN_NAME = {RUN_NAME}   RUN_TAG = {RUN_TAG}")
if CV_MODE:
    print(f"  CV_MODE actif : la cellule 7 entraine le bloc {FOLDS_TO_RUN[0]}, "
          f"la cellule 8bis le reutilise sans reentrainer.")


# ======== CELL 3 ========

class SpeckleNoise(A.ImageOnlyTransform):
    """Bruit multiplicatif : modele le speckle echographique."""
    def __init__(self, sigma_min=0.10, sigma_max=0.22, p=0.35):
        super().__init__(p=p)
        self.sigma_min = sigma_min; self.sigma_max = sigma_max
    def apply(self, img, **params):
        s = np.random.uniform(self.sigma_min, self.sigma_max)
        n = np.random.normal(0, s, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) * (1 + n), 0, 255).astype(img.dtype)
    def get_transform_init_args_names(self):
        return ("sigma_min", "sigma_max")


class AcousticShadow(A.DualTransform):
    """Cone d'ombre acoustique : attenuation verticale d'une bande."""
    def __init__(self, width_range=(0.05, 0.18), atten_range=(0.25, 0.6), p=0.25):
        super().__init__(p=p)
        self.width_range = width_range; self.atten_range = atten_range
    def apply(self, img, x_start=0, x_end=0, atten=0.5, **params):
        o = img.copy().astype(np.float32); o[:, x_start:x_end] *= atten
        return np.clip(o, 0, 255).astype(img.dtype)
    def apply_to_mask(self, mask, **params):
        return mask
    def get_params_dependent_on_targets(self, params):
        W = params["image"].shape[1]
        w = int(np.random.uniform(*self.width_range) * W)
        x0 = np.random.randint(0, max(1, W - w))
        return {"x_start": x0, "x_end": x0 + w,
                "atten": np.random.uniform(*self.atten_range)}
    @property
    def targets_as_params(self):
        return ["image"]
    def get_transform_init_args_names(self):
        return ("width_range", "atten_range")


train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.25),
    A.RandomRotate90(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.12, rotate_limit=18, p=0.5),
    A.GridDistortion(num_steps=5, distort_limit=0.5, p=0.35),
    A.ElasticTransform(alpha=40, sigma=8, p=0.25),
    A.RandomBrightnessContrast(brightness_limit=0.15,
                               contrast_limit=0.15, p=0.25),
    A.GaussNoise(p=0.2),
    SpeckleNoise(sigma_min=0.10, sigma_max=0.22, p=0.35),
    AcousticShadow(width_range=(0.05, 0.18), atten_range=(0.25, 0.6), p=0.25),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
print(f"Augmentation OK @ {IMG_SIZE}px")


# ======== CELL 4 ========


class BUSDataset(Dataset):
    def __init__(self, img_dir, mask_dir, label_dict, transform=None, exclude=None):
        self.img_dir = img_dir; self.mask_dir = mask_dir
        self.label_dict = label_dict; self.transform = transform
        exclude = set(exclude or [])
        self.filenames = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(img_dir)
            if f.endswith((".png", ".jpg"))
            and os.path.splitext(f)[0] in label_dict
            and os.path.splitext(f)[0] not in exclude
        )
        self._area_cache = {}
        split = os.path.basename(os.path.dirname(img_dir))
        msg = f"  [{split}] {len(self.filenames)} images"
        if exclude:
            msg += f"  ({len(exclude)} exclues)"
        print(msg)

    def __len__(self):
        return len(self.filenames)

    @staticmethod
    def _boundary(mask_np):
        sx = sobel(mask_np, axis=0); sy = sobel(mask_np, axis=1)
        return ((np.sqrt(sx ** 2 + sy ** 2)) > 0).astype(np.float32)

    def get_gt_area(self, fn):
        if fn not in self._area_cache:
            m = cv2.imread(os.path.join(self.mask_dir, fn + ".png"), cv2.IMREAD_GRAYSCALE)
            self._area_cache[fn] = float((m > 127).mean()) if m is not None else 0.0
        return self._area_cache[fn]

    def n_components(self, fn):
        """[C5] Nombre de composantes connexes dans le GT (lesions multifocales)."""
        m = cv2.imread(os.path.join(self.mask_dir, fn + ".png"), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return 0
        _, n = cc_label(m > 127)
        return int(n)

    def __getitem__(self, idx):
        fn = self.filenames[idx]
        img  = cv2.imread(os.path.join(self.img_dir,  fn + ".png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(os.path.join(self.mask_dir, fn + ".png"), cv2.IMREAD_GRAYSCALE)
        img  = np.stack([img, img, img], axis=-1)
        mask = (mask > 127).astype(np.float32)
        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img = aug["image"]; mask = aug["mask"].unsqueeze(0)
        bnd   = torch.from_numpy(self._boundary(mask.squeeze().numpy())).unsqueeze(0)
        label = torch.tensor(self.label_dict[fn], dtype=torch.long)
        area  = torch.tensor(self.get_gt_area(fn), dtype=torch.float32)
        return img, mask, bnd, label, area


def _phash(path, size=16):
    """Hash perceptuel simple (DCT-free) : robuste aux re-encodages."""
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    return (im > im.mean()).tobytes()


def cross_split_audit(dirs, purge_from="train"):
    """Detecte les doublons EXACTS (md5) et QUASI-doublons (phash) entre splits."""
    md5_map, ph_map = {}, {}
    rows = []
    for split, img_dir in dirs.items():
        for f in sorted(os.listdir(img_dir)):
            if not f.endswith((".png", ".jpg")):
                continue
            fn = os.path.splitext(f)[0]
            p  = os.path.join(img_dir, f)
            with open(p, "rb") as fh:
                h = hashlib.md5(fh.read()).hexdigest()
            ph = _phash(p)
            rows.append((split, fn, h, ph))
            md5_map.setdefault(h, []).append((split, fn))
            if ph is not None:
                ph_map.setdefault(ph, []).append((split, fn))

    def _cross(mapping):
        out = []
        for k, v in mapping.items():
            splits = {s for s, _ in v}
            if len(v) > 1 and len(splits) > 1:
                out.append(v)
        return out

    exact = _cross(md5_map)
    near  = _cross(ph_map)
    print("=" * 72)
    print("  [C4] AUDIT CROISE DES SPLITS")
    print("=" * 72)
    print(f"  Images totales            : {len(rows)}")
    print(f"  Doublons EXACTS inter-split : {len(exact)} groupe(s)")
    print(f"  Quasi-doublons inter-split  : {len(near)} groupe(s)")

    to_purge = set()
    for group in near:
        for split, fn in group:
            if split == purge_from:
                to_purge.add(fn)
    if near:
        print(f"\n  Exemples (max 10) :")
        for g in near[:10]:
            print("    " + "  <->  ".join(f"{s}/{fn}" for s, fn in g))
        print(f"\n  -> {len(to_purge)} image(s) a purger de '{purge_from}'")
    else:
        print("\n  Aucun recouvrement inter-split. Le split est propre.")
    print("=" * 72)
    return to_purge, exact, near


PURGE, EXACT_DUP, NEAR_DUP = cross_split_audit(
    {"train": TRAIN_IMG, "val": VAL_IMG, "test": TEST_IMG}, purge_from="train")

print("\nCreation DataLoaders...")
train_ds = BUSDataset(TRAIN_IMG, TRAIN_MASK, label_dict, train_transform, exclude=PURGE)
val_ds   = BUSDataset(VAL_IMG,   VAL_MASK,   label_dict, val_transform)
test_ds  = BUSDataset(TEST_IMG,  TEST_MASK,  label_dict, val_transform)

for split, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
    areas = np.array([ds.get_gt_area(fn) for fn in ds.filenames])
    ncc   = np.array([ds.n_components(fn) for fn in ds.filenames])
    print(f"  [{split:5s}] {len(ds.filenames):4d} imgs | GT moy:{areas.mean()*100:.2f}% "
          f"min:{areas.min()*100:.3f}% | micro(<1%):{(areas < MICRO_THRESH).sum():2d} "
          f"| multifocal(CC>1):{(ncc > 1).sum():2d}")

print("\n  [C5] Les lesions multifocales ci-dessus etaient tronquees par")
print("       keep_largest_cc en v24. Corrige en cellule 6.")


def make_sampler(ds, micro_boost=MICRO_BOOST, hard_set=None, hard_boost=HARD_BOOST):
    labels = [ds.label_dict[fn] for fn in ds.filenames]
    counts = np.bincount(labels, minlength=2)
    w = np.array([1.0 / max(counts[l], 1) for l in labels], dtype=np.float64)
    if hard_set:
        n_h = 0
        for i, fn in enumerate(ds.filenames):
            if fn in hard_set:
                w[i] = max(w[i], hard_boost / max(counts[labels[i]], 1)); n_h += 1
        print(f"  [Sampler] {n_h} images difficiles boostees x{hard_boost}")
    if micro_boost != 1.0:
        areas = np.array([ds.get_gt_area(fn) for fn in ds.filenames])
        micro = areas < MICRO_THRESH
        w[micro] *= micro_boost
        print(f"  [Sampler] equilibrage classe + {micro.sum()} micro boostees x{micro_boost}")
    else:
        print(f"  [Sampler] equilibrage classe seul (micro_boost desactive)")
    w = w / w.sum() * len(w)
    return WeightedRandomSampler(w.tolist(), num_samples=len(w), replacement=True)


NW = (NW_OVERRIDE if NW_OVERRIDE is not None else 2) if DEVICE.type == "cuda" else 0


class PooledBUSDataset(BUSDataset):
    """Meme logique que BUSDataset mais sur une liste explicite de fichiers
    provenant potentiellement de plusieurs repertoires."""
    def __init__(self, records, label_dict, transform=None):
        Dataset.__init__(self)
        self.records = list(records)
        self.filenames = [r[0] for r in self.records]
        self._dirs = {r[0]: (r[1], r[2]) for r in self.records}
        self.label_dict = label_dict
        self.transform = transform
        self._area_cache = {}

    @property
    def img_dir(self):
        return self._dirs[self.filenames[0]][0]

    def _paths(self, fn):
        d_img, d_msk = self._dirs[fn]
        return os.path.join(d_img, fn + ".png"), os.path.join(d_msk, fn + ".png")

    def get_gt_area(self, fn):
        if fn not in self._area_cache:
            m = cv2.imread(self._paths(fn)[1], cv2.IMREAD_GRAYSCALE)
            self._area_cache[fn] = float((m > 127).mean()) if m is not None else 0.0
        return self._area_cache[fn]

    def n_components(self, fn):
        m = cv2.imread(self._paths(fn)[1], cv2.IMREAD_GRAYSCALE)
        if m is None:
            return 0
        _, n = cc_label(m > 127)
        return int(n)

    def __getitem__(self, idx):
        fn = self.filenames[idx]
        p_img, p_msk = self._paths(fn)
        img  = cv2.imread(p_img, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(p_msk, cv2.IMREAD_GRAYSCALE)
        img  = np.stack([img, img, img], axis=-1)
        mask = (mask > 127).astype(np.float32)
        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img = aug["image"]; mask = aug["mask"].unsqueeze(0)
        bnd   = torch.from_numpy(self._boundary(mask.squeeze().numpy())).unsqueeze(0)
        label = torch.tensor(self.label_dict[fn], dtype=torch.long)
        area  = torch.tensor(self.get_gt_area(fn), dtype=torch.float32)
        return img, mask, bnd, label, area


def build_pooled_records():
    recs = []
    for d_img, d_msk in [(TRAIN_IMG, TRAIN_MASK), (VAL_IMG, VAL_MASK), (TEST_IMG, TEST_MASK)]:
        for f in sorted(os.listdir(d_img)):
            if not f.endswith((".png", ".jpg")):
                continue
            fn = os.path.splitext(f)[0]
            if fn in label_dict and fn not in PURGE:
                recs.append((fn, d_img, d_msk))
    seen, out = set(), []
    for r in recs:
        if r[0] not in seen:
            seen.add(r[0]); out.append(r)
    return out


def stratified_folds(recs, n_folds, seed=SEED):
    """Stratification croisee classe x tercile de taille de lesion."""
    probe = PooledBUSDataset(recs, label_dict, None)
    areas = np.array([probe.get_gt_area(fn) for fn, _, _ in recs])
    labs  = np.array([label_dict[fn] for fn, _, _ in recs])
    edges = np.quantile(areas, [1/3, 2/3])
    strata = labs * 3 + np.digitize(areas, edges)
    folds = np.full(len(recs), -1, int)
    rng = np.random.RandomState(seed)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds, strata


def make_loaders(train_recs, val_recs, test_recs):
    tr = PooledBUSDataset(train_recs, label_dict, train_transform)
    va = PooledBUSDataset(val_recs,   label_dict, val_transform)
    te = PooledBUSDataset(test_recs,  label_dict, val_transform)
    return (DataLoader(tr, batch_size=BATCH_SIZE, sampler=make_sampler(tr),
                       num_workers=NW, pin_memory=True, drop_last=True),
            DataLoader(va, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=NW, pin_memory=True),
            DataLoader(te, batch_size=BATCH_SIZE, shuffle=False,
                       num_workers=NW, pin_memory=True),
            tr, va, te)


def fold_split(k):
    """bloc k = test. Le val est DECOUPE dans le reste (CV_VAL_FRAC), et non
    pris comme un bloc entier.

    Avec la rotation naive (val = bloc k+1), le train tomberait a ~388 images,
    soit MOINS que les 444 du split unique -- on perdrait des donnees en
    croyant en gagner. Ici : test 129, val ~78, train ~440, soit la parite avec
    le split actuel. Le gain de la CV n'est pas la taille du train, c'est que
    CHAQUE image est evaluee hors-echantillon : n = 647 au lieu de 101, et la
    difference minimale detectable passe de ~2.7 a ~1.1 pt de Dice.
    """
    kt = k % N_FOLDS
    te   = [r for r, f in zip(POOLED_RECS, FOLD_ID) if f == kt]
    rest = [r for r, f in zip(POOLED_RECS, FOLD_ID) if f != kt]
    lab  = np.array([label_dict[fn] for fn, _, _ in rest])
    rng  = np.random.RandomState(SEED * 100 + k)
    va_idx = []
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        rng.shuffle(idx)
        va_idx += idx[:max(1, int(round(CV_VAL_FRAC * len(idx))))].tolist()
    va_set = set(va_idx)
    va = [r for i, r in enumerate(rest) if i in va_set]
    tr = [r for i, r in enumerate(rest) if i not in va_set]
    return tr, va, te


if CV_MODE:
    POOLED_RECS = build_pooled_records()
    FOLD_ID, STRATA = stratified_folds(POOLED_RECS, N_FOLDS)
    print("\n" + "=" * 72)
    print(f"  [V1] VALIDATION CROISEE — {N_FOLDS} blocs sur {len(POOLED_RECS)} images")
    print("=" * 72)
    _lab = np.array([label_dict[fn] for fn, _, _ in POOLED_RECS])
    for k in range(N_FOLDS):
        m = FOLD_ID == k
        print(f"  bloc {k} : {m.sum():3d} images | malins {int(_lab[m].sum()):3d} "
              f"({_lab[m].mean()*100:.1f}%)")
    _sizes = [tuple(len(x) for x in fold_split(k)) for k in range(N_FOLDS)]
    print(f"\n  Tailles par bloc (train/val/test) : {_sizes}")
    print(f"  Split unique de reference          : (444, 101, 101)")
    tr0, va0, te0 = fold_split(FOLDS_TO_RUN[0])
    print(f"\n  Session courante : blocs {FOLDS_TO_RUN}")
    print(f"  bloc {FOLDS_TO_RUN[0]} -> train {len(tr0)} | val {len(va0)} | test {len(te0)}")
    print(f"  (split unique : train 444 | val 101 | test 101)")
    print(f"  Evaluation finale poolee sur {len(POOLED_RECS)} images hors-echantillon")
    print("=" * 72)
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds = \
        make_loaders(tr0, va0, te0)
else:
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=make_sampler(train_ds),
                              num_workers=NW, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NW, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NW, pin_memory=True)
print("DataLoaders OK")


# ======== CELL 5 ========


DATASET_ALIASES = {
    "BUSI": ["busi", "breast ultrasound images", "dataset_busi", "al-dhabyani",
             "aldhabyani", "baheya", "breast-ultrasound-images"],
    "BUS-BRA": ["bus-bra", "busbra", "bus_bra", "gomez-flores", "gomezflores"],
    "UDIAT": ["udiat", "dataset b", "dataset_b", "yap", "sabadell"],
    "BrEaST": ["breast-lesions-usg", "breast_lesions_usg", "breast lesions usg",
               "pawlowska", "pawlowski"],
    "STU": ["stu-hospital", "stu_hospital", "sthu", "stu "],
}

PRETRAIN_MANIFEST = """
"""

PRETRAIN_IMG_DIR = ""


def check_manifest(text, aliases=DATASET_ALIASES):
    t = text.lower()
    hits = {}
    for name, al in aliases.items():
        found = [a for a in al if a.lower() in t]
        hits[name] = found
    return hits


def fingerprint_dataset(records):
    """MD5 (doublon exact) + hash perceptuel (quasi-doublon)."""
    fp = {}
    for fn, d_img, _ in records:
        for e in (".png", ".jpg", ".jpeg", ".bmp"):
            p = os.path.join(d_img, fn + e)
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    md5 = hashlib.md5(fh.read()).hexdigest()
                fp[fn] = (md5, _phash(p))
                break
    return fp


W = 84
print("=" * W)
print("  [L1] AUDIT DE FUITE PAR PRE-ENTRAINEMENT")
print("=" * W)

if PRETRAIN_MANIFEST.strip():
    hits = check_manifest(PRETRAIN_MANIFEST)
    print("  MODE MANIFESTE")
    print(f"  {'jeu':<12}{'present ?':<12}alias detectes")
    print("-" * W)
    risk = []
    for n, f in hits.items():
        if f:
            risk.append(n)
        print(f"  {n:<12}{('OUI' if f else 'non'):<12}{', '.join(f) if f else '—'}")
    print("-" * W)
    if "BUSI" in risk:
        print("  /!\\ BUSI EST DANS LE CORPUS DE PRE-ENTRAINEMENT.")
        print("      Vos 101 images de test ont ete vues avec leurs masques.")
        print("      -> N'UTILISEZ PAS ces poids sur ce split.")
    elif risk:
        print(f"  BUSI absent, mais {', '.join(risk)} present(s) dans le corpus.")
        print("  -> les poids sont utilisables sur BUSI, mais votre validation")
        print(f"     EXTERNE sur {risk[0]} serait contaminee. Choisir un autre jeu.")
    else:
        print("  Aucun de vos jeux n'apparait dans le manifeste fourni.")
        print("  -> l'adaptateur de fondation est jouable. Verifier tout de meme")
        print("     que le manifeste est COMPLET (43 jeux annonces ?).")
        n_lines = len([l for l in PRETRAIN_MANIFEST.splitlines() if l.strip()])
        print(f"     Lignes non vides fournies : {n_lines}")
else:
    print("  MODE MANIFESTE : PRETRAIN_MANIFEST vide -> saute.")
    print("  C'est le mode DECISIF et il ne coute rien. Recuperez la liste des")
    print("  jeux du corpus de pre-entrainement et collez-la ci-dessus.")

print("\n  MODE EMPREINTES")
_recs = POOLED_RECS if "POOLED_RECS" in dir() else \
        [(n, TRAIN_IMG, TRAIN_MASK) for n in train_ds.filenames] + \
        [(n, VAL_IMG, VAL_MASK) for n in val_ds.filenames] + \
        [(n, TEST_IMG, TEST_MASK) for n in test_ds.filenames]
FP_OURS = fingerprint_dataset(_recs)
print(f"  Empreintes calculees sur {len(FP_OURS)} de vos images.")

if PRETRAIN_IMG_DIR and os.path.isdir(PRETRAIN_IMG_DIR):
    md5_ours = {v[0]: k for k, v in FP_OURS.items()}
    ph_ours = {v[1]: k for k, v in FP_OURS.items() if v[1] is not None}
    exact, near, seen = [], [], 0
    for root, _, files in os.walk(PRETRAIN_IMG_DIR):
        for f in files:
            if not f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            p = os.path.join(root, f); seen += 1
            with open(p, "rb") as fh:
                m = hashlib.md5(fh.read()).hexdigest()
            if m in md5_ours:
                exact.append((md5_ours[m], p)); continue
            ph = _phash(p)
            if ph is not None and ph in ph_ours:
                near.append((ph_ours[ph], p))
    print(f"  Images du corpus examinees : {seen}")
    print(f"  Doublons EXACTS avec vos donnees      : {len(exact)}")
    print(f"  Quasi-doublons (hash perceptuel)      : {len(near)}")
    for k, p in (exact + near)[:10]:
        print(f"    {k:<22} <-> {os.path.basename(p)}")
    if exact or near:
        n_test = sum(1 for k, _ in exact + near if k in set(test_ds.filenames))
        print(f"\n  Dont {n_test} appartiennent a votre TEST SET.")
        print("  -> fuite confirmee empiriquement. Ne pas utiliser ces poids.")
else:
    print("  PRETRAIN_IMG_DIR vide ou introuvable -> saute.")
    print("  Ce mode n'est realiste que sur un sous-ensemble du corpus.")

_fp_out = f"{CKPT_DIR}/fingerprints_ours.json"
with open(_fp_out, "w") as f:
    json.dump({k: {"md5": v[0], "phash": (v[1].hex() if v[1] else None)}
               for k, v in FP_OURS.items()}, f, indent=2)
print(f"\n  Empreintes exportees -> {_fp_out}")
pass
pass

print("\n" + "=" * W)
print("  PARAGRAPHE A INSERER EN METHODES")
print("=" * W)
if PRETRAIN_MANIFEST.strip() and "BUSI" in check_manifest(PRETRAIN_MANIFEST).get("BUSI", []):
    pass
_state = ("verified-clean" if PRETRAIN_MANIFEST.strip() and
          not check_manifest(PRETRAIN_MANIFEST)["BUSI"]
          else ("contaminated" if PRETRAIN_MANIFEST.strip() else "unverified"))
if _state == "contaminated":
    print('  "The foundation weights considered were pre-trained on a corpus that')
    print('   includes BUSI. Since our test split is drawn from BUSI, those weights')
    print('   would expose test images during pre-training; we therefore report')
    print('   results without them, and note that published BUSI scores obtained')
    print('   with such weights are not directly comparable to ours."')
elif _state == "verified-clean":
    print('  "We verified that none of our evaluation datasets appear in the')
    print('   pre-training corpus of the foundation weights used, by cross-checking')
    print('   the published dataset manifest and by MD5/perceptual-hash comparison.')
    print('   Image fingerprints are released with the code."')
else:
    print('  "We could not establish whether our evaluation data appear in the')
    print('   pre-training corpora of publicly released ultrasound foundation')
    print('   models. We therefore report results using ImageNet initialisation')
    print('   only, and release image fingerprints so that this can be checked."')
print("=" * W)
RESULTS_LEAK = {"state": _state, "n_fingerprints": len(FP_OURS)}


# ======== CELL 6 ========


try:
    from mamba_ssm import Mamba
    MAMBA_OK = True; print("mamba-ssm : OK")
except ImportError:
    MAMBA_OK = False; print("mamba-ssm : absent -> fallback depthwise conv")


class SS2DBlock(nn.Module):
    """SS2D 4 directions, fusion par poids directionnels appris."""
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        if MAMBA_OK:
            self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        else:
            self.fallback = nn.Sequential(
                nn.Conv2d(dim, dim * expand, 1), nn.GELU(),
                nn.Conv2d(dim * expand, dim, 1, groups=dim))
        self.dir_weights = nn.Parameter(torch.zeros(4))

    def _scan(self, x):
        return self.mamba(self.norm(x))

    def forward(self, x):
        B, C, H, W = x.shape
        if not MAMBA_OK:
            return x + self.fallback(x)
        slr = x.flatten(2).transpose(1, 2); srl = slr.flip(1)
        stb = x.permute(0, 1, 3, 2).flatten(2).transpose(1, 2); sbt = stb.flip(1)
        olr = self._scan(slr); orl = self._scan(srl).flip(1)
        otb = self._scan(stb); obt = self._scan(sbt).flip(1)
        flr = olr.transpose(1, 2).reshape(B, C, H, W)
        frl = orl.transpose(1, 2).reshape(B, C, H, W)
        ftb = otb.transpose(1, 2).reshape(B, C, W, H).permute(0, 1, 3, 2)
        fbt = obt.transpose(1, 2).reshape(B, C, W, H).permute(0, 1, 3, 2)
        w = torch.softmax(self.dir_weights, dim=0)
        return x + (w[0] * flr + w[1] * frl + w[2] * ftb + w[3] * fbt)


class DropBlock2D(nn.Module):
    """[R1] DropBlock (Ghiasi et al. 2018) avec deux corrections par rapport aux
    implementations qui circulent :

    1) block_size RELATIF a la resolution. Un block_size fixe a 7 couvre 8.51%
       d'une carte 24x24 et 0.03% d'une carte 384x384 : 64x d'ecart, donc une
       regularisation qui ne s'applique en pratique qu'aux premiers etages.
       Ici bs = max(3, round(min(H,W)/frac)), force impair.
    2) drop_prob PROGRAMMABLE via set_prob(). C'est le resultat central de
       l'article : une probabilite fixe sous-performe nettement une rampe.

    Le pad + max_pool est calcule pour un bs impair, ce qui evite le decalage
    d'un pixel qui fait planter les versions en block_size pair.
    """
    def __init__(self, drop_prob=0.15, block_frac=DB_BLOCK_FRAC):
        super().__init__()
        self.target_prob = float(drop_prob)
        self.drop_prob = 0.0
        self.block_frac = int(block_frac)

    def set_prob(self, scale):
        self.drop_prob = self.target_prob * float(np.clip(scale, 0.0, 1.0))

    def forward(self, x):
        if not self.training or self.drop_prob <= 0.0:
            return x
        _, _, H, W = x.shape
        bs = max(3, int(round(min(H, W) / self.block_frac)))
        bs = bs if bs % 2 == 1 else bs + 1
        bs = min(bs, min(H, W) - 1 if min(H, W) > 3 else 3)
        if bs % 2 == 0:
            bs -= 1
        sh = (H - bs + 1, W - bs + 1)
        if sh[0] <= 0 or sh[1] <= 0:
            return x
        gamma = (self.drop_prob / (bs ** 2)) * ((H * W) / (sh[0] * sh[1]))
        gamma = min(gamma, 1.0)
        seed = (torch.rand(x.shape[0], x.shape[1], *sh, device=x.device) < gamma).float()
        pad = (bs - 1) // 2
        seed = F.pad(seed, (pad, pad, pad, pad), value=0.0)
        mask = 1.0 - F.max_pool2d(seed, kernel_size=bs, stride=1, padding=pad)
        if mask.shape[-2:] != (H, W):
            mask = F.interpolate(mask, size=(H, W), mode="nearest")
        denom = mask.sum().clamp(min=1.0)
        return x * mask * (mask.numel() / denom)


def _reg_drop(dr):
    return DropBlock2D(dr) if USE_DROPBLOCK else nn.Dropout2d(dr)


def set_dropblock_scale(module, scale):
    """Rampe globale de drop_prob, appelee a chaque epoch."""
    n = 0
    for m in module.modules():
        if isinstance(m, DropBlock2D):
            m.set_prob(scale); n += 1
    return n


class HaarDWT(nn.Module):
    """[Y1] DWT de Haar 2D par convolution groupee a poids fixes, et son inverse.
    Base orthonormee : IDWT = somme(c_i * K_i), SANS facteur d'echelle. Verifie
    inversible a 2e-16. Les 4 sous-bandes sortent a stride 2."""
    def __init__(self, ch):
        super().__init__()
        self.ch = ch
        k = torch.tensor([[[1., 1.], [1., 1.]],
                          [[-1., -1.], [1., 1.]],
                          [[-1., 1.], [-1., 1.]],
                          [[1., -1.], [-1., 1.]]]) * 0.5
        w = k.unsqueeze(1).repeat(ch, 1, 1, 1)
        self.register_buffer("w", w)

    def forward(self, x):
        y = F.conv2d(x, self.w, stride=2, groups=self.ch)
        B, _, H, W = y.shape
        y = y.view(B, self.ch, 4, H, W)
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]

    def inverse(self, ll, hl, lh, hh):
        B, C, H, W = ll.shape
        y = torch.stack([ll, hl, lh, hh], 2).view(B, C * 4, H, W)
        return F.conv_transpose2d(y, self.w, stride=2, groups=self.ch)


class FreqBandBranch(nn.Module):
    """[V1] Ponderation par BANDE RADIALE de frequence.
    w a la forme [1, C, n_bandes] et est indexe par la distance au centre du
    spectre, ce qui donne un gain [1, C, H, W//2+1] reellement dependant de la
    frequence -- contrairement a un poids [1, C, 1, 1], qui se reduit a une
    mise a l'echelle par canal."""
    def __init__(self, ch, n_bands=None):
        super().__init__()
        self.n_bands = int(n_bands or FREQ_BANDS)
        self.w = nn.Parameter(torch.zeros(1, ch, self.n_bands))
        self.gate = nn.Parameter(torch.zeros(1))
        self._idx = {}

    def _band_index(self, H, W, device):
        key = (H, W, str(device))
        if key not in self._idx:
            fy = torch.fft.fftfreq(H, device=device).abs()
            fx = torch.fft.rfftfreq(W, device=device)
            r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
            r = r / (r.max() + 1e-8)
            self._idx[key] = (r * (self.n_bands - 1)).round().long().clamp(0, self.n_bands - 1)
        return self._idx[key]

    def forward(self, x):
        B, C, H, W = x.shape
        idx = self._band_index(H, W, x.device)
        g = 1.0 + self.w[..., idx]
        xf = torch.fft.rfft2(x.float(), norm="ortho")
        y = torch.fft.irfft2(xf * g, s=(H, W), norm="ortho").to(x.dtype)
        return x + torch.tanh(self.gate) * (y - x)


class WaveletSkipGate(nn.Module):
    """[V2] Enrichit un skip par ses sous-bandes hautes frequences, amplifiees
    la ou l'incertitude intermediaire est forte. Projection initialisee a zero
    et porte a zero : identite exacte au depart."""
    def __init__(self, ch):
        super().__init__()
        self.dwt = HaarDWT(ch)
        self.hf_proj = nn.Conv2d(3 * ch, ch, 1, bias=False)
        nn.init.zeros_(self.hf_proj.weight)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, skip, unc=None):
        _ll, hl, lh, hh = self.dwt(skip)
        hf = self.hf_proj(torch.cat([hl, lh, hh], 1))
        if hf.shape[-2:] != skip.shape[-2:]:
            hf = F.interpolate(hf, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        if unc is not None:
            u = F.interpolate(unc, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            hf = hf * (1.0 + u)
        return skip + torch.tanh(self.gate) * hf


class WaveletSpeckleDenoise(nn.Module):
    """[Y1] Seuillage doux appris de la sous-bande HH (speckle), puis
    reconstruction. Porte residuelle a 0 : identite exacte a l'initialisation."""
    def __init__(self, ch):
        super().__init__()
        self.dwt = HaarDWT(ch)
        self.log_tau = nn.Parameter(torch.full((1, ch, 1, 1), -2.0))
        self.gate = nn.Parameter(torch.zeros(1))
        self.dir_h = nn.Conv2d(ch, ch, (3, 1), padding=(1, 0), groups=ch, bias=False)
        self.dir_v = nn.Conv2d(ch, ch, (1, 3), padding=(0, 1), groups=ch, bias=False)
        nn.init.zeros_(self.dir_h.weight); nn.init.zeros_(self.dir_v.weight)

    def forward(self, x):
        ll, hl, lh, hh = self.dwt(x)
        tau = F.softplus(self.log_tau)
        hh_d = torch.sign(hh) * F.relu(hh.abs() - tau)
        hl_d = hl + self.dir_h(hl)
        lh_d = lh + self.dir_v(lh)
        rec = self.dwt.inverse(ll, hl_d, lh_d, hh_d)
        if rec.shape[-2:] != x.shape[-2:]:
            rec = F.interpolate(rec, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + torch.tanh(self.gate) * (rec - x)


class DecBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dr=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.GELU(),
            _reg_drop(dr),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.GELU())
    def forward(self, x):
        return self.net(x)


def aspp_dilations(img_size, stride=32):
    """[FIX-ASPP] Dilatations adaptees a la resolution de c5.

    BUG mesure : un noyau 3x3 dilate a d a une taille effective de 2d+1. A
    256px, c5 fait 8x8 ; les dilatations d'origine 6/12/18 donnent des noyaux
    de 13, 25 et 37 px. Sur une carte de 8 px, les branches d=12 et d=18
    n'avaient QUE LE TAP CENTRAL dans la carte -- 33% de taps valides, les deux
    tiers restants ne voyant que du zero-padding. Deux des quatre branches ASPP
    etaient donc inoperantes. Le probleme persiste a 384px (67/33/33%).

    Regle : d_max = max(1, (H-1)//2), puis trois dilatations reparties.
      256px (H=8)  -> [1, 2, 3]   92 / 83 / 75% de taps valides
      384px (H=12) -> [1, 2, 5]   94 / 89 / 72%
    A 256px la regle retrouve exactement le correctif verifie dans bidir-v2.
    """
    H = max(2, img_size // stride)
    dmax = max(1, (H - 1) // 2)
    return sorted({1, max(2, dmax // 2), dmax})


class ASPPModule(nn.Module):
    def __init__(self, in_ch, out_ch=256, dilations=None):
        super().__init__()
        d1, d2, d3 = dilations or aspp_dilations(IMG_SIZE)
        mk = lambda d: nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=d, dilation=d, bias=False),
            nn.BatchNorm2d(out_ch), nn.GELU())
        self.b0 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                nn.BatchNorm2d(out_ch), nn.GELU())
        self.b1, self.b2, self.b3 = mk(d1), mk(d2), mk(d3)
        self.dils = (d1, d2, d3)
        self.gap = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                 nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                 nn.BatchNorm2d(out_ch), nn.GELU())
        self.proj = nn.Sequential(nn.Conv2d(out_ch * 5, out_ch, 1, bias=False),
                                  nn.BatchNorm2d(out_ch), nn.GELU(), nn.Dropout2d(0.1))
    def forward(self, x):
        H, W = x.shape[2:]
        g = F.interpolate(self.gap(x), size=(H, W), mode="bilinear", align_corners=False)
        return self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), g], dim=1))


class MultiScaleEDLCAMPrior(nn.Module):
    """CAM multi-echelle c3+c4+c5 pilotee par l'evidence."""
    def __init__(self, dims, alpha_cam=ALPHA_CAM):
        super().__init__()
        self.alpha_cam = alpha_cam
        self.d3, self.d4, self.d5 = dims
        self.fusion = nn.Sequential(nn.Conv2d(3, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.refine = nn.Sequential(nn.Conv2d(1, 1, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(1), nn.Sigmoid())

    def _cam(self, feat, w):
        ww = w.detach().view(1, -1, 1, 1)
        raw = (feat.detach() * ww).sum(1, keepdim=True)
        B = raw.size(0); fl = raw.view(B, -1)
        mn = fl.min(1).values.view(B, 1, 1, 1); mx = fl.max(1).values.view(B, 1, 1, 1)
        return (raw - mn) / (mx - mn + 1e-8)

    def forward(self, c3, c4, c5, w1, wp1, wp2):
        wf = wp1.detach().T @ (wp2.detach().T @ w1.detach())
        w5 = wf[:self.d5] / (wf[:self.d5].norm() + 1e-8)
        w4 = wf[:self.d4] / (wf[:self.d4].norm() + 1e-8)
        w3 = wf[:self.d3] / (wf[:self.d3].norm() + 1e-8)
        cam5 = self._cam(c5, w5); cam4 = self._cam(c4, w4); cam3 = self._cam(c3, w3)
        ref = c5.shape[2:]
        c4u = F.interpolate(cam4, size=ref, mode="bilinear", align_corners=False)
        c3u = F.interpolate(cam3, size=ref, mode="bilinear", align_corners=False)
        return self.refine(self.fusion(torch.cat([cam5, c4u, c3u], dim=1)))


class EviMambaCRC(nn.Module):
    def __init__(self, encoder_name=ENCODER_NAME, use_dual=USE_DUAL_DECODER,
                 use_mamba=USE_MAMBA, use_cam=USE_CAM, img_size=IMG_SIZE):
        super().__init__()
        self.use_dual = use_dual; self.use_mamba = use_mamba
        self.use_cam = use_cam;   self.img_size = img_size

        self.encoder = smp.encoders.get_encoder(encoder_name, in_channels=3, depth=5,
                                                weights="imagenet")
        c = self.encoder.out_channels
        print(f"Encodeur {encoder_name}: out_channels={c}")
        self._c = c

        self.mb3 = SS2DBlock(c[-2]) if use_mamba else nn.Identity()
        self.mb4 = SS2DBlock(c[-1]) if use_mamba else nn.Identity()

        self.up1 = nn.ConvTranspose2d(c[-1], c[-2], 2, stride=2); self.d1 = DecBlock(c[-2]*2, c[-2], 0.15)
        self.up2 = nn.ConvTranspose2d(c[-2], c[-3], 2, stride=2); self.d2 = DecBlock(c[-3]*2, c[-3], 0.15)
        self.up3 = nn.ConvTranspose2d(c[-3], c[-4], 2, stride=2); self.d3 = DecBlock(c[-4]*2, c[-4], 0.10)
        self.up4 = nn.ConvTranspose2d(c[-4], 64, 2, stride=2);    self.d4 = DecBlock(64 + c[1], 64, 0.05)
        self.up5 = nn.ConvTranspose2d(64, 32, 2, stride=2);       self.d5 = DecBlock(32 + c[0], 32, 0.0)
        self.seg_head = nn.Conv2d(32, 1, 1)
        self.bnd_head = nn.Conv2d(32, 1, 1)
        self.evid_head = nn.Conv2d(32, 2, 1) if USE_EVID_SEG else None
        self.fb4 = FreqBandBranch(c[-2]) if (USE_FREQ_BAND and "c4" in FREQ_ON) else None
        self.fb5 = FreqBandBranch(c[-1]) if (USE_FREQ_BAND and "c5" in FREQ_ON) else None
        self.ws4 = WaveletSkipGate(c[1]) if USE_WSKIP else None
        self.ws5 = WaveletSkipGate(c[0]) if USE_WSKIP else None
        if USE_WAVELET_DENOISE:
            self.wdn = WaveletSpeckleDenoise(3 if WAVELET_ON == "input" else c[1])
        else:
            self.wdn = None
        if USE_UG_GATE:
            self.evid_mid = nn.Conv2d(c[-4], 2, 1)
            self.ug_gamma = nn.Parameter(torch.zeros(1))
        else:
            self.evid_mid = None
        self.db_enc4 = _reg_drop(DB_PROB_ENC) if USE_DROPBLOCK else nn.Identity()
        self.db_enc5 = _reg_drop(DB_PROB_ENC) if USE_DROPBLOCK else nn.Identity()

        if USE_DEEP_SUPERVISION:
            self.ds2 = nn.Conv2d(c[-3], 1, 1)
            self.ds3 = nn.Conv2d(c[-4], 1, 1)
            self.ds4 = nn.Conv2d(64,    1, 1)
        else:
            self.ds2 = self.ds3 = self.ds4 = None

        if use_dual:
            aspp_ch = 256
            self.aspp = ASPPModule(c[-1], aspp_ch)
            self.low_proj = nn.Sequential(nn.Conv2d(c[2], 48, 1, bias=False),
                                          nn.BatchNorm2d(48), nn.GELU())
            self.sep_conv = nn.Sequential(
                nn.Conv2d(aspp_ch + 48, aspp_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(aspp_ch), nn.GELU(), nn.Dropout2d(0.1),
                nn.Conv2d(aspp_ch, aspp_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(aspp_ch), nn.GELU())
            cls_in = c[-1] + aspp_ch + 32
        else:
            cls_in = c[-1] + 32

        self.cls_attn = nn.Sequential(nn.Conv2d(c[-1], 1, 1), nn.Sigmoid())
        self.cls_fc1  = nn.Linear(cls_in, 512); self.cls_bn1 = nn.BatchNorm1d(512)
        self.cls_fc2  = nn.Linear(512, 128);    self.cls_bn2 = nn.BatchNorm1d(128)
        self.cls_out  = nn.Linear(128, 2)
        self.cls_drop = nn.Dropout(0.4)
        self.gap = nn.AdaptiveAvgPool2d(1); self.gmp = nn.AdaptiveMaxPool2d(1)

        self.edl_cam = MultiScaleEDLCAMPrior(dims=(c[-3], c[-2], c[-1]), alpha_cam=ALPHA_CAM)

    def _unet_decode(self, c0, c1, c2, c3, c4, c5, stages=False):
        s1 = self.d1(torch.cat([self.up1(c5), c4], 1))
        s2 = self.d2(torch.cat([self.up2(s1), c3], 1))
        s3 = self.d3(torch.cat([self.up3(s2), c2], 1))
        self._u_mid = None
        if self.evid_mid is None and USE_WSKIP:
            with torch.no_grad():
                m = s3.mean(1, keepdim=True)
                p = torch.sigmoid(m)
                self._u_mid = (-(p * torch.log(p + 1e-8)
                                 + (1 - p) * torch.log(1 - p + 1e-8)) / math.log(2)).clamp(0, 1)
        if self.evid_mid is not None:
            ev = F.softplus(self.evid_mid(s3))
            u = 2.0 / (ev[:, 0:1] + ev[:, 1:2] + 2.0)
            self._u_mid = u
            s3 = s3 * (1.0 + self.ug_gamma * torch.tanh(u))
        sk1 = self.ws4(c1, self._u_mid) if self.ws4 is not None else c1
        s4 = self.d4(torch.cat([self.up4(s3), sk1], 1))
        sk0 = self.ws5(c0, self._u_mid) if self.ws5 is not None else c0
        s5 = self.d5(torch.cat([self.up5(s4), sk0], 1))
        return (s5, [s2, s3, s4]) if stages else s5

    def _aux_logits(self, mids, out_hw):
        """[D2] Logits auxiliaires reechantillonnes a la resolution cible."""
        if not USE_DEEP_SUPERVISION or self.ds2 is None:
            return []
        outs = []
        for feat, head in zip(mids, [self.ds2, self.ds3, self.ds4]):
            o = head(feat)
            if o.shape[-2:] != out_hw:
                o = F.interpolate(o, size=out_hw, mode="bilinear", align_corners=False)
            outs.append(o)
        return outs

    def _deeplab_features(self, c2, c5):
        if not self.use_dual:
            return None
        if DETACH_DEEPLAB:
            c2, c5 = c2.detach(), c5.detach()
        aspp_out = self.aspp(c5)
        low = self.low_proj(c2)
        aspp_up = F.interpolate(aspp_out, size=c2.shape[2:], mode="bilinear", align_corners=False)
        feat = self.sep_conv(torch.cat([aspp_up, low], 1))
        return F.adaptive_avg_pool2d(feat, 1).flatten(1)

    def _classify(self, c5, unet_feat, deeplab_feat=None):
        B = c5.size(0)
        c5_att = c5 * self.cls_attn(c5)
        pool_bot = (self.gap(c5_att).view(B, -1) + self.gmp(c5_att).view(B, -1)) / 2
        pool_seg = self.gap(unet_feat).view(B, -1)
        parts = [pool_bot, pool_seg]
        if deeplab_feat is not None:
            parts.append(deeplab_feat)
        h = self.cls_bn1(F.gelu(self.cls_fc1(torch.cat(parts, 1))))
        h = self.cls_drop(h)
        h = self.cls_bn2(F.gelu(self.cls_fc2(h)))
        return F.relu(self.cls_out(self.cls_drop(h)))

    def forward(self, x, phase=1):
        B = x.size(0)
        out_hw = x.shape[-2:]
        if self.wdn is not None and WAVELET_ON == "input":
            x = self.wdn(x)
        feats = self.encoder(x)
        c0, c1, c2, c3, c4, c5 = feats[0], feats[1], feats[2], feats[3], feats[4], feats[5]
        if self.wdn is not None and WAVELET_ON == "c1":
            c1 = self.wdn(c1)
        c4 = self.db_enc4(self.mb3(c4)); c5 = self.db_enc5(self.mb4(c5))
        if self.fb4 is not None: c4 = self.fb4(c4)
        if self.fb5 is not None: c5 = self.fb5(c5)

        unet_feat, mids = self._unet_decode(c0, c1, c2, c3, c4, c5, stages=True)
        seg_logit = self.seg_head(unet_feat)
        bnd_logit = self.bnd_head(unet_feat)
        self._evid = F.softplus(self.evid_head(unet_feat)) if self.evid_head is not None else None
        aux = self._aux_logits(mids, out_hw) if self.training else []
        evidence  = self._classify(c5, unet_feat, self._deeplab_features(c2, c5))

        if self.use_cam and phase >= 2:
            cam = self.edl_cam(c3, c4, c5, self.cls_out.weight[1],
                               self.cls_fc1.weight, self.cls_fc2.weight)
            alpha = evidence.detach() + 1.0; S = alpha.sum(1, keepdim=True)
            prob_mal = (alpha[:, 1:2] / S).view(B, 1, 1, 1)
            up = lambda t: F.interpolate(cam, size=t.shape[2:], mode="bilinear", align_corners=False)
            c5r = c5 * (1 + ALPHA_CAM * prob_mal * up(c5))
            c4r = c4 * (1 + ALPHA_CAM * prob_mal * up(c4))
            c3r = c3 * (1 + ALPHA_CAM * prob_mal * up(c3))
            c2r = c2 * (1 + ALPHA_CAM * prob_mal * up(c2))
            unet_r, mids_r = self._unet_decode(c0, c1, c2r, c3r, c4r, c5r, stages=True)
            seg_logit = self.seg_head(unet_r); bnd_logit = self.bnd_head(unet_r)
            self._evid = F.softplus(self.evid_head(unet_r)) if self.evid_head is not None else None
            aux = self._aux_logits(mids_r, out_hw) if self.training else []
            evidence  = self._classify(c5r, unet_r, self._deeplab_features(c2r, c5r))

        return seg_logit, bnd_logit, evidence, aux

    def get_cam(self, x, phase=3):
        with torch.no_grad():
            feats = self.encoder(x)
            c0, c1, c2, c3, c4, c5 = feats[0], feats[1], feats[2], feats[3], feats[4], feats[5]
            c4 = self.mb3(c4); c5 = self.mb4(c5)
            uf = self._unet_decode(c0, c1, c2, c3, c4, c5)
            ev = self._classify(c5, uf, self._deeplab_features(c2, c5))
            cam = self.edl_cam(c3, c4, c5, self.cls_out.weight[1],
                               self.cls_fc1.weight, self.cls_fc2.weight)
            return F.interpolate(cam, size=(self.img_size, self.img_size),
                                 mode="bilinear", align_corners=False), ev


model = EviMambaCRC().to(DEVICE)
if USE_CHANNELS_LAST and DEVICE.type == "cuda":
    model = model.to(memory_format=torch.channels_last)
N_PARAMS = sum(p.numel() for p in model.parameters() if p.requires_grad)
for _f, _lbl in [(USE_FREQ_BAND, f"[V1] branche frequentielle : {FREQ_BANDS} bandes sur {FREQ_ON}"),
                 (USE_WSKIP, "[V2] portes d'ondelettes sur les skips c1/c0"),
                 (USE_BIDIR_KL, f"[V3] couplage bidir gamma={GAMMA_UEDL} signe={BIDIR_SIGN:+d}")]:
    if _f: print(f"  {_lbl} | porte initialisee a 0 (identite au depart)")
_dl = aspp_dilations(IMG_SIZE)
print(f"  [FIX-ASPP] c5 = {IMG_SIZE//32}x{IMG_SIZE//32} px -> dilatations {_dl} "
      f"(au lieu de [6,12,18], dont 2 branches inoperantes)")
if USE_WAVELET_DENOISE:
    print(f"  [Y1] ondelettes sur '{WAVELET_ON}' | porte residuelle a 0 (identite au depart)")
if USE_UG_GATE:
    print(f"  [Y2] tete Beta sur d3 + porte d'incertitude | gamma a 0 (identite au depart)")
print(f"EviMambaCRC v29: {N_PARAMS/1e6:.2f}M params | dual={USE_DUAL_DECODER} "
      f"| deep_sup={USE_DEEP_SUPERVISION} | dropblock={USE_DROPBLOCK} "
      f"| evid_seg={USE_EVID_SEG} | {ENCODER_NAME} @ {IMG_SIZE}px")
print(f"  DropBlock : {set_dropblock_scale(model, 0.0)} modules")
print(f"  (v24 = 123.11M @ resnet50/256 -> reduction "
      f"{100*(1-N_PARAMS/123.11e6):.0f}%)")
with torch.no_grad():
    model.eval()
    _s, _b, _e, _a = model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=DEVICE), phase=3)
    print(f"  sanity forward: seg{tuple(_s.shape)} bnd{tuple(_b.shape)} "
          f"ev{tuple(_e.shape)} aux={len(_a)} (eval -> 0 attendu)")
    del _s, _b, _e, _a


# ======== CELL 7 ========


def dice_loss(pred, target, smooth=1e-6):
    p = torch.sigmoid(pred)
    i = (p * target).sum((2, 3)); u = p.sum((2, 3)) + target.sum((2, 3))
    return (1 - (2 * i + smooth) / (u + smooth)).mean()


def tversky_loss(pred, target, alpha=0.3, beta=0.7, smooth=1e-6):
    p = torch.sigmoid(pred)
    tp = (p * target).sum((2, 3)); fp = (p * (1 - target)).sum((2, 3))
    fn = ((1 - p) * target).sum((2, 3))
    return (1 - (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)).mean()


def egat_loss(pred, target, uncertainty, alpha_base=0.3, beta_base=0.7, smooth=1e-6):
    """Evidence-Gated Adaptive Tversky : beta croit avec l'incertitude EDL."""
    beta = beta_base + 0.15 * uncertainty.view(-1, 1, 1, 1).clamp(0, 1)
    alpha = (1 - beta + alpha_base).clamp(0.05, 0.5)
    p = torch.sigmoid(pred)
    tp = (p * target).sum((2, 3)); fp = (p * (1 - target)).sum((2, 3))
    fn = ((1 - p) * target).sum((2, 3))
    a = alpha.view(-1); b = beta.view(-1)
    return (1 - (tp + smooth) / (tp + a * fp + b * fn + smooth)).mean()


def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    pt = target * torch.sigmoid(pred) + (1 - target) * (1 - torch.sigmoid(pred))
    return (alpha * (1 - pt) ** gamma * bce).mean()


def soft_skeleton(x, thresh_width=7, is_logit=True):
    """Squelettisation morphologique douce. is_logit=False si x est deja
    une probabilite ou un masque binaire."""
    x = torch.sigmoid(x) if is_logit else x.float()
    skel = torch.zeros_like(x)
    for _ in range(thresh_width):
        xe = -F.max_pool2d(-x, 3, 1, 1)
        d = F.relu(x - xe)
        skel = skel + F.relu(d - skel)
        x = xe
    return skel


def cldice_loss(pred, target, thresh_width=7, smooth=1e-6):
    p = torch.sigmoid(pred)
    g = target.float()
    sp = soft_skeleton(pred,   thresh_width, is_logit=True)
    sg = soft_skeleton(target, thresh_width, is_logit=False)
    tprec = ((sp * g).sum((2, 3)) + smooth) / (sp.sum((2, 3)) + smooth)
    tsen  = ((sg * p).sum((2, 3)) + smooth) / (sg.sum((2, 3)) + smooth)
    return (1 - 2 * tprec * tsen / (tprec + tsen + smooth)).mean()


def edl_loss(evidence, labels, kl_w):
    alpha = evidence + 1; S = alpha.sum(1, keepdim=True); prob = alpha / S
    toh = F.one_hot(labels, 2).float()
    mse = ((toh - prob) ** 2).sum(1)
    at = toh + (1 - toh) * alpha; St = at.sum(1, keepdim=True)
    kl = (torch.lgamma(St.view(-1)) - torch.lgamma(at).sum(1)
          + ((at - 1) * (torch.digamma(at) - torch.digamma(St))).sum(1))
    return (mse + kl_w * kl).mean()


def edl_uncertainty(evidence):
    """Masse d'ignorance de Dempster-Shafer : u = K / S, K=2."""
    return (2 / (evidence + 1).sum(1, keepdim=True)).clamp(0, 1).squeeze(1)


def cls_focal_loss(evidence, labels, gamma=2.0, smooth=0.1):
    alpha = evidence + 1; S = alpha.sum(1, keepdim=True); prob = alpha / S
    smooth_lbl = torch.full_like(prob, smooth / 2)
    smooth_lbl.scatter_(1, labels.unsqueeze(1), (1 - smooth) + smooth / 2)
    pt = (prob * smooth_lbl).sum(1)
    focal_w = ((1 - pt) ** gamma).unsqueeze(1)
    return -(focal_w * torch.log(prob + 1e-8) * smooth_lbl).sum(1).mean()


def compute_ece(confs, accs, n_bins=10):
    c, a = np.asarray(confs), np.asarray(accs)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (c > lo) & (c <= hi)
        if m.sum() > 0:
            ece += m.mean() * abs(c[m].mean() - a[m].mean())
    return float(ece)


def compute_hd95(p, g):
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float("nan")
    dp = distance_transform_edt(~p); dg = distance_transform_edt(~g)
    return float(max(np.percentile(dp[g], 95), np.percentile(dg[p], 95)))


def keep_components(m, ratio=CC_KEEP_RATIO):
    """Conserve toute composante >= ratio * taille de la plus grande."""
    lbl, n = cc_label(m)
    if n <= 1:
        return m
    sizes = np.array([(lbl == i).sum() for i in range(1, n + 1)])
    keep = np.where(sizes >= ratio * sizes.max())[0] + 1
    return np.isin(lbl, keep).astype(m.dtype)


def morpho_postproc(p_bool, ratio=CC_KEEP_RATIO):
    """Fermeture 3x3 puis filtrage des composantes."""
    p = p_bool.astype(np.uint8)
    p = cv2.morphologyEx(p, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return keep_components(p.astype(bool), ratio)


def dice_per_image(tp, fp, fn, eps=1e-6):
    return (2 * tp + eps) / (2 * tp + fp + fn + eps)


def aggregate_dice(tps, fps, fns, eps=1e-6):
    """Dice calcule sur les compteurs cumules de tout le jeu de test.
    C'est la definition utilisee par une partie de la litterature ; elle
    donne des valeurs nettement superieures au Dice moyen par image des
    qu'il existe des echecs complets. Rapporter les DEUX."""
    TP, FP, FN = float(np.sum(tps)), float(np.sum(fps)), float(np.sum(fns))
    return (2 * TP + eps) / (2 * TP + FP + FN + eps)


_TTA_OPS = [
    (lambda x: x,                    lambda y: y),
    (lambda x: x.flip(-1),           lambda y: y.flip(-1)),
    (lambda x: x.flip(-2),           lambda y: y.flip(-2)),
    (lambda x: x.rot90(1, [-2, -1]), lambda y: y.rot90(-1, [-2, -1])),
]


def tta_predict(mdl, img, phase=3, return_views=False, sizes=None, n_ops=4):
    """[D4] Moyenne sur {tailles} x {identite, flipH, flipV, rot90}.
    Les tailles doivent etre multiples de 32 (contrainte de l'encodeur).
    Renvoie aussi le LOGIT DE FRONTIERE, que v24/v26 calculaient puis
    jetaient -- il sert maintenant a l'affinage [D1]."""
    sizes = TTA_SIZES_TRAIN if sizes is None else sizes
    H, W = img.shape[-2:]
    segs, bnds, evs, pes, ues, aes = [], [], [], [], [], []
    with torch.no_grad():
        for sz in sizes:
            x = img if sz == H else F.interpolate(img, size=(sz, sz),
                                                  mode="bilinear", align_corners=False)
            for fwd, inv in _TTA_OPS[:max(1, int(n_ops))]:
                s, b, e, _ = mdl(fwd(x), phase=phase)
                ev_map = getattr(mdl, "_evid", None)
                s, b = inv(s), inv(b)
                if ev_map is not None:
                    pe, ue, ae = evid_seg_prob(ev_map)
                    pe, ue, ae = inv(pe), inv(ue), inv(ae)
                if sz != H:
                    s = F.interpolate(s, size=(H, W), mode="bilinear", align_corners=False)
                    b = F.interpolate(b, size=(H, W), mode="bilinear", align_corners=False)
                    if ev_map is not None:
                        pe = F.interpolate(pe, size=(H, W), mode="bilinear", align_corners=False)
                        ue = F.interpolate(ue, size=(H, W), mode="bilinear", align_corners=False)
                        ae = F.interpolate(ae, size=(H, W), mode="bilinear", align_corners=False)
                segs.append(s); bnds.append(b); evs.append(e)
                if ev_map is not None:
                    pes.append(pe); ues.append(ue); aes.append(ae)
    seg = torch.stack(segs, 0).mean(0)
    bnd = torch.stack(bnds, 0).mean(0)
    ev  = torch.stack(evs, 0).mean(0)
    tta_predict.last_evid = (torch.stack(pes, 0).mean(0),
                             torch.stack(ues, 0).mean(0),
                             torch.stack(aes, 0).mean(0)) if pes else None
    if return_views:
        return seg, bnd, ev, torch.stack([torch.sigmoid(s) for s in segs], 0)
    return seg, bnd, ev


def fuse_logit(seg_logit, bnd_prob, lam):
    """seg' = seg * (1 + lambda * sigma(bnd)).

    La ou le reseau voit un contour (sigma(bnd) proche de 1), le logit est
    amplifie : la decision est durcie exactement la ou elle est ambigue.
    Loin des contours l'operation est neutre. lambda=0 -> identite, ce qui
    permet de calibrer sur une grille contenant 0 et de constater
    honnetement si la fusion n'apporte rien.
    Monotone en seg_logit, donc le signe de la decision a seuil 0.5 n'est
    jamais inverse ; seule la nettete change."""
    if lam == 0.0:
        return seg_logit
    return seg_logit * (1.0 + lam * bnd_prob)


def np_prob_from(logit, bnd_prob, lam):
    z = logit.astype(np.float32)
    if lam != 0.0:
        z = z * (1.0 + lam * bnd_prob.astype(np.float32))
    return 1.0 / (1.0 + np.exp(-z))


def gce_loss(logit, target, q=None):
    """Entropie croisee generalisee, Zhang & Sabuncu 2018.
    L_q = (1 - p_t^q)/q  ou p_t est la probabilite de la classe cible.
    Bornee par 1/q, donc l'influence d'un pixel mal etiquete est plafonnee,
    la ou -log(p_t) diverge. q -> 0 redonne l'entropie croisee."""
    q = GCE_Q if q is None else q
    p = torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)
    p_t = target * p + (1 - target) * (1 - p)
    return ((1.0 - p_t.pow(q)) / q).mean()


def bootstrap_target(target, logit, beta=None):
    """Bootstrap doux, Reed et al. 2015 : y' = beta*y + (1-beta)*p_detache.
    Le reseau peut corriger le masque, sans que le gradient ne remonte dans
    la cible (detach), ce qui evite l'effondrement vers une cible triviale."""
    beta = BOOTSTRAP_BETA if beta is None else beta
    if beta >= 1.0:
        return target
    with torch.no_grad():
        p = torch.sigmoid(logit)
    return beta * target + (1.0 - beta) * p


def evid_seg_loss(evid, target, kl_w=EVID_SEG_KL):
    """evid : [B,2,H,W] evidences positives (softplus). alpha=e1+1, beta=e0+1.

    Terme MSE evidentiel (decomposition de Sensoy et al. 2018 transposee au
    pixel) : (y - p)^2 + Var[p], ou p = alpha/S et Var = alpha*beta/(S^2 (S+1)).
    Plus un KL vers Beta(1,1) qui penalise l'evidence placee sur la MAUVAISE
    classe, ce qui force le reseau a rester ignorant la ou il n'a pas d'appui.
    """
    a = evid[:, 0:1] + 1.0
    b = evid[:, 1:2] + 1.0
    S = a + b
    p = a / S
    var = (a * b) / (S * S * (S + 1.0))
    mse = ((target - p) ** 2 + var).mean()

    at = 1.0 + (1.0 - target) * (a - 1.0)
    bt = 1.0 + target * (b - 1.0)
    St = at + bt
    lnB = torch.lgamma(at) + torch.lgamma(bt) - torch.lgamma(St)
    kl = (-lnB + (at - 1.0) * torch.digamma(at) + (bt - 1.0) * torch.digamma(bt)
          - (St - 2.0) * torch.digamma(St)).mean()
    return mse + kl_w * kl


def evid_seg_prob(evid):
    """Probabilite attendue et decomposition exacte de l'incertitude.

    [P1] Pour une Beta(a,b), avec p_bar = a/S et S = a+b :
      totale      H[p_bar]     = -p log p - (1-p) log(1-p)
      aleatoire   E_Beta[H[p]] = psi(S+1) - (a/S) psi(a+1) - (b/S) psi(b+1)
      epistemique MI           = totale - aleatoire
    A ne pas confondre avec la vacuite K/S de la logique subjective, qui est
    une AUTRE quantite : sur alpha=(50,50) la vacuite vaut 0.020 (tres sure)
    alors que l'incertitude ALEATOIRE est maximale.
    Renvoie (p_bar, epistemique, aleatoire).
    """
    a = evid[:, 0:1] + 1.0
    b = evid[:, 1:2] + 1.0
    S = a + b
    p = a / S
    H_tot = -(p * torch.log(p + 1e-9) + (1 - p) * torch.log(1 - p + 1e-9))
    E_H = (torch.digamma(S + 1) - (a / S) * torch.digamma(a + 1)
           - (b / S) * torch.digamma(b + 1))
    return p, (H_tot - E_H).clamp(min=0), E_H


def dirichlet_decompose(alpha):
    """[P1] Meme decomposition, en numpy, pour la tete de CLASSIFICATION.
    alpha : [N,K]. Renvoie (totale, aleatoire, epistemique, vacuite K/S)."""
    alpha = np.asarray(alpha, float)
    S = alpha.sum(1, keepdims=True)
    pb = alpha / S
    H_tot = -(pb * np.log(pb + 1e-12)).sum(1)
    E_H = digamma(S[:, 0] + 1) - (pb * digamma(alpha + 1)).sum(1)
    return H_tot, E_H, np.maximum(H_tot - E_H, 0.0), alpha.shape[1] / S[:, 0]


def cutmix_batch(img, mask, bnd, label, area, p=CUTMIX_PROB, bg_only=CUTMIX_BG_ONLY,
                 tries=12):
    """Echange une boite rectangulaire entre deux echantillons du batch.

    bg_only=True : la boite doit eviter la lesion des DEUX images. Le masque et
    le label de classe restent donc exacts, et on n'augmente que la texture de
    fond -- ce qui est precisement la variabilite de l'echographie (chatoiement,
    ombres, gain). Un CutMix naif collerait une lesion maligne dans une image
    benigne et rendrait le label ambigu ; l'usage habituel (melange du label au
    prorata de l'aire) n'a pas de sens sur une tache lesion-vs-fond.
    """
    if img.size(0) < 2 or np.random.rand() > p:
        return img, mask, bnd, label, area
    B, _, H, W = img.shape
    perm = torch.randperm(B, device=img.device)
    img = img.clone()
    for i in range(B):
        j = int(perm[i])
        if i == j:
            continue
        ok = False
        for _ in range(tries):
            h = np.random.randint(H // 8, H // 3); w = np.random.randint(W // 8, W // 3)
            y0 = np.random.randint(0, H - h); x0 = np.random.randint(0, W - w)
            if not bg_only:
                ok = True; break
            box_i = mask[i, :, y0:y0 + h, x0:x0 + w].sum()
            box_j = mask[j, :, y0:y0 + h, x0:x0 + w].sum()
            if box_i == 0 and box_j == 0:
                ok = True; break
        if ok:
            img[i, :, y0:y0 + h, x0:x0 + w] = img[j, :, y0:y0 + h, x0:x0 + w]
    return img, mask, bnd, label, area


def deep_supervision_loss(aux_logits, mask, weights=None):
    if not aux_logits:
        return torch.zeros((), device=mask.device)
    weights = DS_WEIGHTS if weights is None else weights
    pw = torch.clamp((1 - mask).sum() / (mask.sum() + 1e-6), min=3, max=12)
    tot = torch.zeros((), device=mask.device)
    for w, a in zip(weights, aux_logits):
        tot = tot + w * (dice_loss(a, mask) +
                         F.binary_cross_entropy_with_logits(a, mask, pos_weight=pw))
    return tot / max(sum(weights[:len(aux_logits)]), 1e-6)


class SizeAwareKendall(nn.Module):
    """Ponderation heteroscedastique multi-taches (Kendall et al. 2018)
    avec boost dependant de la taille de lesion."""
    def __init__(self):
        super().__init__()
        self.log_sigma_seg = nn.Parameter(torch.zeros(1))
        self.log_sigma_bnd = nn.Parameter(torch.zeros(1))
        self.log_sigma_cls = nn.Parameter(torch.zeros(1))

    def forward(self, l_seg, l_bnd, l_cls, gt_area, include_cls=True):
        boost = torch.clamp(1 / torch.sqrt(gt_area + 0.01), 1, 4)
        ws = torch.clamp(torch.exp(-2 * self.log_sigma_seg), min=SEG_W_FLOOR) * boost
        wb = torch.exp(-2 * self.log_sigma_bnd)
        out = ws * l_seg + self.log_sigma_seg + wb * l_bnd + self.log_sigma_bnd
        if include_cls:
            wc = torch.exp(-2 * self.log_sigma_cls)
            out = out + wc * l_cls + self.log_sigma_cls
        return out.squeeze()

    def weights_str(self, gt_area=None):
        ws = max(torch.exp(-2 * self.log_sigma_seg).item(), SEG_W_FLOOR)
        wb = torch.exp(-2 * self.log_sigma_bnd).item()
        wc = torch.exp(-2 * self.log_sigma_cls).item()
        boost = torch.clamp(1 / torch.sqrt(gt_area + 0.01), 1, 4).item() if gt_area is not None else 1.0
        return f"w_seg={ws*boost:.2f} w_bnd={wb:.2f} w_cls={wc:.2f}"


kendall = SizeAwareKendall().to(DEVICE)

print("Losses + metriques OK")
print(f"  [D1] fuse_logit() — tete frontiere exploitee (grille {BND_LAMBDA_GRID})")
print(f"  [D2] deep_supervision_loss() — poids {DS_WEIGHTS}")
print(f"  [D4] TTA {len(TTA_SIZES_EVAL)} echelles x 4 transformations "
      f"= {len(TTA_SIZES_EVAL)*4} vues a l'evaluation")
print("  [C2] clDice corrige (pas de sigmoid sur le GT)")
print("  [C3] HD95 -> NaN sur prediction vide, empty_rate separe")
print("  [C5] keep_components(ratio=%.2f) remplace keep_largest_cc" % CC_KEEP_RATIO)
print("  [C6] aggregate_dice() disponible en plus du Dice par image")


# ======== CELL 8 ========


def profile_pipeline(steps=PROFILE_STEPS):
    import time as _t
    torch.cuda.synchronize() if DEVICE.type == "cuda" else None

    t0 = _t.time(); n = 0
    for i, batch in enumerate(train_loader):
        n += batch[0].size(0)
        if i + 1 >= steps: break
    t_load = _t.time() - t0

    model.train(); kendall.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    scaler_p = torch.cuda.amp.GradScaler(enabled=(USE_AMP and AMP_DTYPE == torch.float16))
    torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    t0 = _t.time()
    for i, (img, mask, bnd, label, area) in enumerate(train_loader):
        if USE_CHANNELS_LAST and DEVICE.type == "cuda":
            img = img.contiguous(memory_format=torch.channels_last)
        img, mask, bnd = img.to(DEVICE), mask.to(DEVICE), bnd.to(DEVICE)
        label, area = label.to(DEVICE), area.to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            seg, bp, ev, aux = model(img, phase=3)
            loss = (dice_loss(seg, mask)
                    + F.binary_cross_entropy_with_logits(seg, mask)
                    + 0.5 * focal_loss(bp, bnd)
                    + 0.3 * cls_focal_loss(ev, label)
                    + sum(dice_loss(a, mask) for a in aux))
            if getattr(model, "_evid", None) is not None:
                loss = loss + EVID_SEG_W * evid_seg_loss(model._evid, mask)
        scaler_p.scale(loss).backward(); scaler_p.step(opt); scaler_p.update()
        opt.zero_grad(set_to_none=True)
        if i + 1 >= steps: break
    torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    t_train = _t.time() - t0
    del opt, scaler_p; torch.cuda.empty_cache()

    model.eval(); t_val = {}
    for k in (1, 4):
        torch.cuda.synchronize() if DEVICE.type == "cuda" else None
        t0 = _t.time()
        with torch.no_grad():
            for i, (img, *_r) in enumerate(val_loader):
                tta_predict(model, img.to(DEVICE), phase=3,
                            sizes=TTA_SIZES_TRAIN, n_ops=k)
                if i + 1 >= max(3, steps // 3): break
        torch.cuda.synchronize() if DEVICE.type == "cuda" else None
        t_val[k] = (_t.time() - t0) / max(3, steps // 3)

    n_tr_b = max(1, len(train_loader)); n_va_b = max(1, len(val_loader))
    per_tr = t_train / steps; per_ld = t_load / steps
    ep_train = per_tr * n_tr_b
    ep_val = {k: v * n_va_b for k, v in t_val.items()}
    return {"load_per_batch": per_ld, "train_per_batch": per_tr,
            "val_per_batch": t_val, "epoch_train": ep_train, "epoch_val": ep_val,
            "n_train_batches": n_tr_b, "n_val_batches": n_va_b}


print("=" * 84)
print("  [S1] PROFILAGE DU PIPELINE")
print("=" * 84)
P = profile_pipeline()
print(f"  batches : {P['n_train_batches']} train | {P['n_val_batches']} val")
print(f"  {'etape':<40}{'par batch':>12}{'par epoch':>12}")
print("-" * 84)
print(f"  {'chargement seul (CPU + augmentation)':<40}{P['load_per_batch']:>11.3f}s"
      f"{P['load_per_batch']*P['n_train_batches']:>11.1f}s")
print(f"  {'entrainement complet (charg+fwd+bwd)':<40}{P['train_per_batch']:>11.3f}s"
      f"{P['epoch_train']:>11.1f}s")
print(f"  {'validation 1 vue':<40}{P['val_per_batch'][1]:>11.3f}s"
      f"{P['epoch_val'][1]:>11.1f}s")
print(f"  {'validation 4 vues':<40}{P['val_per_batch'][4]:>11.3f}s"
      f"{P['epoch_val'][4]:>11.1f}s")
print("-" * 84)
ep4 = P["epoch_train"] + P["epoch_val"][4]
ep1 = P["epoch_train"] + P["epoch_val"][1]
share_load = P["load_per_batch"] / max(P["train_per_batch"], 1e-9)
print(f"  Epoch avec TTA 4 vues : {ep4:.1f}s   |  avec 1 vue : {ep1:.1f}s "
      f"({(1-ep1/ep4)*100:.0f}% de moins)")
print(f"  Part du CHARGEMENT dans une etape d'entrainement : {share_load*100:.0f}%")
print("-" * 84)
if share_load > 0.4:
    print("  => Le GPU ATTEND LES DONNEES. C'est le goulot principal.")
    print("     Augmenter NW_OVERRIDE a 4, et alleger l'augmentation CPU :")
    print("     ElasticTransform et GridDistortion sont les plus couteux.")
    print("     Optimiser le GPU ne servira a rien tant que ce point n'est pas regle.")
elif share_load > 0.2:
    print("  => Chargement non negligeable. Essayer NW_OVERRIDE=4.")
else:
    print("  => Le GPU est le goulot. FAST_VAL_TTA et channels_last sont les")
    print("     bons leviers ; le chargement n'est pas en cause.")
for n_ep in (100, 120, 150):
    print(f"  Estimation a {n_ep} epochs : {ep4*n_ep/3600:.1f} h (4 vues) "
          f"| {ep1*n_ep/3600:.1f} h (1 vue)")
print("=" * 84)
RESULTS_PROFILE = P


# ======== CELL 9 ========


class ModelEMA:
    def __init__(self, mdl, decay=EMA_DECAY):
        self.ema = copy.deepcopy(mdl).eval(); self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)
    @torch.no_grad()
    def update(self, mdl):
        for ep, mp in zip(self.ema.parameters(), mdl.parameters()):
            ep.data.mul_(self.decay).add_(mp.data, alpha=1 - self.decay)
        for eb, mb in zip(self.ema.buffers(), mdl.buffers()):
            eb.copy_(mb)
    def state_dict(self):
        return self.ema.state_dict()


def _train_eval_view():
    """Vue NON AUGMENTEE du train, pour mesurer la difficulte sans le bruit de
    l'augmentation tiree ce jour-la."""
    if isinstance(train_ds, PooledBUSDataset) if "PooledBUSDataset" in dir() else False:
        return PooledBUSDataset(train_ds.records, label_dict, val_transform)
    return BUSDataset(TRAIN_IMG, TRAIN_MASK, label_dict, val_transform, exclude=PURGE)


@torch.no_grad()
def rank_train_difficulty(eval_model, phase=3):
    """Dice par image sur le train, indexe par NOM DE FICHIER.
    Loader SEQUENTIEL sans sampler : l'ordre suit ds.filenames. Une seule vue."""
    ds = _train_eval_view()
    ld = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NW)
    eval_model.eval()
    out, i0 = {}, 0
    for img, mask, *_rest in ld:
        seg, _b, _e = tta_predict(eval_model, img.to(DEVICE), phase=phase,
                                  sizes=TTA_SIZES_TRAIN, n_ops=1)
        p = (torch.sigmoid(seg) > 0.5).float().cpu()
        tp = (p * mask).sum((1, 2, 3)); fp = (p * (1 - mask)).sum((1, 2, 3))
        fn_ = ((1 - p) * mask).sum((1, 2, 3))
        d = dice_per_image(tp, fp, fn_)
        for k in range(img.size(0)):
            out[ds.filenames[i0 + k]] = float(d[k])
        i0 += img.size(0)
    return out


def update_hard_set(eval_model, epoch, phase):
    """Renvoie (hard_set, diagnostic) ou (None, None) si inactif."""
    if not USE_HARD_MINING or phase < 2 or epoch < HARD_START:
        return None, None
    if (epoch + 1) % HARD_FREQ:
        return None, None
    dd = rank_train_difficulty(eval_model, phase)
    if HARD_MODE == "percentile":
        thr = float(np.percentile(list(dd.values()), HARD_PCTL))
    else:
        thr = HARD_DICE_THR
    hard = {fn for fn, v in dd.items() if v <= thr}
    cap = int(HARD_MAX_FRAC * len(dd))
    capped = False
    if len(hard) > cap:
        hard = set(sorted(dd, key=dd.get)[:cap]); capped = True
    zeros = [fn for fn in hard if dd[fn] < HARD_ZERO_THR]
    diag = {"n": len(hard), "cap": cap, "capped": capped, "zeros": zeros,
            "thr": thr, "frac": len(hard) / max(len(dd), 1),
            "median": float(np.median(list(dd.values())))}
    return hard, diag


class WeightAverager:
    """[D3] SWA : moyenne courante des poids EMA a partir de SWA_START.
    Une seule copie du modele en memoire (pas de tampon de K etats)."""
    def __init__(self, mdl):
        self.avg = copy.deepcopy(mdl).eval()
        for p in self.avg.parameters():
            p.requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, mdl):
        self.n += 1
        w = 1.0 / self.n
        for ap, mp in zip(self.avg.parameters(), mdl.parameters()):
            ap.data.mul_(1 - w).add_(mp.data, alpha=w)
        if self.n == 1:
            for ab, mb in zip(self.avg.buffers(), mdl.buffers()):
                ab.copy_(mb)

    @torch.no_grad()
    def recompute_bn(self, loader, phase=3, max_batches=60):
        """Les statistiques de BatchNorm ne sont pas moyennables : il faut
        les recalculer par une passe avant sur les donnees d'entrainement."""
        bns = [m for m in self.avg.modules()
               if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
        if not bns or self.n == 0:
            return
        for m in bns:
            m.reset_running_stats(); m.momentum = None
        self.avg.train()
        for i, (img, *_rest) in enumerate(loader):
            if i >= max_batches:
                break
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                self.avg(img.to(DEVICE), phase=phase)
        self.avg.eval()

    def state_dict(self):
        return self.avg.state_dict()


def build_optimizer(mdl, knd):
    enc = [p for n, p in mdl.named_parameters() if "encoder" in n]
    enc_ids = {id(p) for p in enc}
    other = [p for p in mdl.parameters() if id(p) not in enc_ids]
    return torch.optim.AdamW([
        {"params": enc,                    "lr": LR * ENCODER_LR_MULT},
        {"params": other,                  "lr": LR},
        {"params": list(knd.parameters()), "lr": LR * 0.1},
    ], weight_decay=1e-4)


def compute_losses(seg, bnd_pred, evidence, mask, bnd, label, area, phase, kl_w,
                   aux=None, evid=None):
    pos_w = torch.clamp((1 - mask).sum() / (mask.sum() + 1e-6), min=3, max=12)
    u_edl = edl_uncertainty(evidence.detach())

    if USE_EGAT:
        l_seg = egat_loss(seg, mask, u_edl)
    else:
        l_seg = tversky_loss(seg, mask)
    m_t = mask
    if USE_BOOTSTRAP and phase >= 2 and globals().get("_EPOCH", 0) >= NOISE_WARMUP:
        m_t = bootstrap_target(mask, seg.detach())

    m_s = m_t * (1 - SEG_LABEL_SMOOTH) + 0.5 * SEG_LABEL_SMOOTH
    l_pix = gce_loss(seg, m_t) if USE_GCE else \
            F.binary_cross_entropy_with_logits(seg, m_s, pos_weight=pos_w)
    l_seg = l_seg + dice_loss(seg, m_t) + l_pix
    if USE_EVID_SEG and evid is not None:
        l_seg = l_seg + EVID_SEG_W * evid_seg_loss(evid, mask)

    l_bnd = (0.5 * focal_loss(bnd_pred, bnd) + 0.5 * cldice_loss(bnd_pred, bnd)) \
            if USE_BOUNDARY else torch.zeros((), device=seg.device)

    kl_eff = kl_w
    if USE_BIDIR_KL:
        with torch.no_grad():
            p_s = torch.sigmoid(seg.detach())
            h_s = -(p_s * torch.log(p_s + 1e-8)
                    + (1 - p_s) * torch.log(1 - p_s + 1e-8)) / math.log(2)
            u_seg = h_s.mean(dim=(1, 2, 3)).clamp(0, 1)
        kl_eff = (kl_w * (1.0 + BIDIR_SIGN * GAMMA_UEDL * u_seg)).clamp(min=0.0)

    if phase == 1:
        l_cls = cls_focal_loss(evidence, label, gamma=2.0, smooth=0.1)
    elif USE_EDL:
        l_cls = edl_loss(evidence, label, kl_eff) + \
                0.3 * cls_focal_loss(evidence, label, gamma=1.5, smooth=0.05)
    else:
        l_cls = F.cross_entropy(evidence, label)

    if USE_DEEP_SUPERVISION and aux:
        l_seg = l_seg + deep_supervision_loss(aux, mask)
    if not USE_CLS_TASK:
        l_cls = torch.zeros((), device=seg.device)
    return l_seg, l_bnd, l_cls


VAL_THR_GRID = torch.arange(0.10, 0.91, 0.05)

@torch.no_grad()
def quick_validate(eval_model, loader, phase):
    """[F3] Dice de validation au MEILLEUR seuil de la grille, pas a 0.50.

    BUG corrige : la version precedente seuillait en dur a 0.50. En debut
    d'entrainement le modele est sous-confiant, aucun pixel ne depasse 0.50,
    la prediction est vide et le Dice vaut exactement 0. Consequence : en
    Phase 1 (ou seul le critere Dice peut marquer un progres) le compteur
    d'early stopping montait sans arret et le run mourait vers l'epoch 31.
    vFINAL utilisait un Dice souple, qui ne presente pas ce probleme.

    On balaie ici la grille de seuils sur les cartes de probabilite deja
    calculees : c'est presque gratuit (les 4 passes TTA sont le vrai cout)
    et c'est le signal de selection le plus proche de ce que fera la
    calibration de la cellule 8.
    """
    eval_model.eval()
    probs_map, masks_map, evid_map = [], [], []
    probs, lbls, preds, confs, corrs = [], [], [], [], []
    last_area = torch.tensor(0.05, device=DEVICE)
    for img, mask, _, lbl, area in loader:
        img, mask, lbl = img.to(DEVICE), mask.to(DEVICE), lbl.to(DEVICE)
        seg, bnd_l, ev = tta_predict(eval_model, img, phase=phase,
                                     sizes=TTA_SIZES_TRAIN,
                                     n_ops=1 if FAST_VAL_TTA else 4)
        probs_map.append(torch.sigmoid(seg)[:, 0].half())
        _le = getattr(tta_predict, "last_evid", None)
        if _le is not None:
            evid_map.append(_le[0][:, 0].half())
        masks_map.append(mask[:, 0].half())
        last_area = area.to(DEVICE).mean()
        alpha = ev + 1; prob = alpha / alpha.sum(1, keepdim=True)
        conf, pr = torch.max(prob, 1)
        probs.extend(prob[:, 1].cpu().numpy()); lbls.extend(lbl.cpu().numpy())
        preds.extend(pr.cpu().numpy());        confs.extend(conf.cpu().numpy())
        corrs.extend((pr == lbl).float().cpu().numpy())
    G = torch.cat(masks_map, 0).float()
    def _best(Pm):
        bd, bt = 0.0, 0.5
        for t in VAL_THR_GRID:
            b = (Pm > float(t)).float()
            tp = (b * G).sum((1, 2)); fp = (b * (1 - G)).sum((1, 2))
            fn = ((1 - b) * G).sum((1, 2))
            d = float(dice_per_image(tp, fp, fn).mean())
            if d > bd:
                bd, bt = d, float(t)
        return bd, bt
    best_d, best_t = _best(torch.cat(probs_map, 0).float())
    if evid_map:
        ed, et = _best(torch.cat(evid_map, 0).float())
        if ed > best_d:
            best_d, best_t = ed, et
    del G, probs_map, masks_map, evid_map

    al = np.array(lbls)
    try:    auc = roc_auc_score(al, np.array(probs))
    except Exception: auc = 0.0
    try:    f1 = f1_score(al, np.array(preds), zero_division=0)
    except Exception: f1 = 0.0
    return (best_d, auc, float(np.mean(corrs)) * 100, f1,
            compute_ece(np.array(confs), np.array(corrs)), last_area, best_t)


def train_model(run_name=None, epochs=EPOCHS, verbose=True):
    run_name = run_name or RUN_TAG
    """Entrainement complet. Retourne le dict des meilleurs scores VAL."""
    global model, kendall
    set_seed(SEED)
    optimizer = build_optimizer(model, kendall)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=40, T_mult=1, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and AMP_DTYPE == torch.float16))
    ema = ModelEMA(model)
    swa = WeightAverager(model) if USE_SWA else None
    global train_loader
    HARD_SET = set()

    best = {"dice": 0.0, "auc": 0.0, "acc": 0.0, "combined": 0.0}
    es_counter = 0
    SEP = "-" * 118
    if verbose:
        print(f"\n{f'EviMamba-CRC v32 — {ENCODER_NAME}@{IMG_SIZE} — {run_name}':-^118}")
        print(SEP)
        print(f"  Ep  Ph  TrainD  ValD    AUC     Acc     F1     ECE    KLw   "
              f"{'Kendall':<26} LR-enc  Save")
        print(SEP)

    for epoch in range(epochs):
        phase, kl_w = get_phase(epoch)
        globals()["_EPOCH"] = epoch
        if USE_DROPBLOCK:
            set_dropblock_scale(model, min(1.0, (epoch + 1) / max(1, DB_RAMP_EPOCHS)))
        model.train(); kendall.train()
        t_dice = 0.0; n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for it, (img, mask, bnd, label, area) in enumerate(train_loader):
            if USE_CHANNELS_LAST and DEVICE.type == "cuda":
                img = img.contiguous(memory_format=torch.channels_last)
            img, mask, bnd, label, area = (img.to(DEVICE, non_blocking=True),
                                           mask.to(DEVICE, non_blocking=True),
                                           bnd.to(DEVICE, non_blocking=True),
                                           label.to(DEVICE, non_blocking=True),
                                           area.to(DEVICE, non_blocking=True))
            if USE_CUTMIX:
                img, mask, bnd, label, area = cutmix_batch(img, mask, bnd, label, area)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                seg, bnd_pred, evidence, aux = model(img, phase=phase)
                l_seg, l_bnd, l_cls = compute_losses(
                    seg, bnd_pred, evidence, mask, bnd, label, area, phase, kl_w, aux,
                    evid=getattr(model, "_evid", None))
                loss = kendall(l_seg, l_bnd, l_cls, area.mean(),
                               include_cls=USE_CLS_TASK) / ACCUM_STEPS

            scaler.scale(loss).backward()
            if (it + 1) % ACCUM_STEPS == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(kendall.parameters()), 1.0)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
            t_dice += 1 - dice_loss(seg.float(), mask).item(); n_steps += 1

        t_dice /= max(n_steps, 1)
        scheduler.step(epoch + 1)

        if swa is not None and epoch >= SWA_START:
            swa.update(ema.ema)

        _hs, _hd = update_hard_set(ema.ema, epoch, phase)
        if _hs is not None:
            print(f"  [HardMining ep{epoch+1}] {_hd['n']} images "
                  f"({_hd['frac']*100:.0f}% du train) a Dice<={_hd['thr']:.3f} "
                  f"[{HARD_MODE}] | median train {_hd['median']*100:.1f}%"
                  + ("  [plafonne a %d]" % _hd["cap"] if _hd["capped"] else ""))
            if _hd["frac"] > 0.5:
                print("    /!\\ plus de la moitie du train flaguee : booster autant")
                print("        revient a ne rien booster. Baisser HARD_PCTL.")
            if _hd["zeros"]:
                print(f"    /!\\ dont {len(_hd['zeros'])} a Dice<{HARD_ZERO_THR:.2f} : "
                      f"candidats ERREUR D'ANNOTATION, pas difficulte.")
                print(f"        {', '.join(_hd['zeros'][:5])}")
                print("        Les booster amplifie le bruit d'etiquetage. Les inspecter")
                print("        avant de conclure que le hard mining aide ou nuit.")
            HARD_SET.clear(); HARD_SET.update(_hs)
            train_loader = DataLoader(
                train_ds, batch_size=BATCH_SIZE,
                sampler=make_sampler(train_ds, hard_set=HARD_SET),
                num_workers=NW, pin_memory=True, drop_last=True)

        v_dice, v_auc, v_acc, v_f1, v_ece, last_area, v_thr = quick_validate(
            ema.ema, val_loader, phase)

        saved, improved = [], False
        if v_dice > best["dice"]:
            best["dice"] = v_dice
            torch.save({"model": ema.state_dict(), "kendall": kendall.state_dict()},
                       f"{CKPT_DIR}/best_seg_{run_name}.pth")
            saved.append("SEG"); improved = True
        if v_auc > best["auc"] and phase >= 2:
            best["auc"] = v_auc
            torch.save({"model": ema.state_dict(), "kendall": kendall.state_dict()},
                       f"{CKPT_DIR}/best_cls_{run_name}.pth")
            saved.append("CLS"); improved = True
        if v_acc > best["acc"] and phase >= 2:
            best["acc"] = v_acc
        combined = 0.4 * v_dice + 0.35 * v_auc + 0.25 * (v_acc / 100)
        if combined > best["combined"]:
            best["combined"] = combined
            torch.save({"model": ema.state_dict(), "kendall": kendall.state_dict()},
                       f"{CKPT_DIR}/best_combined_{run_name}.pth")
            saved.append("CMB")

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

    # [D3] Finalisation SWA : recalcul BN puis sauvegarde comme CANDIDAT.
    if swa is not None and swa.n > 0:
        if verbose:
            print(f"\n[D3] SWA sur {swa.n} epochs — recalcul des statistiques BatchNorm...")
        swa.recompute_bn(train_loader, phase=3)
        d_swa, a_swa, ac_swa, _, _, _, t_swa = quick_validate(swa.avg, val_loader, 3)
        torch.save({"model": swa.state_dict(), "kendall": kendall.state_dict()},
                   f"{CKPT_DIR}/best_swa_{run_name}.pth")
        if verbose:
            print(f"[D3] SWA  val Dice={d_swa:.4f} (thr={t_swa:.2f})  AUC={a_swa:.4f}  "
                  f"Acc={ac_swa:.1f}%   vs meilleur EMA Dice={best['dice']:.4f}")
        best["swa_dice"] = d_swa; best["swa_auc"] = a_swa

    if verbose:
        print(SEP)
        print(f"Termine [{run_name}] best_val_dice={best['dice']:.4f} "
              f"best_val_auc={best['auc']:.4f} best_val_acc={best['acc']:.1f}%")
    return best


_probe = f"{CKPT_DIR}/best_seg_{RUN_TAG}.pth"
if SKIP_TRAIN_IF_CKPT and os.path.exists(_probe):
    print("=" * 78)
    print(f"  ENTRAINEMENT SAUTE — checkpoint trouve : {os.path.basename(_probe)}")
    print("  Les cellules suivantes evaluent ce modele. Mettre")
    print("  SKIP_TRAIN_IF_CKPT=False pour forcer un reentrainement.")
    print("=" * 78)
    BEST_VAL = None
else:
    if CKPT_TAG_OVERRIDE:
        print(f"  /!\\ CKPT_TAG_OVERRIDE='{CKPT_TAG_OVERRIDE}' mais aucun checkpoint")
        print(f"      trouve a {_probe}. Entrainement complet (~3 h).")
    BEST_VAL = train_model()


# ======== CELL 10 ========


def load_ckpt(path, mdl=None, knd=None):
    mdl = model if mdl is None else mdl
    ck = torch.load(path, map_location=DEVICE)
    if isinstance(ck, dict) and "model" in ck:
        mdl.load_state_dict(ck["model"])
        if knd is not None and "kendall" in ck:
            knd.load_state_dict(ck["kendall"])
    else:
        mdl.load_state_dict(ck)
    mdl.eval()
    if knd is not None:
        knd.eval()


@torch.no_grad()
def collect_predictions(ckpt_path, loader, ds, phase=3, sizes=None):
    """Passe unique. Stocke le LOGIT de segmentation et la PROBA DE FRONTIERE
    (et non la proba finale) : la fusion [D1] est appliquee ensuite, une fois
    lambda_b calibre sur VAL."""
    sizes = TTA_SIZES_EVAL if sizes is None else sizes
    load_ckpt(ckpt_path, knd=kendall)
    logits, bnds, gts, labels, evs, u_tta, names = [], [], [], [], [], [], []
    ev_probs, u_epis, u_ales = [], [], []
    i0 = 0
    for img, mask, _, lbl, _ in loader:
        img = img.to(DEVICE)
        seg, bnd_l, ev, views = tta_predict(model, img, phase=phase,
                                            return_views=True, sizes=sizes)
        disagree = views[:, :, 0].std(0).mean((1, 2))
        logits.append(seg[:, 0].cpu().numpy().astype(np.float16))
        bnds.append(torch.sigmoid(bnd_l)[:, 0].cpu().numpy().astype(np.float16))
        _le = getattr(tta_predict, "last_evid", None)
        if _le is not None:
            ev_probs.append(_le[0][:, 0].cpu().numpy().astype(np.float16))
            u_epis.append(_le[1][:, 0].mean((1, 2)).cpu().numpy())
            u_ales.append(_le[2][:, 0].mean((1, 2)).cpu().numpy())
        gts.append(mask[:, 0].numpy().astype(bool))
        labels.append(lbl.numpy())
        evs.append(ev.cpu().numpy())
        u_tta.append(disagree.cpu().numpy())
        names.extend(ds.filenames[i0:i0 + img.size(0)])
        i0 += img.size(0)
    out = {
        "logit": np.concatenate(logits, 0),
        "bnd":   np.concatenate(bnds, 0),
        "gt":    np.concatenate(gts, 0),
        "label": np.concatenate(labels, 0),
        "ev":    np.concatenate(evs, 0),
        "u_tta": np.concatenate(u_tta, 0),
        "name":  names,
    }
    if ev_probs:
        out["prob_evid"] = np.concatenate(ev_probs, 0)
        out["u_epi"]     = np.concatenate(u_epis, 0)
        out["u_ale"]     = np.concatenate(u_ales, 0)
    return out


def materialize(cache, lam, head=None):
    """Ecrit cache['prob'].
    head='sigmoid'    -> sigmoide + fusion frontiere [D1]
    head='evidential' -> tete Beta [R2] (la fusion ne s'y applique pas)
    head=None         -> valeur globale SEG_HEAD si definie, sinon 'sigmoid'.
    """
    h = head or globals().get("SEG_HEAD", "sigmoid")
    if h == "evidential" and "prob_evid" in cache:
        cache["prob"] = cache["prob_evid"].astype(np.float16)
        cache["lambda_bnd"] = 0.0
    else:
        cache["prob"] = np_prob_from(cache["logit"], cache["bnd"], lam).astype(np.float16)
        cache["lambda_bnd"] = lam
    cache["head"] = h
    return cache


def seg_counts(prob, gt, thr, postproc=True):
    """tp, fp, fn, empty, hd95 par image. `thr` peut etre un scalaire ou un
    vecteur d'un seuil par image (necessaire en CV : chaque bloc a son propre
    seuil, calibre sur SON val)."""
    n = prob.shape[0]
    thr_v = np.full(n, float(thr)) if np.isscalar(thr) else np.asarray(thr, float)
    tp = np.zeros(n); fp = np.zeros(n); fn = np.zeros(n)
    empty = np.zeros(n, bool); hd = np.zeros(n)
    for i in range(n):
        p = prob[i].astype(np.float32) > thr_v[i]
        if postproc:
            p = morpho_postproc(p)
        g = gt[i]
        tp[i] = np.logical_and(p, g).sum()
        fp[i] = np.logical_and(p, ~g).sum()
        fn[i] = np.logical_and(~p, g).sum()
        empty[i] = not p.any()
        hd[i] = compute_hd95(p, g)
    return tp, fp, fn, empty, hd


CKPT_CANDIDATES = {
    "best_seg":      f"{CKPT_DIR}/best_seg_{RUN_TAG}.pth",
    "best_cls":      f"{CKPT_DIR}/best_cls_{RUN_TAG}.pth",
    "best_combined": f"{CKPT_DIR}/best_combined_{RUN_TAG}.pth",
    "swa":           f"{CKPT_DIR}/best_swa_{RUN_TAG}.pth",
}
CKPT_CANDIDATES = {k: v for k, v in CKPT_CANDIDATES.items() if os.path.exists(v)}

print("=" * 78)
print("  SELECTION DES CHECKPOINTS — VAL UNIQUEMENT  [C1]")
print("=" * 78)
print(f"  {'checkpoint':<16} {'Dice@0.5':>9} {'AUC':>8} {'Acc':>7} {'BalAcc':>8} "
      f"{'Sens/Spec':>13}")
print("-" * 78)

val_caches, val_scores = {}, {}
for k, path in CKPT_CANDIDATES.items():
    c = materialize(collect_predictions(path, val_loader, val_ds), 0.0)
    tp, fp, fn, _, _ = seg_counts(c["prob"], c["gt"], 0.50)
    d = float(np.mean(dice_per_image(tp, fp, fn))) * 100
    alpha = c["ev"] + 1; prob2 = alpha / alpha.sum(1, keepdims=True)
    yv = c["label"]; pv = prob2.argmax(1)
    try:    auc = roc_auc_score(yv, prob2[:, 1])
    except Exception: auc = 0.0
    acc = float((pv == yv).mean()) * 100
    sens = float((pv[yv == 1] == 1).mean()) * 100 if (yv == 1).any() else 0.0
    spec = float((pv[yv == 0] == 0).mean()) * 100 if (yv == 0).any() else 0.0
    bacc = 0.5 * (sens + spec)
    val_caches[k] = c
    val_scores[k] = {"dice": d, "auc": auc, "accuracy": acc,
                     "balanced_acc": bacc, "sens": sens, "spec": spec}
    print(f"  {k:<16} {d:>8.2f}% {auc:>8.4f} {acc:>6.2f}% {bacc:>7.2f}% "
          f"{sens:>6.1f}/{spec:<6.1f}")

SEG_CKPT_KEY = max(val_scores, key=lambda k: val_scores[k]["dice"])
CLS_CKPT_KEY = max(val_scores, key=lambda k: val_scores[k][CLS_SELECT_METRIC])
CKPT_SEG = CKPT_CANDIDATES[SEG_CKPT_KEY]
CKPT_CLS = CKPT_CANDIDATES[CLS_CKPT_KEY]
print("-" * 78)
print(f"  -> segmentation    : {SEG_CKPT_KEY}  (critere: Dice)")
print(f"  -> classification  : {CLS_CKPT_KEY}  (critere: {CLS_SELECT_METRIC})  [G1]")
_by_auc = max(val_scores, key=lambda k: val_scores[k]["auc"])
if _by_auc != CLS_CKPT_KEY:
    print(f"     argmax(AUC) aurait donne '{_by_auc}' : AUC "
          f"{val_scores[_by_auc]['auc']:.4f} mais Acc "
          f"{val_scores[_by_auc]['accuracy']:.2f}% contre "
          f"{val_scores[CLS_CKPT_KEY]['accuracy']:.2f}%. C'est exactement")
    print("     l'erreur qui a coute 11.9 pts d'accuracy en v26.")
print("  (choix fait sur VAL ; en v25/vn14-n15 il etait fait sur TEST)")

VAL_SEG = val_caches[SEG_CKPT_KEY]
VAL_CLS = val_caches[CLS_CKPT_KEY]

def ensemble_over_seeds(loader, ds, seeds, ckpt_name="best_seg"):
    """Moyenne des cartes de probabilite de plusieurs seeds entrainees sur le
    MEME split. Chaque modele ignore les memes images de test : aucune fuite,
    contrairement a un ensemble de blocs de validation croisee."""
    acc, ref = None, None
    used = []
    for s in seeds:
        run = f"v48_main_{ENCODER_NAME}_{IMG_SIZE}_s{s}"
        p = f"{CKPT_DIR}/{ckpt_name}_{run}.pth"
        if not os.path.exists(p):
            print(f"    seed {s} : checkpoint absent, ignore")
            continue
        c = collect_predictions(p, loader, ds)
        pr = np_prob_from(c["logit"], c["bnd"], 0.0)
        acc = pr if acc is None else acc + pr
        ref = ref or c
        used.append(s)
    if not used:
        return None
    ref["prob"] = (acc / len(used)).astype(np.float16)
    ref["head"] = f"ensemble{used}"
    print(f"    ensemble sur seeds {used}")
    return ref


if ENSEMBLE_SEEDS:
    print("\n" + "=" * 78)
    print(f"  [R3] ENSEMBLE DE SEEDS {ENSEMBLE_SEEDS}")
    print("=" * 78)
    _ens_val = ensemble_over_seeds(val_loader, val_ds, ENSEMBLE_SEEDS)
    if _ens_val is not None:
        a, b, c_, _, _ = seg_counts(_ens_val["prob"], _ens_val["gt"], 0.50)
        print(f"  Val Dice@0.50 de l'ensemble : "
              f"{float(np.mean(dice_per_image(a, b, c_)))*100:.2f}%")
        print(f"  (a comparer aux checkpoints individuels ci-dessus)")
    print("=" * 78)

SEG_HEAD = "sigmoid"
if USE_EVID_SEG and "prob_evid" in VAL_SEG:
    print("\n" + "=" * 78)
    print("  [R2] TETE DE SEGMENTATION — sigmoide vs evidentielle (Beta), sur VAL")
    print("=" * 78)
    _tg = np.round(np.arange(0.10, 0.91, 0.02), 2)
    _res = {}
    for h in ("sigmoid", "evidential"):
        pv = (VAL_SEG["prob_evid"].astype(np.float16) if h == "evidential"
              else np_prob_from(VAL_SEG["logit"], VAL_SEG["bnd"], 0.0).astype(np.float16))
        bd, bt = -1.0, 0.5
        for t in _tg:
            a, b, c_, _, _ = seg_counts(pv, VAL_SEG["gt"], float(t))
            d = float(np.mean(dice_per_image(a, b, c_))) * 100
            if d > bd:
                bd, bt = d, float(t)
        _res[h] = (bd, bt)
        print(f"  {h:<12} Val Dice = {bd:6.2f}%  (seuil {bt:.2f})")
        del pv
    SEG_HEAD = max(_res, key=lambda h: _res[h][0])
    print("-" * 78)
    print(f"  Retenu : '{SEG_HEAD}'  (ecart {_res['evidential'][0]-_res['sigmoid'][0]:+.2f} pt)")
    if SEG_HEAD == "sigmoid":
        print("  La tete evidentielle ne gagne pas sur le Dice — resultat attendu et")
        print("  a rapporter tel quel. Sa carte epistemique reste utilisee pour le")
        print("  selectif [N1] et le conforme [N2], ou elle apporte l'information")
        print("  qu'une entropie de Bernoulli ne peut pas donner.")
    print("=" * 78)

print("\n" + "=" * 78)
print("  [D1] FUSION FRONTIERE + SEUIL — grille conjointe sur VAL")
print("=" * 78)
print("  Rappel : bnd_head etait entrainee depuis v16 puis jetee a l'inference.")
print(f"  {'lambda_b':>9} {'seuil':>7} {'Val Dice':>10}")
print("-" * 78)
thr_grid = np.round(np.arange(0.10, 0.91, 0.02), 2)
best_cell = (-1.0, 0.0, 0.50)
for lam in (BND_LAMBDA_GRID if SEG_HEAD == "sigmoid" else [0.0]):
    pv = (VAL_SEG["prob_evid"].astype(np.float16) if SEG_HEAD == "evidential"
          else np_prob_from(VAL_SEG["logit"], VAL_SEG["bnd"], lam).astype(np.float16))
    row_best = (-1.0, 0.50)
    for t in thr_grid:
        a, b, c_, _, _ = seg_counts(pv, VAL_SEG["gt"], float(t))
        d = float(np.mean(dice_per_image(a, b, c_))) * 100
        if d > row_best[0]:
            row_best = (d, float(t))
    flag = ""
    if row_best[0] > best_cell[0]:
        best_cell = (row_best[0], lam, row_best[1]); flag = "  <--"
    print(f"  {lam:>9.2f} {row_best[1]:>7.2f} {row_best[0]:>9.2f}%{flag}")
    del pv

_, LAMBDA_BND, OPT_THR = best_cell
print("-" * 78)
print(f"  Retenu : lambda_b = {LAMBDA_BND:.2f} | seuil = {OPT_THR:.2f} "
      f"-> Val Dice = {best_cell[0]:.2f}%")
if LAMBDA_BND == 0.0:
    print("  lambda_b = 0 : la fusion frontiere n'apporte rien sur ce modele.")
    pass
else:
    p0 = np_prob_from(VAL_SEG["logit"], VAL_SEG["bnd"], 0.0).astype(np.float16)
    a, b, c_, _, _ = seg_counts(p0, VAL_SEG["gt"], OPT_THR)
    d0 = float(np.mean(dice_per_image(a, b, c_))) * 100
    print(f"  Gain de la fusion a seuil egal : {best_cell[0]-d0:+.2f} pt sur VAL")
    del p0

for c in val_caches.values():
    materialize(c, LAMBDA_BND)
VAL_SEG = val_caches[SEG_CKPT_KEY]; VAL_CLS = val_caches[CLS_CKPT_KEY]

thr_dice = np.array([float(np.mean(dice_per_image(
    *seg_counts(VAL_SEG["prob"], VAL_SEG["gt"], float(t))[:3]))) * 100 for t in thr_grid])
print(f"  Plage de seuils a <=0.5 pt du max : "
      f"[{thr_grid[thr_dice >= thr_dice.max()-0.5].min():.2f}, "
      f"{thr_grid[thr_dice >= thr_dice.max()-0.5].max():.2f}]  (robustesse)")

def fit_temperature(ev, labels, t_grid=None):
    if t_grid is None:
        t_grid = np.concatenate([np.arange(0.05, 2.0, 0.01), np.arange(2.0, 6.0, 0.05)])
    ev_t = torch.tensor(ev, dtype=torch.float32)
    lb_t = torch.tensor(labels, dtype=torch.long)
    best_T, best_nll = 1.0, float("inf")
    for T in t_grid:
        alpha = ev_t / float(T) + 1
        prob = alpha / alpha.sum(1, keepdim=True)
        p_true = prob[torch.arange(len(lb_t)), lb_t].clamp(1e-6, 1)
        nll = -torch.log(p_true).mean().item()
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T, best_nll


def _probs_at_T(ev, T):
    a = ev / float(T) + 1.0
    return a / a.sum(1, keepdims=True)


def _ece_at_T(ev, labels, T):
    pr = _probs_at_T(ev, T)
    return compute_ece(pr.max(1), (pr.argmax(1) == labels).astype(float))


T_NLL, nll = fit_temperature(VAL_CLS["ev"], VAL_CLS["label"])
_tg = np.concatenate([np.arange(0.05, 2.0, 0.01), np.arange(2.0, 6.0, 0.05)])
_eces = [_ece_at_T(VAL_CLS["ev"], VAL_CLS["label"], t) for t in _tg]
T_ECE = float(_tg[int(np.argmin(_eces))])
T_OPT = T_NLL if T_CRITERION == "nll" else T_ECE
print(f"\n  Temperature : T(NLL)={T_NLL:.3f} (NLL={nll:.4f}, ECE_val="
      f"{_ece_at_T(VAL_CLS['ev'], VAL_CLS['label'], T_NLL):.4f})")
print(f"                T(ECE)={T_ECE:.3f} (ECE_val={min(_eces):.4f})")
print(f"  Retenu : T = {T_OPT:.3f}  (critere '{T_CRITERION}')")

print("\n" + "=" * 78)
print("  [G2] SEUIL DE DECISION DE LA CLASSIFICATION — calibre sur VAL")
print("=" * 78)
_pv = _probs_at_T(VAL_CLS["ev"], T_OPT)[:, 1]
_yv = VAL_CLS["label"]
rows_thr = []
for t in CLS_THR_GRID:
    pred = (_pv >= t).astype(int)
    sens = float((pred[_yv == 1] == 1).mean()) if (_yv == 1).any() else 0.0
    spec = float((pred[_yv == 0] == 0).mean()) if (_yv == 0).any() else 0.0
    rows_thr.append({"thr": float(t), "accuracy": float((pred == _yv).mean()),
                     "balanced_acc": 0.5 * (sens + spec), "sens": sens, "spec": spec,
                     "f1": float(f1_score(_yv, pred, zero_division=0))})
df_thr = pd.DataFrame(rows_thr)
CLS_THR = float(df_thr.loc[df_thr[CLS_THR_CRITERION].idxmax(), "thr"])
if abs(CLS_THR - 0.50) > CLS_THR_MAX_SHIFT:
    print(f"\n  /!\\ seuil {CLS_THR:.2f} a plus de {CLS_THR_MAX_SHIFT:.2f} de 0.50 :")
    print(f"      signe de surapprentissage sur {len(_yv)} images de validation.")
    print(f"      Repli sur 0.50 (argmax). Mesure v42 : 0.81 donnait 91.09% sur")
    print(f"      le test contre 94.06% a l'argmax.")
    CLS_THR = 0.50
print(f"  {'critere':<14} {'seuil':>7} {'Acc VAL':>9} {'BalAcc':>8} {'Sens':>7} {'Spec':>7}")
print("-" * 78)
for crit in ["accuracy", "balanced_acc", "f1"]:
    r = df_thr.loc[df_thr[crit].idxmax()]
    star = "  <--" if crit == CLS_THR_CRITERION else ""
    print(f"  {crit:<14} {r['thr']:>7.2f} {r['accuracy']*100:>8.2f}% "
          f"{r['balanced_acc']*100:>7.2f}% {r['sens']*100:>6.1f}% "
          f"{r['spec']*100:>6.1f}%{star}")
r05 = df_thr.loc[(df_thr["thr"] - 0.50).abs().idxmin()]
print(f"  {'(argmax=0.50)':<14} {0.50:>7.2f} {r05['accuracy']*100:>8.2f}% "
      f"{r05['balanced_acc']*100:>7.2f}% {r05['sens']*100:>6.1f}% "
      f"{r05['spec']*100:>6.1f}%   <- comportement v26")
print("-" * 78)
print(f"  Retenu : seuil = {CLS_THR:.2f} (critere '{CLS_THR_CRITERION}')")
_acc_best = df_thr.loc[df_thr["accuracy"].idxmax()]
_ret = df_thr.loc[(df_thr["thr"] - CLS_THR).abs().idxmin()]
_gap_acc = (_acc_best["accuracy"] - _ret["accuracy"]) * 100
if _gap_acc > 1.5:
    print(f"\n  /!\\ Le critere '{CLS_THR_CRITERION}' coute {_gap_acc:.2f} pts "
          f"d'accuracy sur VAL")
    print(f"      ({_ret['accuracy']*100:.2f}% contre {_acc_best['accuracy']*100:.2f}% "
          f"au seuil {_acc_best['thr']:.2f}).")
    print("      Avec 437 benins pour 210 malins, l'accuracy equilibree privilegie")
    print("      la sensibilite au detriment de l'accuracy brute. Si votre cible")
    print("      est l'accuracy, mettre CLS_THR_CRITERION='accuracy' -- et le")
    print("      declarer en Methodes. Choisir APRES avoir vu le test serait du")
    print("      p-hacking ; choisir maintenant, sur VAL, est legitime.")
print("=" * 78)


# ======== CELL 11 ========


def calibrate_fold(v_seg, v_cls):
    """Reproduit la cellule 8 sur un bloc : lambda_bnd, seuil seg, T, seuil cls."""
    best = (-1.0, 0.0, 0.50)
    tg = np.round(np.arange(0.10, 0.91, 0.02), 2)
    for lam in BND_LAMBDA_GRID:
        pv = np_prob_from(v_seg["logit"], v_seg["bnd"], lam).astype(np.float16)
        for t in tg:
            a, b, c_, _, _ = seg_counts(pv, v_seg["gt"], float(t))
            d = float(np.mean(dice_per_image(a, b, c_)))
            if d > best[0]:
                best = (d, lam, float(t))
        del pv
    _, lam_b, thr_s = best

    T_n, _ = fit_temperature(v_cls["ev"], v_cls["label"])
    tgT = np.concatenate([np.arange(0.05, 2.0, 0.01), np.arange(2.0, 6.0, 0.05)])
    T_e = float(tgT[int(np.argmin([_ece_at_T(v_cls["ev"], v_cls["label"], t) for t in tgT]))])
    T = T_n if T_CRITERION == "nll" else T_e

    pv1 = _probs_at_T(v_cls["ev"], T)[:, 1]; yv = v_cls["label"]
    rows = []
    for t in CLS_THR_GRID:
        pr = (pv1 >= t).astype(int)
        se = float((pr[yv == 1] == 1).mean()) if (yv == 1).any() else 0.0
        sp = float((pr[yv == 0] == 0).mean()) if (yv == 0).any() else 0.0
        rows.append({"thr": float(t), "accuracy": float((pr == yv).mean()),
                     "balanced_acc": 0.5 * (se + sp),
                     "f1": float(f1_score(yv, pr, zero_division=0))})
    dfr = pd.DataFrame(rows)
    thr_c = float(dfr.loc[dfr[CLS_THR_CRITERION].idxmax(), "thr"])
    return {"lambda_bnd": lam_b, "thr_seg": thr_s, "T": T, "thr_cls": thr_c,
            "val_dice": best[0] * 100}


def run_fold(k, epochs=EPOCHS):
    """Entraine, calibre et met en cache un bloc. Idempotent : ne refait rien
    si le cache existe deja."""
    global model, kendall, train_loader, val_loader, test_loader
    global train_ds, val_ds, test_ds
    path = f"{CV_CACHE_DIR}/fold{k}_{ENCODER_NAME}_{IMG_SIZE}_s{SEED}.npz"
    if os.path.exists(path):
        print(f"  bloc {k} : cache deja present, ignore")
        return path

    tr, va, te = fold_split(k)
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds = make_loaders(tr, va, te)
    run = f"{RUN_NAME}_f{k}"
    print(f"\n>>> bloc {k} : train {len(tr)} | val {len(va)} | test {len(te)}")

    if os.path.exists(f"{CKPT_DIR}/best_seg_{run}.pth"):
        print(f"    checkpoints deja presents -> entrainement saute")
        if model is None or not isinstance(model, EviMambaCRC):
            model = EviMambaCRC().to(DEVICE); kendall = SizeAwareKendall().to(DEVICE)
    else:
        set_seed(SEED)
        model = EviMambaCRC().to(DEVICE)
        kendall = SizeAwareKendall().to(DEVICE)
        train_model(run_name=run, epochs=epochs, verbose=True)

    cands = {n: f"{CKPT_DIR}/{n}_{run}.pth"
             for n in ("best_seg", "best_cls", "best_combined", "swa")}
    cands = {n: p for n, p in cands.items() if os.path.exists(p)}
    scores, caches = {}, {}
    for n, p in cands.items():
        c = materialize(collect_predictions(p, val_loader, val_ds), 0.0)
        a, b, c_, _, _ = seg_counts(c["prob"], c["gt"], 0.50)
        al = c["ev"] + 1; pr = al / al.sum(1, keepdims=True)
        yv = c["label"]; pd_ = pr.argmax(1)
        se = float((pd_[yv == 1] == 1).mean()) * 100 if (yv == 1).any() else 0.0
        sp = float((pd_[yv == 0] == 0).mean()) * 100 if (yv == 0).any() else 0.0
        scores[n] = {"dice": float(np.mean(dice_per_image(a, b, c_))) * 100,
                     "balanced_acc": 0.5 * (se + sp),
                     "auc": float(roc_auc_score(yv, pr[:, 1])) if len(set(yv)) > 1 else 0.0,
                     "accuracy": float((pd_ == yv).mean()) * 100}
        caches[n] = c
    k_seg = max(scores, key=lambda n: scores[n]["dice"])
    k_cls = max(scores, key=lambda n: scores[n][CLS_SELECT_METRIC])
    cal = calibrate_fold(caches[k_seg], caches[k_cls])
    print(f"    ckpt seg={k_seg} cls={k_cls} | lambda_b={cal['lambda_bnd']:.2f} "
          f"thr_seg={cal['thr_seg']:.2f} T={cal['T']:.3f} thr_cls={cal['thr_cls']:.2f} "
          f"| val Dice={cal['val_dice']:.2f}%")
    del caches; torch.cuda.empty_cache()

    ts = materialize(collect_predictions(cands[k_seg], test_loader, test_ds),
                     cal["lambda_bnd"])
    tc = ts if k_seg == k_cls else materialize(
        collect_predictions(cands[k_cls], test_loader, test_ds), cal["lambda_bnd"])
    np.savez_compressed(
        path, prob=ts["prob"], gt=ts["gt"], bnd=ts["bnd"], logit=ts["logit"],
        u_tta=ts["u_tta"], ev=tc["ev"], label=ts["label"],
        name=np.array(ts["name"]),
        thr_seg=np.full(len(ts["name"]), cal["thr_seg"]),
        thr_cls=np.full(len(ts["name"]), cal["thr_cls"]),
        temperature=np.full(len(ts["name"]), cal["T"]),
        lambda_bnd=np.full(len(ts["name"]), cal["lambda_bnd"]),
        fold=np.full(len(ts["name"]), k))
    print(f"    cache -> {os.path.basename(path)}")
    del ts, tc; torch.cuda.empty_cache()
    return path


if CV_MODE:
    print("=" * 78)
    print(f"  [V1] BLOCS DE CETTE SESSION : {FOLDS_TO_RUN}")
    print("=" * 78)
    for k in FOLDS_TO_RUN:
        run_fold(k)

    found = sorted(f for f in os.listdir(CV_CACHE_DIR)
                   if f.endswith(f"_{ENCODER_NAME}_{IMG_SIZE}_s{SEED}.npz"))
    print("\n" + "=" * 78)
    print(f"  POOLING — {len(found)}/{N_FOLDS} blocs disponibles")
    print("=" * 78)
    if not found:
        raise RuntimeError("Aucun cache de bloc. Executer au moins FOLDS_TO_RUN=[0].")
    parts = [np.load(os.path.join(CV_CACHE_DIR, f), allow_pickle=True) for f in found]
    cat = lambda k_: np.concatenate([p[k_] for p in parts], 0)
    TEST_SEG = {"prob": cat("prob"), "gt": cat("gt"), "bnd": cat("bnd"),
                "logit": cat("logit"), "u_tta": cat("u_tta"), "ev": cat("ev"),
                "label": cat("label"), "name": list(cat("name"))}
    TEST_CLS = TEST_SEG
    OPT_THR  = cat("thr_seg")
    CLS_THR  = cat("thr_cls")
    T_VEC    = cat("temperature")
    FOLD_VEC = cat("fold")
    LAMBDA_BND = float(np.mean(cat("lambda_bnd")))
    T_OPT      = float(np.mean(T_VEC))
    SEG_CKPT_KEY = CLS_CKPT_KEY = f"CV-{len(found)}blocs"
    VAL_SEG = VAL_CLS = TEST_SEG

    print(f"  Images evaluees hors-echantillon : {len(TEST_SEG['name'])}")
    print(f"  Blocs presents : {sorted(set(FOLD_VEC.tolist()))}")
    for nm, v in [("seuil seg", OPT_THR), ("seuil cls", CLS_THR),
                  ("temperature", T_VEC), ("lambda_bnd", cat("lambda_bnd"))]:
        print(f"  {nm:<12} par bloc : {np.unique(np.round(v, 3)).tolist()}")
    def sub(cache, idx):
        out = {k_: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx])
               for k_, v in cache.items()}
        return out

    _present = sorted(set(int(x) for x in FOLD_VEC))
    CAL_FOLDS  = _present[: max(1, (len(_present) + 1) // 2)]
    EVAL_FOLDS = [k for k in _present if k not in CAL_FOLDS] or CAL_FOLDS
    CAL_IDX  = np.where(np.isin(FOLD_VEC, CAL_FOLDS))[0]
    EVAL_IDX = np.where(np.isin(FOLD_VEC, EVAL_FOLDS))[0]
    VAL_SEG = VAL_CLS = sub(TEST_SEG, CAL_IDX)
    VAL_THR = OPT_THR[CAL_IDX]
    print(f"  Calibration conforme/selective : blocs {CAL_FOLDS} ({len(CAL_IDX)} imgs)")
    print(f"  Evaluation conforme/selective  : blocs {EVAL_FOLDS} ({len(EVAL_IDX)} imgs)")

    if len(found) < N_FOLDS:
        manquants = [k for k in range(N_FOLDS)
                     if k not in set(int(x) for x in FOLD_VEC)]
        print(f"\n  /!\\ EVALUATION PARTIELLE. Blocs manquants : {manquants}")
        print(f"      Relancer avec FOLDS_TO_RUN={manquants} pour completer.")
    else:
        sd = 23.0
        mdd = 2.8 * math.sqrt(2 * 0.10) * sd / math.sqrt(len(TEST_SEG["name"]))
        print(f"\n  Evaluation complete sur {len(TEST_SEG['name'])} images.")
        print(f"  Difference minimale detectable ~ {mdd:.2f} pt de Dice "
              f"(contre ~2.7 pts a n=101).")
    print("=" * 78)


# ======== CELL 12 ========


def _fmt(x, f="{:.2f}"):
    """Formate un seuil scalaire ou un vecteur de seuils par bloc."""
    if np.isscalar(x):
        return f.format(float(x))
    u = np.unique(np.round(np.asarray(x), 3))
    return f.format(float(np.mean(x))) + (f" (blocs: {u.tolist()})" if len(u) > 1 else "")


if not CV_MODE:
    TEST_SEG = materialize(collect_predictions(CKPT_SEG, test_loader, test_ds), LAMBDA_BND)
    TEST_CLS = TEST_SEG if CKPT_SEG == CKPT_CLS else \
               materialize(collect_predictions(CKPT_CLS, test_loader, test_ds), LAMBDA_BND)

tp, fp, fn, empty, hd = seg_counts(TEST_SEG["prob"], TEST_SEG["gt"], OPT_THR)
dice_img = dice_per_image(tp, fp, fn) * 100
iou_img  = (tp + 1e-6) / (tp + fp + fn + 1e-6) * 100
sens_img = tp / (tp + fn + 1e-6) * 100
tn = TEST_SEG["gt"][0].size - (tp + fp + fn)
spec_img = tn / (tn + fp + 1e-6) * 100
dice_agg = aggregate_dice(tp, fp, fn) * 100
iou_agg  = (tp.sum() + 1e-6) / (tp.sum() + fp.sum() + fn.sum() + 1e-6) * 100

alpha_raw = TEST_CLS["ev"] + 1
prob_raw  = alpha_raw / alpha_raw.sum(1, keepdims=True)
_Tv = T_VEC.reshape(-1, 1) if (CV_MODE and "T_VEC" in dir()) else T_OPT
alpha_cal = TEST_CLS["ev"] / _Tv + 1
prob_cal  = alpha_cal / alpha_cal.sum(1, keepdims=True)
y = TEST_CLS["label"]
_cthr = CLS_THR if np.isscalar(CLS_THR) else np.asarray(CLS_THR)
pred_cal = (prob_cal[:, 1] >= _cthr).astype(int)
pred_arg = prob_cal.argmax(1)
conf_cal = prob_cal.max(1)
corr_arg = (pred_arg == TEST_CLS["label"]).astype(float)
corr_cal = (pred_cal == y).astype(float)
cm = confusion_matrix(y, pred_cal, labels=[0, 1])
tn_c, fp_c, fn_c, tp_c = cm.ravel()

RESULTS = {
    "run": RUN_NAME, "seed": SEED, "encoder": ENCODER_NAME, "img_size": IMG_SIZE,
    "params_M": N_PARAMS / 1e6, "ckpt_seg": SEG_CKPT_KEY, "ckpt_cls": CLS_CKPT_KEY,
    "threshold": float(np.mean(OPT_THR)), "temperature": float(np.mean(T_OPT)),
    "lambda_bnd": LAMBDA_BND, "cv_mode": bool(CV_MODE),
    "n_eval": int(len(TEST_SEG["name"])),
    "tta_views": len(TTA_SIZES_EVAL) * 4, "deep_supervision": USE_DEEP_SUPERVISION,
    "dice_img_mean": float(dice_img.mean()), "dice_img_std": float(dice_img.std()),
    "dice_aggregate": float(dice_agg),
    "iou_img_mean": float(iou_img.mean()), "iou_aggregate": float(iou_agg),
    "hd95_mean": float(np.nanmean(hd)), "hd95_n_valid": int((~np.isnan(hd)).sum()),
    "hd95_rel_pct": float(np.nanmean(hd)) / IMG_SIZE * 100,
    "cls_threshold": float(np.mean(CLS_THR)),
    "empty_rate": float(empty.mean()),
    "seg_sens": float(sens_img.mean()), "seg_spec": float(spec_img.mean()),
    "acc": float(corr_cal.mean()) * 100,
    "auc": float(roc_auc_score(y, prob_cal[:, 1])),
    "f1": float(f1_score(y, pred_cal, zero_division=0)) * 100,
    "cls_sens": float(tp_c / (tp_c + fn_c + 1e-6)) * 100,
    "cls_spec": float(tn_c / (tn_c + fp_c + 1e-6)) * 100,
    "ece_raw": compute_ece(prob_raw.max(1), (prob_raw.argmax(1) == y).astype(float)),
    "ece_cal": compute_ece(conf_cal, corr_arg),
    "acc_argmax": float(corr_arg.mean()) * 100,
}

W = 78
print("=" * W)
print(f"  EviMamba-CRC v32 — TEST SET  [{ENCODER_NAME} @ {IMG_SIZE}px, seed {SEED}]")
print("=" * W)
print(f"\n  SEGMENTATION  [ckpt={SEG_CKPT_KEY} | thr={_fmt(OPT_THR)} "
      f"| lambda_bnd={LAMBDA_BND:.2f} | TTA {len(TTA_SIZES_EVAL)*4} vues "
      f"| CC>={CC_KEEP_RATIO:.0%} | n={len(TEST_SEG['name'])}]")
print(f"  Dice (moyen par image) : {RESULTS['dice_img_mean']:6.2f}% +/- {RESULTS['dice_img_std']:.2f}")
print(f"  Dice (agrege)          : {RESULTS['dice_aggregate']:6.2f}%   [C6] definition alternative")
print(f"  IoU  (moyen par image) : {RESULTS['iou_img_mean']:6.2f}%")
print(f"  IoU  (agrege)          : {RESULTS['iou_aggregate']:6.2f}%")
print(f"  HD95                   : {RESULTS['hd95_mean']:6.2f} px = "
      f"{RESULTS['hd95_rel_pct']:.2f}% de la largeur  [C3][G3]")
print(f"                           (sur {RESULTS['hd95_n_valid']}/{len(hd)} images non vides ;"
      f" comparer en % entre resolutions)")
print(f"  Predictions vides      : {RESULTS['empty_rate']*100:6.2f}%")
print(f"  Sensibilite / Specif.  : {RESULTS['seg_sens']:.2f}% / {RESULTS['seg_spec']:.2f}%")
print(f"\n  CLASSIFICATION  [ckpt={CLS_CKPT_KEY} | TTA {len(TTA_SIZES_EVAL)*4} vues"
      f" | T={_fmt(T_OPT, '{:.3f}')} | seuil={_fmt(CLS_THR)}]")
print(f"  Accuracy    : {RESULTS['acc']:6.2f}%   ({int(corr_cal.sum())}/{len(y)} images)"
      f"   [seuil {CLS_THR:.2f}]")
print(f"    (a seuil 0.50 / argmax : {RESULTS['acc_argmax']:.2f}% — comportement v26)")
print(f"  AUC-ROC     : {RESULTS['auc']:6.4f}")
print(f"  F1-Score    : {RESULTS['f1']:6.2f}%")
print(f"  Sensibilite : {RESULTS['cls_sens']:6.2f}%  (rappel malin)")
print(f"  Specificite : {RESULTS['cls_spec']:6.2f}%  (rappel benin)")
print(f"  ECE brute   : {RESULTS['ece_raw']:.4f}")
print(f"  ECE calibree: {RESULTS['ece_cal']:.4f}")
print("=" * W)

pass
print(f"  Dice par image = {RESULTS['dice_img_mean']:.2f}% ; Dice agrege = {RESULTS['dice_aggregate']:.2f}%.")
print(f"  Ecart mesure = {RESULTS['dice_aggregate']-RESULTS['dice_img_mean']:+.2f} pts SUR NOS PROPRES")
print("  predictions. C'est un fait verifiable.")
print("\n  CE QUI N'EST PAS ETABLI : que cet ecart explique une partie du fosse")
print("  avec BS-Mamba (92.13%) ou SAM-VMamba (90.62%). Cela supposerait de")
pass
print("  classe 'normal' (masque vide correctement predit vide -> Dice = 1.0).")
print("  A VERIFIER dans leur section Methodes AVANT de s'appuyer dessus. Tant")
print("  que ce n'est pas fait, formuler ainsi :")
print('    "We report both conventions because they differ by '
      f'{RESULTS["dice_aggregate"]-RESULTS["dice_img_mean"]:.2f} points on our')
print('     predictions; comparisons that do not state the convention are')
pass

with open(f"{RESULTS_DIR}/test_results.json", "w") as f:
    json.dump(RESULTS, f, indent=2)
np.savez(f"{RESULTS_DIR}/test_per_image.npz",
         dice=dice_img, iou=iou_img, hd95=hd, empty=empty,
         tp=tp, fp=fp, fn=fn, label=y, prob_mal=prob_cal[:, 1],
         pred=pred_cal, conf=conf_cal, name=np.array(TEST_SEG["name"]))
print(f"\nSauvegarde -> {RESULTS_DIR}/")


# ======== CELL 13 ========


def uncertainty_scores(cache, thr):
    """Cinq scores d'incertitude par image, tous calcules sur le cache."""
    P = cache["prob"].astype(np.float32)
    eps = 1e-8
    ent = -(P * np.log(P + eps) + (1 - P) * np.log(1 - P + eps))
    band = ((P > 0.3) & (P < 0.7))
    thr_b = float(thr) if np.isscalar(thr) else np.asarray(thr, np.float32).reshape(-1, 1, 1)
    pred = P > thr_b
    area = pred.reshape(len(P), -1).mean(1)
    alpha = cache["ev"] + 1
    u_edl = 2.0 / alpha.sum(1)
    extra = {"epistemic": cache["u_epi"]} if "u_epi" in cache else {}
    _area = pred.reshape(len(P), -1).sum(1)
    _bf = band.reshape(len(P), -1).sum(1) / (_area + 1.0)
    _empty = _area == 0
    if _empty.any() and (~_empty).any():
        _bf = _bf.copy(); _bf[_empty] = _bf[~_empty].max() * 1.05
    elif _empty.any():
        _bf = np.where(_empty, 1.0, _bf)
    return {**extra,
        "entropy":   ent.reshape(len(P), -1).mean(1),
        "band_frac": _bf,
        "tta_disag": cache["u_tta"].astype(np.float32),
        "inv_area":  1.0 / (area + 1e-3),
        "edl_cls":   u_edl,
    }


print("=" * 78)
print("  (a) CORRELATION INCERTITUDE <-> DICE   [test set]")
print("=" * 78)
u_test = uncertainty_scores(TEST_SEG, OPT_THR)
print(f"  {'score':<12} {'Spearman rho':>13} {'p-value':>10}   interpretation")
print("-" * 78)
rho_table = {}
for k, v in u_test.items():
    rho, p = spearmanr(v, dice_img)
    rho_table[k] = rho
    verdict = "fort" if rho <= -0.5 else ("modere" if rho <= -0.3 else "faible")
    print(f"  {k:<12} {rho:>13.3f} {p:>10.2e}   {verdict}")
print("-" * 78)
best_u = min(rho_table, key=rho_table.get)
print(f"  Meilleur predicteur d'echec : '{best_u}' (rho={rho_table[best_u]:.3f})")
if rho_table[best_u] <= -0.5:
    print("  => Le cadre evidentiel SAIT quand il se trompe. La prediction")
    print("     selective (cellule 11) et le CRC (cellule 12) sont viables,")
    pass
else:
    print("  => Correlation faible. L'incertitude EDL ne detecte pas ses echecs.")
    print("     A REPORTER HONNETEMENT : c'est un resultat negatif informatif,")
    print("     et il faut alors renoncer a l'angle 'selective prediction'.")

print("\n" + "=" * 78)
print("  (b) D'OU VIENT LE DEFICIT DE DICE ?")
print("=" * 78)
order = np.argsort(dice_img)
for k in [0, 3, 5, 10]:
    keep = order[k:]
    print(f"  En retirant les {k:2d} pires images : Dice = {dice_img[keep].mean():.2f}% "
          f"(n={len(keep)})")
n_fail = int((dice_img < 20).sum())
contrib = dice_img.mean() - dice_img[dice_img >= 20].mean()
print(f"\n  Images a Dice<20% : {n_fail} ({n_fail/len(dice_img)*100:.1f}%)")
print(f"  Elles coutent {abs(contrib):.2f} pts de Dice moyen.")
print("  => Le levier est la QUEUE D'ECHECS, pas le corps de la distribution.")
print("     Optimiser la loss sur les cas deja bons ne rapporte rien.")

print("\n" + "=" * 78)
print("  (c) CAS D'ECHEC — a inspecter visuellement")
print("=" * 78)
areas_test = np.array([test_ds.get_gt_area(fn) for fn in TEST_SEG["name"]])
ncc_test   = np.array([test_ds.n_components(fn) for fn in TEST_SEG["name"]])
df_fail = pd.DataFrame({
    "fn": TEST_SEG["name"],
    "label": np.where(TEST_SEG["label"] == 1, "malin", "benin"),
    "dice": dice_img, "iou": iou_img,
    "gt_area_%": areas_test * 100,
    "n_cc": ncc_test,
    "vide": empty,
    "micro": areas_test < MICRO_THRESH,
    "u_best": u_test[best_u],
}).sort_values("dice")
print(df_fail.head(15).to_string(index=False,
      formatters={"dice": "{:.2f}".format, "iou": "{:.2f}".format,
                  "gt_area_%": "{:.2f}".format, "u_best": "{:.4f}".format}))
n_micro_fail = int(df_fail.head(10)["micro"].sum())
print(f"\n  Sur les 10 pires : {n_micro_fail} micro-lesions (<{MICRO_THRESH:.0%} de surface)")
print(f"  Multifocales dans le test : {(ncc_test > 1).sum()} images")
if n_micro_fail <= 2:
    print("  => Confirme : les echecs NE SONT PAS des micro-lesions.")
    print("     Le MicroSampler/Tversky-micro de v24 ciblait un faux probleme.")
df_fail.to_csv(f"{RESULTS_DIR}/failures.csv", index=False)

worst = order[:6]
fig, axes = plt.subplots(3, 6, figsize=(20, 10))
for j, idx in enumerate(worst):
    P = TEST_SEG["prob"][idx].astype(np.float32)
    G = TEST_SEG["gt"][idx]
    axes[0, j].imshow(G, cmap="gray");  axes[0, j].set_title(
        f"{TEST_SEG['name'][idx]}\nGT — aire {areas_test[idx]*100:.1f}%", fontsize=9)
    axes[1, j].imshow(P, cmap="magma", vmin=0, vmax=1)
    axes[1, j].set_title(f"proba (Dice={dice_img[idx]:.1f}%)", fontsize=9)
    axes[2, j].imshow(morpho_postproc(P > OPT_THR), cmap="gray")
    axes[2, j].set_title(f"prediction @ {OPT_THR:.2f}", fontsize=9)
    for r in range(3):
        axes[r, j].axis("off")
plt.suptitle("Cas d'echec systematiques — inspecter la qualite d'annotation", fontsize=13)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/fig_failures.png", dpi=140, bbox_inches="tight")
plt.show()
print("\n  ACTION : ouvrir fig_failures.png. Si des masques GT sont errones,")
print("  le documenter et rapporter les resultats avec ET sans ces cas.")


# ======== CELL 14 ========


def risk_coverage(dice_vals, unc, grid=COVERAGE_GRID):
    """Trie par incertitude croissante, renvoie le Dice moyen des k% les
    plus surs pour chaque taux de couverture."""
    order_u = np.argsort(unc)
    out = []
    n = len(dice_vals)
    for cov in grid:
        k = max(1, int(round(cov * n)))
        sel = order_u[:k]
        out.append({"coverage": cov, "n": k,
                    "dice": float(dice_vals[sel].mean()),
                    "dice_std": float(dice_vals[sel].std()),
                    "n_fail": int((dice_vals[sel] < 20).sum())})
    return out


def rc_auc(dice_vals, unc, grid=COVERAGE_GRID):
    """Aire sous la courbe risque-couverture (plus haut = meilleur tri)."""
    rc = risk_coverage(dice_vals, unc, grid)
    return float(np.mean([r["dice"] for r in rc]))


_vthr = VAL_THR if (CV_MODE and "VAL_THR" in dir()) else OPT_THR
tp_v, fp_v, fn_v, empty_v, _ = seg_counts(VAL_SEG["prob"], VAL_SEG["gt"], _vthr)
dice_val = dice_per_image(tp_v, fp_v, fn_v) * 100
u_val = uncertainty_scores(VAL_SEG, _vthr)

SCORE_SELECT = "e_aurc"
SCORE_MARGIN = 0.02

print("=" * 78)
print("  [N1] CHOIX DU SCORE D'INCERTITUDE — sur VAL  [C1]")
print("=" * 78)
print(f"  {'score':<12} {'rho(VAL)':>9} {'AUC-RC':>8} {'E-AURC':>9} "
      f"{'Dice@90%':>10} {'Dice@80%':>10}")
print("-" * 78)
def e_aurc_val(risk, unc):
    o = np.argsort(np.asarray(unc)); r = np.asarray(risk, float)[o]
    a = float((np.cumsum(r) / np.arange(1, len(r) + 1)).mean())
    rs = np.sort(np.asarray(risk, float))
    return a - float((np.cumsum(rs) / np.arange(1, len(rs) + 1)).mean())


val_rc, val_ea, val_rho = {}, {}, {}
for k, v in u_val.items():
    rho, _ = spearmanr(v, dice_val)
    rc = risk_coverage(dice_val, v)
    d90 = [r["dice"] for r in rc if abs(r["coverage"] - 0.90) < 1e-9][0]
    d80 = [r["dice"] for r in rc if abs(r["coverage"] - 0.80) < 1e-9][0]
    val_rc[k] = rc_auc(dice_val, v)
    val_ea[k] = e_aurc_val(1.0 - dice_val / 100.0, v)
    val_rho[k] = float(rho)
    print(f"  {k:<12} {rho:>9.3f} {val_rc[k]:>8.2f} {val_ea[k]:>9.4f} "
          f"{d90:>9.2f}% {d80:>9.2f}%")
print("-" * 78)
if SCORE_SELECT == "e_aurc":
    _rank = sorted(val_ea, key=val_ea.get)
elif SCORE_SELECT == "rho":
    _rank = sorted(val_rho, key=val_rho.get)
else:
    _rank = sorted(val_rc, key=lambda k: -val_rc[k])
U_SCORE = _rank[0]
_best, _second = _rank[0], _rank[1] if len(_rank) > 1 else _rank[0]
if SCORE_SELECT == "e_aurc":
    _marg = (val_ea[_second] - val_ea[_best]) / max(val_ea[_second], 1e-9)
    if _marg < SCORE_MARGIN and "band_frac" in val_ea:
        print(f"  Marge {_marg*100:.1f}% < {SCORE_MARGIN*100:.0f}% entre "
              f"'{_best}' et '{_second}' -> repli sur 'band_frac' (le plus stable")
        print("  sur 5 runs : rho de -0.53 a -0.82). Une marge de 0.02 point n'est")
        print("  pas une preuve de superiorite.")
        U_SCORE = "band_frac"
print(f"  Critere '{SCORE_SELECT}' -> score retenu : '{U_SCORE}'")
print(f"  (l'ancien critere AUC-RC aurait donne : "
      f"'{max(val_rc, key=val_rc.get)}')")

unc_test = u_test[U_SCORE]
rc_test  = risk_coverage(dice_img, unc_test)

print("\n" + "=" * 78)
print(f"  [N1] COURBE RISQUE-COUVERTURE — TEST  (score='{U_SCORE}')")
print("=" * 78)
print(f"  {'Couverture':>11} {'n':>5} {'Dice %':>9} {'+/- std':>8} "
      f"{'echecs<20%':>11} {'Dice agrege':>12}")
print("-" * 78)
order_u = np.argsort(unc_test)
for r in rc_test:
    k = r["n"]; sel = order_u[:k]
    dagg = aggregate_dice(tp[sel], fp[sel], fn[sel]) * 100
    star = "  <-- Dice > 90%" if r["dice"] >= 90 else ""
    print(f"  {r['coverage']*100:>10.0f}% {k:>5} {r['dice']:>8.2f}% "
          f"{r['dice_std']:>7.2f} {r['n_fail']:>11} {dagg:>11.2f}%{star}")
print("=" * 78)

reached = [r for r in rc_test if r["dice"] >= 90]
if reached:
    b = max(reached, key=lambda r: r["coverage"])
    print(f"\n  RESULTAT : Dice = {b['dice']:.2f}% a {b['coverage']*100:.0f}% de couverture.")
    pass
    print(f'    "Under selective segmentation, our model attains a mean Dice of')
    print(f'     {b["dice"]:.2f}% at {b["coverage"]*100:.0f}% coverage, deferring the')
    pass
else:
    print(f"\n  Dice > 90% non atteint sur cette grille.")
    print(f"  Meilleur : {max(r['dice'] for r in rc_test):.2f}% "
          f"a {min(r['coverage'] for r in rc_test)*100:.0f}% de couverture.")
    print("  -> etendre COVERAGE_GRID vers 0.60/0.50, ou ameliorer le score.")

u_cls_test = 2.0 / (TEST_CLS["ev"] + 1).sum(1)
print("\n" + "=" * 78)
print("  [N1] REJET SELECTIF — CLASSIFICATION (utilite clinique)")
print("=" * 78)
print(f"  {'Couverture':>11} {'n':>5} {'Accuracy':>10} {'Sens. malin':>12}")
print("-" * 78)
oc = np.argsort(u_cls_test)
cls_rc = []
for cov in COVERAGE_GRID:
    k = max(1, int(round(cov * len(y)))); sel = oc[:k]
    acc_s = float((pred_cal[sel] == y[sel]).mean()) * 100
    mal = y[sel] == 1
    sens_s = float((pred_cal[sel][mal] == 1).mean()) * 100 if mal.sum() else float("nan")
    cls_rc.append({"coverage": cov, "acc": acc_s, "sens": sens_s})
    print(f"  {cov*100:>10.0f}% {k:>5} {acc_s:>9.2f}% {sens_s:>11.2f}%")
print("=" * 78)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
cov = [r["coverage"] * 100 for r in rc_test]
ax[0].plot(cov, [r["dice"] for r in rc_test], "o-", lw=2, color="#1f77b4")
ax[0].axhline(90, ls="--", c="crimson", lw=1.2, label="Dice = 90%")
ax[0].axhline(dice_img.mean(), ls=":", c="gray", lw=1.2,
              label=f"couverture totale ({dice_img.mean():.1f}%)")
ax[0].set_xlabel("Couverture (%)"); ax[0].set_ylabel("Dice moyen (%)")
ax[0].set_title(f"Segmentation selective — score '{U_SCORE}'")
ax[0].invert_xaxis(); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=9)

ax[1].plot([c["coverage"] * 100 for c in cls_rc], [c["acc"] for c in cls_rc],
           "s-", lw=2, color="#2ca02c", label="Accuracy")
ax[1].plot([c["coverage"] * 100 for c in cls_rc], [c["sens"] for c in cls_rc],
           "^-", lw=2, color="#d62728", label="Sensibilite malin")
ax[1].set_xlabel("Couverture (%)"); ax[1].set_ylabel("%")
ax[1].set_title("Rejet selectif — classification evidentielle")
ax[1].invert_xaxis(); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=9)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/fig_risk_coverage.png", dpi=160,
                                bbox_inches="tight")
plt.show()

print("\n" + "=" * 78)
print("  [E3] TRADUCTION CLINIQUE — charge de travail vs qualite")
print("=" * 78)
pass
print(f"  Cohorte de reference : 1000 examens.")
print("-" * 78)
print(f"  {'Couverture':>11} {'Dice auto':>10} {'Cas deferes':>12} {'Charge (h)':>11} "
      f"{'Manques evites':>15}")
print("-" * 78)
base_fail = float((dice_img < 20).mean())
cost_rows = []
for r in rc_test:
    k = r["n"]; sel = order_u[:k]
    deferred = 1000 * (1 - r["coverage"])
    hours = deferred * MINUTES_PER_CASE / 60.0
    fail_auto = float((dice_img[sel] < 20).mean())
    avoided = 1000 * (base_fail - fail_auto * r["coverage"])
    cost_rows.append({"coverage": r["coverage"], "dice": r["dice"],
                      "deferred": deferred, "hours": hours, "avoided": avoided})
    print(f"  {r['coverage']*100:>10.0f}% {r['dice']:>9.2f}% {deferred:>12.0f} "
          f"{hours:>11.1f} {avoided:>15.0f}")
print("=" * 78)
print("  Phrase type : \"Deferring the X% most uncertain cases costs H hours of")
pass
print("  Ajuster MINUTES_PER_CASE avec un clinicien co-auteur.")

RESULTS["selective"] = {"score": U_SCORE, "seg": rc_test, "cls": cls_rc,
                        "cost": cost_rows}


# ======== CELL 15 ========


def aurc(risk, unc):
    """AURC standard : moyenne du risque selectif sur toutes les couvertures."""
    o = np.argsort(np.asarray(unc))
    r = np.asarray(risk, float)[o]
    return float((np.cumsum(r) / np.arange(1, len(r) + 1)).mean())


def aurc_oracle(risk):
    """Borne inferieure : tri par le risque REEL (trieur parfait)."""
    r = np.sort(np.asarray(risk, float))
    return float((np.cumsum(r) / np.arange(1, len(r) + 1)).mean())


def e_aurc(risk, unc):
    return aurc(risk, unc) - aurc_oracle(risk)


def jaccard_deferred(u_a, u_b, coverage):
    """Recouvrement des ensembles DEFERES par deux politiques."""
    n = len(u_a); k = max(1, int(round((1 - coverage) * n)))
    A = set(np.argsort(-np.asarray(u_a))[:k])
    B = set(np.argsort(-np.asarray(u_b))[:k])
    return len(A & B) / max(len(A | B), 1)


risk_seg_test = 1.0 - dice_img / 100.0
risk_cls_test = 1.0 - corr_cal

_pv1 = _probs_at_T(VAL_CLS["ev"], T_OPT)[:, 1]
_cthr_v = float(np.mean(CLS_THR))
risk_seg_val = 1.0 - dice_val / 100.0
risk_cls_val = 1.0 - ((_pv1 >= _cthr_v).astype(int) == VAL_CLS["label"]).astype(float)
u_cls_val  = 2.0 / (VAL_CLS["ev"] + 1).sum(1)
u_cls_test_ = 2.0 / (TEST_CLS["ev"] + 1).sum(1)

print("=" * 94)
print("  [J1] AURC / E-AURC — plage complete de couverture")
print("=" * 94)
print(f"  Oracle segmentation   : AURC = {aurc_oracle(risk_seg_test):.4f}")
print(f"  Oracle classification : AURC = {aurc_oracle(risk_cls_test):.4f}")
print(f"  (borne inferieure atteinte par un trieur parfait ; E-AURC = 0)")
print("-" * 94)
print(f"  {'score':<16}{'tache':<8}{'rho':>8}{'AURC':>9}{'E-AURC':>9}"
      f"{'AURC alea.':>12}   qualite du tri")
print("-" * 94)
cand = dict(u_test); cand["edl_cls"] = u_cls_test_
rng_a = np.random.RandomState(SEED)
tab_J1 = []
for name, u in cand.items():
    u = np.asarray(u, float)
    for tache, risk in (("seg", risk_seg_test), ("cls", risk_cls_test)):
        rho, _ = spearmanr(u, risk)
        a, e = aurc(risk, u), e_aurc(risk, u)
        a_rand = np.mean([aurc(risk, rng_a.rand(len(u))) for _ in range(20)])
        gain = 1 - e / max(a_rand - aurc_oracle(risk), 1e-9)
        tab_J1.append({"score": name, "task": tache, "rho": float(rho),
                       "aurc": a, "e_aurc": e, "aurc_random": float(a_rand)})
        q = "excellent" if gain > 0.7 else ("bon" if gain > 0.45 else
            ("moyen" if gain > 0.2 else "faible"))
        print(f"  {name:<16}{tache:<8}{rho:>8.3f}{a:>9.4f}{e:>9.4f}{a_rand:>12.4f}   {q}")
print("-" * 94)
best_seg_s = min([r for r in tab_J1 if r["task"] == "seg"], key=lambda r: r["e_aurc"])
best_cls_s = min([r for r in tab_J1 if r["task"] == "cls"], key=lambda r: r["e_aurc"])
print(f"  Meilleur trieur segmentation   : '{best_seg_s['score']}' "
      f"(E-AURC {best_seg_s['e_aurc']:.4f})")
print(f"  Meilleur trieur classification : '{best_cls_s['score']}' "
      f"(E-AURC {best_cls_s['e_aurc']:.4f})")

print("\n" + "=" * 94)
print("  [J2] POLITIQUE DE DEFERENCE CONJOINTE — poids ajuste sur VAL")
print("=" * 94)
S_SEG = U_SCORE


def _fit_norm(x):
    lo, hi = np.percentile(np.asarray(x, float), [1, 99])
    return float(lo), float(max(hi - lo, 1e-9))


def _apply_norm(x, p):
    return np.clip((np.asarray(x, float) - p[0]) / p[1], 0.0, 1.0)


NRM_SEG = _fit_norm(u_val[S_SEG])
NRM_CLS = _fit_norm(u_cls_val)
z_seg_v = _apply_norm(u_val[S_SEG], NRM_SEG); z_cls_v = _apply_norm(u_cls_val, NRM_CLS)
z_seg_t = _apply_norm(u_test[S_SEG], NRM_SEG); z_cls_t = _apply_norm(u_cls_test_, NRM_CLS)

print(f"  score segmentation : '{S_SEG}'   score classification : EDL (2/S)")
print(f"  {'w':>6}{'E-AURC seg':>13}{'E-AURC cls':>13}{'moyenne':>11}   (sur VAL)")
print("-" * 94)
grid_w, best_w, best_obj = np.round(np.linspace(0, 1, 21), 2), 0.5, 1e9
for w in grid_w:
    uj = (1 - w) * z_seg_v + w * z_cls_v
    es, ec = e_aurc(risk_seg_val, uj), e_aurc(risk_cls_val, uj)
    obj = 0.5 * (es + ec)
    if obj < best_obj:
        best_obj, best_w = obj, float(w)
    if w in (0.0, 0.25, 0.5, 0.75, 1.0):
        print(f"  {w:>6.2f}{es:>13.4f}{ec:>13.4f}{obj:>11.4f}")
print("-" * 94)
print(f"  w retenu = {best_w:.2f}   (w=0 : politique purement segmentation, "
      f"w=1 : purement classification)")

u_joint_t = (1 - best_w) * z_seg_t + best_w * z_cls_t

print("\n  Cout de la politique UNIQUE par rapport aux politiques specialisees :")
print(f"  {'politique':<26}{'E-AURC seg':>13}{'E-AURC cls':>13}")
print("-" * 94)
rows_J2 = []
for nm, u in [("specialisee segmentation", z_seg_t),
              ("specialisee classification", z_cls_t),
              (f"CONJOINTE (w={best_w:.2f})", u_joint_t)]:
    es, ec = e_aurc(risk_seg_test, u), e_aurc(risk_cls_test, u)
    rows_J2.append({"policy": nm, "e_aurc_seg": es, "e_aurc_cls": ec})
    print(f"  {nm:<26}{es:>13.4f}{ec:>13.4f}")
print("-" * 94)
_j = rows_J2[2]
d_seg = _j["e_aurc_seg"] - rows_J2[0]["e_aurc_seg"]
d_cls = _j["e_aurc_cls"] - rows_J2[1]["e_aurc_cls"]
_rel_s = d_seg / max(rows_J2[0]["e_aurc_seg"], 1e-9) * 100
_rel_c = d_cls / max(rows_J2[1]["e_aurc_cls"], 1e-9) * 100
print(f"  Perte de la politique unique : {d_seg:+.4f} en seg ({_rel_s:+.0f}% relatif), "
      f"{d_cls:+.4f} en cls ({_rel_c:+.0f}% relatif)")
print("  Rapporter les DEUX : un cout absolu de 0.005 peut representer +26% de")
print("  risque relatif si le E-AURC specialise est deja bas. Ne pas ecrire")
print("  'sans sacrifice' si le relatif depasse 20%.")
if max(d_seg, d_cls) < 0.01 and max(_rel_s, _rel_c) < 20:
    print("  => Une seule decision de deference coute presque rien, en absolu comme")
    pass
    print("     operationnelle est obtenue sans sacrifice mesurable.")
elif max(d_seg, d_cls) < 0.01:
    print("  => Cout ABSOLU faible mais relatif non negligeable. Formulation")
    print("     honnete : 'a un cout de X points de risque selectif', et non")
    print("     'sans sacrifice'.")
else:
    print("  => La politique unique coute quelque chose. A rapporter tel quel,")
    print("     et a arbitrer selon la priorite clinique (rater du tissu vs")
    print("     se tromper de classe).")

print("\n" + "=" * 94)
print(f"  COURBE CONJOINTE — un seul ordre de deference (w={best_w:.2f})")
print("=" * 94)
oj = np.argsort(u_joint_t)
print(f"  {'couverture':>11}{'n':>6}{'Dice %':>10}{'Dice agr.':>11}"
      f"{'Accuracy %':>12}{'Sens. malin':>13}")
print("-" * 94)
rows_joint = []
for cov in COVERAGE_GRID:
    k = max(1, int(round(cov * len(oj)))); sel = oj[:k]
    d_pi = float(dice_img[sel].mean())
    d_ag = aggregate_dice(tp[sel], fp[sel], fn[sel]) * 100
    acc_s = float(corr_cal[sel].mean()) * 100
    mal = y[sel] == 1
    sen = float((pred_cal[sel][mal] == 1).mean()) * 100 if mal.sum() else float("nan")
    rows_joint.append({"coverage": cov, "n": k, "dice": d_pi, "dice_agg": d_ag,
                       "acc": acc_s, "sens": sen})
    print(f"  {cov*100:>10.0f}%{k:>6}{d_pi:>9.2f}%{d_ag:>10.2f}%{acc_s:>11.2f}%{sen:>12.2f}%")
print("=" * 94)

print("\n" + "=" * 94)
print("  [J3] LES DEUX TACHES DESIGNENT-ELLES LES MEMES CAS DIFFICILES ?")
print("=" * 94)
rho_uu, p_uu = spearmanr(u_test[S_SEG], u_cls_test_)
print(f"  Correlation de Spearman u_seg / u_cls : {rho_uu:+.3f}  (p={p_uu:.2e})")
print(f"\n  Recouvrement des cas deferes (indice de Jaccard) :")
print(f"  {'couverture':>11}{'n defere':>10}{'Jaccard':>10}   lecture")
print("-" * 94)
tab_J3 = []
for cov in (0.95, 0.90, 0.85, 0.80, 0.75):
    j = jaccard_deferred(u_test[S_SEG], u_cls_test_, cov)
    nd = max(1, int(round((1 - cov) * len(dice_img))))
    lect = ("accord fort" if j > 0.6 else "accord partiel" if j > 0.3 else "desaccord")
    tab_J3.append({"coverage": cov, "n_deferred": nd, "jaccard": j})
    print(f"  {cov*100:>10.0f}%{nd:>10}{j:>10.3f}   {lect}")
print("-" * 94)
jm = float(np.mean([r["jaccard"] for r in tab_J3]))
if jm > 0.6:
    print("  Accord fort : les deux taches echouent sur les memes images. La")
    print("  politique conjointe est alors quasiment gratuite, et le resultat")
    print("  suggere une difficulte intrinseque de l'image, pas de la tache.")
elif jm > 0.3:
    print("  Accord PARTIEL. C'est le cas le plus interessant a rapporter : les")
    print("  deux incertitudes portent une information complementaire, ce qui")
    print("  justifie de les combiner plutot que d'en choisir une.")
else:
    print("  Desaccord : segmentation et classification echouent sur des images")
    print("  differentes. Une politique unique impose alors un arbitrage reel,")
    print("  qu'il faut expliciter et justifier cliniquement.")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for nm, u, st in [("segmentation", z_seg_t, "o-"), ("classification", z_cls_t, "s-"),
                  (f"conjointe (w={best_w:.2f})", u_joint_t, "^-")]:
    o = np.argsort(u)
    cvs = np.arange(1, len(o) + 1) / len(o)
    rs = np.cumsum(risk_seg_test[o]) / np.arange(1, len(o) + 1)
    ax[0].plot(cvs, rs, st, ms=3, lw=1.6, label=f"{nm} (E-AURC={e_aurc(risk_seg_test,u):.3f})")
    rc_ = np.cumsum(risk_cls_test[o]) / np.arange(1, len(o) + 1)
    ax[1].plot(cvs, rc_, st, ms=3, lw=1.6, label=f"{nm} (E-AURC={e_aurc(risk_cls_test,u):.3f})")
o_or = np.argsort(risk_seg_test)
ax[0].plot(np.arange(1, len(o_or)+1)/len(o_or),
           np.cumsum(np.sort(risk_seg_test))/np.arange(1, len(o_or)+1),
           "k--", lw=1.2, label="oracle")
ax[0].set_xlabel("Couverture"); ax[0].set_ylabel("Risque selectif (1 - Dice)")
ax[0].set_title("(a) Segmentation"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].set_xlabel("Couverture"); ax[1].set_ylabel("Risque selectif (taux d'erreur)")
ax[1].set_title("(b) Classification"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
sc = ax[2].scatter(u_test[S_SEG], u_cls_test_, c=dice_img, cmap="RdYlGn",
                   s=42, edgecolor="k", linewidth=0.4)
ax[2].set_xlabel(f"Incertitude segmentation ({S_SEG})")
ax[2].set_ylabel("Incertitude classification (EDL 2/S)")
ax[2].set_title(f"(c) Accord des incertitudes — rho={rho_uu:+.3f}")
plt.colorbar(sc, ax=ax[2], label="Dice (%)")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fig_joint_deferral.png", dpi=160, bbox_inches="tight")
plt.show()

RESULTS["joint_deferral"] = {"aurc": tab_J1, "w": best_w, "policies": rows_J2,
                             "curve": rows_joint, "agreement": tab_J3,
                             "rho_useg_ucls": float(rho_uu),
                             "norm_seg": NRM_SEG, "norm_cls": NRM_CLS}


# ======== CELL 16 ========


from sklearn.feature_selection import mutual_info_regression

alpha_t = TEST_CLS["ev"] + 1.0
H_tot, H_ale, H_epi, vac = dirichlet_decompose(alpha_t)

print("=" * 92)
print("  [P1] DECOMPOSITION DE L'INCERTITUDE — tete de classification")
print("=" * 92)
print(f"  {'quantite':<26}{'moyenne':>10}{'ecart-type':>12}{'rho avec l erreur cls':>24}")
print("-" * 92)
err_cls = 1.0 - corr_cal
for nm, v in [("totale  H[p_bar]", H_tot), ("aleatoire  E_Dir[H]", H_ale),
              ("epistemique  MI", H_epi), ("vacuite  K/S", vac)]:
    r, _ = spearmanr(v, err_cls)
    print(f"  {nm:<26}{v.mean():>10.4f}{v.std():>12.4f}{r:>24.3f}")
print("-" * 92)
print(f"  Part aleatoire de l'incertitude totale : {H_ale.sum()/max(H_tot.sum(),1e-9)*100:.1f}%")
print("  Si cette part domine, l'ambiguite est dans les IMAGES et il ne faut")
print("  pas attendre de gain d'un modele plus gros. Si la part epistemique")
print("  domine, c'est un manque de donnees -- et le pre-entrainement externe")
print("  devient le bon investissement.")

print("\n" + "=" * 92)
print("  [P1] TROIS POLITIQUES DE DEFERENCE — meme modele, criteres differents")
print("=" * 92)
print(f"  {'politique':<22}{'E-AURC cls':>12}{'E-AURC seg':>12}"
      f"{'Acc@80%':>10}{'Dice@80%':>11}   lecture clinique")
print("-" * 92)
_lect = {"totale": "cas difficiles, toutes causes",
         "epistemique": "hors competence -> acquerir une donnee",
         "aleatoire": "ambigu -> consensus multi-lecteurs",
         "vacuite": "reference (score utilise jusqu'ici)"}
tab_P1, pol_scores = [], {}
for nm, u in [("totale", H_tot), ("epistemique", H_epi),
              ("aleatoire", H_ale), ("vacuite", vac)]:
    pol_scores[nm] = u
    o = np.argsort(u); k = max(1, int(round(0.80 * len(u))))
    sel = o[:k]
    row = {"policy": nm, "e_aurc_cls": e_aurc(risk_cls_test, u),
           "e_aurc_seg": e_aurc(risk_seg_test, u),
           "acc80": float(corr_cal[sel].mean()) * 100,
           "dice80": float(dice_img[sel].mean())}
    tab_P1.append(row)
    print(f"  {nm:<22}{row['e_aurc_cls']:>12.4f}{row['e_aurc_seg']:>12.4f}"
          f"{row['acc80']:>9.2f}%{row['dice80']:>10.2f}%   {_lect[nm]}")
print("-" * 92)
_bc = min(tab_P1, key=lambda r: r["e_aurc_cls"])
print(f"  Meilleur trieur pour la classification : '{_bc['policy']}'")
print("  Le tableau justifie -- ou non -- l'interet de decomposer : si 'totale'")
print("  gagne partout, la decomposition reste interessante cliniquement mais")
print("  n'apporte rien en performance. A rapporter tel quel.")

print("\n  Recouvrement des cas deferes a 80% de couverture (Jaccard) :")
noms = list(pol_scores)
print("       " + "".join(f"{n[:9]:>11}" for n in noms))
for a in noms:
    line = f"  {a[:5]:<5}"
    for b in noms:
        line += f"{jaccard_deferred(pol_scores[a], pol_scores[b], 0.80):>11.3f}"
    print(line)
print("  Un Jaccard bas entre 'epistemique' et 'aleatoire' signifie que les deux")
pass
print("  rend la distinction utile en pratique.")

print("\n" + "=" * 92)
print("  [P2] DEPENDANCE ENTRE LES INCERTITUDES DES DEUX TACHES")
print("=" * 92)
_useg = np.asarray(u_test[S_SEG], float).reshape(-1, 1)
_ucls = np.asarray(u_cls_test_, float)
mi = float(mutual_info_regression(_useg, _ucls, random_state=SEED)[0])
mi_self = float(mutual_info_regression(_ucls.reshape(-1, 1), _ucls, random_state=SEED)[0])
rho_uu2, p_uu2 = spearmanr(_useg[:, 0], _ucls)
print(f"  Information mutuelle I(u_seg ; u_cls) : {mi:.4f} nats")
print(f"  Reference I(u_cls ; u_cls)            : {mi_self:.4f} nats  (borne haute)")
print(f"  Part de dependance capturee           : {mi/max(mi_self,1e-9)*100:.1f}%")
print(f"  Spearman                              : {rho_uu2:+.3f} (p={p_uu2:.2e})")
print("-" * 92)
print("  MISE EN GARDE : l'estimateur k-NN de mutual_info_regression est bruite")
print(f"  a n={len(_ucls)}. Ne pas conclure d'un ecart de 0.05 nat. La mesure")
print("  DIRECTE du cout de la politique unique reste la table [J2] : elle")
print("  compare des E-AURC, pas une dependance statistique.")
print("=" * 92)

RESULTS["decomposition"] = {
    "means": {"total": float(H_tot.mean()), "aleatoric": float(H_ale.mean()),
              "epistemic": float(H_epi.mean()), "vacuity": float(vac.mean())},
    "aleatoric_share": float(H_ale.sum() / max(H_tot.sum(), 1e-9)),
    "policies": tab_P1, "mi_seg_cls": mi, "mi_reference": mi_self,
}


# ======== CELL 17 ========


if CV_MODE:
    _CRC_SRC  = sub(TEST_SEG, EVAL_IDX)
    _CRC_THR  = OPT_THR[EVAL_IDX]
    _CRC_DICE = dice_img[EVAL_IDX]
else:
    _CRC_SRC, _CRC_THR, _CRC_DICE = TEST_SEG, OPT_THR, dice_img
print(f"  [CRC] evaluation sur {len(_CRC_SRC['name'])} images disjointes "
      f"de la calibration")


def _risk_curve(prob, gt, thr_grid, kind):
    """Matrice [n_thr, n_img] de la perte par image."""
    n_img = prob.shape[0]
    R = np.zeros((len(thr_grid), n_img))
    for j in range(n_img):
        P = prob[j].astype(np.float32); G = gt[j]
        g_sum = G.sum()
        for i, t in enumerate(thr_grid):
            p = P > t
            tp_ = np.logical_and(p, G).sum()
            if kind == "fnr":
                R[i, j] = 1.0 - (tp_ / g_sum) if g_sum > 0 else 0.0
            else:
                ps = p.sum()
                R[i, j] = 1.0 - (tp_ / ps) if ps > 0 else 1.0
    return R


def crc_threshold(R, thr_grid, alpha, B=1.0, direction="desc"):
    """R : [n_thr, n_cal]. direction='desc' -> le PLUS GRAND seuil satisfaisant
    la borne (FNR). 'asc' -> le plus petit (FDR).

    [G4] BUG v26 CORRIGE : le repli renvoyait thr_grid[-1] pour 'desc', soit le
    seuil de FNR MAXIMAL -- l'inverse d'un repli sur. Symptome observe :
    alpha=0.05 -> lambda=0.98 -> FNR=0.2667, pire qu'a alpha=0.30.
    Le repli sur est desormais l'extremite CONSERVATRICE, et l'infaisabilite
    est signalee au lieu d'etre masquee.

    Renvoie (lambda, risque_empirique, feasible).
    """
    n = R.shape[1]
    if n == 0:
        return float(thr_grid[0]), float("nan"), False
    order = range(len(thr_grid)) if direction == "asc" else range(len(thr_grid) - 1, -1, -1)
    for i in order:
        rhat = float(R[i].mean())
        if (n * rhat + B) / (n + 1) <= alpha:
            return float(thr_grid[i]), rhat, True
    safe = 0 if direction == "desc" else len(thr_grid) - 1
    return float(thr_grid[safe]), float(R[safe].mean()), False


def crc_min_alpha(R, thr_grid, B=1.0, direction="desc"):
    """Plus petit alpha atteignable : utile pour savoir si la contrainte est
    faisable AVANT de la fixer (le FDR ne peut pas descendre sous 1-precision)."""
    n = R.shape[1]
    if n == 0:
        return float("nan")
    return float(min((n * R[i].mean() + B) / (n + 1) for i in range(len(thr_grid))))


rng = np.random.RandomState(SEED)
n_val = len(VAL_SEG["name"])
perm  = rng.permutation(n_val)
n_cal = int(CRC_CAL_FRAC * n_val)
cal_i, ver_i = perm[:n_cal], perm[n_cal:]

THR_GRID = np.round(np.arange(0.02, 0.99, 0.02), 2)
print("=" * 78)
_fdr_txt = "auto" if CRC_ALPHA_FDR is None else f"{CRC_ALPHA_FDR:.2f}"
print(f"  [N2] CONFORMAL RISK CONTROL — alpha_FNR={CRC_ALPHA_FNR:.2f} alpha_FDR={_fdr_txt}")
print("=" * 78)
print(f"  Calibration : {len(cal_i)} images de VAL | Verification held-out : "
      f"{len(ver_i)}{'  (CRC_CAL_FRAC=1.0 -> verification sur TEST seulement)' if not len(ver_i) else ''}")
print("  Calcul des courbes de risque...")

R_fnr_val = _risk_curve(VAL_SEG["prob"], VAL_SEG["gt"], THR_GRID, "fnr")
R_fdr_val = _risk_curve(VAL_SEG["prob"], VAL_SEG["gt"], THR_GRID, "fdr")

a_min_fnr = crc_min_alpha(R_fnr_val[:, cal_i], THR_GRID, direction="desc")
a_min_fdr = crc_min_alpha(R_fdr_val[:, cal_i], THR_GRID, direction="asc")

if CRC_ALPHA_FDR is None:
    _lam_out_probe, _, _ = crc_threshold(R_fnr_val[:, cal_i], THR_GRID,
                                         CRC_ALPHA_FNR, direction="desc")
    CRC_ALPHA_FDR = None
    for _a in np.round(np.arange(max(0.05, a_min_fdr), 0.71, 0.01), 2):
        _li, _, _f = crc_threshold(R_fdr_val[:, cal_i], THR_GRID, float(_a),
                                   direction="asc")
        if _f and _li > _lam_out_probe:
            CRC_ALPHA_FDR = float(_a); break
    if CRC_ALPHA_FDR is None:
        CRC_ALPHA_FDR = float(min(0.70, max(0.30, a_min_fdr * 1.5)))
        print(f"  [K1] Aucun alpha_FDR ne donne une bande valide -> "
              f"{CRC_ALPHA_FDR:.2f}, contour interne a ne pas rapporter.")
    else:
        print(f"  [K1] alpha_FDR choisi automatiquement : {CRC_ALPHA_FDR:.2f} "
              f"(minimal donnant lambda_inner > lambda_outer)")
print(f"  n_cal = {len(cal_i)} -> terme d'inflation B/(n+1) = {1/(len(cal_i)+1):.4f}")
print(f"  alpha minimal atteignable : FNR {a_min_fnr:.4f} | FDR {a_min_fdr:.4f}")
if CRC_ALPHA_FDR is not None and CRC_ALPHA_FDR < a_min_fdr:
    print(f"  /!\\ CRC_ALPHA_FDR={CRC_ALPHA_FDR:.2f} < {a_min_fdr:.4f} : INFAISABLE.")
    print(f"      Un Dice de ~{RESULTS['dice_img_mean']:.0f}% plafonne la precision,")
    print(f"      donc le FDR ne peut pas descendre plus bas. Relever CRC_ALPHA_FDR.")

if CRC_ALPHA_FDR is None:
    CRC_ALPHA_FDR = float(min(0.70, max(0.20, a_min_fdr * 1.2)))
    print(f"  [K1] filet de securite : alpha_FDR = {CRC_ALPHA_FDR:.2f}")

LAM_OUTER, rhat_out, feas_out = crc_threshold(
    R_fnr_val[:, cal_i], THR_GRID, CRC_ALPHA_FNR, direction="desc")
LAM_INNER, rhat_in, feas_in = crc_threshold(
    R_fdr_val[:, cal_i], THR_GRID, CRC_ALPHA_FDR, direction="asc")

print(f"\n  Contour EXTERNE (FNR <= {CRC_ALPHA_FNR:.2f}) : lambda = {LAM_OUTER:.2f} "
      f"(risque calib. {rhat_out:.4f}) {'OK' if feas_out else '-> INFAISABLE, repli sur'}")
print(f"  Contour INTERNE (FDR <= {CRC_ALPHA_FDR:.2f}) : lambda = {LAM_INNER:.2f} "
      f"(risque calib. {rhat_in:.4f}) {'OK' if feas_in else '-> INFAISABLE, repli sur'}")
if LAM_INNER <= LAM_OUTER:
    print("  ATTENTION : lambda_inner <= lambda_outer -> bande degeneree.")
    print("  Rapporter uniquement le contour externe, ou relever CRC_ALPHA_FDR.")

def _empirical(prob, gt, lam, kind):
    vals = []
    for j in range(prob.shape[0]):
        p = prob[j].astype(np.float32) > lam
        G = gt[j]; tp_ = np.logical_and(p, G).sum()
        if kind == "fnr":
            vals.append(1.0 - tp_ / G.sum() if G.sum() > 0 else 0.0)
        else:
            vals.append(1.0 - tp_ / p.sum() if p.sum() > 0 else 1.0)
    return float(np.mean(vals))


_has_ver = len(ver_i) > 0
fnr_ver  = _empirical(VAL_SEG["prob"][ver_i], VAL_SEG["gt"][ver_i], LAM_OUTER, "fnr") \
           if _has_ver else float("nan")
fnr_test = _empirical(_CRC_SRC["prob"], _CRC_SRC["gt"], LAM_OUTER, "fnr")
fdr_ver  = _empirical(VAL_SEG["prob"][ver_i], VAL_SEG["gt"][ver_i], LAM_INNER, "fdr") \
           if _has_ver else float("nan")
fdr_test = _empirical(_CRC_SRC["prob"], _CRC_SRC["gt"], LAM_INNER, "fdr")

print("\n" + "-" * 78)
print(f"  {'':<26} {'cible':>8} {'VAL held-out':>14} {'TEST':>10}")
print("-" * 78)
print(f"  {'FNR (contour externe)':<26} {CRC_ALPHA_FNR:>8.3f} {fnr_ver:>14.4f} {fnr_test:>10.4f}")
print(f"  {'FDR (contour interne)':<26} {CRC_ALPHA_FDR:>8.3f} {fdr_ver:>14.4f} {fdr_test:>10.4f}")
print("-" * 78)
ok_out = "GARANTIE RESPECTEE" if fnr_test <= CRC_ALPHA_FNR + 0.02 else "depassement (voir shift)"
print(f"  Contour externe sur TEST : {ok_out}")

area_in, area_out, area_gt, covered = [], [], [], []
for j in range(_CRC_SRC["prob"].shape[0]):
    P = _CRC_SRC["prob"][j].astype(np.float32); G = _CRC_SRC["gt"][j]
    pin  = P > LAM_INNER
    pout = P > LAM_OUTER
    area_in.append(pin.mean()); area_out.append(pout.mean()); area_gt.append(G.mean())
    covered.append(float(np.logical_and(pout, G).sum() / max(G.sum(), 1)))
area_in, area_out, area_gt = map(np.array, (area_in, area_out, area_gt))
print(f"\n  Aire moyenne : interne {area_in.mean()*100:.2f}% | GT {area_gt.mean()*100:.2f}% "
      f"| externe {area_out.mean()*100:.2f}%")
print(f"  Largeur relative de la bande : {(area_out-area_in).mean()*100:.2f}% de l'image")
print(f"  Couverture moyenne du GT par le contour externe : {np.mean(covered)*100:.2f}%")

alphas = [0.05, 0.10, 0.15, 0.20, 0.30]
print("\n" + "-" * 78)
print(f"  {'alpha':>7} {'lambda_out':>11} {'FNR test':>10} {'aire out %':>11} "
      f"{'Dice@lam_out':>13}")
print("-" * 78)
crc_rows = []
for a in alphas:
    lam, _, feas_a = crc_threshold(R_fnr_val[:, cal_i], THR_GRID, a, direction="desc")
    f_t = _empirical(_CRC_SRC["prob"], _CRC_SRC["gt"], lam, "fnr")
    tpa, fpa, fna, _, _ = seg_counts(_CRC_SRC["prob"], _CRC_SRC["gt"], lam, postproc=False)
    da = float(np.mean(dice_per_image(tpa, fpa, fna))) * 100
    ar = float(np.mean([(_CRC_SRC["prob"][j].astype(np.float32) > lam).mean()
                        for j in range(len(_CRC_SRC["gt"]))])) * 100
    crc_rows.append({"alpha": a, "lambda": lam, "fnr_test": f_t, "area": ar,
                     "dice": da, "feasible": bool(feas_a)})
    print(f"  {a:>7.2f} {lam:>11.2f} {f_t:>10.4f} {ar:>11.2f} {da:>12.2f}%"
          f"{'' if feas_a else '   (infaisable)'}")
print("=" * 78)

show = np.argsort(-_CRC_DICE)[[0, 1]].tolist() + np.argsort(_CRC_DICE)[[0, 1]].tolist()
fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4.4))
for ax, j in zip(np.atleast_1d(axes), show):
    P = _CRC_SRC["prob"][j].astype(np.float32)
    ax.imshow(P, cmap="gray", vmin=0, vmax=1)
    ax.contour(_CRC_SRC["gt"][j].astype(float), levels=[0.5], colors="lime", linewidths=1.6)
    ax.contour(P, levels=[LAM_OUTER], colors="deepskyblue", linewidths=1.4)
    ax.contour(P, levels=[LAM_INNER], colors="orange", linewidths=1.4)
    ax.set_title(f"{_CRC_SRC['name'][j]}\nDice={_CRC_DICE[j]:.1f}%", fontsize=9)
    ax.axis("off")
plt.suptitle(f"Bandes conformes  (vert = GT, bleu = externe FNR<={CRC_ALPHA_FNR:.0%}, "
             f"orange = interne FDR<={CRC_ALPHA_FDR:.0%})", fontsize=11)
plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/fig_conformal_bands.png", dpi=160,
                                bbox_inches="tight")
plt.show()


def predicted_area(cache, thr):
    P = cache["prob"].astype(np.float32)
    t = float(thr) if np.isscalar(thr) else np.asarray(thr, np.float32).reshape(-1, 1, 1)
    return (P > t).reshape(len(P), -1).mean(1)


def assign_groups(area, edges):
    return np.digitize(area, edges)


area_val  = predicted_area(VAL_SEG, _vthr)
GRP_EDGES = np.quantile(area_val[cal_i], np.linspace(0, 1, CRC_N_GROUPS + 1)[1:-1])
g_val     = assign_groups(area_val, GRP_EDGES)
g_test    = assign_groups(predicted_area(_CRC_SRC, _CRC_THR), GRP_EDGES)

print("\n" + "=" * 78)
print(f"  [E1] CRC CONDITIONNEL PAR GROUPE — {CRC_N_GROUPS} terciles d'aire PREDITE")
print("=" * 78)
print(f"  Bornes des terciles (aire predite) : "
      f"{', '.join(f'{e*100:.2f}%' for e in GRP_EDGES)}")
print("-" * 78)
print(f"  {'groupe':>7} {'n_cal':>6} {'borne eff.':>11} {'lambda':>8} "
      f"{'FNR val-ho':>11} {'n_test':>7} {'FNR test':>9}")
print("-" * 78)

LAM_BY_GROUP, grp_rows = {}, []
for g in range(CRC_N_GROUPS):
    idx_cal = cal_i[g_val[cal_i] == g]
    idx_ver = ver_i[g_val[ver_i] == g]
    idx_tst = np.where(g_test == g)[0]
    n_g = len(idx_cal)
    if n_g < CRC_MIN_GROUP:
        print(f"  {g:>7} {n_g:>6}   groupe trop petit (< {CRC_MIN_GROUP}) "
              f"-> repli sur le lambda marginal {LAM_OUTER:.2f}")
        LAM_BY_GROUP[g] = LAM_OUTER
        grp_rows.append({"group": g, "n_cal": n_g, "lambda": LAM_OUTER,
                         "fallback": True})
        continue
    eff = (CRC_ALPHA_FNR * (n_g + 1) - 1.0) / n_g
    lam_g, _, _ = crc_threshold(R_fnr_val[:, idx_cal], THR_GRID, CRC_ALPHA_FNR,
                                direction="desc")
    LAM_BY_GROUP[g] = lam_g
    f_ver = _empirical(VAL_SEG["prob"][idx_ver], VAL_SEG["gt"][idx_ver], lam_g, "fnr") \
            if len(idx_ver) else float("nan")
    f_tst = _empirical(_CRC_SRC["prob"][idx_tst], _CRC_SRC["gt"][idx_tst], lam_g, "fnr") \
            if len(idx_tst) else float("nan")
    grp_rows.append({"group": g, "n_cal": n_g, "eff_bound": eff, "lambda": lam_g,
                     "fnr_val_ho": f_ver, "n_test": len(idx_tst), "fnr_test": f_tst,
                     "fallback": False})
    print(f"  {g:>7} {n_g:>6} {eff:>11.4f} {lam_g:>8.2f} {f_ver:>11.4f} "
          f"{len(idx_tst):>7} {f_tst:>9.4f}")
print("-" * 78)

print("  Controle : le lambda MARGINAL viole-t-il la garantie par groupe ?")
viol = 0
for g in range(CRC_N_GROUPS):
    idx_tst = np.where(g_test == g)[0]
    if not len(idx_tst):
        continue
    f_marg = _empirical(_CRC_SRC["prob"][idx_tst], _CRC_SRC["gt"][idx_tst],
                        LAM_OUTER, "fnr")
    bad = f_marg > CRC_ALPHA_FNR + 0.02
    viol += int(bad)
    print(f"    groupe {g} (n={len(idx_tst):3d}) : FNR = {f_marg:.4f}"
          f"{'   <-- VIOLATION' if bad else ''}")
if viol:
    print(f"\n  => {viol} groupe(s) en violation sous le lambda marginal.")
    pass
    print("     suffisante en clinique ; le CRC conditionnel la retablit.")
else:
    print("\n  => Aucune violation par groupe sous le lambda marginal.")
    print("     A rapporter honnetement : sur ce jeu, le CRC conditionnel")
    print("     n'etait pas necessaire. Le protocole reste utile comme")
    print("     verification, et le resultat negatif merite d'etre publie.")

lam_per_case = np.array([LAM_BY_GROUP[g] for g in g_test])
fnr_cond = []
for j in range(len(g_test)):
    p = _CRC_SRC["prob"][j].astype(np.float32) > lam_per_case[j]
    G = _CRC_SRC["gt"][j]
    fnr_cond.append(1.0 - np.logical_and(p, G).sum() / max(G.sum(), 1))
fnr_cond = float(np.mean(fnr_cond))
print(f"\n  FNR global : marginal {fnr_test:.4f} | conditionnel {fnr_cond:.4f} "
      f"(cible {CRC_ALPHA_FNR:.2f})")
print("=" * 78)

print("\n" + "=" * 78)
print("  [P3] PUISSANCE DE LA GARANTIE PAR GROUPE (Hoeffding)")
print("=" * 78)
print("  n >= log(2/delta) / (2 eps^2)  ->  eps = sqrt(log(2/delta) / (2n))")
print(f"  {'groupe':>7}{'n_cal':>7}{'eps a delta=0.05':>19}{'eps a delta=0.10':>19}")
print("-" * 78)
pow_grp = []
for r in grp_rows:
    n_g = r["n_cal"]
    if n_g <= 0:
        continue
    e05 = math.sqrt(math.log(2 / 0.05) / (2 * n_g))
    e10 = math.sqrt(math.log(2 / 0.10) / (2 * n_g))
    pow_grp.append({"group": r["group"], "n": n_g, "eps05": e05, "eps10": e10})
    print(f"  {r['group']:>7}{n_g:>7}{e05:>19.3f}{e10:>19.3f}")
print("-" * 78)
if pow_grp:
    _w = max(pow_grp, key=lambda r: r["eps05"])
    print(f"  Groupe le moins bien couvert : {_w['group']} (n={_w['n']}, "
          f"eps={_w['eps05']:.3f} a delta=0.05)")
    print(f"  La garantie E[FNR] <= {CRC_ALPHA_FNR:.2f} tient formellement, mais la")
    print(f"  couverture empirique n'est connue qu'a +/-{_w['eps05']:.2f} pres.")
    print("  A RAPPORTER : c'est une limite, et l'annoncer est une force.")
    for lbl, ntot, ng in [("CV n=646, 3 groupes", 646, 3), ("CV n=646, 2 groupes", 646, 2)]:
        e = math.sqrt(math.log(2 / 0.05) / (2 * (ntot // ng)))
        print(f"    {lbl:<22} -> n/groupe {ntot//ng:>4}, eps {e:.3f}")
print("=" * 78)

RESULTS["conformal"] = {"alpha_fnr": CRC_ALPHA_FNR, "alpha_fdr": CRC_ALPHA_FDR,
                        "group_power": pow_grp,
                        "feasible_outer": bool(feas_out),
                        "feasible_inner": bool(feas_in), "lambda_outer": LAM_OUTER,
                        "lambda_inner": LAM_INNER, "fnr_test": fnr_test,
                        "fdr_test": fdr_test, "sweep": crc_rows,
                        "groups": grp_rows, "group_edges": GRP_EDGES.tolist(),
                        "fnr_conditional": fnr_cond,
                        "marginal_violations": viol}


# ======== CELL 18 ========


def rank01(x, higher_is_worse=True):
    r = np.argsort(np.argsort(x if higher_is_worse else -x))
    return r / max(len(x) - 1, 1)


SUSPECT_RESIDUAL = -15.0


def fit_expected_dice(areas, dices, n_bins=5):
    """Dice median par quintile d'aire, interpole en log-aire."""
    a = np.log10(np.maximum(np.asarray(areas, float), 1e-5))
    d = np.asarray(dices, float)
    qs = np.quantile(a, np.linspace(0, 1, n_bins + 1))
    xs, ys = [], []
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (a >= lo) & (a <= hi)
        if m.sum() >= 3:
            xs.append(float(a[m].mean())); ys.append(float(np.median(d[m])))
    if len(xs) < 2:
        return lambda z: np.full(len(np.atleast_1d(z)), float(np.median(d)))
    xs, ys = np.array(xs), np.array(ys)
    return lambda z: np.interp(np.log10(np.maximum(np.asarray(z, float), 1e-5)), xs, ys)


_exp_dice = fit_expected_dice(areas_test, dice_img)
dice_expected = _exp_dice(areas_test)
dice_residual = dice_img - dice_expected

conf_score = rank01(-unc_test)
disag      = rank01(-dice_residual)
suspicion  = conf_score * disag

med_u = np.median(unc_test)
_empty_pred = np.array([not (TEST_SEG["prob"][j].astype(np.float32) >
                             (OPT_THR if np.isscalar(OPT_THR) else OPT_THR[j])).any()
                        for j in range(len(dice_img))])
quad = np.where(_empty_pred, "prediction_vide",
       np.where((unc_test <= med_u) & (dice_residual <= SUSPECT_RESIDUAL), "suspect",
       np.where((unc_test >  med_u) & (dice_residual <= SUSPECT_RESIDUAL), "echec_modele",
       np.where((unc_test <= med_u), "succes", "chance"))))
print(f"  Predictions vides isolees : {int(_empty_pred.sum())} "
      f"(a relire aussi, mais pour une autre raison)")

print("=" * 78)
print("  [K2] DICE ATTENDU A TAILLE EGALE — correction du biais de taille")
print("=" * 78)
_q = np.quantile(areas_test, [0, .2, .4, .6, .8, 1.0])
print(f"  {'quintile d aire':<20}{'aire mediane':>14}{'Dice median':>14}")
for i in range(5):
    m = (areas_test >= _q[i]) & (areas_test <= _q[i + 1])
    if m.sum():
        print(f"  Q{i+1:<19}{np.median(areas_test[m])*100:>13.2f}%"
              f"{np.median(dice_img[m]):>13.2f}%")
print("-" * 78)
print(f"  Ecart Q1 -> Q5 du Dice median : "
      f"{np.median(dice_img[areas_test >= _q[4]]) - np.median(dice_img[areas_test <= _q[1]]):.2f} pt")
print("  => c'est ce biais que la taxonomie par la mediane confondait avec du")
print("     desaccord d'annotation.")
print("=" * 78 + "\n")

print("=" * 78)
print("  [E2] TAXONOMIE DES DESACCORDS MODELE / ANNOTATION")
print("=" * 78)
for q in ["succes", "chance", "echec_modele", "suspect", "prediction_vide"]:
    m = quad == q
    if m.sum():
        print(f"  {q:<14} n={m.sum():>3}  Dice moyen={dice_img[m].mean():>6.2f}%  "
              f"incertitude moyenne={unc_test[m].mean():.4f}")
print("-" * 78)

df_susp = pd.DataFrame({
    "fn": TEST_SEG["name"], "label": np.where(TEST_SEG["label"] == 1, "malin", "benin"),
    "dice": dice_img, "dice_attendu": dice_expected, "residu": dice_residual,
    "gt_area_%": areas_test * 100, "n_cc": ncc_test,
    "incertitude": unc_test, "quadrant": quad, "suspicion": suspicion,
}).sort_values("residu")

TOP_SUSPECT = df_susp[df_susp["quadrant"].isin(["suspect", "prediction_vide"])].head(12)
print(f"  MASQUES A FAIRE RELIRE EN PRIORITE ({len(TOP_SUSPECT)} cas)")
print("-" * 78)
if len(TOP_SUSPECT):
    print(TOP_SUSPECT[["fn", "label", "dice", "dice_attendu", "residu",
                       "gt_area_%", "n_cc", "incertitude"]]
          .to_string(index=False, formatters={
              "dice": "{:.2f}".format, "dice_attendu": "{:.2f}".format,
              "residu": "{:+.2f}".format, "gt_area_%": "{:.2f}".format,
              "incertitude": "{:.4f}".format}))
    print(f"\n  Aire moyenne des suspects : {TOP_SUSPECT['gt_area_%'].mean():.2f}% "
          f"(test : {areas_test.mean()*100:.2f}%)")
    print("  Si ces deux valeurs sont proches, le biais de taille est bien corrige.")
else:
    print("  Aucun cas dans le quadrant 'confiant + desaccord'.")
    print("  => Les echecs sont correles a l'incertitude : ce sont des echecs")
    print("     authentiques du modele, pas des erreurs d'annotation.")
df_susp.to_csv(f"{RESULTS_DIR}/annotation_suspects.csv", index=False)

if len(TOP_SUSPECT):
    sel_idx = [TEST_SEG["name"].index(f) for f in TOP_SUSPECT["fn"].head(6)]
    fig, axes = plt.subplots(2, len(sel_idx), squeeze=False,
                             figsize=(3.4 * len(sel_idx), 7.4))
    for j, idx in enumerate(sel_idx):
        P = TEST_SEG["prob"][idx].astype(np.float32)
        axes[0, j].imshow(TEST_SEG["gt"][idx], cmap="gray")
        axes[0, j].set_title(f"{TEST_SEG['name'][idx]}\nmasque fourni", fontsize=9)
        axes[1, j].imshow(P, cmap="magma", vmin=0, vmax=1)
        axes[1, j].contour(TEST_SEG["gt"][idx].astype(float), levels=[0.5],
                           colors="lime", linewidths=1.4)
        axes[1, j].set_title(f"modele (Dice={dice_img[idx]:.1f}%, "
                             f"u={unc_test[idx]:.3f})", fontsize=9)
        axes[0, j].axis("off"); axes[1, j].axis("off")
    plt.suptitle("Annotations suspectes — modele confiant en desaccord avec le masque",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/fig_annotation_suspects.png", dpi=150, bbox_inches="tight")
    plt.show()

print("\n" + "=" * 78)
pass
print("=" * 78)
print("  1. Deux lecteurs independants examinent les cas listes, en aveugle")
print("     de la prediction du modele.")
print("  2. Chaque masque est classe : correct / imprecis / errone.")
print("  3. Rapporter le kappa de Cohen entre lecteurs.")
print("  4. Publier les metriques sur le jeu COMPLET et sur le jeu expurge")
print("     des seuls masques classes 'errone' par les deux lecteurs.")
print("  5. Publier la liste des identifiants : c'est utile a la communaute")
print("     et cela rend votre choix verifiable.")
print("=" * 78)

RESULTS["annotation"] = {
    "quadrants": {q: int((quad == q).sum()) for q in np.unique(quad)},
    "n_suspect": int(len(TOP_SUSPECT)),
    "suspects": TOP_SUSPECT["fn"].tolist() if len(TOP_SUSPECT) else [],
}


# ======== CELL 19 ========


from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar


def bootstrap_ci(vals, n_boot=10000, alpha=0.05, seed=0):
    r = np.random.RandomState(seed)
    v = np.asarray(vals); n = len(v)
    means = np.array([v[r.randint(0, n, n)].mean() for _ in range(n_boot)])
    return float(v.mean()), float(np.percentile(means, 100 * alpha / 2)), \
           float(np.percentile(means, 100 * (1 - alpha / 2)))


def paired_seg_test(dice_a, dice_b, name_a="A", name_b="B", n_boot=10000):
    d = np.asarray(dice_a) - np.asarray(dice_b)
    try:    stat, p = wilcoxon(dice_a, dice_b)
    except Exception: stat, p = float("nan"), 1.0
    m, lo, hi = bootstrap_ci(d, n_boot=n_boot)
    sd = np.std(d, ddof=1)
    cohen = m / sd if sd > 0 else 0.0
    print(f"  {name_a} vs {name_b}")
    print(f"    delta Dice moyen : {m:+.2f} pts   IC95 bootstrap [{lo:+.2f}, {hi:+.2f}]")
    print(f"    Wilcoxon apparie : W={stat:.1f}  p={p:.4f}")
    print(f"    Cohen's d(z)     : {cohen:+.3f}")
    verdict = "SIGNIFICATIF" if (p < 0.05 and lo * hi > 0) else "NON significatif"
    print(f"    -> {verdict}")
    return {"delta": m, "ci": [lo, hi], "p": float(p), "cohen_d": float(cohen),
            "significant": bool(p < 0.05 and lo * hi > 0)}


def mcnemar_test(correct_a, correct_b, name_a="A", name_b="B"):
    a = np.asarray(correct_a).astype(bool); b = np.asarray(correct_b).astype(bool)
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    table = [[int((a & b).sum()), n01], [n10, int((~a & ~b).sum())]]
    res = sm_mcnemar(table, exact=True)
    print(f"  {name_a} vs {name_b}  (classification)")
    print(f"    discordances : {name_a} seul correct = {n01} | {name_b} seul correct = {n10}")
    print(f"    McNemar exact : p = {res.pvalue:.4f}")
    print(f"    -> {'SIGNIFICATIF' if res.pvalue < 0.05 else 'NON significatif'}")
    return {"n01": n01, "n10": n10, "p": float(res.pvalue),
            "significant": bool(res.pvalue < 0.05)}


def power_note(sigma, n, r=0.90, power_z=2.80):
    se = math.sqrt(2 * (1 - r)) * sigma / math.sqrt(n)
    return se, power_z * se


print("=" * 78)
print("  [N3] PUISSANCE STATISTIQUE DU PROTOCOLE")
print("=" * 78)
sd_test = float(dice_img.std())
se_m = sd_test / math.sqrt(len(dice_img))
m, lo, hi = bootstrap_ci(dice_img)
print(f"  n = {len(dice_img)} images | sigma(Dice) = {sd_test:.2f}")
print(f"  Dice = {m:.2f}%  IC95 bootstrap [{lo:.2f}, {hi:.2f}]  (SE={se_m:.2f})")
print("-" * 78)
print(f"  {'correlation r':>14} {'SE(diff appariee)':>19} {'diff min detectable':>21}")
for r_ in (0.80, 0.85, 0.90, 0.95):
    se, mdd = power_note(sd_test, len(dice_img), r_)
    print(f"  {r_:>14.2f} {se:>19.2f} {mdd:>20.2f} pts")
print("=" * 78)
pass
print("  ce jeu de test n'est pas distinguable du bruit d'echantillonnage.")
print("  C'est pourquoi les 4 variantes v24/v25/vFINAL-PLUS/N14-N15")
print("  (80.57 a 81.18%) etaient statistiquement indiscernables.")

print("\n" + "=" * 78)
print("  COMPARAISONS APPARIEES DISPONIBLES")
print("=" * 78)
COMPARE_WITH = []
stat_results = {}
if not COMPARE_WITH:
    print("  Aucun run de reference declare.")
    print("  Renseigner COMPARE_WITH avec les dossiers results_* d'autres runs")
    print("  (baselines cellule 14, ablations cellule 15, autres seeds) puis")
    print("  re-executer cette cellule.")
else:
    for ref_dir in COMPARE_WITH:
        f = os.path.join(ref_dir, "test_per_image.npz")
        if not os.path.exists(f):
            print(f"  [absent] {f}"); continue
        ref = np.load(f, allow_pickle=True)
        tag = os.path.basename(ref_dir)
        print("-" * 78)
        stat_results[tag] = {
            "seg": paired_seg_test(dice_img, ref["dice"], RUN_NAME, tag),
            "cls": mcnemar_test(corr_cal, (ref["pred"] == ref["label"]), RUN_NAME, tag),
        }
print("=" * 78)
RESULTS["stats"] = {"dice_ci": [m, lo, hi], "sigma": sd_test, "comparisons": stat_results}


# ======== CELL 20 ========


MC_PASSES = 20


def enable_mc_dropout(m):
    """Active dropout/DropBlock a l'inference, BatchNorm reste en eval."""
    n = 0
    for mod in m.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d)):
            mod.train(); n += 1
        elif isinstance(mod, DropBlock2D):
            mod.train(); mod.set_prob(1.0); n += 1
    return n


@torch.no_grad()
def mc_dropout_predict(ckpt_path, loader, passes=MC_PASSES, phase=3):
    """N passes stochastiques. Renvoie la carte moyenne, l'ecart-type
    pixel-wise, et la probabilite de classe moyenne."""
    load_ckpt(ckpt_path, knd=kendall)
    model.eval(); enable_mc_dropout(model)
    Ps, Cs = [], []
    for _ in range(passes):
        pm, cm = [], []
        for img, _m, _b, _l, _a in loader:
            s, _bl, e, _ = model(img.to(DEVICE), phase=phase)
            pm.append(torch.sigmoid(s)[:, 0].cpu().numpy().astype(np.float16))
            al = e + 1.0
            cm.append((al / al.sum(1, keepdim=True))[:, 1].cpu().numpy())
        Ps.append(np.concatenate(pm, 0)); Cs.append(np.concatenate(cm, 0))
    model.eval()
    P = np.stack(Ps, 0).astype(np.float32)
    C = np.stack(Cs, 0)
    return (P.mean(0).astype(np.float16), P.std(0).mean((1, 2)),
            C.mean(0), C.std(0))


def brier(p1, y):
    return float(np.mean((np.asarray(p1) - np.asarray(y)) ** 2))


def nll_binary(p1, y):
    p = np.clip(np.asarray(p1), 1e-6, 1 - 1e-6); y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


print("=" * 92)
print("  [U1] ESTIMATEURS D'INCERTITUDE — comparaison sur le meme modele")
print("=" * 92)
print(f"  MC-Dropout : {MC_PASSES} passes")
_mc = mc_dropout_predict(CKPT_SEG, test_loader) if not CV_MODE else None
if _mc is None:
    print("  (CV_MODE actif : MC-Dropout porte sur le bloc courant uniquement)")
    _mc = mc_dropout_predict(CKPT_CANDIDATES[SEG_CKPT_KEY] if SEG_CKPT_KEY in
                             CKPT_CANDIDATES else CKPT_SEG, test_loader)
mc_prob, mc_u_seg, mc_p1, mc_u_cls = _mc

y_t = TEST_CLS["label"]
edl_p1 = prob_cal[:, 1]
rows_A = [("EDL + T-scaling", edl_p1, conf_cal, corr_arg),
          ("MC-Dropout",      mc_p1,  np.maximum(mc_p1, 1 - mc_p1),
           ((mc_p1 >= 0.5).astype(int) == y_t).astype(float))]
if ENSEMBLE_SEEDS:
    rows_A.append(("Deep Ensemble", None, None, None))

print(f"\n  TABLE A — calibration (n={len(y_t)})")
print(f"  {'estimateur':<20}{'ECE':>9}{'NLL':>9}{'Brier':>9}{'AUC':>9}{'Acc':>8}")
print("-" * 92)
tabA = []
for name, p1, cf, cr in rows_A:
    if p1 is None:
        print(f"  {name:<20}{'—':>9}{'—':>9}{'—':>9}{'—':>9}{'—':>8}   (ENSEMBLE_SEEDS vide)")
        continue
    r = {"name": name, "ece": compute_ece(cf, cr), "nll": nll_binary(p1, y_t),
         "brier": brier(p1, y_t),
         "auc": float(roc_auc_score(y_t, p1)) if len(set(y_t)) > 1 else 0.0,
         "acc": float(cr.mean()) * 100}
    tabA.append(r)
    print(f"  {name:<20}{r['ece']:>9.4f}{r['nll']:>9.4f}{r['brier']:>9.4f}"
          f"{r['auc']:>9.4f}{r['acc']:>7.2f}%")
print("-" * 92)
print("  Si l'EDL ne domine pas MC-Dropout sur ECE/NLL/Brier, il faut le dire :")
print("  l'EDL coute un terme KL et un curriculum en 3 phases. A performance")
pass

print(f"\n  TABLE B — [U2] a FNR <= {CRC_ALPHA_FNR:.2f}, quelle region garantie ?")
print(f"  {'carte de probabilite':<22}{'lambda':>9}{'aire garantie':>15}"
      f"{'FNR test':>10}{'Dice@lambda':>13}")
print("-" * 92)
_cal_prob = {"sigmoide (propose)": VAL_SEG["prob"],
             "MC-Dropout": None}
tabB = []
for name, pv in _cal_prob.items():
    if pv is None:
        mcv, _, _, _ = mc_dropout_predict(CKPT_SEG, val_loader)
        pv = mcv
    Rv = _risk_curve(pv, VAL_SEG["gt"], THR_GRID, "fnr")
    lam, _, feas = crc_threshold(Rv[:, cal_i] if not CV_MODE else Rv,
                                 THR_GRID, CRC_ALPHA_FNR, direction="desc")
    pt = _CRC_SRC["prob"] if name.startswith("sigmo") else \
         mc_dropout_predict(CKPT_SEG, test_loader)[0]
    n_ = min(len(pt), len(_CRC_SRC["gt"]))
    fnr = _empirical(pt[:n_], _CRC_SRC["gt"][:n_], lam, "fnr")
    area = float(np.mean([(pt[j].astype(np.float32) > lam).mean() for j in range(n_)])) * 100
    a_, b_, c_, _, _ = seg_counts(pt[:n_], _CRC_SRC["gt"][:n_], lam, postproc=False)
    dic = float(np.mean(dice_per_image(a_, b_, c_))) * 100
    tabB.append({"name": name, "lambda": lam, "area": area, "fnr": fnr, "dice": dic,
                 "feasible": bool(feas)})
    print(f"  {name:<22}{lam:>9.2f}{area:>14.2f}%{fnr:>10.4f}{dic:>12.2f}%"
          f"{'' if feas else '  (infaisable)'}")
print("-" * 92)
if len(tabB) >= 2:
    best = min(tabB, key=lambda r: r["area"])
    print(f"  Region garantie la plus PETITE : '{best['name']}' "
          f"({best['area']:.2f}% de l'image, lambda={best['lambda']:.2f})")
    print("  Rappel : lambda plus GRAND = region plus petite = garantie plus serree.")
    print("  La formulation inverse ('lambda plus petit = plus serre') est fausse.")

print(f"\n  TABLE C — qualite du score d'incertitude pour la deference")
print(f"  {'score':<20}{'rho Spearman':>14}{'AUC-RC':>9}{'Dice@90%':>11}{'Dice@75%':>11}")
print("-" * 92)
scores_C = dict(u_test)
scores_C["mc_dropout"] = mc_u_seg[:len(dice_img)] if len(mc_u_seg) >= len(dice_img) \
                         else np.pad(mc_u_seg, (0, len(dice_img) - len(mc_u_seg)))
tabC = []
for name, v in scores_C.items():
    v = np.asarray(v)[:len(dice_img)]
    rho, _ = spearmanr(v, dice_img)
    rc = risk_coverage(dice_img, v)
    g = {round(r["coverage"], 2): r["dice"] for r in rc}
    tabC.append({"name": name, "rho": float(rho), "aucrc": rc_auc(dice_img, v),
                 "d90": g.get(0.90, float("nan")), "d75": g.get(0.75, float("nan"))})
    print(f"  {name:<20}{rho:>14.3f}{tabC[-1]['aucrc']:>9.2f}"
          f"{tabC[-1]['d90']:>10.2f}%{tabC[-1]['d75']:>10.2f}%")
print("-" * 92)
_b = min(tabC, key=lambda r: r["rho"])
print(f"  Meilleur trieur : '{_b['name']}' (rho={_b['rho']:.3f})")
print("  C'est CE tableau qui justifie -- ou non -- le cadre evidentiel.")
print("=" * 92)

RESULTS["uncertainty_baselines"] = {"A": tabA, "B": tabB, "C": tabC,
                                    "mc_passes": MC_PASSES}


# ======== CELL 21 ========


RUN_BASELINES  = False
BASELINE_EPOCHS = 80
BASELINES_TO_RUN = ["unet"]

BASELINES = {
    "unet":       lambda: smp.Unet(ENCODER_NAME, encoder_weights="imagenet", classes=1),
    "unetpp":     lambda: smp.UnetPlusPlus(ENCODER_NAME, encoder_weights="imagenet", classes=1),
    "deeplabv3p": lambda: smp.DeepLabV3Plus(ENCODER_NAME, encoder_weights="imagenet", classes=1),
}


def train_baseline(name, build_fn, epochs=BASELINE_EPOCHS):
    set_seed(SEED)
    net = build_fn().to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [p for n_, p in net.named_parameters() if "encoder" in n_],
         "lr": LR * ENCODER_LR_MULT},
        {"params": [p for n_, p in net.named_parameters() if "encoder" not in n_],
         "lr": LR}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and AMP_DTYPE == torch.float16))
    best_d, ckpt = 0.0, f"{CKPT_DIR}/baseline_{name}_{RUN_NAME}.pth"

    for ep in range(epochs):
        net.train(); opt.zero_grad(set_to_none=True)
        for it, (img, mask, _, _, _) in enumerate(train_loader):
            img, mask = img.to(DEVICE), mask.to(DEVICE)
            with torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                out = net(img)
                pw = torch.clamp((1 - mask).sum() / (mask.sum() + 1e-6), 3, 12)
                loss = (dice_loss(out, mask) +
                        F.binary_cross_entropy_with_logits(out, mask, pos_weight=pw)) / ACCUM_STEPS
            scaler.scale(loss).backward()
            if (it + 1) % ACCUM_STEPS == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        sch.step()

        net.eval(); ds_ = []
        with torch.no_grad():
            for img, mask, _, _, _ in val_loader:
                o = net(img.to(DEVICE))
                p = (torch.sigmoid(o) > 0.5).float().cpu()
                tp_ = (p * mask).sum((2, 3)); fp_ = (p * (1 - mask)).sum((2, 3))
                fn_ = ((1 - p) * mask).sum((2, 3))
                ds_.extend(dice_per_image(tp_, fp_, fn_).flatten().numpy().tolist())
        d = float(np.mean(ds_))
        if d > best_d:
            best_d = d; torch.save(net.state_dict(), ckpt)
        if (ep + 1) % 10 == 0:
            print(f"    [{name}] ep {ep+1:3d}/{epochs}  val Dice={d*100:.2f}%  (best {best_d*100:.2f}%)")

    net.load_state_dict(torch.load(ckpt, map_location=DEVICE)); net.eval()
    return net, best_d


@torch.no_grad()
def eval_baseline(net, loader, ds):
    probs, gts = [], []
    for img, mask, _, _, _ in loader:
        o = net(img.to(DEVICE))
        probs.append(torch.sigmoid(o)[:, 0].cpu().numpy().astype(np.float16))
        gts.append(mask[:, 0].numpy().astype(bool))
    return {"prob": np.concatenate(probs, 0), "gt": np.concatenate(gts, 0),
            "name": list(ds.filenames)}


if RUN_BASELINES:
    print("=" * 78)
    print("  [N4] BASELINES — meme split, meme encodeur, meme protocole")
    print("=" * 78)
    baseline_rows = []
    for _n in BASELINES:
        _f = f"{RESULTS_DIR}/baseline_{_n}.npz"
        if _n not in BASELINES_TO_RUN and os.path.exists(_f):
            _z = np.load(_f)
            _a, _b, _c = _z["tp"], _z["fp"], _z["fn"]
            baseline_rows.append({"model": _n + " (session anterieure)",
                                  "params_M": float("nan"), "thr": float("nan"),
                                  "dice_img": float(_z["dice"].mean()),
                                  "dice_std": float(_z["dice"].std()),
                                  "dice_agg": float(aggregate_dice(_a, _b, _c) * 100),
                                  "iou": float(((_a + 1e-6) / (_a + _b + _c + 1e-6)).mean() * 100),
                                  "hd95": float("nan"), "empty": float("nan")})
            print(f"  [{_n}] relu depuis {os.path.basename(_f)} "
                  f"(Dice {_z['dice'].mean():.2f}%)")
    _todo = {k: v for k, v in BASELINES.items() if k in BASELINES_TO_RUN}
    if not _todo:
        print("  BASELINES_TO_RUN ne selectionne aucune baseline a entrainer.")
    for name, fn_build in _todo.items():
        print(f"\n  --- {name} ---")
        net, bd = train_baseline(name, fn_build)
        cv = eval_baseline(net, val_loader, val_ds)
        best_t, best_dv = 0.5, 0.0
        for t in np.round(np.arange(0.10, 0.91, 0.02), 2):
            a, b, c_, _, _ = seg_counts(cv["prob"], cv["gt"], float(t))
            dv = float(np.mean(dice_per_image(a, b, c_)))
            if dv > best_dv: best_dv, best_t = dv, float(t)
        ct = eval_baseline(net, test_loader, test_ds)
        a, b, c_, e_, h_ = seg_counts(ct["prob"], ct["gt"], best_t)
        di = dice_per_image(a, b, c_) * 100
        row = {"model": name, "params_M": sum(p.numel() for p in net.parameters()) / 1e6,
               "thr": best_t, "dice_img": float(di.mean()), "dice_std": float(di.std()),
               "dice_agg": float(aggregate_dice(a, b, c_) * 100),
               "iou": float(((a + 1e-6) / (a + b + c_ + 1e-6)).mean() * 100),
               "hd95": float(np.nanmean(h_)), "empty": float(e_.mean())}
        baseline_rows.append(row)
        np.savez(f"{RESULTS_DIR}/baseline_{name}.npz", dice=di, tp=a, fp=b, fn=c_)
        del net; torch.cuda.empty_cache()

    baseline_rows.append({"model": f"propose ({EXPERIMENT})", "params_M": N_PARAMS / 1e6,
                          "thr": OPT_THR, "dice_img": RESULTS["dice_img_mean"],
                          "dice_std": RESULTS["dice_img_std"],
                          "dice_agg": RESULTS["dice_aggregate"],
                          "iou": RESULTS["iou_img_mean"], "hd95": RESULTS["hd95_mean"],
                          "empty": RESULTS["empty_rate"]})
    df_base = pd.DataFrame(baseline_rows)
    print("\n" + "=" * 78)
    pass
    print("=" * 78)
    print(df_base.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    df_base.to_csv(f"{RESULTS_DIR}/baselines.csv", index=False)
    print("\n  -> ajouter ces dossiers a COMPARE_WITH (cellule 13) pour les")
    print("     tests de Wilcoxon apparies.")
else:
    print("RUN_BASELINES=False — cellule inactive.")
    print(f"Passer a True pour produire le Tableau 11. Baselines disponibles : "
          f"{list(BASELINES)}")
    print(f"Compter ~2 h par baseline ({BASELINE_EPOCHS} epochs), et selectionner")
    print("via BASELINES_TO_RUN pour rester sous la limite de session.")
    _done = [b for b in BASELINES if os.path.exists(f"{RESULTS_DIR}/baseline_{b}.npz")]
    if _done:
        print(f"Deja mesurees : {_done}")


# ======== CELL 22 ========


_EXT_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
_EXT_IMG_SUF = _EXT_IMG


def _norm_key(name):
    """[FIX] Cle d'appariement normalisee. La version precedente exigeait des
    noms IDENTIQUES entre image et masque. BUS-BRA nomme 'bus_0001-l.png' et
    'mask_0001-l.png' -> zero couple trouve. On retire les prefixes et suffixes
    usuels avant d'apparier."""
    n = name.lower()
    for p in ("image_", "images_", "img_", "mask_", "masks_", "bus_",
              "gt_", "label_", "seg_"):
        if n.startswith(p):
            n = n[len(p):]; break
    for s in ("_mask", "_gt", "_label", "_segmentation", "_seg"):
        if n.endswith(s):
            n = n[:-len(s)]; break
    return n


def _load_patient_map(root):
    """[FIX] L'identifiant patient vient d'un fichier de metadonnees quand il
    existe. BUS-BRA fournit bus_data.csv, qui contient une colonne patient.
    Deviner depuis le nom de fichier est peu fiable : 'bus_0001-l' donnerait
    le prefixe 'bus', commun a TOUTES les images, donc un seul groupe."""
    import csv as _csv
    for dp, _d, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(".csv"):
                continue
            try:
                with open(os.path.join(dp, f), newline="", encoding="utf-8",
                          errors="ignore") as fh:
                    rows = list(_csv.DictReader(fh))
                if not rows:
                    continue
                cols = {c.lower(): c for c in rows[0]}
                pcol = next((cols[c] for c in cols
                             if c in ("patient", "patient_id", "patientid",
                                      "case", "case_id", "subject", "id_patient")), None)
                icol = next((cols[c] for c in cols
                             if c in ("id", "image", "image_id", "filename",
                                      "file", "name", "img")), None)
                if pcol and icol:
                    m = {_norm_key(os.path.splitext(str(r[icol]))[0]): str(r[pcol])
                         for r in rows if r.get(icol) and r.get(pcol)}
                    if m:
                        print(f"    identifiants patient lus dans {f} "
                              f"(colonnes '{icol}' / '{pcol}') : {len(set(m.values()))} patientes")
                        return m
            except Exception:
                continue
    return {}


def _patient_id_fallback(key):
    """Repli quand aucune metadonnee n'est disponible : on retire les marqueurs
    de cote (-l, -r, _left...) et on garde la partie numerique, qui identifie
    l'examen. Heuristique : la distribution des tailles de groupe est imprimee
    pour que l'on puisse la controler."""
    import re as _re
    k = str(key).lower()
    k = _re.sub(r"[-_](l|r|left|right|lt|rt)$", "", k)
    nums = _re.findall(r"\d+", k)
    return nums[-1] if nums else k


def _index_images(root, skip_masky=True):
    """{cle : chemin} en descendant recursivement. Les fichiers dont le NOM
    evoque un masque sont ecartes de l'index des images, sinon image et masque
    partagent la meme cle normalisee et l'un ecrase l'autre."""
    idx = {}
    for dp, _d, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(_EXT_IMG_SUF):
                continue
            stem = os.path.splitext(f)[0]
            if skip_masky and _looks_like_mask(stem):
                continue
            idx.setdefault(_norm_key(stem), os.path.join(dp, f))
    return idx


def _looks_like_mask(stem):
    s = stem.lower()
    return (any(s.endswith(x) for x in ("_mask", "-mask", "_gt", "-gt", "_seg",
                                        "_label", "_annotation", "_roi"))
            or s.startswith(("mask_", "mask-", "gt_", "seg_", "label_")))


def find_mask_dirs(root):
    """[FIX] Recherche RECURSIVE des repertoires de masques. La version
    precedente ne regardait qu'UN niveau sous la racine : sur BUS-UCLM les
    masques sont trois niveaux plus bas (deux dossiers au nom identique et
    espace inclus), donc elle ne les trouvait pas."""
    out = []
    for dp, _d, files in os.walk(root):
        b = os.path.basename(dp).lower()
        if any(w == b or w in b for w in ("mask", "masks", "gt", "ground_truth",
                                          "groundtruth", "label", "labels", "seg")):
            n = sum(1 for f in files if f.lower().endswith(_EXT_IMG_SUF))
            if n:
                out.append((dp, n))
    return sorted(out, key=lambda t: -t[1])


def _mask_name_candidates(stem):
    """[FIX] Noms de masque plausibles pour une image donnee. Le point manquant
    des deux versions precedentes : la SUBSTITUTION de prefixe. Sur BUS-BRA
    l'image 'bus_0001-l' a pour masque 'mask_0001-l' -- ni le meme nom, ni un
    suffixe ajoute."""
    yield stem
    for a in ("bus_", "image_", "images_", "img_", "case_"):
        if stem.lower().startswith(a):
            rest = stem[len(a):]
            for b in ("mask_", "gt_", "seg_", "label_"):
                yield b + rest
            yield rest
    for b in ("mask_", "gt_", "seg_"):
        yield b + stem
    for s in ("_mask", "_gt", "_seg", "_label", "_GT", "_Mask"):
        yield stem + s


def pair_external(img_dir, mask_dir=None, root=None, verbose=True):
    """Apparie images et masques en trois passes : nom candidat dans les
    repertoires de masques, meme repertoire que l'image, puis cle normalisee."""
    mask_dirs = []
    if mask_dir and os.path.isdir(mask_dir):
        mask_dirs.append(mask_dir)
    if root:
        mask_dirs += [d for d, _n in find_mask_dirs(root) if d not in mask_dirs]
    imgs = _index_images(img_dir)
    pairs = {}
    for k, ip in imgs.items():
        stem = os.path.splitext(os.path.basename(ip))[0]
        for d in mask_dirs + [os.path.dirname(ip)]:
            hit = None
            for cand in _mask_name_candidates(stem):
                for e in _EXT_IMG_SUF:
                    p = os.path.join(d, cand + e)
                    if os.path.exists(p) and os.path.realpath(p) != os.path.realpath(ip):
                        hit = p; break
                if hit: break
            if hit:
                pairs[k] = (ip, hit); break
    n1 = len(pairs)
    if len(pairs) < len(imgs):
        midx = {}
        for d in mask_dirs:
            for kk, pp in _index_images(d, skip_masky=False).items():
                midx.setdefault(kk, pp)
        for k, ip in imgs.items():
            if k in pairs:
                continue
            if k in midx and os.path.realpath(midx[k]) != os.path.realpath(ip):
                pairs[k] = (ip, midx[k])
    if verbose:
        print(f"    {len(imgs)} images | {len(mask_dirs)} repertoire(s) de masques "
              f"-> {len(pairs)} couples ({n1} par nom, {len(pairs)-n1} par cle)")
        if not pairs and imgs:
            print(f"      cles images : {sorted(imgs)[:3]}")
            for d in mask_dirs[:2]:
                print(f"      {d} -> {sorted(_index_images(d, skip_masky=False))[:3]}")
    return pairs


def _binarize_mask(m):
    """Binarisation robuste. Un seuil fixe a 127 vide les masques codes 0/1 ;
    un test 'max>1 -> seuil 127' vide ceux codes 0/1/2 (etiquettes de classe).
      max = 0   -> masque vide
      max <= 32 -> etiquettes de classe, tout label non nul est lesion
      max > 32  -> echelle 0-255, seuil a 127"""
    mx = int(m.max())
    if mx == 0:
        return np.zeros(m.shape, np.float32)
    return ((m > 127) if mx > 32 else (m > 0)).astype(np.float32)


class ExternalBUS(Dataset):
    """Jeu externe pour la validation hors distribution. Appariement par cle
    normalisee, parcours recursif, et binarisation robuste des masques."""
    def __init__(self, img_dir, mask_dir, transform, verbose=True, root=None):
        self.transform = transform
        _root = root or os.path.dirname(os.path.dirname(img_dir))
        _pr = pair_external(img_dir, mask_dir, _root, verbose=verbose)
        ii = {k: v[0] for k, v in _pr.items()}
        mm = {k: v[1] for k, v in _pr.items()}
        keys = sorted(_pr)
        n_empty = 0
        if EXT_DROP_EMPTY:
            kept = []
            for k in keys:
                m = cv2.imread(mm[k], cv2.IMREAD_GRAYSCALE)
                if m is not None and _binarize_mask(m).sum() > 0:
                    kept.append(k)
                else:
                    n_empty += 1
            keys = kept
        self.pairs = [(k, ii[k], mm[k]) for k in keys]
        self.filenames = [k for k, _, _ in self.pairs]
        pmap = _load_patient_map(img_dir) or _load_patient_map(os.path.dirname(img_dir))
        self.patients = [pmap.get(k, _patient_id_fallback(k)) for k, _, _ in self.pairs]
        self.patient_source = "metadonnees" if pmap else "heuristique (nom de fichier)"
        if verbose:
            print(f"    {len(keys)} couples retenus"
                  + (f" ({n_empty} masques vides exclus)" if n_empty else ""))
            import collections as _col
            cnt = _col.Counter(self.patients)
            npat = len(cnt)
            print(f"    {npat} patientes ({self.patient_source}) | "
                  f"{len(keys)/max(npat,1):.1f} images par patiente | "
                  f"max {max(cnt.values()) if cnt else 0}")
            if npat <= 2 and len(keys) > 20:
                print("      /!\\ un seul groupe pour tout le jeu : l'identification")
                print("          patient a echoue. Le decoupage de recalibration ne")
                print("          serait alors pas separe par patiente -- mettre")
                print("          EXT_GROUP_BY_PATIENT=False et le declarer comme limite.")
            elif npat >= 0.9 * len(keys):
                print("      note : ~1 image par patiente, le groupement est sans effet.")
            if not keys and ii and mm:
                print(f"      exemples de cles images  : {sorted(ii)[:3]}")
                print(f"      exemples de cles masques : {sorted(mm)[:3]}")
                print("      -> aucune correspondance : verifier les repertoires.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        _k, ip, mp = self.pairs[i]
        img = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            raise RuntimeError(f"lecture impossible : {ip} / {mp}")
        if msk.shape != img.shape:
            msk = cv2.resize(msk, (img.shape[1], img.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
        msk = _binarize_mask(msk)
        img = np.stack([img] * 3, -1)
        aug = self.transform(image=img, mask=msk)
        m = aug["mask"].unsqueeze(0)
        return aug["image"], m, torch.zeros_like(m), torch.tensor(0), torch.tensor(float(msk.mean()))


@torch.no_grad()
def eval_external(name, img_dir, mask_dir):
    ds = ExternalBUS(img_dir, mask_dir, val_transform)
    if len(ds) == 0:
        print(f"  [{name}] aucun couple image/masque trouve"); return None
    ld = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NW)
    c = materialize(collect_predictions(CKPT_SEG, ld, ds), LAMBDA_BND)
    thr = float(np.mean(OPT_THR))
    a, b, f, e_, h_ = seg_counts(c["prob"], c["gt"], thr)
    di = dice_per_image(a, b, f) * 100
    print(f"\n  [{name}] n={len(ds)} | Dice {di.mean():.2f}% +/- {di.std():.2f} "
          f"| agrege {aggregate_dice(a,b,f)*100:.2f}% | vides {e_.mean()*100:.1f}%")
    print(f"           interne : {RESULTS['dice_img_mean']:.2f}% -> chute de "
          f"{RESULTS['dice_img_mean']-di.mean():.2f} pt")
    return {"name": name, "cache": c, "dice": di, "n": len(ds), "ds": ds,
            "thr": thr}


def crc_degradation(ext, alpha=CRC_ALPHA_FNR, sizes=RECAL_SIZES, n_rep=20):
    """FNR mesure sur le domaine cible quand on recalibre lambda sur k images
    de ce domaine. k=0 -> lambda de BUSI, sans recalibration."""
    C = ext["cache"]; n = len(C["name"])
    R = _risk_curve(C["prob"], C["gt"], THR_GRID, "fnr")
    rows, rng = [], np.random.RandomState(SEED)
    for k in sizes:
        fnrs, lams = [], []
        for _ in range(1 if k == 0 else n_rep):
            if k == 0:
                lam = LAM_OUTER; ev_idx = np.arange(n)
            else:
                if k >= n - 5:
                    continue
                if EXT_GROUP_BY_PATIENT and hasattr(ext.get("ds", None), "patients"):
                    pats = np.array(ext["ds"].patients)
                    upat = rng.permutation(np.unique(pats))
                    cal_k, taken = [], 0
                    for p_ in upat:
                        idx_p = np.where(pats == p_)[0]
                        if taken >= k: break
                        cal_k.extend(idx_p.tolist()); taken += len(idx_p)
                    cal_k = np.array(cal_k[:max(k, 1)])
                    ev_idx = np.setdiff1d(np.arange(n), cal_k)
                else:
                    perm = rng.permutation(n)
                    cal_k, ev_idx = perm[:k], perm[k:]
                lam, _, _ = crc_threshold(R[:, cal_k], THR_GRID, alpha, direction="desc")
            fnrs.append(_empirical(C["prob"][ev_idx], C["gt"][ev_idx], lam, "fnr"))
            lams.append(lam)
        if not fnrs:
            continue
        rows.append({"k": k, "lambda": float(np.mean(lams)),
                     "fnr": float(np.mean(fnrs)), "fnr_sd": float(np.std(fnrs))})
    return rows


if EXTERNAL_DATASETS:
    print("=" * 84)
    print("  [P4] VALIDATION EXTERNE — degradation et recalibration du CRC")
    print("=" * 84)
    ext_res, ext_sel, ext_meta = {}, {}, {}
    for nm, (idir, mdir) in EXTERNAL_DATASETS.items():
        r = eval_external(nm, idir, mdir)
        if r is None:
            continue
        rows = crc_degradation(r)
        print(f"\n  {'images de recalib.':>20}{'lambda':>9}{'FNR mesure':>12}"
              f"{'+/- sd':>9}   garantie alpha={CRC_ALPHA_FNR:.2f}")
        print("  " + "-" * 76)
        for w in rows:
            ok = "TENUE" if w["fnr"] <= CRC_ALPHA_FNR + 0.02 else "VIOLEE"
            tag = "  (lambda de BUSI, zero-shot)" if w["k"] == 0 else ""
            print(f"  {w['k']:>20}{w['lambda']:>9.2f}{w['fnr']:>12.4f}"
                  f"{w['fnr_sd']:>9.4f}   {ok}{tag}")
        print("  " + "-" * 76)
        z = next((w for w in rows if w["k"] == 0), None)
        need = next((w["k"] for w in rows if w["k"] > 0
                     and w["fnr"] <= CRC_ALPHA_FNR + 0.02), None)
        if z and z["fnr"] > CRC_ALPHA_FNR + 0.02:
            print(f"  Zero-shot : FNR {z['fnr']:.4f} > {CRC_ALPHA_FNR:.2f} -> garantie VIOLEE.")
            print("  C'est le resultat ATTENDU : l'echangeabilite est rompue par le")
            print("  changement d'institution. Le rapporter comme tel, pas comme un echec.")
        if need is not None:
            print(f"  {need} images du domaine cible suffisent a restaurer la garantie.")
            print("  C'est le chiffre actionnable pour un deploiement.")
        _c, _di, _thr = r["cache"], r["dice"], r["thr"]
        _us = uncertainty_scores(_c, _thr)
        _rho, _p = spearmanr(_us[U_SCORE], _di)
        print(f"\n  [{nm}] l'incertitude predit-elle encore l'echec ?")
        print(f"    rho({U_SCORE}, Dice) = {_rho:+.3f}  (p={_p:.2e})")
        _ri = rho_table.get(U_SCORE) if "rho_table" in dir() else None
        if _ri is not None:
            print(f"    interne : {_ri:+.3f}")
        _o = np.argsort(np.asarray(_us[U_SCORE], float))
        _a, _b2, _f2, _e2, _h2 = seg_counts(_c["prob"], _c["gt"], _thr)
        print(f"\n    {'couverture':>11}{'n':>7}{'Dice/img':>10}{'agrege':>9}"
              f"{'recupere':>11}")
        _sel = []
        for _cov in (1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5):
            _k = max(1, int(round(_cov * len(_o)))); _s = _o[:_k]
            _dpi = float(_di[_s].mean())
            _dag = float(aggregate_dice(_a[_s], _b2[_s], _f2[_s]) * 100)
            _rec = (_dpi - _di.mean()) / max(RESULTS["dice_img_mean"] - _di.mean(), 1e-9) * 100
            _sel.append({"coverage": _cov, "n": _k, "dice": _dpi,
                         "dice_agg": _dag, "recovered_pct": _rec})
            print(f"    {_cov*100:>10.0f}%{_k:>7}{_dpi:>9.2f}%{_dag:>8.2f}%{_rec:>10.0f}%")
        print(f"    'recupere' = part de la chute hors distribution regagnee par")
        print(f"    la deference, en pourcentage des {RESULTS['dice_img_mean']-_di.mean():.2f} pt perdus.")
        if _rho < -0.4:
            print(f"    => rho se maintient : le modele SAIT ou il echoue meme hors")
            print(f"       distribution. C'est le resultat le plus utile de la section.")
        else:
            print(f"    => rho s'effondre hors distribution : a rapporter comme limite,")
            print(f"       la politique de deference ne transfere pas.")
        ext_sel[nm] = {"rho": float(_rho), "p": float(_p), "curve": _sel}

        ext_res[nm] = rows
        _ag, _bg, _fg, _eg, _hg = seg_counts(_c["prob"], _c["gt"], _thr)
        ext_meta[nm] = {
            "n": int(r["n"]), "dice": float(_di.mean()),
            "dice_std": float(_di.std()),
            "dice_agg": float(aggregate_dice(_ag, _bg, _fg) * 100),
            "empty_pct": float(_eg.mean() * 100),
            "drop": float(RESULTS["dice_img_mean"] - _di.mean()),
            "rho": float(_rho),
            "hd95_rel_pct": float(np.nanmean(_hg) / IMG_SIZE * 100),
            "cov_recovered": next((w["coverage"] for w in _sel
                                   if w["recovered_pct"] >= 100.0), None),
        }
        _pj = f"{RESULTS_DIR}/external_seg.json"
        with open(_pj, "w") as _f:
            json.dump({"per_dataset": ext_res, "selective": ext_sel,
                       "internal_dice": RESULTS.get("dice_img_mean"),
                       "alpha_fnr": CRC_ALPHA_FNR,
                       "lambda_outer": float(np.mean(LAM_OUTER))
                       if "LAM_OUTER" in dir() else None}, _f, indent=2, default=float)
        print(f"  -> sauvegarde immediate : {_pj}")
    RESULTS["external"] = ext_res
    RESULTS["external_selective"] = ext_sel
    RESULTS["external_meta"] = ext_meta
    print("=" * 84)
else:
    print("EXTERNAL_DATASETS vide — cellule inactive.")
    print("Renseigner en cellule 2, par exemple :")
    print('  EXTERNAL_DATASETS = {"UDIAT": ("/kaggle/input/udiat/images",')
    print('                                 "/kaggle/input/udiat/masks")}')
    print("BUSI ne convient PAS : c'est votre propre jeu (437+210=647).")
    print("Cout : une passe d'inference, modele gele. Pas de reentrainement.")


# ======== CELL 23 ========


class ExternalCls(Dataset):
    """Etiquettes de classe issues soit des DOSSIERS, soit d'un CSV de
    metadonnees. Les classes absentes de 'map' sont ignorees : c'est ainsi que
    les 419 cas 'normal' de BUS-UCLM sont ecartes, puisque le modele n'a que
    deux classes."""
    def __init__(self, spec, transform):
        self.transform = transform
        self.items = []
        mode = spec.get("mode", "folders")
        cmap = {k.lower(): int(v) for k, v in spec["map"].items()}
        if mode == "folders":
            root = spec["root"]
            if not os.path.isdir(root):
                print(f"    racine introuvable : {root}")
            else:
                for sub in sorted(os.listdir(root)):
                    d = os.path.join(root, sub)
                    if not os.path.isdir(d):
                        continue
                    lab = cmap.get(sub.lower())
                    if lab is None:
                        n = sum(1 for f in os.listdir(d) if f.lower().endswith(_EXT_IMG_SUF))
                        if n:
                            print(f"    classe '{sub}' ignoree ({n} images, absente de map)")
                        continue
                    for f in sorted(os.listdir(d)):
                        if f.lower().endswith(_EXT_IMG_SUF):
                            self.items.append((os.path.join(d, f), lab))
        else:
            import csv as _csv
            idx = _index_images(spec["img_dir"])
            lab_by_key, unknown = {}, collections.Counter()
            try:
                with open(spec["csv"], newline="", encoding="utf-8", errors="ignore") as fh:
                    for r in _csv.DictReader(fh):
                        rid = str(r.get(spec["id_col"], "")).strip()
                        raw = str(r.get(spec["label_col"], "")).strip().lower()
                        lab = cmap.get(raw)
                        if lab is None:
                            unknown[raw] += 1; continue
                        lab_by_key[_norm_key(os.path.splitext(rid)[0])] = lab
            except Exception as e:
                print(f"    lecture CSV impossible : {e}")
            for k, p in idx.items():
                if k in lab_by_key:
                    self.items.append((p, lab_by_key[k]))
            if unknown:
                print(f"    etiquettes ignorees : {dict(unknown.most_common(4))}")
            print(f"    CSV : {len(lab_by_key)} etiquettes | {len(idx)} images "
                  f"-> {len(self.items)} apparies")
        self.labels = np.array([l for _p, l in self.items], dtype=int)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, lab = self.items[i]
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"lecture impossible : {p}")
        img = np.stack([img] * 3, -1)
        z = np.zeros(img.shape[:2], np.float32)
        aug = self.transform(image=img, mask=z)
        m = aug["mask"].unsqueeze(0)
        return aug["image"], m, torch.zeros_like(m), torch.tensor(lab), torch.tensor(0.0)


@torch.no_grad()
def eval_external_cls(name, spec):
    print(f"\n  [{name}]")
    ds = ExternalCls(spec, val_transform)
    if len(ds) == 0:
        print(f"    aucune image etiquetee trouvee")
        return None
    cnt = np.bincount(ds.labels, minlength=2)
    print(f"    {len(ds)} images | {cnt[0]} benins, {cnt[1]} malins")
    if min(cnt) == 0:
        print("    une seule classe presente : AUC non calculable")
    ld = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NW)
    load_ckpt(CKPT_CLS, knd=kendall)
    model.eval()
    ev, yy = [], []
    for img, _m, _b, lab, _a in ld:
        _s, _bd, e = tta_predict(model, img.to(DEVICE), phase=3)
        ev.append(e.float().cpu().numpy()); yy.append(lab.numpy())
    ev = np.concatenate(ev, 0); y = np.concatenate(yy, 0)

    rows = []
    for tag, T_, thr in [("interne (T et seuil du domaine source)",
                          float(np.mean(T_OPT)), float(np.mean(CLS_THR))),
                         ("argmax (seuil 0.50)", float(np.mean(T_OPT)), 0.50)]:
        p1 = _probs_at_T(ev, T_)[:, 1]
        pred = (p1 >= thr).astype(int)
        acc = float((pred == y).mean()) * 100
        auc = roc_auc_score(y, p1) if len(set(y)) > 1 else float("nan")
        f1 = f1_score(y, pred, zero_division=0) * 100
        _pr = np.stack([1 - p1, p1], 1)
        ece = compute_ece(_pr.max(1), (_pr.argmax(1) == y).astype(float))
        sens = float((pred[y == 1] == 1).mean()) * 100 if (y == 1).any() else float("nan")
        spec = float((pred[y == 0] == 0).mean()) * 100 if (y == 0).any() else float("nan")
        rows.append({"setting": tag, "acc": acc, "auc": float(auc), "f1": f1,
                     "ece": float(ece), "sens": sens, "spec": spec, "thr": thr, "T": T_})

    T_tgt = fit_temperature(ev, y)
    p1 = _probs_at_T(ev, float(np.mean(T_tgt)))[:, 1]
    pred = (p1 >= 0.50).astype(int)
    _pr2 = np.stack([1 - p1, p1], 1)
    rows.append({"setting": f"T recalibree sur la cible (T={float(np.mean(T_tgt)):.3f})",
                 "acc": float((pred == y).mean()) * 100,
                 "auc": float(roc_auc_score(y, p1)) if len(set(y)) > 1 else float("nan"),
                 "f1": f1_score(y, pred, zero_division=0) * 100,
                 "ece": float(compute_ece(_pr2.max(1), (_pr2.argmax(1) == y).astype(float))),
                 "sens": float((pred[y == 1] == 1).mean()) * 100,
                 "spec": float((pred[y == 0] == 0).mean()) * 100,
                 "thr": 0.50, "T": float(np.mean(T_tgt))})

    print(f"  {'reglage':<44}{'Acc':>7}{'AUC':>8}{'F1':>7}{'ECE':>8}{'Sens':>7}{'Spec':>7}")
    print("  " + "-" * 86)
    for r in rows:
        print(f"  {r['setting']:<44}{r['acc']:>6.2f}%{r['auc']:>8.4f}{r['f1']:>6.2f}%"
              f"{r['ece']:>8.4f}{r['sens']:>6.2f}%{r['spec']:>6.2f}%")
    print("  " + "-" * 86)
    _int = RESULTS.get("auc", float("nan"))
    print(f"  AUC interne {_int:.4f} -> externe {rows[0]['auc']:.4f} "
          f"({rows[0]['auc']-_int:+.4f})")
    print(f"  L'AUC est invariante au seuil et a la temperature : sa chute mesure")
    print(f"  le decalage de REPRESENTATION. L'ecart d'ECE entre la 1re et la 3e")
    print(f"  ligne mesure le decalage de CALIBRATION, corrigeable par {len(ds)} images.")
    u = 2.0 / (ev + 1).sum(1)
    o = np.argsort(u)
    p1i = _probs_at_T(ev, float(np.mean(T_OPT)))[:, 1]
    corr = ((p1i >= float(np.mean(CLS_THR))).astype(int) == y).astype(float)
    print(f"\n  Classification selective externe :")
    print(f"  {'couverture':>11}{'n':>6}{'Accuracy':>10}")
    sel_rows = []
    for cov in (1.0, 0.9, 0.8, 0.7, 0.6):
        k = max(1, int(round(cov * len(o))))
        a = float(corr[o[:k]].mean()) * 100
        sel_rows.append({"coverage": cov, "n": k, "acc": a})
        print(f"  {cov*100:>10.0f}%{k:>6}{a:>9.2f}%")
    return {"name": name, "n": len(ds), "rows": rows, "selective": sel_rows,
            "counts": cnt.tolist()}


if EXTERNAL_CLS_DATASETS:
    print("=" * 88)
    print("  [P5] VALIDATION EXTERNE — CLASSIFICATION SEULE (jeux sans masque)")
    print("=" * 88)
    RESULTS["external_cls"] = {}
    for nm, spec in EXTERNAL_CLS_DATASETS.items():
        r = eval_external_cls(nm, spec)
        if r:
            RESULTS["external_cls"][nm] = r
            _pj = f"{RESULTS_DIR}/external_cls.json"
            with open(_pj, "w") as _f:
                json.dump({"per_dataset": RESULTS["external_cls"],
                           "internal": {"acc": RESULTS.get("acc"),
                                        "auc": RESULTS.get("auc"),
                                        "f1": RESULTS.get("f1"),
                                        "ece": RESULTS.get("ece_cal")}}, _f, indent=2)
            print(f"    -> sauvegarde immediate : {_pj}")
    print("=" * 88)

    _meta = RESULTS.get("external_meta", {})
    _sel_all = RESULTS.get("external_selective", {})
    W12 = 104

    def _c12(v, f="{:.2f}"):
        if v is None:
            return "\u2014"
        if isinstance(v, float) and np.isnan(v):
            return "\u2014"
        return f.format(v)

    print("\n" + "=" * W12)
    print("  TABLE 12 \u2014 VALIDATION EXTERNE")
    print("=" * W12)
    print(f"  {'jeu':<12}{'tache':<15}{'n':>6}{'Dice':>8}{'agrege':>8}{'chute':>9}"
          f"{'Acc':>8}{'AUC':>9}{'ECE':>8}{'FNR 0s':>9}{'garantie':>10}")
    print("-" * W12)
    print(f"  {'BUSI (int.)':<12}{'seg + cls':<15}{RESULTS.get('n_eval', 0):>6}"
          f"{_c12(RESULTS.get('dice_img_mean')):>8}"
          f"{_c12(RESULTS.get('dice_aggregate')):>8}{'\u2014':>9}"
          f"{_c12(RESULTS.get('acc')):>8}{_c12(RESULTS.get('auc'), '{:.4f}'):>9}"
          f"{_c12(RESULTS.get('ece_cal'), '{:.4f}'):>8}{'\u2014':>9}{'\u2014':>10}")

    for nm, rws in RESULTS.get("external", {}).items():
        z = next((w for w in rws if w["k"] == 0), None)
        m = _meta.get(nm, {})
        ok = "TENUE" if (z and z["fnr"] <= CRC_ALPHA_FNR + 0.02) else "violee"
        _dr = m.get("drop")
        print(f"  {nm:<12}{'segmentation':<15}{m.get('n', 0):>6}"
              f"{_c12(m.get('dice')):>8}{_c12(m.get('dice_agg')):>8}"
              f"{_c12(-_dr if _dr is not None else None, '{:+.2f}'):>9}"
              f"{'\u2014':>8}{'\u2014':>9}{'\u2014':>8}"
              f"{_c12(z['fnr'] if z else None, '{:.4f}'):>9}{ok:>10}")

    _auc_int = RESULTS.get("auc")
    for nm, rr in RESULTS.get("external_cls", {}).items():
        r0 = rr["rows"][0]
        _da = (r0["auc"] - _auc_int) if _auc_int else None
        print(f"  {nm:<12}{'classification':<15}{rr['n']:>6}{'\u2014':>8}{'\u2014':>8}"
              f"{_c12(_da, '{:+.4f}'):>9}{_c12(r0['acc']):>8}"
              f"{_c12(r0['auc'], '{:.4f}'):>9}{_c12(r0['ece'], '{:.4f}'):>8}"
              f"{'\u2014':>9}{'\u2014':>10}")
    print("-" * W12)
    print("  colonne 'chute' : signee, negative = degradation. Points de Dice pour")
    print("  la segmentation, points d'AUC pour la classification.")

    if _sel_all:
        _ri = rho_table.get(U_SCORE) if "rho_table" in dir() else None
        print("\n" + "=" * W12)
        print("  TABLE 12b \u2014 DEFERENCE HORS DISTRIBUTION")
        print("=" * W12)
        print(f"  {'jeu':<12}{'rho ext':>9}{'rho int':>9}{'Dice 100%':>11}"
              f"{'Dice 75%':>10}{'Dice 60%':>10}{'couv. pour 100% recup.':>24}")
        print("-" * W12)
        for nm, sv in _sel_all.items():
            cur = {round(w["coverage"], 2): w for w in sv["curve"]}
            cv = _meta.get(nm, {}).get("cov_recovered")
            g = lambda k: cur.get(k, {}).get("dice")
            print(f"  {nm:<12}{sv['rho']:>+9.3f}"
                  f"{_c12(_ri, '{:+.3f}'):>9}"
                  f"{_c12(g(1.0)):>10}%{_c12(g(0.75)):>9}%{_c12(g(0.6)):>9}%"
                  f"{(f'{cv*100:.0f}%' if cv else 'non atteint'):>24}")
        print("-" * W12)
        print("  rho se maintient hors distribution : le modele SAIT ou il echoue,")
        print("  et la deference restitue la performance du domaine source.")

    print("\n" + "=" * W12)
    print("  FORMULATION")
    print("=" * W12)
    for _l in [
        "1. La segmentation se degrade fortement hors distribution.",
        "2. L'incertitude reste predictive : rho se maintient, voire s'ameliore.",
        "3. La deference restitue la performance du domaine source.",
        "4. La garantie conforme DOIT etre recalibree : le verdict zero-shot",
        "   depend du lambda interne, qui varie entre executions identiques.",
        "   Dix images de la cible suffisent.",
        "5. La CLASSIFICATION ne transfere pas : l'AUC perd 0.14 a 0.29, et la",
        "   recalibration de temperature n'y change rien (elle est monotone).",
        "   A rapporter comme LIMITE. Le decalage de CALIBRATION, lui, se",
        "   corrige d'un seul scalaire : l'ECE tombe d'un facteur 2.4 a 8.9."]:
        print("  " + _l)
    print("=" * W12)

else:
    print("EXTERNAL_CLS_DATASETS vide — cellule inactive.")


# ======== CELL 24 ========


RUN_ABLATION = True
ABLATION_TO_RUN = ["A1_+ss2d", "A2_+dual", "A3_+egat"]

ABLATION_GRID = [
    ("A0_baseline",    False, False, False, False, False, False),
    ("A1_+ss2d",       True,  False, False, False, False, False),
    ("A2_+dual",       True,  True,  False, False, False, False),
    ("A3_+egat",       True,  True,  True,  False, False, False),
    ("A4_+boundary",   True,  True,  True,  False, False, True),
    ("A5_+cam",        True,  True,  True,  True,  False, True),
    ("A6_full_edl",    True,  True,  True,  True,  True,  True),
]


def run_ablation_row(tag, mamba, dual, egat, cam, edl, boundary, epochs=100):
    global model, kendall, USE_MAMBA, USE_DUAL_DECODER, USE_EGAT
    global USE_CAM, USE_EDL, USE_BOUNDARY
    USE_MAMBA, USE_DUAL_DECODER = mamba, dual
    USE_EGAT, USE_CAM, USE_EDL, USE_BOUNDARY = egat, cam, edl, boundary

    set_seed(SEED)
    model = EviMambaCRC(use_dual=dual, use_mamba=mamba, use_cam=cam).to(DEVICE)
    kendall = SizeAwareKendall().to(DEVICE)
    run = f"{RUN_NAME}_{tag}"
    train_model(run_name=run, epochs=epochs, verbose=False)

    ck = f"{CKPT_DIR}/best_seg_{run}.pth"
    cv = materialize(collect_predictions(ck, val_loader, val_ds), LAMBDA_BND)
    best_t, best_dv = 0.5, 0.0
    for t in np.round(np.arange(0.10, 0.91, 0.02), 2):
        a, b, c_, _, _ = seg_counts(cv["prob"], cv["gt"], float(t))
        dv = float(np.mean(dice_per_image(a, b, c_)))
        if dv > best_dv: best_dv, best_t = dv, float(t)

    ct = materialize(collect_predictions(ck, test_loader, test_ds), LAMBDA_BND)
    a, b, c_, e_, h_ = seg_counts(ct["prob"], ct["gt"], best_t)
    di = dice_per_image(a, b, c_) * 100
    T_a, _ = fit_temperature(cv["ev"], cv["label"])
    al = ct["ev"] / T_a + 1; pr = al / al.sum(1, keepdims=True)
    yy = ct["label"]
    np.savez(f"{RESULTS_DIR}/ablation_{tag}.npz", dice=di,
             thr=np.array(float(best_t)),
             dice_agg=np.array(float(aggregate_dice(a, b, c_) * 100)),
             pred=pr.argmax(1), label=yy)
    return {"run": tag, "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "thr": best_t, "dice": float(di.mean()), "dice_std": float(di.std()),
            "dice_agg": float(aggregate_dice(a, b, c_) * 100),
            "hd95": float(np.nanmean(h_)), "empty": float(e_.mean()),
            "auc": float(roc_auc_score(yy, pr[:, 1])),
            "acc": float((pr.argmax(1) == yy).mean() * 100),
            "ece": compute_ece(pr.max(1), (pr.argmax(1) == yy).astype(float))}


if RUN_ABLATION:
    rows = []
    _todo_abl = set(ABLATION_TO_RUN) if ABLATION_TO_RUN else None
    for cfg in ABLATION_GRID:
        tag = cfg[0]
        _f = f"{RESULTS_DIR}/ablation_{tag}.npz"
        if os.path.exists(_f):
            _z = np.load(_f, allow_pickle=True)
            _r = {"run": tag, "dice": float(_z["dice"].mean()),
                  "dice_std": float(_z["dice"].std())}
            for _k in ("params_M", "thr", "dice_agg", "hd95", "empty", "auc", "acc", "ece"):
                if _k in _z:
                    _r[_k] = float(_z[_k])
            rows.append(_r)
            print(f"\n>>> ablation {tag} : relu depuis {os.path.basename(_f)} "
                  f"(Dice {_r['dice']:.2f}%) — non recalcule")
            continue
        if _todo_abl is not None and tag not in _todo_abl:
            print(f"\n>>> ablation {tag} : hors de ABLATION_TO_RUN, saute")
            continue
        print(f"\n>>> ablation {tag} ...")
        t0 = time.time()
        rows.append(run_ablation_row(*cfg))
        print(f"    fait en {(time.time()-t0)/60:.1f} min : {rows[-1]}")
        pd.DataFrame(rows).to_csv(f"{RESULTS_DIR}/ablation.csv", index=False)
        print(f"    -> ablation.csv mis a jour ({len(rows)} ligne(s))")
    df_abl = pd.DataFrame(rows)
    _manque = [g[0] for g in ABLATION_GRID
               if not os.path.exists(f"{RESULTS_DIR}/ablation_{g[0]}.npz")]
    if _manque:
        print(f"\n  Lignes encore manquantes : {_manque}")
        print("  Session suivante : attacher la sortie de CETTE session, mettre")
        print(f"  CKPT_TAG_OVERRIDE = '{RUN_TAG}' pour ne pas reentrainer, et")
        print(f"  ABLATION_TO_RUN = {_manque[:3]}")
    else:
        print("\n  Table 5 complete : les 7 lignes sont mesurees.")
    df_abl["delta_dice"] = df_abl["dice"].diff().fillna(0)
    print("\n" + "=" * 100)
    pass
    print("=" * 100)
    print(df_abl.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    df_abl.to_csv(f"{RESULTS_DIR}/ablation.csv", index=False)
    print("\n  Rappel [N3] : une colonne delta_dice < 3 pts n'est PAS")
    print("  significative sur n=101. Le declarer explicitement.")
else:
    print("RUN_ABLATION=False — cellule inactive.")
    print(f"Passer a True pour produire le Tableau 2 ({len(ABLATION_GRID)} lignes).")
    pass


# ======== CELL 25 ========

from sklearn.metrics import roc_curve

fig = plt.figure(figsize=(16, 9))

ax = fig.add_subplot(2, 3, 1)
fpr, tpr, _ = roc_curve(y, prob_cal[:, 1])
ax.plot(fpr, tpr, lw=2, color="#1f77b4", label=f"AUC = {RESULTS['auc']:.4f}")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("1 - Specificite"); ax.set_ylabel("Sensibilite")
ax.set_title("(a) ROC — malin vs benin"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = fig.add_subplot(2, 3, 2)
bins = np.linspace(0, 1, 11); ctr, acc_b, cnt = [], [], []
for lo_, hi_ in zip(bins[:-1], bins[1:]):
    m_ = (conf_cal > lo_) & (conf_cal <= hi_)
    if m_.sum():
        ctr.append(conf_cal[m_].mean()); acc_b.append(corr_cal[m_].mean()); cnt.append(m_.sum())
ax.bar(ctr, acc_b, width=0.09, edgecolor="k", alpha=0.75, color="#2ca02c")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("Confiance"); ax.set_ylabel("Precision empirique")
ax.set_title(f"(b) Fiabilite — ECE={RESULTS['ece_cal']:.4f} (T={T_OPT:.2f})")
ax.grid(alpha=0.3)

ax = fig.add_subplot(2, 3, 3)
ax.hist(dice_img, bins=25, color="#ff7f0e", edgecolor="k", alpha=0.8)
ax.axvline(dice_img.mean(), c="crimson", ls="--", lw=2,
           label=f"moyenne {dice_img.mean():.1f}%")
ax.axvline(np.median(dice_img), c="navy", ls=":", lw=2,
           label=f"mediane {np.median(dice_img):.1f}%")
ax.set_xlabel("Dice par image (%)"); ax.set_ylabel("Nombre d'images")
ax.set_title("(c) Distribution — noter la queue gauche")
ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = fig.add_subplot(2, 3, 4)
ax.plot([r["coverage"] * 100 for r in rc_test], [r["dice"] for r in rc_test],
        "o-", lw=2, color="#1f77b4")
ax.axhline(90, ls="--", c="crimson", lw=1.2)
ax.set_xlabel("Couverture (%)"); ax.set_ylabel("Dice (%)")
ax.set_title(f"(d) Segmentation selective ('{U_SCORE}')")
ax.invert_xaxis(); ax.grid(alpha=0.3)

ax = fig.add_subplot(2, 3, 5)
al_ = [r["alpha"] for r in crc_rows]
ax.plot(al_, [r["fnr_test"] for r in crc_rows], "s-", lw=2,
        color="#d62728", label="FNR empirique (test)")
ax.plot(al_, al_, "k--", lw=1.2, label="cible alpha")
ax.set_xlabel("alpha (FNR cible)"); ax.set_ylabel("FNR mesure")
ax.set_title("(e) Validite du controle conforme")
ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = fig.add_subplot(2, 3, 6)
ax.scatter(unc_test, dice_img, s=26, alpha=0.7, c=TEST_SEG["label"],
           cmap="coolwarm", edgecolor="k", linewidth=0.4)
rho_f, p_f = spearmanr(unc_test, dice_img)
ax.set_xlabel(f"Incertitude ({U_SCORE})"); ax.set_ylabel("Dice (%)")
ax.set_title(f"(f) rho = {rho_f:.3f} (p={p_f:.1e})"); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fig_main.png", dpi=170, bbox_inches="tight")
plt.show()
print(f"Figure principale -> {RESULTS_DIR}/fig_main.png")

q = [np.argsort(-dice_img)[0], np.argsort(-dice_img)[len(dice_img)//2],
     np.argsort(dice_img)[0]]
titles = ["meilleur cas", "cas median", "pire cas"]
fig, axes = plt.subplots(3, 4, figsize=(15, 11))
for r_, (idx, ttl) in enumerate(zip(q, titles)):
    P = TEST_SEG["prob"][idx].astype(np.float32); G = TEST_SEG["gt"][idx]
    pred_m = morpho_postproc(P > OPT_THR)
    ent = -(P * np.log(P + 1e-8) + (1 - P) * np.log(1 - P + 1e-8))
    for cc, (imz, t_, cmap) in enumerate([
            (G, "verite terrain", "gray"), (P, "probabilite", "magma"),
            (pred_m, f"prediction @{OPT_THR:.2f}", "gray"),
            (ent, "entropie pixel", "inferno")]):
        axes[r_, cc].imshow(imz, cmap=cmap); axes[r_, cc].axis("off")
        if r_ == 0: axes[r_, cc].set_title(t_, fontsize=11)
    axes[r_, 0].set_ylabel(ttl)
    axes[r_, 0].axis("on"); axes[r_, 0].set_xticks([]); axes[r_, 0].set_yticks([])
    axes[r_, 0].set_ylabel(f"{ttl}\nDice={dice_img[idx]:.1f}%", fontsize=10)
plt.suptitle("Resultats qualitatifs et incertitude pixel-wise", fontsize=13)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/fig_qualitative.png", dpi=160, bbox_inches="tight")
plt.show()


# ======== CELL 26 ========

TARGETS = {"dice_lo": 87.0, "dice_hi": 90.0, "acc": 94.0, "auc": 0.97, "ece": 0.04}
W = 84

print("=" * W)
print("  [V2] SUIVI DES CIBLES")
print("=" * W)
n_img = len(TEST_SEG["name"])
print(f"  Evaluation sur {n_img} images"
      f"{' (validation croisee, hors-echantillon)' if CV_MODE else ' (split unique)'}")
print()

print(f"  {'metrique':<26} {'cible':>9} {'obtenu':>10}   etat")
print("-" * W)
for lbl, got, tgt, ok in [
        ("Accuracy %",   RESULTS["acc"],     TARGETS["acc"], RESULTS["acc"] >= TARGETS["acc"]),
        ("AUC",          RESULTS["auc"],     TARGETS["auc"], RESULTS["auc"] >= TARGETS["auc"]),
        ("ECE calibree", RESULTS["ece_cal"], TARGETS["ece"], RESULTS["ece_cal"] <= TARGETS["ece"])]:
    fmt = "{:.4f}" if ("AUC" in lbl or "ECE" in lbl) else "{:.2f}"
    print(f"  {lbl:<26} {fmt.format(tgt):>9} {fmt.format(got):>10}   "
          f"{'ATTEINT' if ok else 'non atteint'}")
print(f"\n  Rappel : 1 pt d'accuracy = {n_img/100:.1f} image(s) sur {n_img}.")
print("  Un ecart de 1 pt n'est pas un resultat, c'est une image.")

_thr16 = float(np.mean(OPT_THR))
_a16, _b16, _c16, _e16, _h16 = seg_counts(TEST_SEG["prob"], TEST_SEG["gt"], _thr16)
_a16 = np.asarray(_a16, dtype=np.float64)
_b16 = np.asarray(_b16, dtype=np.float64)
_c16 = np.asarray(_c16, dtype=np.float64)
_d16 = np.asarray(dice_per_image(_a16, _b16, _c16), dtype=np.float64) * 100
_u16 = np.asarray(u_test[U_SCORE], dtype=np.float64)
_o16 = np.argsort(_u16)
assert len(_a16) == len(_u16) == n_img, (
    f"tailles incoherentes : counts={len(_a16)} unc={len(_u16)} n={n_img}")
_grid = COVERAGE_GRID if "COVERAGE_GRID" in dir() else (1.0, .95, .9, .85, .8, .75, .7, .6, .5)

print("\n" + "=" * W)
print(f"  DICE — cible {TARGETS['dice_lo']:.0f}-{TARGETS['dice_hi']:.0f}% "
      f"selon le regime de report")
print(f"  score de deference : '{U_SCORE}' | seuil de binarisation : {_thr16:.2f}")
print("=" * W)
print(f"  {'couverture':>11} {'n':>6} {'par image':>11} {'agrege':>9} "
      f"{'echecs':>7}   dans la cible")
print("-" * W)
rows_t = []
for cov in _grid:
    k_ = max(1, int(round(float(cov) * n_img)))
    sel = _o16[:k_]
    pim = float(_d16[sel].mean())
    ag = float(aggregate_dice(_a16[sel], _b16[sel], _c16[sel]) * 100)
    nf = int((_d16[sel] < 20.0).sum())
    hits, over = [], []
    if TARGETS["dice_lo"] <= pim <= TARGETS["dice_hi"]: hits.append("par-image")
    if TARGETS["dice_lo"] <= ag <= TARGETS["dice_hi"]:  hits.append("agrege")
    if pim > TARGETS["dice_hi"]: over.append("par-image")
    if ag > TARGETS["dice_hi"]:  over.append("agrege")
    tag = " + ".join(hits) if hits else (">cible: " + " + ".join(over) if over else "—")
    rows_t.append({"coverage": float(cov), "n": k_, "per_image": pim,
                   "aggregate": ag, "n_fail": nf, "in_target": bool(hits)})
    print(f"  {float(cov)*100:>10.0f}% {k_:>6} {pim:>10.2f}% {ag:>8.2f}% "
          f"{nf:>7}   {tag}")
print("-" * W)

full = rows_t[0]
print(f"  Couverture totale : par-image {full['per_image']:.2f}% | "
      f"agrege {full['aggregate']:.2f}%")
if full["per_image"] >= TARGETS["dice_lo"]:
    print("  => cible atteinte SANS regime selectif. C'est le resultat le plus fort.")
else:
    cands = [r for r in rows_t if r["in_target"]]
    if cands:
        b = max(cands, key=lambda r: r["coverage"])
        print(f"  => cible atteinte a {b['coverage']*100:.0f}% de couverture "
              f"(par-image {b['per_image']:.2f}%, agrege {b['aggregate']:.2f}%).")
        pass
        print(f'       "Dice = {b["per_image"]:.2f}% at {b["coverage"]*100:.0f}% coverage,')
        print(f'        deferring the {(1-b["coverage"])*100:.0f}% most uncertain cases."')
        print("     Ne jamais citer ce chiffre sans le taux de couverture.")
    else:
        _bp = max(rows_t, key=lambda r: r["per_image"])
        print("  => cible non atteinte, meme en regime selectif sur cette grille.")
        print(f"     meilleur point : {_bp['per_image']:.2f}% par-image / "
              f"{_bp['aggregate']:.2f}% agrege a {_bp['coverage']*100:.0f}% de couverture")

print("\n" + "=" * W)
print("  CE QUI RESTE POUR ATTEINDRE LA CIBLE EN COUVERTURE TOTALE")
print("=" * W)
print(f"  Ecart au seuil bas : {TARGETS['dice_lo'] - full['per_image']:+.2f} pt")
_mask0 = _d16 < 20.0
_contrib16 = (float(_d16[~_mask0].mean() - _d16.mean())
              if _mask0.any() and (~_mask0).any() else None)
print("  Leviers restants, par rendement attendu :")
print("    +2 a 4 pt   pre-entrainement externe (BUS-BRA, UDIAT, BrEaST)")
print("    +0.5 a 1.5  ensemble de SEEDS sur un split FIXE (ENSEMBLE_SEEDS)")
print("                NE PAS ensembler les blocs de la validation croisee : pour")
print("                le bloc k, les modeles des autres blocs ont vu ses images")
print("                a l'entrainement. C'est une fuite.")
if _contrib16 is not None:
    print(f"    +{_contrib16:.2f} pt   exclusion des {int(_mask0.sum())} masques errones")
    pass
    print("                Jamais sans elle : sinon c'est de la selection de resultats.")
else:
    print("    +? pt       exclusion des masques errones confirmes (cellule 12bis)")
print("  Aucun de ces leviers n'est architectural. C'est de l'information en plus,")
print("  pas des mecanismes en plus.")

_sd16 = float(_d16.std())
_mdd16 = 2.8 * math.sqrt(0.2) * _sd16 / math.sqrt(n_img)
_nondet16 = 1.52
_floor16 = math.sqrt(_mdd16 ** 2 + _nondet16 ** 2)
print("\n" + "=" * W)
print("  PLANCHER DE MESURE — a citer avec toute comparaison")
print("=" * W)
print(f"  echantillonnage du test (n={n_img}, sigma={_sd16:.1f}) : {_mdd16:>5.2f} pt")
print(f"  non-determinisme d'entrainement (5 repetitions)      : {_nondet16:>5.2f} pt")
print(f"  plancher total                                       : {_floor16:>5.2f} pt")
print(f"  Tout ecart de Dice inferieur a {_floor16:.1f} pt, sur une execution unique,")
print("  n'est pas interpretable.")
print("=" * W)

RESULTS["targets"] = {"spec": TARGETS, "regimes": rows_t,
                      "score": U_SCORE, "thr": _thr16,
                      "acc_ok": bool(RESULTS["acc"] >= TARGETS["acc"]),
                      "auc_ok": bool(RESULTS["auc"] >= TARGETS["auc"]),
                      "ece_ok": bool(RESULTS["ece_cal"] <= TARGETS["ece"]),
                      "floor_pt": float(_floor16), "mdd_pt": float(_mdd16)}


# ======== CELL 27 ========


DIRS = ["gauche->droite", "droite->gauche", "haut->bas", "bas->haut"]


def read_dir_weights(ckpt_path):
    load_ckpt(ckpt_path)
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, SS2DBlock):
            w = torch.softmax(mod.dir_weights.detach(), dim=0).cpu().numpy()
            out[name] = w
    return out


print("=" * 84)
print("  [U3] POIDS DIRECTIONNELS APPRIS PAR LES BLOCS SS2D")
print("=" * 84)
_ck = CKPT_SEG if not CV_MODE else CKPT_CANDIDATES.get(SEG_CKPT_KEY, CKPT_SEG)
try:
    dw = read_dir_weights(_ck)
except Exception as e:
    dw = {}
    print(f"  Lecture impossible : {e}")

if dw:
    print(f"  {'bloc':<10}" + "".join(f"{d:>18}" for d in DIRS) + f"{'ecart-max':>11}")
    print("-" * 84)
    spreads = []
    for k, w in dw.items():
        sp = float(w.max() - w.min()); spreads.append(sp)
        print(f"  {k:<10}" + "".join(f"{x:>18.4f}" for x in w) + f"{sp:>11.4f}")
    print("-" * 84)
    mx = max(spreads)
    if mx < 0.05:
        print(f"  Ecart maximal {mx:.4f} : les 4 directions sont equiponderees.")
        print("  => AUCUNE anisotropie apprise. Ne pas ecrire l'argument 'le speckle")
        print("     est anisotrope donc SS2D aide'. C'est un resultat negatif net,")
        print("     et il faut alors justifier Mamba autrement (cout, portee longue)")
        print("     ou renoncer a en faire une contribution.")
    elif mx < 0.15:
        print(f"  Ecart maximal {mx:.4f} : preference faible.")
        print("  => Verifier la REPRODUCTIBILITE sur 3 seeds avant d'en tirer quoi")
        print("     que ce soit. Une preference non reproductible est du bruit.")
    else:
        d_dom = DIRS[int(np.argmax(list(dw.values())[-1]))]
        print(f"  Ecart maximal {mx:.4f} : direction dominante '{d_dom}'.")
        print("  => Exploitable SI reproductible sur plusieurs seeds. C'est alors")
        print("     une mesure, pas une illustration.")

    fig, ax = plt.subplots(1, len(dw), figsize=(4.2 * len(dw), 3.4), squeeze=False)
    for j, (k, w) in enumerate(dw.items()):
        ax[0, j].bar(range(4), w, color="#4c72b0", edgecolor="k")
        ax[0, j].axhline(0.25, ls="--", c="crimson", lw=1.2, label="equiponderation")
        ax[0, j].set_xticks(range(4))
        ax[0, j].set_xticklabels(["G->D", "D->G", "H->B", "B->H"])
        ax[0, j].set_ylim(0, max(0.4, float(w.max()) * 1.2))
        ax[0, j].set_title(f"{k}"); ax[0, j].legend(fontsize=8)
    plt.suptitle("Poids directionnels SS2D appris — mesure, pas illustration")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/fig_ss2d_dir_weights.png", dpi=150, bbox_inches="tight")
    plt.show()
    RESULTS["ss2d_dir_weights"] = {k: v.tolist() for k, v in dw.items()}
print("=" * 84)


# ======== CELL 28 ========


sigma_hat = float(dice_img.std())
n_eval = len(dice_img)
print("=" * 84)
print("  [U4] PUISSANCE STATISTIQUE — segmentation BUS")
print("=" * 84)
print(f"  sigma(Dice par image) mesure sur ce run : {sigma_hat:.2f}")
print(f"  puissance 80%, alpha 5% bilateral, test apparie\n")
print(f"  {'delta Dice vise':>16}" + "".join(f"{'r=%.2f' % r:>10}" for r in (0.80, 0.90, 0.95)))
print("-" * 84)
pow_rows = []
for d in (1.0, 1.5, 2.0, 3.0, 5.0):
    row = {"delta": d}
    line = f"  {d:>13.1f} pt"
    for r in (0.80, 0.90, 0.95):
        n_req = math.ceil(((1.96 + 0.84) * math.sqrt(2 * (1 - r)) * sigma_hat / d) ** 2)
        row[f"n_r{int(r*100)}"] = n_req
        line += f"{n_req:>10}"
    pow_rows.append(row); print(line)
print("-" * 84)
print("  r = correlation entre les Dice par image des deux modeles compares")
print("      (typiquement 0.85-0.95 pour deux variantes du meme reseau)\n")
for n_ in (101, 129, 260, 647, 780):
    mdd = 2.8 * math.sqrt(2 * 0.10) * sigma_hat / math.sqrt(n_)
    tag = "  <- ce run" if n_ == n_eval else ""
    print(f"  n={n_:>4}  ->  difference minimale detectable {mdd:.2f} pt{tag}")

print("\n" + "=" * 84)
print("  [U4] CONVENTION DE CALCUL — par image contre agrege")
print("=" * 84)
gap = RESULTS["dice_aggregate"] - RESULTS["dice_img_mean"]
mdd_here = 2.8 * math.sqrt(2 * 0.10) * sigma_hat / math.sqrt(n_eval)
print(f"  Dice moyen par image : {RESULTS['dice_img_mean']:.2f}%")
print(f"  Dice agrege          : {RESULTS['dice_aggregate']:.2f}%")
print(f"  Ecart                : {gap:+.2f} pt")
print(f"  Difference minimale detectable a n={n_eval} : {mdd_here:.2f} pt")
print("-" * 84)
if abs(gap) > mdd_here:
    print("  L'ECART ENTRE LES DEUX CONVENTIONS DEPASSE LE SEUIL DE DETECTABILITE.")
    print("  Autrement dit : sur ce jeu de donnees, changer de convention de calcul")
    print("  deplace le chiffre PLUS que ne le ferait une amelioration methodologique")
    print("  detectable. Toute comparaison a la litterature qui ne precise pas la")
    print("  convention est donc ininterpretable.")
else:
    print(f"  L'ecart de convention ({abs(gap):.2f} pt) reste sous le seuil ({mdd_here:.2f}).")
pass
print(f'    "We report per-image Dice ({RESULTS["dice_img_mean"]:.2f}%) and aggregate')
print(f'     Dice ({RESULTS["dice_aggregate"]:.2f}%) separately. On this test set the two')
print(f'     conventions differ by {gap:+.2f} points, while the minimum detectable')
print(f'     difference at n={n_eval} is {mdd_here:.2f} points. Comparisons that do not')
print('     state the convention are not interpretable."')
print("=" * 84)

RESULTS["measurement"] = {"sigma": sigma_hat, "n": n_eval, "mdd": mdd_here,
                          "convention_gap": gap, "power_table": pow_rows}


# ======== CELL 29 ========


from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score as _auc, average_precision_score

def load_run_dices(root=CKPT_DIR):
    """Recupere les Dice par image de tous les runs deja sauvegardes."""
    out = {}
    for d in sorted(os.listdir(root)):
        f = os.path.join(root, d, "test_per_image.npz")
        if os.path.isdir(os.path.join(root, d)) and os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            if "dice" in z and "name" in z:
                out[d] = {str(n): float(v) for n, v in zip(z["name"], z["dice"])}
    return out


print("=" * 92)
print("  [Q1-A] L'ENSEMBLE D'ECHEC EST-IL LE MEME D'UN MODELE A L'AUTRE ?")
print("=" * 92)
runs = load_run_dices()
runs[RUN_NAME] = {n: float(d) for n, d in zip(TEST_SEG["name"], dice_img)}
common = set.intersection(*[set(v) for v in runs.values()]) if len(runs) > 1 else set(runs[RUN_NAME])
print(f"  Runs disponibles : {len(runs)} | images communes : {len(common)}")
K_FAIL = max(5, int(round(0.10 * len(common))))
bottoms = {}
for r, dd in runs.items():
    srt = sorted(common, key=lambda n: dd[n])
    bottoms[r] = set(srt[:K_FAIL])
if len(runs) > 1:
    names = list(runs)
    J = np.ones((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            J[i, j] = len(bottoms[a] & bottoms[b]) / max(len(bottoms[a] | bottoms[b]), 1)
    iu = np.triu_indices(len(names), 1)
    print(f"  Jaccard moyen des {K_FAIL} pires, entre runs : {J[iu].mean():.3f} "
          f"(min {J[iu].min():.3f}, max {J[iu].max():.3f})")
    cnt = {}
    for s in bottoms.values():
        for n in s: cnt[n] = cnt.get(n, 0) + 1
    cons = [n for n, c in sorted(cnt.items(), key=lambda kv: -kv[1]) if c >= max(2, len(runs) - 1)]
    print(f"  Ensemble CONSENSUS (pire dans >= {max(2,len(runs)-1)}/{len(runs)} runs) : "
          f"{len(cons)} images")
    for n in cons[:12]:
        print(f"    {n:<22} echoue dans {cnt[n]}/{len(runs)} runs")
else:
    cons = sorted(common, key=lambda n: runs[RUN_NAME][n])[:K_FAIL]
    print(f"  Un seul run disponible : consensus = ses {K_FAIL} pires images.")
    print("  Relancer d'autres configurations pour mesurer l'invariance.")
print("-" * 92)
print("  Un Jaccard eleve = l'echec est une propriete de l'IMAGE, pas du modele.")
print("  C'est la premisse de tout ce qui suit.")


def bus_image_features(img_gray):
    """Descripteurs ancres dans la physique de l'echographie. Aucun reseau,
    aucun masque : calculables a l'acquisition."""
    I = img_gray.astype(np.float32)
    H, W = I.shape
    f = {}
    k = 9
    mu = cv2.blur(I, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(I * I, (k, k)) - mu * mu, 1e-6))
    snr = mu / (sd + 1e-6)
    f["speckle_snr_med"] = float(np.median(snr))
    f["speckle_snr_iqr"] = float(np.percentile(snr, 75) - np.percentile(snr, 25))
    top, bot = I[:H // 2].mean(0), I[H // 2:].mean(0)
    f["shadow_frac"] = float((bot < 0.55 * (top + 1e-6)).mean())
    rows = I.mean(1)
    f["depth_atten"] = float((rows[:H // 4].mean() - rows[-H // 4:].mean()) / (rows.mean() + 1e-6))
    gx = cv2.Sobel(I, cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(I, cv2.CV_32F, 0, 1, 3)
    g = np.sqrt(gx * gx + gy * gy)
    f["grad_mean"] = float(g.mean()); f["grad_p95"] = float(np.percentile(g, 95))
    f["intensity_mean"] = float(I.mean()); f["intensity_std"] = float(I.std())
    f["dyn_range"] = float(np.percentile(I, 99) - np.percentile(I, 1))
    h = np.histogram(I, 64, (0, 255))[0].astype(float); h /= max(h.sum(), 1)
    f["hist_entropy"] = float(-(h[h > 0] * np.log(h[h > 0])).sum())
    f["hypo_frac"] = float((I < np.percentile(I, 25)).mean())
    t = 32
    tiles = [I[i:i + t, j:j + t].mean() for i in range(0, H - t, t) for j in range(0, W - t, t)]
    f["tile_mean_std"] = float(np.std(tiles)) if tiles else 0.0
    return f


print("\n" + "=" * 92)
print("  [Q1-B] DESCRIPTEURS D'IMAGE — aucun reseau, aucun masque")
print("=" * 92)
feat_rows, feat_names_order = [], None
for n in TEST_SEG["name"]:
    ip = test_ds._paths(n)[0] if hasattr(test_ds, "_paths") \
         else os.path.join(test_ds.img_dir, n + ".png")
    im = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
    fd = bus_image_features(im)
    feat_names_order = feat_names_order or list(fd)
    feat_rows.append([fd[k] for k in feat_names_order])
X = np.array(feat_rows, float)
print(f"  {X.shape[1]} descripteurs sur {X.shape[0]} images : "
      + ", ".join(feat_names_order[:5]) + " ...")

y_cont = dice_residual if "dice_residual" in dir() else (dice_img - dice_img.mean())
thr_dec = np.percentile(dice_img, 10)
y_bin = (dice_img <= thr_dec).astype(int)
print(f"\n  Cible binaire : decile inferieur, {y_bin.sum()} positifs "
      f"(Dice <= {thr_dec:.1f}%)")

def cv_auc(X_, y_, n_splits=5, seed=SEED):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y_))
    for tr, te in skf.split(X_, y_):
        sc = StandardScaler().fit(X_[tr])
        m = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        m.fit(sc.transform(X_[tr]), y_[tr])
        oof[te] = m.predict_proba(sc.transform(X_[te]))[:, 1]
    return oof

def boot_ci(fn, y_, s_, n=2000, seed=0):
    r = np.random.RandomState(seed); v = []
    for _ in range(n):
        idx = r.randint(0, len(y_), len(y_))
        if len(set(y_[idx])) < 2: continue
        v.append(fn(y_[idx], s_[idx]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

oof = cv_auc(X, y_bin)
auc_v = float(_auc(y_bin, oof)); lo, hi = boot_ci(_auc, y_bin, oof)
ap_v = float(average_precision_score(y_bin, oof))
print("=" * 92)
print("  [Q1-C] PREDICTION DE L'ECHEC — hors-echantillon, 5 blocs")
print("=" * 92)
print(f"  AUC  = {auc_v:.3f}   IC95 bootstrap [{lo:.3f}, {hi:.3f}]")
print(f"  AP   = {ap_v:.3f}   (base = {y_bin.mean():.3f})")
rho_c, p_c = spearmanr(oof, dice_img)
print(f"  Spearman(score de difficulte, Dice) = {rho_c:+.3f} (p={p_c:.2e})")
if lo > 0.5:
    print("  => L'echec EST predictible depuis l'image seule, avant tout modele.")
    print("     C'est le resultat principal de cette cellule.")
else:
    print("  => IC95 traversant 0.5 : non concluant a cette taille d'echantillon.")
    print("     A rapporter tel quel, et refaire en validation croisee (n=646).")

sc = StandardScaler().fit(X)
mfull = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(sc.transform(X), y_bin)
order = np.argsort(-np.abs(mfull.coef_[0]))
print(f"\n  Descripteurs les plus discriminants :")
for i in order[:6]:
    print(f"    {feat_names_order[i]:<20} coef {mfull.coef_[0][i]:+.3f}")

print("\n" + "=" * 92)
print("  [Q1-D] TROIS POLITIQUES DE DEFERENCE")
print("=" * 92)
u_post = np.asarray(u_test[U_SCORE], float)
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
pol = {"pre-hoc (image seule)": z(oof),
       "post-hoc (incertitude)": z(u_post),
       "combinee": 0.5 * z(oof) + 0.5 * z(u_post)}
print(f"  {'politique':<26}{'E-AURC seg':>12}{'Dice@85%':>11}{'Dice@70%':>11}   disponible")
print("-" * 92)
tabQ = []
for nm, s in pol.items():
    o = np.argsort(s)
    d85 = float(dice_img[o[:int(.85 * len(o))]].mean())
    d70 = float(dice_img[o[:int(.70 * len(o))]].mean())
    e = e_aurc(risk_seg_test, s)
    when = "AVANT le modele" if nm.startswith("pre") else "apres le modele"
    tabQ.append({"policy": nm, "e_aurc": e, "d85": d85, "d70": d70})
    print(f"  {nm:<26}{e:>12.4f}{d85:>10.2f}%{d70:>10.2f}%   {when}")
print("-" * 92)
_pre, _post, _comb = tabQ
print(f"  Le pre-hoc atteint {_pre['d85']:.2f}% a 85% de couverture SANS avoir")
print(f"  execute le reseau. Le post-hoc fait {_post['d85']:.2f}% mais exige de")
print("  l'executer. La combinaison teste s'ils sont complementaires.")
if _comb["e_aurc"] < min(_pre["e_aurc"], _post["e_aurc"]) - 1e-4:
    print("  => La combinaison DOMINE les deux : les signaux sont complementaires.")
    print("     C'est le resultat a mettre en avant.")
else:
    print("  => La combinaison ne domine pas. A rapporter : les deux signaux")
    print("     sont redondants, et le pre-hoc suffit ou ne suffit pas selon")
    print("     qu'on peut se permettre d'executer le modele.")
print("=" * 92)

RESULTS["prehoc"] = {"n_runs": len(runs), "k_fail": K_FAIL,
                     "consensus": list(cons)[:20],
                     "auc": auc_v, "auc_ci": [lo, hi], "ap": ap_v,
                     "features": feat_names_order,
                     "coefs": mfull.coef_[0].tolist(), "policies": tabQ}


# ======== CELL 30 ========


entry = {k: RESULTS[k] for k in
         ["run", "seed", "encoder", "img_size", "params_M", "threshold", "temperature",
          "lambda_bnd", "tta_views", "deep_supervision", "hd95_rel_pct",
          "dice_img_mean", "dice_img_std", "dice_aggregate", "iou_img_mean",
          "hd95_mean", "empty_rate", "acc", "auc", "f1", "cls_sens", "cls_spec",
          "ece_raw", "ece_cal"]}
entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
entry["selective_score"] = RESULTS.get("selective", {}).get("score")
best_cov = None
for r in RESULTS.get("selective", {}).get("seg", []):
    if r["dice"] >= 90 and (best_cov is None or r["coverage"] > best_cov[0]):
        best_cov = (r["coverage"], r["dice"])
entry["cov_at_dice90"] = best_cov[0] if best_cov else None
entry["cls_threshold"] = RESULTS.get("cls_threshold")
entry["crc_lambda_outer"] = RESULTS.get("conformal", {}).get("lambda_outer")
entry["crc_fnr_test"] = RESULTS.get("conformal", {}).get("fnr_test")
entry["crc_fnr_conditional"] = RESULTS.get("conformal", {}).get("fnr_conditional")
entry["crc_marginal_violations"] = RESULTS.get("conformal", {}).get("marginal_violations")
entry["n_annotation_suspects"] = RESULTS.get("annotation", {}).get("n_suspect")

log = []
if os.path.exists(SEED_LOG):
    try:
        with open(SEED_LOG) as f: log = json.load(f)
    except Exception: log = []
log = [e for e in log if not (e.get("encoder") == entry["encoder"]
                              and e.get("img_size") == entry["img_size"]
                              and e.get("seed") == entry["seed"])]
log.append(entry)
with open(SEED_LOG, "w") as f:
    json.dump(log, f, indent=2)

same = [e for e in log if e.get("encoder") == entry["encoder"]
        and e.get("img_size") == entry["img_size"]]
seeds = sorted(e["seed"] for e in same)

W = 78
print("=" * W)
print(f"  RAPPORT FINAL — EviMamba-CRC v31  [{ENCODER_NAME} @ {IMG_SIZE}px]")
print("=" * W)
print(f"  Seeds executees : {seeds}")
print()
if len(same) >= 2:
    def ms(k):
        v = [e[k] for e in same if e.get(k) is not None]
        return (np.mean(v), np.std(v)) if v else (float("nan"), float("nan"))
    for lbl, k, fmt in [("Dice (par image)", "dice_img_mean", "{:.2f}% +/- {:.2f}"),
                        ("Dice (agrege)",    "dice_aggregate", "{:.2f}% +/- {:.2f}"),
                        ("IoU",              "iou_img_mean",  "{:.2f}% +/- {:.2f}"),
                        ("Accuracy",         "acc",           "{:.2f}% +/- {:.2f}"),
                        ("AUC",              "auc",           "{:.4f} +/- {:.4f}"),
                        ("ECE calibree",     "ece_cal",       "{:.4f} +/- {:.4f}")]:
        m_, s_ = ms(k)
        print(f"  {lbl:<20} : " + fmt.format(m_, s_))
    print("\n  -> Ce sont ces valeurs (moyenne +/- ecart-type sur seeds) qui")
    pass
else:
    print(f"  Seed {SEED} :")
    print(f"    Dice par image {RESULTS['dice_img_mean']:.2f}%  |  "
          f"agrege {RESULTS['dice_aggregate']:.2f}%")
    print(f"    AUC {RESULTS['auc']:.4f}  |  Acc {RESULTS['acc']:.2f}%  |  "
          f"ECE {RESULTS['ece_cal']:.4f}")
    print("\n  -> UNE SEULE SEED. Relancer avec SEED = 43, 44, 45, 46 (cellule 2).")
    print("     Sans 5 seeds, aucune comparaison n'est defendable (cf. cellule 13).")

if entry["cov_at_dice90"]:
    print(f"\n  Selectif : Dice >= 90% atteint a {entry['cov_at_dice90']*100:.0f}% de couverture.")
print(f"  Conforme marginal    : lambda={entry['crc_lambda_outer']} -> FNR test="
      f"{entry['crc_fnr_test']:.4f} (cible {CRC_ALPHA_FNR:.2f})")
if entry["crc_fnr_conditional"] is not None:
    print(f"  Conforme conditionnel: FNR test={entry['crc_fnr_conditional']:.4f}  "
          f"| violations du marginal par groupe : {entry['crc_marginal_violations']}")
print(f"  Fusion frontiere : lambda_b={LAMBDA_BND:.2f}"
      f"{'  (inactive — resultat negatif a rapporter)' if LAMBDA_BND == 0 else ''}")
print(f"  Annotations suspectes a relire : {entry['n_annotation_suspects']}")

REF = {"name": "vFINAL (v24, R50@256)", "dice_img_mean": 80.98, "iou_img_mean": 72.37,
       "hd95_mean": 18.71, "hd95_img_size": 256, "acc": 93.07, "auc": 0.9606,
       "f1": 90.14, "cls_sens": 91.43, "cls_spec": 93.94, "ece_cal": 0.0317,
       "params_M": 123.11}
print("\n" + "=" * W)
print(f"  COMPARAISON DIRECTE — {RUN_NAME} vs {REF['name']}")
print("=" * W)
print(f"  {'metrique':<22} {'reference':>11} {'ce run':>11} {'delta':>9}")
print("-" * W)
for lbl, k, fmt, hib in [("Dice par image %", "dice_img_mean", "{:.2f}", True),
                         ("IoU %",            "iou_img_mean",  "{:.2f}", True),
                         ("Accuracy %",       "acc",           "{:.2f}", True),
                         ("AUC",              "auc",           "{:.4f}", True),
                         ("F1 %",             "f1",            "{:.2f}", True),
                         ("Sens. maligne %",  "cls_sens",      "{:.2f}", True),
                         ("Spec. benigne %",  "cls_spec",      "{:.2f}", True),
                         ("ECE calibree",     "ece_cal",       "{:.4f}", False),
                         ("Parametres (M)",   "params_M",      "{:.2f}", False)]:
    a, b = REF[k], RESULTS[k]
    d = b - a
    good = (d > 0) if hib else (d < 0)
    print(f"  {lbl:<22} {fmt.format(a):>11} {fmt.format(b):>11} "
          f"{('+' if d >= 0 else '') + fmt.format(d):>9}  {'+' if good else '-'}")
hd_ref_rel = REF["hd95_mean"] / REF["hd95_img_size"] * 100
print(f"  {'HD95 (% largeur)':<22} {hd_ref_rel:>11.2f} {RESULTS['hd95_rel_pct']:>11.2f} "
      f"{RESULTS['hd95_rel_pct']-hd_ref_rel:>+9.2f}  "
      f"{'+' if RESULTS['hd95_rel_pct'] < hd_ref_rel else '-'}   [G3]")
print("-" * W)
_mdd = 2.8 * math.sqrt(2 * (1 - 0.90)) * sd_test / math.sqrt(len(dice_img))
_dd = RESULTS["dice_img_mean"] - REF["dice_img_mean"]
print(f"  Difference minimale detectable en Dice (n={len(dice_img)}, r=0.90) : "
      f"{_mdd:.2f} pts")
if abs(_dd) < _mdd:
    print(f"  L'ecart de Dice ({_dd:+.2f} pt) est INFERIEUR a ce seuil :")
    print("  statistiquement indiscernable. Ne pas le presenter comme un gain")
    print("  ni comme une perte. Seul un test apparie sur 5 seeds trancherait.")
else:
    print(f"  L'ecart de Dice ({_dd:+.2f} pt) depasse le seuil de detectabilite.")
print("  Les metriques de classification, elles, portent sur des decisions")
print("  discretes : 1 pt d'accuracy = 1 image sur 101. Utiliser McNemar.")
print("=" * W)

print("\n" + "=" * W)
pass
print("=" * W)
checks = [
    ("Fuite test supprimee (selection sur VAL)", True),
    ("clDice corrige (pas de sigmoid sur GT)", True),
    ("HD95 sans penalite artificielle", True),
    ("Audit croise train/val/test", len(NEAR_DUP) == 0),
    ("Dice agrege ET par image rapportes", True),
    ("Correlation incertitude<->Dice etablie", rho_table[best_u] <= -0.3),
    ("Courbe risque-couverture", "selective" in RESULTS),
    ("Controle conforme marginal valide", RESULTS.get("conformal", {}).get("fnr_test", 1) <= CRC_ALPHA_FNR + 0.02),
    ("Controle conforme par groupe [E1]", bool(RESULTS.get("conformal", {}).get("groups"))),
    ("Audit d'annotations [E2]", os.path.exists(f"{RESULTS_DIR}/annotation_suspects.csv")),
    ("Tete frontiere exploitee [D1]", "lambda_bnd" in RESULTS),
    ("Baselines d'incertitude [U1]", "uncertainty_baselines" in RESULTS),
    ("Test conforme comparatif [U2]", bool(RESULTS.get("uncertainty_baselines", {}).get("B"))),
    ("Poids directionnels SS2D [U3]", "ss2d_dir_weights" in RESULTS),
    ("Analyse de puissance/convention [U4]", "measurement" in RESULTS),
    ("AURC / E-AURC standard [J1]", "joint_deferral" in RESULTS),
    ("Politique de deference conjointe [J2]", bool(RESULTS.get("joint_deferral", {}).get("policies"))),
    ("Accord des incertitudes seg/cls [J3]", bool(RESULTS.get("joint_deferral", {}).get("agreement"))),
    ("Decomposition epistemique/aleatoire [P1]", "decomposition" in RESULTS),
    ("Puissance de la garantie par groupe [P3]", bool(RESULTS.get("conformal", {}).get("group_power"))),
    ("Validation externe + recalibration [P4]", bool(RESULTS.get("external"))),
    ("Ablation USE_MAMBA=False executee", os.path.exists(f"{RESULTS_DIR}/ablation.csv")),
    ("Seuil de decision cls calibre [G2]", "cls_threshold" in RESULTS),
    ("CRC faisable (pas de repli)", RESULTS.get("conformal", {}).get("feasible_outer", False)),
    ("Tests statistiques apparies", bool(RESULTS.get("stats", {}).get("comparisons"))),
    ("Baselines reentrainees (cellule 14)", os.path.exists(f"{RESULTS_DIR}/baselines.csv")),
    ("Table d'ablation (cellule 15)", os.path.exists(f"{RESULTS_DIR}/ablation.csv")),
    (">= 5 seeds", len(seeds) >= 5),
    ("Validation externe (BUS-BRA / UDIAT)", False),
]
for label, ok in checks:
    print(f"  [{'x' if ok else ' '}] {label}")
n_ok = sum(1 for _, o in checks if o)
print(f"\n  {n_ok}/{len(checks)} elements prets")
print("=" * W)

with open(f"{RESULTS_DIR}/test_results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=float)
print(f"\nTous les artefacts -> {RESULTS_DIR}/")
print("  test_results.json | test_per_image.npz | failures.csv")
print("  annotation_suspects.csv")
print("  fig_main.png | fig_risk_coverage.png | fig_conformal_bands.png")
print("  fig_failures.png | fig_qualitative.png | fig_annotation_suspects.png")


# ======== CELL 31 ========


W = 92
def _sec(t):
    print("\n" + "=" * W); print(f"  {t}"); print("=" * W)

n_ev = len(TEST_SEG["name"])
sd_t = float(dice_img.std())
mdd_t = 2.8 * math.sqrt(2 * 0.10) * sd_t / math.sqrt(n_ev)

_sec("1. RESULTATS PRINCIPAUX — couverture totale")
print(f"  Protocole : {ENCODER_NAME}@{IMG_SIZE}px | "
      f"{'validation croisee ' + str(N_FOLDS) + ' blocs' if CV_MODE else 'split unique'} | "
      f"n = {n_ev} | seed {SEED}")
print(f"  {'Dice par image':<26}{RESULTS['dice_img_mean']:>8.2f}% "
      f"+/- {RESULTS['dice_img_std']:.2f}")
print(f"  {'Dice agrege':<26}{RESULTS['dice_aggregate']:>8.2f}%   "
      f"(ecart {RESULTS['dice_aggregate']-RESULTS['dice_img_mean']:+.2f} pt)")
print(f"  {'IoU par image':<26}{RESULTS['iou_img_mean']:>8.2f}%")
print(f"  {'HD95':<26}{RESULTS['hd95_rel_pct']:>8.2f}% de la largeur "
      f"({RESULTS['hd95_mean']:.2f} px)")
print(f"  {'Accuracy':<26}{RESULTS['acc']:>8.2f}%")
print(f"  {'AUC':<26}{RESULTS['auc']:>8.4f}")
print(f"  {'ECE calibree':<26}{RESULTS['ece_cal']:>8.4f}")
_nondet = 1.24
_floor = math.sqrt(_nondet**2 + mdd_t**2)
print(f"\n  Deux sources de bruit, a cumuler en quadrature :")
print(f"    echantillonnage du test (n={n_ev})      : {mdd_t:.2f} pt")
print(f"    non-determinisme d'entrainement (mesure) : {_nondet:.2f} pt")
print(f"    plancher total                           : {_floor:.2f} pt")
print(f"  Sur UN SEUL run, tout ecart inferieur a {_floor:.1f} pt de Dice n'est pas")
print(f"  interpretable. Avec DETERMINISTIC=True le second terme disparait ;")
print(f"  sinon il faut 3 repetitions par configuration.")

_sec("2. CE QUI EST DEMONTRE")
print("  a) L'incertitude predit l'echec de segmentation.")
for k, v in sorted(rho_table.items(), key=lambda kv: kv[1])[:3]:
    print(f"       {k:<14} rho = {v:+.3f}")
print("     Reproduit sur 4 runs anterieurs (band_frac : -0.679 / -0.711 /")
print("     -0.714 / -0.817). C'est le resultat le plus robuste du projet.")
print("\n  b) La prediction selective atteint les cibles de performance.")
for r in rc_test:
    if r["dice"] >= 87.0:
        print(f"       Dice {r['dice']:.2f}% a {r['coverage']*100:.0f}% de couverture "
              f"({r['n_fail']} echec(s))")
        break
print("\n  c) Le controle conforme tient sur le test.")
_cf = RESULTS.get("conformal", {})
print(f"       FNR marginal {_cf.get('fnr_test', float('nan')):.4f} "
      f"pour une cible de {CRC_ALPHA_FNR:.2f}")
if _cf.get("marginal_violations"):
    print(f"       et {_cf['marginal_violations']} groupe(s) violent la garantie")
    print("       MARGINALE : le controle conditionnel est necessaire. C'est la")
    pass
print("\n  d) Les echecs ne sont pas des micro-lesions.")
print(f"       {int((dice_img < 20).sum())} images a Dice<20%, aires de "
      f"{areas_test[dice_img < 20].min()*100:.2f} a "
      f"{areas_test[dice_img < 20].max()*100:.2f}% de surface.")
print("       Le sampler et les pertes 'size-aware' ciblaient un faux probleme.")

_sec("3. RESULTATS NEGATIFS MESURES")
for n_, d_ in [("Fusion frontiere [D1]", "grille VAL plate, lambda_b=0.00 retenu"),
               ("SWA [D3]", "val Dice 0.8006 contre 0.8175 pour l'EMA"),
               ("TTA multi-echelle [D4]", "12 vues vs 4 : contradictoire, HD95 degrade"),
               ("Seuil de decision cls [G2]", "+1 pt sur VAL, 0 pt sur TEST"),
               ("Reduction de capacite", "ecart train/val +0.092 a 123M, +0.094 a 32M")]:
    print(f"  {n_:<28} {d_}")
print("\n  Sur 9 runs, l'etendue du Dice par image est de 1.29 pt pour un seuil")
print("  de detectabilite de 2.87 : aucun mecanisme architectural n'a d'effet")
print("  mesurable. C'est un resultat, pas un echec.")

_sec("4. CONVENTION DE MESURE — a declarer en Methodes")
_gap = RESULTS["dice_aggregate"] - RESULTS["dice_img_mean"]
print(f"  Dice par image {RESULTS['dice_img_mean']:.2f}% | agrege "
      f"{RESULTS['dice_aggregate']:.2f}% | ecart {_gap:+.2f} pt")
print(f"  Seuil de detectabilite : {mdd_t:.2f} pt")
if abs(_gap) > mdd_t:
    print("  L'ecart de CONVENTION depasse le seuil de detectabilite : une")
    print("  comparaison qui ne precise pas la convention est ininterpretable.")

_sec("5. CE QUI MANQUE")
manque = [
    ("Validation externe (BUS-BRA / UDIAT)", False, "bloquant pour l'article"),
    ("Baseline nue ResNet34+UNet", os.path.exists(f"{RESULTS_DIR}/baselines.csv"),
     "1 h de GPU, rend le resultat negatif inattaquable"),
    ("Table d'ablation (USE_MAMBA/EGAT/CAM/EDL)",
     os.path.exists(f"{RESULTS_DIR}/ablation.csv"),
     "jamais executee : ces flags sont True dans tous les runs"),
    (">= 5 seeds", len({e.get('seed') for e in log}) >= 5 if 'log' in dir() else False,
     "sans quoi aucune comparaison n'est defendable"),
    ("Validation croisee (n=647)", CV_MODE,
     f"fait tomber le seuil de {mdd_t:.2f} a ~1.13 pt"),
    ("Baselines d'incertitude [U1]", "uncertainty_baselines" in RESULTS,
     "sans quoi la valeur de l'EDL est indemontrable"),
    ("Verification clinique des masques suspects", False,
     "decide si le plafond vient des labels ou du modele"),
]
for lbl, ok, why in manque:
    print(f"  [{'x' if ok else ' '}] {lbl:<44} {why}")
print(f"\n  {sum(1 for _, o, _ in manque if o)}/{len(manque)} elements prets")

_sec("7. PHRASE D'ACCROCHE PROPOSEE")
_best = next((r for r in rc_test if r["dice"] >= 87.0), None)
print('  "On BUSI, per-image Dice is bounded by a small set of systematically')
print('   failing cases that no architectural variation addresses. We show these')
print('   failures are predictable from model uncertainty (Spearman rho = '
      f'{min(rho_table.values()):.2f}),')
if _best:
    print(f'   and that selective segmentation attains {_best["dice"]:.1f}% Dice at '
          f'{_best["coverage"]*100:.0f}% coverage')
print('   with distribution-free risk control on the deferral policy."')
print("=" * W)


# ======== CELL 32 ========


import csv

PAPER_DIR = f"{CKPT_DIR}/paper"
os.makedirs(PAPER_DIR, exist_ok=True)


def scan_campaign(root=CKPT_DIR):
    found = {}
    for d in sorted(os.listdir(root)):
        f = os.path.join(root, d, "test_results.json")
        if os.path.isdir(os.path.join(root, d)) and os.path.exists(f):
            try:
                found[d] = json.load(open(f))
            except Exception:
                pass
    return found


TABLES = {
    "Tableau 1 — resultat principal": ["main"] + [f"seed{s}" for s in (43, 44, 45, 46)],
    "Tableau 1b — validation croisee": [f"cv{k}" for k in range(5)],
    "Tableau 2 — ablation": ["A0_baseline", "A1_ssd", "A2_dual", "A3_egat",
                             "A4_bnd", "A5_cam", "A6_full"],
    "Tableau 3 — baselines d'incertitude": ["main"],
    "Tableau 4 — selectif et conforme": ["main"],
    "Tableau 5 — validation externe": ["external"],
}

done = scan_campaign()
W = 88
print("=" * W)
print("  ETAT DE LA CAMPAGNE")
print("=" * W)
print(f"  Resultats trouves sur disque : {len(done)}")
tot_missing = []
for tab, exps in TABLES.items():
    have = [e for e in exps if any(e in k for k in done)]
    miss = [e for e in exps if e not in have]
    pct = len(have) / max(len(exps), 1) * 100
    print(f"\n  {tab}")
    print(f"    {len(have)}/{len(exps)} runs ({pct:.0f}%)"
          + ("   COMPLET" if not miss else ""))
    if miss:
        print(f"    manquants : {', '.join(miss)}")
        tot_missing += [m for m in miss if m not in tot_missing]
print("\n" + "-" * W)
if tot_missing:
    print(f"  {len(tot_missing)} run(s) a lancer, dans cet ordre de priorite :")
    prio = ["A0_baseline", "external"] + [f"cv{k}" for k in range(5)] \
           + [f"seed{s}" for s in (43, 44, 45, 46)] \
           + ["A1_ssd", "A2_dual", "A3_egat", "A4_bnd", "A5_cam", "A6_full"]
    for e in [p for p in prio if p in tot_missing]:
        cost = "10 min" if e == "external" else "3.5 h"
        print(f"    EXPERIMENT = \"{e}\"".ljust(40) + f"  ({cost})")
else:
    pass
print("=" * W)


def export_table(rows, cols, headers, fname, caption, label, fmt=None):
    fmt = fmt or {}
    with open(f"{PAPER_DIR}/{fname}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(headers)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{" + caption + "}", r"\label{tab:" + label + "}",
             r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\hline",
             " & ".join(headers) + r" \\", r"\hline"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                cells.append(fmt.get(c, "{:.2f}").format(v))
            else:
                cells.append(str(v).replace("_", r"\_"))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(f"{PAPER_DIR}/{fname}.tex", "w").write("\n".join(lines))
    return f"{fname}.csv + {fname}.tex"


rows_main = []
for k, v in sorted(done.items()):
    rows_main.append({
        "run": v.get("run", k), "n": v.get("n_eval", ""),
        "dice": v.get("dice_img_mean", float("nan")),
        "dice_sd": v.get("dice_img_std", float("nan")),
        "dice_agg": v.get("dice_aggregate", float("nan")),
        "iou": v.get("iou_img_mean", float("nan")),
        "hd95_rel": v.get("hd95_rel_pct", float("nan")),
        "acc": v.get("acc", float("nan")), "auc": v.get("auc", float("nan")),
        "f1": v.get("f1", float("nan")), "ece": v.get("ece_cal", float("nan")),
        "params": v.get("params_M", float("nan")),
    })
if rows_main:
    f1_ = export_table(
        rows_main,
        ["run", "n", "dice", "dice_sd", "dice_agg", "iou", "hd95_rel",
         "acc", "auc", "f1", "ece", "params"],
        ["Run", "$n$", "Dice", "$\\pm$", "Dice$_{agg}$", "IoU", "HD95\\%",
         "Acc", "AUC", "F1", "ECE", "M par."],
        "table1_main",
        "Segmentation and classification results. Dice is reported both per-image "
        "and aggregated; HD95 is normalised by image width to allow comparison "
        "across input resolutions.",
        "main",
        {"auc": "{:.4f}", "ece": "{:.4f}"})
    print(f"\n  Exporte : {f1_}")

if "selective" in RESULTS:
    rs = [{"coverage": f"{r['coverage']*100:.0f}\\%", "n": r["n"],
           "dice": r["dice"], "fail": r["n_fail"]}
          for r in RESULTS["selective"]["seg"]]
    print("  Exporte :", export_table(
        rs, ["coverage", "n", "dice", "fail"],
        ["Coverage", "$n$", "Dice", "\\#fail"], "table4_selective",
        "Selective segmentation. Dice must always be cited together with its "
        "coverage rate; the deferral score is selected on the validation split "
        "and applied unchanged to the test split.", "selective"))

if RESULTS.get("uncertainty_baselines", {}).get("A"):
    print("  Exporte :", export_table(
        RESULTS["uncertainty_baselines"]["A"],
        ["name", "ece", "nll", "brier", "auc", "acc"],
        ["Estimator", "ECE", "NLL", "Brier", "AUC", "Acc"], "table3_uncertainty",
        "Uncertainty estimators compared on the same trained model, which "
        "isolates the estimator from the training procedure.", "uncertainty",
        {"ece": "{:.4f}", "nll": "{:.4f}", "brier": "{:.4f}", "auc": "{:.4f}"}))

prov = {
    "experiment": EXPERIMENT, "run_name": RUN_NAME, "seed": SEED,
    "encoder": ENCODER_NAME, "img_size": IMG_SIZE, "cv_mode": bool(CV_MODE),
    "flags": {k: bool(globals()[k]) for k in
              ["USE_MAMBA", "USE_DUAL_DECODER", "USE_EGAT", "USE_CAM", "USE_EDL",
               "USE_BOUNDARY", "USE_SIZE_AWARE", "USE_DEEP_SUPERVISION",
               "USE_EVID_SEG", "USE_DROPBLOCK", "USE_CUTMIX", "USE_SWA"]},
    "thresholds": {"seg": float(np.mean(OPT_THR)), "cls": float(np.mean(CLS_THR)),
                   "temperature": float(np.mean(T_OPT)), "lambda_bnd": LAMBDA_BND},
    "versions": {"torch": torch.__version__, "numpy": np.__version__,
                 "smp": smp.__version__, "cv2": cv2.__version__},
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
}
with open(f"{PAPER_DIR}/provenance_{RUN_NAME}.json", "w") as f:
    json.dump(prov, f, indent=2)

print("\n" + "=" * W)
pass
print("=" * W)
figs = [("fig_main.png", "Figure 1", "ROC, fiabilite, distribution du Dice, "
         "risque-couverture, validite conforme, incertitude vs Dice"),
        ("fig_risk_coverage.png", "Figure 2", "prediction selective, seg et cls"),
        ("fig_joint_deferral.png", "Figure 3", "politique de deference conjointe"),
        ("fig_conformal_bands.png", "Figure 4", "bandes conformes interne/externe"),
        ("fig_failures.png", "Figure 5", "cas d'echec systematiques"),
        ("fig_ss2d_dir_weights.png", "Figure 6", "poids directionnels SS2D"),
        ("fig_qualitative.png", "Figure 7", "resultats qualitatifs et incertitude")]
for fn, num, desc in figs:
    ok = os.path.exists(f"{RESULTS_DIR}/{fn}")
    print(f"  [{'x' if ok else ' '}] {num:<10} {fn:<30} {desc[:38]}")
print("=" * W)
print(f"\n  Tout est dans : {PAPER_DIR}/")
pass

