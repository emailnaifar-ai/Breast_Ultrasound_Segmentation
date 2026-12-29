# =====================================================================================
# [E2] PAIRED PREPROCESSING TEST ON BUS-BRA -- paste as the LAST cell of the notebook.
#
# Evaluates THE SAME checkpoint (the one selected by this session: CKPT_SEG, with its own
# validation threshold OPT_THR and its own CRC lambda LAM_OUTER) on BUS-BRA under several
# preprocessing variants, with the notebook's own evaluation functions (eval_external,
# _empirical, crc_degradation, uncertainty_scores). Run it once per checkpoint, in an
# evaluation-only session: CKPT_TAG_OVERRIDE = "<run tag>", SKIP_TRAIN_IF_CKPT = True,
# CKPT_DIR pointing to the attached checkpoint dataset.
#
# Variants (images only; masks are never modified):
#   raw         images as distributed (what the 23-run stress test of the article used)
#   clahe       CLAHE clip 2.0, 8x8 tiles -- the preprocessing used to build breast_bus_q1
#               (identical to clahe_copy() of the audit-uclm-fix-* notebooks, cell B)
#   histmatch   alternative normalisation: global histogram matching of each image to the
#               pooled grey-level histogram of the BUSI training images (which are CLAHE
#               images); a monotone, global intensity map, no local equalisation
#   clahe_clip1, clahe_clip4   optional sensitivity of the clip limit (set E2_VARIANTS)
# Output: {RESULTS_DIR}/e2_{RUN_TAG}.json  -> analysed by e2_analysis.py
# Cost: one inference pass over the 1,875 BUS-BRA images per variant (4 TTA views).
# =====================================================================================
import os, json, shutil
import numpy as np
import cv2
from pathlib import Path
from scipy.stats import spearmanr

E2_DATASET = "BUS-BRA"
E2_VARIANTS = ["raw", "clahe", "histmatch"]          # optional: + ["clahe_clip1", "clahe_clip4"]
E2_ROOT = f"{CKPT_DIR}/e2_preproc"
E2_RECAL = True                                      # also run crc_degradation (k target images)
_E2_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _e2_busi_reference_cdf():
    """Pooled grey-level CDF of the BUSI training images of this split (already CLAHE-equalised)."""
    h = np.zeros(256, np.float64)
    for f in sorted(os.listdir(TRAIN_IMG)):
        if f.lower().endswith(_E2_EXT):
            im = cv2.imread(os.path.join(TRAIN_IMG, f), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                h += np.bincount(im.ravel(), minlength=256)
    c = np.cumsum(h)
    return c / c[-1]


def _e2_transform(name):
    if name == "raw":
        return None
    if name.startswith("clahe"):
        clip = {"clahe": 2.0, "clahe_clip1": 1.0, "clahe_clip4": 4.0}[name]
        _cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        return _cl.apply
    if name == "histmatch":
        ref = _e2_busi_reference_cdf()

        def _hm(im):
            c = np.cumsum(np.bincount(im.ravel(), minlength=256)).astype(np.float64)
            lut = np.searchsorted(ref, c / c[-1], side="left").clip(0, 255).astype(np.uint8)
            return lut[im]
        return _hm
    raise ValueError(f"unknown variant {name}")


def _e2_copy(src, dst, fn):
    """Same walk as clahe_copy() of the audit notebooks: images transformed, other files copied."""
    n = 0
    for dp, _dirs, files in os.walk(src):
        out = Path(dst) / os.path.relpath(dp, src)
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            p = os.path.join(dp, f)
            if f.lower().endswith(_E2_EXT):
                im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    prm = [cv2.IMWRITE_JPEG_QUALITY, 100] if f.lower().endswith((".jpg", ".jpeg")) else []
                    cv2.imwrite(str(out / f), fn(im), prm)
                    n += 1
                    continue
            shutil.copy(p, out / f)
    # keep the metadata (bus_data.csv: patient identifiers) next to the images, as _copy_meta()
    for d_src in {os.path.dirname(src.rstrip("/")), src}:
        for f in os.listdir(d_src):
            if f.lower().endswith((".csv", ".xlsx", ".txt")):
                shutil.copy(os.path.join(d_src, f), os.path.dirname(str(dst).rstrip("/")))
    print(f"    [E2] {n} images -> {dst}")
    return str(dst)


E2_OUT = {"run_tag": RUN_TAG, "run": RUN_NAME, "seed": int(SEED), "dataset": E2_DATASET,
          "ckpt_seg": os.path.basename(CKPT_SEG), "seg_threshold": float(np.mean(OPT_THR)),
          "crc_lambda": float(np.mean(LAM_OUTER)), "alpha": float(CRC_ALPHA_FNR),
          "internal_dice": float(RESULTS.get("dice_img_mean", np.nan)), "variants": {}}
# raw BUS-BRA paths (cell 2 defines _BRA); in the audit notebooks, cell B re-points
# EXTERNAL_DATASETS to CLAHE copies, so never take the "raw" images from there.
_img_dir, _mask_dir = ((f"{_BRA}/Images", f"{_BRA}/Masks") if "_BRA" in globals()
                       else EXTERNAL_DATASETS[E2_DATASET])
assert "ext_clahe" not in _img_dir and "e2_preproc" not in _img_dir, f"[E2] {_img_dir} is not the raw image folder"
for _v in E2_VARIANTS:
    print(f"\n  [E2] {E2_DATASET} -- variant '{_v}'")
    _fn = _e2_transform(_v)
    _idir = _img_dir if _fn is None else _e2_copy(_img_dir, f"{E2_ROOT}/{_v}/Images", _fn)
    _r = eval_external(f"{E2_DATASET}-{_v}", _idir, _mask_dir)
    if _r is None:
        continue
    _c, _di = _r["cache"], _r["dice"]
    _a, _b, _f, _e, _h = seg_counts(_c["prob"], _c["gt"], _r["thr"])
    _us = uncertainty_scores(_c, _r["thr"])
    _rho = float(spearmanr(_us[U_SCORE], _di)[0])
    _row = {"n": int(_r["n"]), "dice": float(_di.mean()), "dice_sd_img": float(_di.std()),
            "dice_agg": float(aggregate_dice(_a, _b, _f) * 100), "empty_pct": float(_e.mean() * 100),
            "hd95_px": float(np.nanmean(_h)),
            "fnr0": float(_empirical(_c["prob"], _c["gt"], float(np.mean(LAM_OUTER)), "fnr")),
            "area0_pct": float(np.mean([(_c["prob"][j].astype(np.float32) > float(np.mean(LAM_OUTER))).mean()
                                        for j in range(len(_c["gt"]))]) * 100),
            "rho_deferral": _rho,
            "names": [str(s) for s in _c["name"]], "patients": [str(p) for p in _r["ds"].patients],
            "dice_per_image": [float(v) for v in _di]}
    if E2_RECAL:
        _row["crc_recalibration"] = crc_degradation(_r)
    E2_OUT["variants"][_v] = _row
    print(f"  [E2] {_v:<10} Dice {_row['dice']:.2f}  agg {_row['dice_agg']:.2f}  empty {_row['empty_pct']:.1f}%  "
          f"FNR0 {_row['fnr0']:.4f}  rho {_rho:+.3f}")
    del _r, _c
with open(f"{RESULTS_DIR}/e2_{RUN_TAG}.json", "w") as _fh:
    json.dump(E2_OUT, _fh, indent=1, default=float)
print(f"\n  [E2] -> {RESULTS_DIR}/e2_{RUN_TAG}.json")
