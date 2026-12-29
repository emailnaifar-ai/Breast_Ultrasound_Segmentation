"""E3 -- nested conformal resampling and pixel-level rank analysis across retrainings.

Input: one compressed npz per run (written by e3_notebook_cell.py, float16 probability maps):
    probmaps_<tag>.npz with
      prob_val  (n_val, H, W) float16     prob_test (n_test, H, W) float16
      gt_val    bool, or uint8 packed along the last axis (np.packbits)   gt_test idem
      name_val, name_test  (str)          map_shape = (H, W)               [optional: tag, nb_crc_lambda]
All runs must share the same images (same split); they are aligned by name.

Three analyses (alpha = 0.10, B = 1, as in the article):

(a) Nested CRC resampling. The n_val + n_test images (202 in the article) are pooled and split
    P times (default 50) at random into a calibration half (n_cal = n_val) and an evaluation
    half, with the SAME partitions for every run (crossed design run x partition). For each run,
    partition and threshold grid: CRC lambda (Eq. 1 of the article), realised FNR on the evaluation
    half, FNR of the same lambda on all pooled images (removes evaluation sampling), region area
    and lesion coverage. Variance components from the two-way crossed random-effects ANOVA
    (method of moments, balanced): between-model (training), between-partition (data sampling),
    residual (model x partition), plus the test-sampling variance s^2/n_eval of the evaluation
    mean at fixed lambda. Two-way (rows and columns) bootstrap percentile intervals.
    The original partition (calibration = validation, evaluation = test) is reported separately.

(b) Pixel-level rank equivalence between every pair of runs: per-image Spearman correlation of
    pixel probabilities (on the region where either map exceeds 0.02, and on a random pixel
    subsample of the whole image); cross-fitted isotonic regression mapping run A onto run B
    (2-fold by image; R^2 of the monotone map against R^2 of the identity, and the share of the
    squared A-B discrepancy that a monotone map removes); overlap (Dice) of superlevel sets at
    MATCHED covered area versus at the SAME raw threshold; overlap of the two CRC regions; and
    the cost of transferring lambda from run A to run B (FNR and area of B at lambda_A).

(c) CRC threshold-grid sensitivity: fixed grids with steps 0.02 (paper), 0.01 and 0.005; a
    quantile grid that is uniform in covered area (levels 0.5 % to 60 % of the image in steps of
    0.25 %), built from the unlabeled maps of the pooled images (a symmetric function of the data,
    which preserves exchangeability; --qgrid-source cal uses the calibration maps only); and the
    exact grid (every float16 value). Exact and quantile grids make CRC invariant to monotone
    reparametrisations (Proposition 2 holds without the grid-resolution caveat).

Implementation: float16 probabilities are mapped to their uint16 bit patterns, which are
monotone in value for non-negative numbers (0 .. 0x3C00 = 1.0, 15361 codes); per-image
reverse-cumulative histograms of these codes give the FNR and area of ANY threshold exactly,
with the semantics of the notebook (pixel in region iff float(p) > t). The synthetic test checks
this against a verbatim copy of the notebook's _risk_curve / crc_threshold / _empirical.

Usage
  python -I -X utf8 e3_nested_crc_analysis.py --maps <dir with probmaps_*.npz> --out <dir>
         [--alpha 0.10] [--partitions 50] [--seed 20261204] [--pair-images all|test]
         [--max-pairs N] [--qgrid-source all|cal] [--boot 500]
  python -I -X utf8 e3_nested_crc_analysis.py --synthetic-test [--out <dir>]
Dependencies: numpy, scipy, matplotlib.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter
from scipy.optimize import isotonic_regression

HERE = os.path.dirname(os.path.abspath(__file__))
N_CODES = 15361                                   # float16 bit patterns 0x0000 .. 0x3C00 (= 1.0)
F16 = np.arange(N_CODES, dtype=np.uint16).view(np.float16).astype(np.float64)
SEED = 20261204


# ======================================================================= utilities
def to_codes(p):
    """float16 probabilities -> uint16 codes, monotone in value (negatives -> 0, >1/nan -> 1.0)."""
    p = np.asarray(p)
    if p.dtype != np.float16:
        p = p.astype(np.float16)
    c = p.view(np.uint16).astype(np.int32)
    c[c >= 0x8000] = 0
    np.minimum(c, N_CODES - 1, out=c)
    return c.astype(np.uint16)


def k_of(t):
    """index of the first code whose value is > t: pixel in {p > t} <=> code >= k_of(t)."""
    return np.searchsorted(F16, np.asarray(t, np.float64), side="right")


def _j(o):
    if isinstance(o, dict):
        return {str(k): _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _j(o.tolist())
    return o


def _unpack_gt(a, shape):
    a = np.asarray(a)
    if a.dtype == np.uint8 and a.shape[-1] != shape[-1]:
        return np.unpackbits(a, axis=-1, count=shape[-1]).astype(bool)
    return a.astype(bool)


class RunMaps:
    """Lazy access to one run's maps, re-ordered to a canonical image order."""

    def __init__(self, path):
        self.path = path
        z = np.load(path, allow_pickle=False)
        self.tag = str(z["tag"]) if "tag" in z.files else os.path.splitext(os.path.basename(path))[0].replace("probmaps_", "")
        self.names_val = [str(s) for s in z["name_val"]]
        self.names_test = [str(s) for s in z["name_test"]]
        self.nb_lambda = float(z["nb_crc_lambda"]) if "nb_crc_lambda" in z.files else None
        self.order = None

    def load(self):
        z = np.load(self.path, allow_pickle=False)
        shp = tuple(int(v) for v in z["map_shape"]) if "map_shape" in z.files else tuple(z["prob_val"].shape[1:])
        prob = np.concatenate([z["prob_val"], z["prob_test"]], 0).astype(np.float16)
        gt = np.concatenate([_unpack_gt(z["gt_val"], shp), _unpack_gt(z["gt_test"], shp)], 0)
        if self.order is not None:
            prob, gt = prob[self.order], gt[self.order]
        return prob, gt


def align_runs(runs):
    """Canonical order = validation names then test names of the first run; every run must hold
    the same validation and test sets."""
    v0, t0 = runs[0].names_val, runs[0].names_test
    canon = list(v0) + list(t0)
    for r in runs:
        if set(r.names_val) != set(v0) or set(r.names_test) != set(t0):
            raise ValueError(f"run {r.tag}: image sets differ from run {runs[0].tag}")
        pos = {n: i for i, n in enumerate(list(r.names_val) + list(r.names_test))}
        r.order = np.array([pos[n] for n in canon])
    return canon, len(v0)


# ======================================================================= per-run tables
def code_tables(prob, gt):
    """Per image: number of pixels (all / lesion) whose code is >= k, for k = 0..N_CODES."""
    n = len(prob)
    above_all = np.zeros((n, N_CODES + 1), np.int64)
    above_gt = np.zeros((n, N_CODES + 1), np.int64)
    gt_tot = np.zeros(n)
    for i in range(n):
        c = to_codes(prob[i]).ravel().astype(np.int64)
        g = gt[i].ravel()
        ca = np.bincount(c, minlength=N_CODES)
        cg = np.bincount(c[g], minlength=N_CODES)
        above_all[i, :N_CODES] = ca[::-1].cumsum()[::-1]
        above_gt[i, :N_CODES] = cg[::-1].cumsum()[::-1]
        gt_tot[i] = g.sum()
    npix = prob[0].size
    fnr = np.where(gt_tot[:, None] > 0, 1.0 - above_gt / np.maximum(gt_tot[:, None], 1), 0.0)
    area = above_all / npix
    return {"fnr": fnr, "area": area, "above_all": above_all, "npix": npix}


def quantile_grid(above_all, npix, idx, a_min=0.005, a_max=0.60, step=0.0025):
    """Thresholds whose pooled covered area over images `idx` is the largest area <= each level."""
    A = above_all[idx].sum(0) / (len(idx) * npix)             # non-increasing in k, A[0] = 1
    levels = np.arange(a_min, a_max + 1e-12, step)
    ks = np.searchsorted(-A, -levels, side="left")            # first k with A[k] <= level
    ks = ks[(ks >= 1) & (ks <= N_CODES)]
    return np.unique(F16[np.unique(ks) - 1])


def fixed_grids():
    return {"fixed_0.02": np.round(np.arange(0.02, 0.99, 0.02), 2),
            "fixed_0.01": np.round(np.arange(0.01, 0.995, 0.01), 2),
            "fixed_0.005": np.round(np.arange(0.005, 0.9951, 0.005), 3),
            "exact": F16[:-1].copy()}


GRIDS = ["fixed_0.02", "fixed_0.01", "fixed_0.005", "quantile_area", "exact"]


def crc_on_grid(fnr_tab, grid, cal, alpha, B=1.0):
    """CRC (Eq. 1): largest grid threshold whose inflated calibration risk is <= alpha; if none,
    the most conservative grid value (as crc_threshold of the notebook). Returns lambda, k, rhat, feasible."""
    ks = k_of(grid)
    L = fnr_tab[np.ix_(cal, ks)]
    n = len(cal)
    rhat = L.mean(0)
    ok = np.where((n * rhat + B) / (n + 1) <= alpha)[0]
    j = int(ok.max()) if len(ok) else 0
    return float(grid[j]), int(ks[j]), float(rhat[j]), bool(len(ok))


# ======================================================================= variance components
def two_way(Y):
    """Balanced two-way crossed random effects without replication (rows = runs, cols = partitions)."""
    R, P = Y.shape
    g = Y.mean(); mr = Y.mean(1); mp = Y.mean(0)
    ms_r = P * ((mr - g) ** 2).sum() / max(R - 1, 1)
    ms_p = R * ((mp - g) ** 2).sum() / max(P - 1, 1)
    ms_e = ((Y - mr[:, None] - mp[None, :] + g) ** 2).sum() / max((R - 1) * (P - 1), 1)
    return {"mean": g, "var_model": max(0.0, (ms_r - ms_e) / P), "var_partition": max(0.0, (ms_p - ms_e) / R),
            "var_residual": ms_e, "ms_model": ms_r, "ms_partition": ms_p, "ms_residual": ms_e}


def components_with_ci(Y, n_boot, rng):
    est = two_way(Y)
    R, P = Y.shape
    bs = {k: [] for k in ("var_model", "var_partition", "var_residual")}
    for _ in range(n_boot):
        rr = rng.integers(0, R, R); pp = rng.integers(0, P, P)
        e = two_way(Y[np.ix_(rr, pp)])
        for k in bs:
            bs[k].append(e[k])
    out = {"mean": est["mean"]}
    for k in bs:
        out[k] = est[k]
        out["sd_" + k[4:]] = float(np.sqrt(est[k]))
        lo, hi = np.percentile(np.sqrt(bs[k]), [2.5, 97.5]) if n_boot else (np.nan, np.nan)
        out["sd_" + k[4:] + "_ci95"] = [float(lo), float(hi)]
    tot = est["var_model"] + est["var_partition"] + est["var_residual"]
    out["share_model"] = est["var_model"] / tot if tot > 0 else np.nan
    out["share_partition"] = est["var_partition"] / tot if tot > 0 else np.nan
    out["share_residual"] = est["var_residual"] / tot if tot > 0 else np.nan
    return out


# ======================================================================= (a) + (c)
def nested_crc(runs, n_val, n_img, alpha, n_part, n_cal, rng_seed, qsrc, n_boot, log):
    rng = np.random.default_rng(rng_seed)
    parts = [(np.arange(n_val), np.arange(n_val, n_img))]          # partition 0 = original val -> test
    for _ in range(n_part):
        perm = rng.permutation(n_img)
        parts.append((np.sort(perm[:n_cal]), np.sort(perm[n_cal:])))
    fg = fixed_grids()
    R = len(runs); Pn = len(parts)
    keys = ["lambda", "fnr_eval", "fnr_pool", "area_eval", "cov_eval", "cal_risk", "feasible", "fnr_eval_se2",
            "area_eval_se2", "area_level_pool"]
    T = {g: {k: np.full((R, Pn), np.nan) for k in keys} for g in GRIDS}
    tables_lam = {}                                              # lambda per run for the pair analysis
    transfer = {g: [] for g in ("fixed_0.02", "exact")}
    fnr_tabs = []
    for r_i, run in enumerate(runs):
        t0 = time.time()
        prob, gt = run.load()
        tab = code_tables(prob, gt)
        del prob, gt
        fnr_tabs.append((tab["fnr"], tab["area"]))
        q_all = quantile_grid(tab["above_all"], tab["npix"], np.arange(n_img)) if qsrc == "all" else None
        for p_i, (cal, ev) in enumerate(parts):
            for g in GRIDS:
                grid = fg.get(g) if g != "quantile_area" else (
                    q_all if qsrc == "all" else quantile_grid(tab["above_all"], tab["npix"], cal))
                lam, k, rhat, feas = crc_on_grid(tab["fnr"], grid, cal, alpha)
                f_ev = tab["fnr"][ev, k]; a_ev = tab["area"][ev, k]
                T[g]["lambda"][r_i, p_i] = lam
                T[g]["fnr_eval"][r_i, p_i] = f_ev.mean()
                T[g]["fnr_pool"][r_i, p_i] = tab["fnr"][:, k].mean()
                T[g]["area_eval"][r_i, p_i] = a_ev.mean() * 100
                T[g]["cov_eval"][r_i, p_i] = (1 - f_ev.mean()) * 100
                T[g]["cal_risk"][r_i, p_i] = rhat
                T[g]["feasible"][r_i, p_i] = feas
                T[g]["fnr_eval_se2"][r_i, p_i] = f_ev.var(ddof=1) / len(ev)
                T[g]["area_eval_se2"][r_i, p_i] = (a_ev * 100).var(ddof=1) / len(ev)
                T[g]["area_level_pool"][r_i, p_i] = tab["area"][:, k].mean() * 100
        tables_lam[run.tag] = {g: float(T[g]["lambda"][r_i, 0]) for g in GRIDS}
        log(f"  [a] run {r_i + 1}/{R} {run.tag}: lambda(orig, 0.02 grid) = {T['fixed_0.02']['lambda'][r_i, 0]:.3f}"
            f"  FNR test = {T['fixed_0.02']['fnr_eval'][r_i, 0]:.4f}  ({time.time() - t0:.1f} s)")
    # threshold transfer on the original partition: run B evaluated at lambda of run A
    for g in transfer:
        for a in range(R):
            for b in range(R):
                if a == b:
                    continue
                lam_a = T[g]["lambda"][a, 0]
                k = int(k_of(lam_a))
                fnr_b, area_b = fnr_tabs[b]
                ev = parts[0][1]
                transfer[g].append({"from": runs[a].tag, "to": runs[b].tag, "lambda_from": lam_a,
                                    "lambda_own": T[g]["lambda"][b, 0],
                                    "fnr_test_transferred": fnr_b[ev, k].mean(), "fnr_test_own": T[g]["fnr_eval"][b, 0],
                                    "area_test_transferred": area_b[ev, k].mean() * 100,
                                    "area_test_own": T[g]["area_eval"][b, 0]})
    return parts, T, tables_lam, transfer


def summarise_nested(T, runs, alpha, n_boot, rng_seed):
    rng = np.random.default_rng(rng_seed + 1)
    out = {}
    for g in GRIDS:
        d = {}
        Y = {k: T[g][k][:, 1:] for k in T[g]}                     # resampled partitions only
        for k in ("lambda", "fnr_eval", "fnr_pool", "area_eval", "cal_risk"):
            if Y[k].shape[0] >= 2 and Y[k].shape[1] >= 2:
                d[k] = components_with_ci(Y[k], n_boot, rng)
        d["test_sampling_sd_fnr"] = float(np.sqrt(np.nanmean(Y["fnr_eval_se2"])))
        d["test_sampling_sd_area"] = float(np.sqrt(np.nanmean(Y["area_eval_se2"])))
        mfr = np.nanmean(Y["fnr_eval"], 1)
        d["guarantee_check"] = {
            "mean_fnr_over_partitions_per_run": dict(zip([r.tag for r in runs], mfr.tolist())),
            "runs_with_mean_fnr_above_alpha": int((mfr > alpha).sum()),
            "max_mean_fnr": float(mfr.max()),
            "mc_se_of_run_mean": float(np.nanmean(np.nanstd(Y["fnr_eval"], 1, ddof=1)) / np.sqrt(Y["fnr_eval"].shape[1])),
            "share_cells_fnr_above_alpha": float(np.nanmean(Y["fnr_eval"] > alpha)),
            "share_cells_infeasible": float(1 - np.nanmean(Y["feasible"]))}
        o = {k: T[g][k][:, 0] for k in ("lambda", "fnr_eval", "area_eval", "cov_eval", "area_level_pool")}
        d["original_partition_across_runs"] = {
            k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                "cv_pct": float(np.std(v, ddof=1) / abs(np.mean(v)) * 100) if len(v) > 1 and np.mean(v) != 0 else np.nan,
                "min": float(np.min(v)), "max": float(np.max(v))} for k, v in o.items()}
        out[g] = d
    # (c) grid sensitivity relative to the exact grid, all partitions
    sens = {}
    for g in GRIDS:
        dF = np.abs(T[g]["fnr_eval"] - T["exact"]["fnr_eval"])
        dA = np.abs(T[g]["area_eval"] - T["exact"]["area_eval"])
        sens[g] = {"mean_abs_dfnr_vs_exact": float(np.nanmean(dF)), "max_abs_dfnr_vs_exact": float(np.nanmax(dF)),
                   "mean_abs_darea_vs_exact_pts": float(np.nanmean(dA)), "max_abs_darea_vs_exact_pts": float(np.nanmax(dA)),
                   "share_cells_region_differs_from_exact": float(np.nanmean(dA > 1e-9))}
    return out, sens


# ======================================================================= (b) pixel-level pairs
def _dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def _level_k(codes, level):
    """first code k such that the pooled fraction of pixels with code >= k is <= level."""
    cnt = np.bincount(codes.ravel(), minlength=N_CODES)
    A = np.concatenate([cnt[::-1].cumsum()[::-1], [0]]) / codes.size
    return int(np.searchsorted(-A, -level, side="left")), A


def _iso_fit_predict(x_fit, y_fit, x_new):
    cf = to_codes(x_fit).astype(np.int64)
    s = np.bincount(cf, weights=y_fit.astype(np.float64), minlength=N_CODES)
    c = np.bincount(cf, minlength=N_CODES)
    u = np.nonzero(c)[0]
    fit = isotonic_regression(s[u] / c[u], weights=c[u].astype(float), increasing=True).x
    return np.interp(F16[to_codes(x_new).astype(np.int64)], F16[u], fit)


def pair_analysis(pa, ga, pb, gb, lam_a, lam_b, rng, roi_min=0.02, n_sub=4096, levels=(0.05, 0.10)):
    """pa, pb: (n, H, W) float16 maps of runs A and B on the same images; ga = gb = lesion masks."""
    n = len(pa)
    rho_roi, rho_full = np.full(n, np.nan), np.full(n, np.nan)
    ss = {"res": 0.0, "id": 0.0, "tot": 0.0, "n": 0}
    folds = [np.arange(0, n, 2), np.arange(1, n, 2)]
    xs, ys = [], []
    for i in range(n):
        x = pa[i].ravel().astype(np.float32); y = pb[i].ravel().astype(np.float32)
        roi = (x > roi_min) | (y > roi_min)
        if roi.sum() >= 10:
            rho_roi[i] = stats.spearmanr(x[roi], y[roi]).statistic
        sub = rng.choice(x.size, min(n_sub, x.size), replace=False)
        rho_full[i] = stats.spearmanr(x[sub], y[sub]).statistic
        xs.append(x[roi]); ys.append(y[roi])
    for f in range(2):
        fit_i, ev_i = folds[1 - f], folds[f]
        if len(fit_i) == 0 or len(ev_i) == 0:
            continue
        xf = np.concatenate([xs[i] for i in fit_i]); yf = np.concatenate([ys[i] for i in fit_i])
        xe = np.concatenate([xs[i] for i in ev_i]); ye = np.concatenate([ys[i] for i in ev_i])
        if len(xf) == 0 or len(xe) == 0:
            continue
        g = _iso_fit_predict(xf, yf, xe)
        ss["res"] += float(((ye - g) ** 2).sum()); ss["id"] += float(((ye - xe) ** 2).sum())
        ss["tot"] += float(((ye - ye.mean()) ** 2).sum()); ss["n"] += len(ye)
    ca, cb = to_codes(pa), to_codes(pb)
    out = {"spearman_roi_mean": float(np.nanmean(rho_roi)), "spearman_roi_median": float(np.nanmedian(rho_roi)),
           "spearman_roi_min": float(np.nanmin(rho_roi)), "spearman_full_mean": float(np.nanmean(rho_full)),
           "iso_r2_crossfit": 1 - ss["res"] / ss["tot"] if ss["tot"] > 0 else np.nan,
           "identity_r2": 1 - ss["id"] / ss["tot"] if ss["tot"] > 0 else np.nan,
           "share_discrepancy_removed_by_monotone_map": 1 - ss["res"] / ss["id"] if ss["id"] > 0 else np.nan,
           "n_roi_pixels": ss["n"]}
    # CRC regions and their area for matched-area comparisons
    ka, kb = int(k_of(lam_a)), int(k_of(lam_b))
    crc_a, crc_b = ca >= ka, cb >= kb
    crc_area = crc_a.mean()
    out["crc_region_dice_pooled"] = _dice(crc_a, crc_b)
    out["crc_region_dice_per_image_mean"] = float(np.mean([_dice(crc_a[i], crc_b[i]) for i in range(n)]))
    out["crc_area_a_pct"] = crc_area * 100; out["crc_area_b_pct"] = crc_b.mean() * 100
    for lab, lev in [("crc_area", crc_area)] + [(f"{v:.2f}", v) for v in levels]:
        kA, _ = _level_k(ca, lev); kB, _ = _level_k(cb, lev)
        ma, mb, ms = ca >= kA, cb >= kB, cb >= kA
        out[f"matched_area_{lab}"] = {
            "level_pct": lev * 100, "area_a_pct": ma.mean() * 100, "area_b_pct": mb.mean() * 100,
            "threshold_a": float(F16[kA - 1]) if kA > 0 else 0.0, "threshold_b": float(F16[kB - 1]) if kB > 0 else 0.0,
            "dice_matched_area": _dice(ma, mb), "dice_same_threshold": _dice(ma, ms),
            "area_b_at_threshold_a_pct": ms.mean() * 100}
    return out


def pairs_analysis(runs, lam_tab, img_idx, rng_seed, max_pairs, log):
    rng = np.random.default_rng(rng_seed + 2)
    R = len(runs)
    pairs = [(a, b) for a in range(R) for b in range(a + 1, R)]
    if max_pairs and len(pairs) > max_pairs:
        sel = np.sort(rng.choice(len(pairs), max_pairs, replace=False))
        pairs = [pairs[i] for i in sel]
    rows = []
    cache = {}
    for a, b in pairs:
        t0 = time.time()
        for k in (a, b):
            if k not in cache:
                for old in [c for c in cache if c not in (a, b)]:   # keep at most the two runs in use
                    cache.pop(old)
                p, g = runs[k].load()
                cache[k] = (p[img_idx], g[img_idx])
        (pa, ga), (pb, gb) = cache[a], cache[b]
        r = pair_analysis(pa, ga, pb, gb, lam_tab[runs[a].tag]["fixed_0.02"], lam_tab[runs[b].tag]["fixed_0.02"], rng)
        r.update({"run_a": runs[a].tag, "run_b": runs[b].tag})
        rows.append(r)
        log(f"  [b] pair {runs[a].tag} / {runs[b].tag}: Spearman(ROI) {r['spearman_roi_mean']:.3f}  "
            f"iso R2 {r['iso_r2_crossfit']:.3f} vs identity {r['identity_r2']:.3f}  "
            f"Dice matched {r['matched_area_crc_area']['dice_matched_area']:.3f} vs same-thr "
            f"{r['matched_area_crc_area']['dice_same_threshold']:.3f}  ({time.time() - t0:.1f} s)")
    return rows


def summarise_pairs(rows):
    if not rows:
        return {}
    def s(f):
        v = np.array([f(r) for r in rows], float)
        return {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
    out = {k: s(lambda r, k=k: r[k]) for k in ("spearman_roi_mean", "spearman_full_mean", "iso_r2_crossfit", "identity_r2",
                                                "share_discrepancy_removed_by_monotone_map", "crc_region_dice_pooled",
                                                "crc_region_dice_per_image_mean")}
    for lab in [k for k in rows[0] if k.startswith("matched_area_")]:
        out[lab] = {m: s(lambda r, m=m: r[lab][m]) for m in ("dice_matched_area", "dice_same_threshold", "area_b_at_threshold_a_pct")}
    out["n_pairs"] = len(rows)
    return out


# ======================================================================= figure
def make_figure(T, pair_rows, nested_sum, runs, alpha, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": "#c3c2b7",
        "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.5,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3), gridspec_kw={"width_ratios": [1.1, 1, 1.2]})
    # (a) FNR on the evaluation half across partitions, per run
    Y = T["fixed_0.02"]["fnr_eval"][:, 1:]
    rng = np.random.default_rng(0)
    for i in range(Y.shape[0]):
        ax[0].scatter(i + rng.uniform(-0.18, 0.18, Y.shape[1]), Y[i], s=4, color=BLUE, alpha=0.45, lw=0)
        ax[0].plot([i - 0.28, i + 0.28], [Y[i].mean()] * 2, color="#0b0b0b", lw=1.0)
    ax[0].axhline(alpha, color=ORANGE, lw=0.9, ls="--")
    ax[0].set_xticks(range(Y.shape[0])); ax[0].set_xticklabels([f"{i + 1}" for i in range(Y.shape[0])])
    ax[0].set_xlabel("Run"); ax[0].set_ylabel("Realized FNR (evaluation half)")
    ax[0].set_title("a  CRC over random partitions", loc="left", fontweight="bold")
    # (b) superlevel-set overlap: matched area vs same threshold
    if pair_rows:
        m = [r["matched_area_crc_area"]["dice_matched_area"] for r in pair_rows]
        s = [r["matched_area_crc_area"]["dice_same_threshold"] for r in pair_rows]
        for a_, b_ in zip(s, m):
            ax[1].plot([0, 1], [a_, b_], color="#898781", lw=0.5, alpha=0.6)
        ax[1].scatter(np.zeros(len(s)), s, s=10, color=ORANGE, zorder=3, lw=0)
        ax[1].scatter(np.ones(len(m)), m, s=10, color=BLUE, zorder=3, lw=0)
        ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["Same\nthreshold", "Matched\narea"])
        ax[1].set_xlim(-0.4, 1.4)
    ax[1].set_ylabel("Dice between runs' regions")
    ax[1].set_title("b  Superlevel-set overlap", loc="left", fontweight="bold")
    # (c) CV across runs on the original partition, by grid
    lab = {"fixed_0.02": "0.02", "fixed_0.01": "0.01", "fixed_0.005": "0.005", "quantile_area": "area-q", "exact": "exact"}
    x = np.arange(len(GRIDS)); w = 0.26
    vmax = 0.0
    for j, (k, c, nm) in enumerate([("lambda", ORANGE, "threshold"), ("area_eval", BLUE, "area"), ("fnr_eval", AQUA, "FNR")]):
        v = [nested_sum[g]["original_partition_across_runs"][k]["cv_pct"] for g in GRIDS]
        vmax = max(vmax, np.nanmax(v))
        ax[2].bar(x + (j - 1) * w, v, w, color=c, label=nm)
    ax[2].set_ylim(0, vmax * 1.32)
    ax[2].set_xticks(x); ax[2].set_xticklabels([lab[g] for g in GRIDS])
    ax[2].set_xlabel("Threshold grid"); ax[2].set_ylabel("CV across runs (%)")
    ax[2].legend(loc="upper center", ncol=3, handlelength=1.0, columnspacing=1.0)
    ax[2].set_title("c  Grid sensitivity", loc="left", fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(path + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path + ".png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# ======================================================================= driver
def run_analysis(maps_dir, out_dir, alpha=0.10, n_part=50, seed=SEED, pair_images="all", max_pairs=0,
                 qsrc="all", n_boot=500, figure=True, quiet=False):
    os.makedirs(out_dir, exist_ok=True)
    lines = []

    def log(s):
        lines.append(s)
        if not quiet:
            print(s, flush=True)

    files = sorted(glob.glob(os.path.join(maps_dir, "probmaps_*.npz")))
    if len(files) < 2:
        raise SystemExit(f"need >= 2 probmaps_*.npz files in {maps_dir}")
    runs = [RunMaps(f) for f in files]
    canon, n_val = align_runs(runs)
    n_img = len(canon)
    log(f"E3: {len(runs)} runs, {n_img} images ({n_val} validation + {n_img - n_val} test), alpha={alpha}, "
        f"{n_part} partitions, seed {seed}")
    parts, T, lam_tab, transfer = nested_crc(runs, n_val, n_img, alpha, n_part, n_val, seed, qsrc, n_boot, log)
    nested_sum, sens = summarise_nested(T, runs, alpha, n_boot, seed)
    # cross-check with lambda recorded by the notebook, if present
    nbchk = [{"run": r.tag, "nb_lambda": r.nb_lambda, "recomputed": lam_tab[r.tag]["fixed_0.02"]}
             for r in runs if r.nb_lambda is not None]
    img_idx = np.arange(n_img) if pair_images == "all" else np.arange(n_val, n_img)
    pair_rows = pairs_analysis(runs, lam_tab, img_idx, seed, max_pairs, log)
    pair_sum = summarise_pairs(pair_rows)
    tr = {}
    for g, rows in transfer.items():
        d_f = np.array([r["fnr_test_transferred"] - r["fnr_test_own"] for r in rows])
        d_a = np.array([r["area_test_transferred"] - r["area_test_own"] for r in rows])
        tr[g] = {"n_ordered_pairs": len(rows), "mean_abs_dfnr": float(np.mean(np.abs(d_f))),
                 "max_abs_dfnr": float(np.max(np.abs(d_f))), "share_transferred_fnr_above_alpha":
                 float(np.mean([r["fnr_test_transferred"] > alpha for r in rows])),
                 "mean_abs_darea_pts": float(np.mean(np.abs(d_a))), "rows": rows}
    res = {"config": {"maps_dir": maps_dir, "n_runs": len(runs), "runs": [r.tag for r in runs], "n_images": n_img,
                      "n_val": n_val, "alpha": alpha, "n_partitions": n_part, "n_cal": n_val, "seed": seed,
                      "qgrid_source": qsrc, "n_boot": n_boot, "pair_images": pair_images,
                      "grids": {g: (len(v) if g != "quantile_area" else "data-dependent") for g, v in
                                {**fixed_grids(), "quantile_area": []}.items()}},
           "a_nested_crc": nested_sum, "c_grid_sensitivity": sens, "lambda_transfer": tr,
           "b_pixel_rank_pairs": {"summary": pair_sum, "pairs": pair_rows},
           "notebook_lambda_check": nbchk}
    json.dump(_j(res), open(os.path.join(out_dir, "e3_results.json"), "w", encoding="utf-8"), indent=1)
    with open(os.path.join(out_dir, "e3_partition_table.csv"), "w", encoding="utf-8") as f:
        f.write("run,partition,grid,lambda,fnr_eval,fnr_pool,area_eval_pct,cal_risk,feasible\n")
        for g in GRIDS:
            for r_i, run in enumerate(runs):
                for p_i in range(len(parts)):
                    f.write(f"{run.tag},{'orig' if p_i == 0 else p_i},{g},{T[g]['lambda'][r_i, p_i]:.6g},"
                            f"{T[g]['fnr_eval'][r_i, p_i]:.6g},{T[g]['fnr_pool'][r_i, p_i]:.6g},"
                            f"{T[g]['area_eval'][r_i, p_i]:.6g},{T[g]['cal_risk'][r_i, p_i]:.6g},"
                            f"{int(T[g]['feasible'][r_i, p_i])}\n")
    if figure:
        make_figure(T, pair_rows, nested_sum, runs, alpha, os.path.join(out_dir, "e3_summary"))
    with open(os.path.join(out_dir, "e3_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return res, T


# ======================================================================= synthetic test
def _nb_risk_curve(prob, gt, thr_grid, kind):          # verbatim logic of the notebook (cell 17)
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


def _nb_crc_threshold(R, thr_grid, alpha, B=1.0, direction="desc"):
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


def _nb_empirical(prob, gt, lam, kind):
    vals = []
    for j in range(prob.shape[0]):
        p = prob[j].astype(np.float32) > lam
        G = gt[j]; tp_ = np.logical_and(p, G).sum()
        if kind == "fnr":
            vals.append(1.0 - tp_ / G.sum() if G.sum() > 0 else 0.0)
        else:
            vals.append(1.0 - tp_ / p.sum() if p.sum() > 0 else 1.0)
    return float(np.mean(vals))


TRANSFORMS = [(1.0, 0.0), (2.0, 1.0), (0.6, -0.8)]     # run r: z_r = a * z0 + b (+ noise): monotone in z0


def make_synthetic(out_dir, noise, n_img=40, size=64, n_val=20, seed=SEED):
    """3 runs x n_img images x size^2: a common latent logit map per image, each run applies a
    different increasing logit-affine transform (sharpening / flattening / shift) plus smooth noise."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    base = []
    for i in range(n_img):
        cy, cx = rng.uniform(0.3, 0.7, 2) * size
        ry, rx = rng.uniform(0.10, 0.28, 2) * size
        th = rng.uniform(0, np.pi)
        dy, dx = yy - cy, xx - cx
        u = (dx * np.cos(th) + dy * np.sin(th)) / rx
        v = (-dx * np.sin(th) + dy * np.cos(th)) / ry
        rr = np.sqrt(u ** 2 + v ** 2)
        gt = rr <= 1.0
        fld = gaussian_filter(rng.standard_normal((size, size)), 3.0); fld /= fld.std()
        z0 = rng.uniform(2.5, 7.0) * (1.0 - rr) + rng.uniform(0.5, 1.6) * fld - rng.uniform(0.0, 1.5)
        base.append((gt, z0))
    names = [f"img{i:03d}" for i in range(n_img)]
    for r, (a, b) in enumerate(TRANSFORMS):
        rng_r = np.random.default_rng([seed, r + 1])
        probs = []
        for gt, z0 in base:
            eps = gaussian_filter(rng_r.standard_normal((size, size)), 1.5)
            eps = eps / eps.std() * noise if noise > 0 else 0.0
            probs.append((1.0 / (1.0 + np.exp(-(a * z0 + b + eps)))).astype(np.float16))
        P = np.stack(probs); G = np.stack([g for g, _ in base])
        np.savez_compressed(os.path.join(out_dir, f"probmaps_synth_run{r + 1}.npz"),
                            prob_val=P[:n_val], gt_val=np.packbits(G[:n_val], axis=-1), name_val=np.array(names[:n_val]),
                            prob_test=P[n_val:], gt_test=np.packbits(G[n_val:], axis=-1), name_test=np.array(names[n_val:]),
                            map_shape=np.array([size, size]), tag=np.array(f"synth_run{r + 1}"))
    return out_dir


def synthetic_test(out_root, n_boot=200):
    """End-to-end check on synthetic maps (3 runs x 40 images x 64 x 64)."""
    t0 = time.time()
    report = {}
    alpha = 0.10
    # -- 1. noisy monotone distortion: full pipeline
    d1 = make_synthetic(os.path.join(out_root, "maps_noisy"), noise=0.25)
    res1, T1 = run_analysis(d1, os.path.join(out_root, "out_noisy"), alpha=alpha, n_part=50, n_boot=n_boot, quiet=True)
    # -- 2. exactness of the code-histogram CRC against the notebook's own functions
    runs = [RunMaps(f) for f in sorted(glob.glob(os.path.join(d1, "probmaps_*.npz")))]
    canon, n_val = align_runs(runs)
    grid = np.round(np.arange(0.02, 0.99, 0.02), 2)
    chk = []
    for i, r in enumerate(runs):
        prob, gt = r.load()
        Rv = _nb_risk_curve(prob[:n_val], gt[:n_val], grid, "fnr")
        lam_nb, _, _ = _nb_crc_threshold(Rv, grid, alpha, direction="desc")
        fnr_nb = _nb_empirical(prob[n_val:], gt[n_val:], lam_nb, "fnr")
        chk.append({"run": r.tag, "lambda_notebook": lam_nb, "lambda_fast": float(T1["fixed_0.02"]["lambda"][i, 0]),
                    "fnr_notebook": fnr_nb, "fnr_fast": float(T1["fixed_0.02"]["fnr_eval"][i, 0])})
    exact_ok = all(c["lambda_notebook"] == c["lambda_fast"] and abs(c["fnr_notebook"] - c["fnr_fast"]) < 1e-12 for c in chk)
    report["notebook_equivalence"] = {"ok": exact_ok, "rows": chk}
    # -- 3. pure monotone distortion (no noise): invariance of exact / quantile grids
    d2 = make_synthetic(os.path.join(out_root, "maps_noise_free"), noise=0.0)
    res2, T2 = run_analysis(d2, os.path.join(out_root, "out_noise_free"), alpha=alpha, n_part=50, n_boot=n_boot,
                            quiet=True, figure=False)
    inv = {}
    for g in GRIDS:
        F = T2[g]["fnr_eval"]; A = T2[g]["area_eval"]
        inv[g] = {"max_across_run_range_fnr": float(np.max(F.max(0) - F.min(0))),
                  "max_across_run_range_area_pts": float(np.max(A.max(0) - A.min(0))),
                  "lambda_orig_by_run": T2[g]["lambda"][:, 0].tolist()}
    report["noise_free_invariance"] = inv
    # -- 4. headline numbers of the noisy run
    a = res1["a_nested_crc"]["fixed_0.02"]
    b = res1["b_pixel_rank_pairs"]["summary"]
    report["noisy"] = {
        "lambda_orig_by_run": T1["fixed_0.02"]["lambda"][:, 0].tolist(),
        "fnr_test_orig_by_run": T1["fixed_0.02"]["fnr_eval"][:, 0].tolist(),
        "area_test_orig_by_run": T1["fixed_0.02"]["area_eval"][:, 0].tolist(),
        "cv_pct_orig": {k: a["original_partition_across_runs"][k]["cv_pct"] for k in ("lambda", "area_eval", "fnr_eval")},
        "fnr_eval_components_sd": {k: a["fnr_eval"][k] for k in ("mean", "sd_model", "sd_partition", "sd_residual",
                                                                    "share_model", "share_partition")},
        "lambda_components_sd": {k: a["lambda"][k] for k in ("mean", "sd_model", "sd_partition", "sd_residual")},
        "test_sampling_sd_fnr": a["test_sampling_sd_fnr"],
        "guarantee": {k: a["guarantee_check"][k] for k in ("mean_fnr_over_partitions_per_run", "max_mean_fnr",
                                                           "mc_se_of_run_mean", "share_cells_fnr_above_alpha")},
        "pairs": {k: b[k] for k in ("spearman_roi_mean", "spearman_full_mean", "iso_r2_crossfit", "identity_r2",
                                    "share_discrepancy_removed_by_monotone_map", "crc_region_dice_pooled",
                                    "matched_area_crc_area")},
        "grid_sensitivity": res1["c_grid_sensitivity"],
        "lambda_transfer_fixed_0.02": {k: v for k, v in res1["lambda_transfer"]["fixed_0.02"].items() if k != "rows"}}
    # -- 5. assertions
    checks = {
        "fast CRC == notebook CRC (lambda and test FNR, 3 runs)": exact_ok,
        "lambda differs across runs (CV > 5 x area CV)":
            report["noisy"]["cv_pct_orig"]["lambda"] > 5 * report["noisy"]["cv_pct_orig"]["area_eval"],
        "per-image Spearman (ROI) > 0.8 for every pair": b["spearman_roi_mean"]["min"] > 0.8,
        "isotonic R2 > identity R2 for every pair": all(r["iso_r2_crossfit"] > r["identity_r2"]
                                                        for r in res1["b_pixel_rank_pairs"]["pairs"]),
        "matched-area overlap > same-threshold overlap for every pair": all(
            r["matched_area_crc_area"]["dice_matched_area"] > r["matched_area_crc_area"]["dice_same_threshold"]
            for r in res1["b_pixel_rank_pairs"]["pairs"]),
        "noise-free: exact grid gives the same FNR in every run (<= 2e-3)": inv["exact"]["max_across_run_range_fnr"] <= 2e-3,
        "noise-free: quantile grid gives the same FNR in every run (<= 2e-3)":
            inv["quantile_area"]["max_across_run_range_fnr"] <= 2e-3,
        "noise-free: fixed 0.02 grid is not invariant (range > exact range)":
            inv["fixed_0.02"]["max_across_run_range_fnr"] > inv["exact"]["max_across_run_range_fnr"],
        "outputs written": all(os.path.exists(os.path.join(out_root, "out_noisy", f)) for f in
                               ("e3_results.json", "e3_partition_table.csv", "e3_summary.png", "e3_summary.pdf")),
    }
    report["checks"] = checks
    report["all_checks_passed"] = all(checks.values())
    report["runtime_s"] = time.time() - t0
    json.dump(_j(report), open(os.path.join(out_root, "synthetic_test_report.json"), "w", encoding="utf-8"), indent=1)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps"); ap.add_argument("--out")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--partitions", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pair-images", choices=["all", "test"], default="all")
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = every pair")
    ap.add_argument("--qgrid-source", choices=["all", "cal"], default="all")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--synthetic-test", action="store_true")
    a = ap.parse_args()
    if a.synthetic_test:
        out = a.out or os.path.join(HERE, "e3_synthetic_test")
        rep = synthetic_test(out)
        print(json.dumps(_j({k: rep[k] for k in ("checks", "all_checks_passed", "runtime_s")}), indent=1))
        print(json.dumps(_j(rep["noisy"]), indent=1))
        print(json.dumps(_j(rep["noise_free_invariance"]), indent=1))
        if not rep["all_checks_passed"]:
            raise SystemExit("synthetic test FAILED")
        return
    if not a.maps or not a.out:
        ap.error("--maps and --out are required (or use --synthetic-test)")
    run_analysis(a.maps, a.out, a.alpha, a.partitions, a.seed, a.pair_images, a.max_pairs, a.qgrid_source, a.boot)


if __name__ == "__main__":
    main()
