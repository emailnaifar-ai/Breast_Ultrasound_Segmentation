"""Module m1: distribution-aware reproducibility spectrum.

Every quantity is summarised on a scale that suits it (log, logit, Fisher z, variance-to-mean ratio), with intervals that
account for the estimated run variance; the image-sampling term uses the correlation of paired per-image results.

Inputs  : ../data/runs_extracted.json            (29 seed-identical retrainings, same extraction as analyze.py)
          ../data/external/run{1,2,5,6}/dice_par_image_test.csv  (per-image test Dice of 4 models, same 101 images)
          ../data/external/run{1,2,5,6}/test_results.json        (used only to identify the 4 models)
Outputs : ../results/m1_spectrum.json
          ../../figures/analysis/qq_panel.pdf (+ .png preview)

Run:  python -I -X utf8 m1_spectrum.py
Dependencies: numpy, scipy, matplotlib only. Every reported number is computed here from the inputs.
Grid constants below are copied from the retraining-notebook code (training notebook, session 2) and are
only used to count runs sitting on a grid edge; the script checks that every observed value lies on the grid.
"""
import csv
import itertools
import json
import os

import numpy as np
from scipy import optimize, stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
DATA = os.path.join(CODE, "data")
RES_PATH = os.path.join(CODE, "results", "m1_spectrum.json")
FIG = os.path.normpath(os.path.join(CODE, "..", "figures", "analysis"))
os.makedirs(FIG, exist_ok=True)
os.makedirs(os.path.dirname(RES_PATH), exist_ok=True)

SEED = 20261204          # base seed; quantity i uses default_rng(SEED + i)
B = 20000                # bootstrap replicates (resampling runs)
N_TEST = 101
ALPHA, POWER = 0.05, 0.80
Z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)   # 2.8016
EARLY_CUT = 98           # "early regime" definition of the article (stop_epoch <= 98)
CAP = 180                # EPOCHS = 180 in the retraining notebook: a run stopping at 180 is right-censored
GRIDS = {                # selection grids in the retraining notebook (used only to count edge hits)
    "segthr": dict(lo=0.10, hi=0.90, step=0.02, code="thr_grid = np.round(np.arange(0.10, 0.91, 0.02), 2)"),
    "lam": dict(lo=0.02, hi=0.98, step=0.02, code="THR_GRID = np.round(np.arange(0.02, 0.99, 0.02), 2)"),
    "clsthr": dict(lo=0.05, hi=0.95, step=0.01, code="CLS_THR_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)"),
    "T": dict(lo=0.05, hi=5.95, step=0.01,
              code="t_grid = concatenate([arange(0.05, 2.0, 0.01), arange(2.0, 6.0, 0.05)]) (step 0.01 below 2.0)"),
}

# ----------------------------------------------------------------- style (as analyze.py)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
    "legend.frameon": False,
})
PAGE = 7.16

# ----------------------------------------------------------------- data (same extraction as analyze.py)
D = json.load(open(os.path.join(DATA, "runs_extracted.json"), encoding="utf-8"))
RUN_IDS = list(D["runs29"].keys())
R = list(D["runs29"].values())
EX_IDS = list(D["extra"].keys())
EX = list(D["extra"].values())
N = len(R)


def arr(fn):
    out = []
    for r in R:
        try:
            v = fn(r)
        except (KeyError, TypeError):
            v = None
        out.append(np.nan if v is None else float(v))
    return np.array(out)


M = {
    "dice": arr(lambda r: r["dice_img"]), "dice_agg": arr(lambda r: r["dice_agg"]), "iou": arr(lambda r: r["iou_img"]),
    "hd95": arr(lambda r: r["hd95_px"]),
    "auc": arr(lambda r: r["auc"]), "acc": arr(lambda r: r["acc"]), "f1": arr(lambda r: r["f1"]),
    "ece_raw": arr(lambda r: r["ece_raw"]), "ece_cal": arr(lambda r: r["ece_cal"]),
    "rho_band": arr(lambda r: r["rho_test"]["band_frac"]), "eaurc": arr(lambda r: r["eaurc_test"]["band_frac_seg"]["eaurc"]),
    "dice90": arr(lambda r: r["rc_test"]["90"]["dice"]), "dice75": arr(lambda r: r["rc_test"]["75"]["dice"]),
    "fnr": arr(lambda r: r["crc_fnr_test"]), "area_out": arr(lambda r: r["area_outer"]),
    "gtcov": arr(lambda r: r["gt_coverage_outer"]), "lam": arr(lambda r: r["crc_lambda"]),
    "segthr": arr(lambda r: r["seg_threshold"]), "T": arr(lambda r: r["temperature"]),
    "clsthr": arr(lambda r: r["cls_threshold"]), "stop": arr(lambda r: r["stop_epoch"]),
    "nfail": arr(lambda r: r["n_fail20"]),
    "nll": arr(lambda r: r["edlT"]["nll"]), "brier": arr(lambda r: r["edlT"]["brier"]),
}
early = M["stop"] <= EARLY_CUT

# class: ratio = ratio-scale positive; correlation; threshold01 = bounded threshold in (0,1);
#        positive_grid = positive but grid-bounded (temperature); censored = censored time; count
SPECTRUM = [  # key, label, layer, kind, class
    ("dice", "Dice, per image (%)", "Overlap", "metric", "ratio"),
    ("dice_agg", "Dice, aggregate (%)", "Overlap", "metric", "ratio"),
    ("iou", "IoU, per image (%)", "Overlap", "metric", "ratio"),
    ("hd95", "HD95 (px)", "Boundary", "metric", "ratio"),
    ("auc", "Classification AUC", "Classification", "metric", "ratio"),
    ("acc", "Classification accuracy (%)", "Classification", "metric", "ratio"),
    ("f1", "Classification F1 (%)", "Classification", "metric", "ratio"),
    ("ece_raw", "ECE, before scaling", "Calibration", "metric", "ratio"),
    ("ece_cal", "ECE, after temperature", "Calibration", "metric", "ratio"),
    ("nll", "Classification NLL, after temperature", "Calibration", "metric", "ratio"),
    ("brier", "Classification Brier score, after temperature", "Calibration", "metric", "ratio"),
    ("rho_band", "Deferral score, Spearman rho", "Uncertainty", "metric", "correlation"),
    ("eaurc", "Deferral score, E-AURC", "Uncertainty", "metric", "ratio"),
    ("dice90", "Selective Dice, 90% cov. (%)", "Selective", "metric", "ratio"),
    ("dice75", "Selective Dice, 75% cov. (%)", "Selective", "metric", "ratio"),
    ("fnr", "CRC realized FNR", "Conformal", "metric", "ratio"),
    ("area_out", "CRC region area (%)", "Conformal", "metric", "ratio"),
    ("gtcov", "CRC lesion coverage (%)", "Conformal", "metric", "ratio"),
    ("nfail", "Gross failures (count)", "Failures", "metric", "count"),
    ("lam", "CRC threshold lambda", "Operating point", "param", "threshold01"),
    ("segthr", "Binarization threshold", "Operating point", "param", "threshold01"),
    ("T", "Temperature", "Operating point", "param", "positive_grid"),
    ("clsthr", "Decision threshold", "Operating point", "param", "threshold01"),
    ("stop", "Stopping epoch", "Operating point", "param", "censored"),
]


# ----------------------------------------------------------------- statistics helpers
def sd_(X):
    return X.std(axis=-1, ddof=1)


def cv_(X):
    return X.std(axis=-1, ddof=1) / np.abs(X.mean(axis=-1))


def vm_(X):
    return X.var(axis=-1, ddof=1) / X.mean(axis=-1)


def chi2_sd_ci(s, n):
    return [s * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)), s * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))]


def boot(x, stat, idx):
    """Percentile and BCa 95% CIs of stat(x) from run-resampling indices idx (B x n).
    BCa: bias correction z0 with half-ties (as scipy.stats.bootstrap), acceleration from the jackknife."""
    theta = float(stat(x[None, :])[0])
    tb = stat(x[idx])
    tb = tb[np.isfinite(tb)]
    pct = np.percentile(tb, [2.5, 97.5])
    prop = (np.sum(tb < theta) + np.sum(tb <= theta)) / (2.0 * len(tb))
    n = len(x)
    jk = stat(np.array([np.delete(x, i) for i in range(n)]))
    dj = jk.mean() - jk
    den = 6.0 * (dj ** 2).sum() ** 1.5
    a = float((dj ** 3).sum() / den) if den > 0 else 0.0
    if 0 < prop < 1:
        z0 = stats.norm.ppf(prop)
        zq = stats.norm.ppf([0.025, 0.975])
        adj = stats.norm.cdf(z0 + (z0 + zq) / (1 - a * (z0 + zq)))
        bca = np.percentile(tb, adj * 100)
    else:
        z0, bca = np.nan, [np.nan, np.nan]
    return dict(est=theta, ci_percentile=[float(pct[0]), float(pct[1])], ci_bca=[float(bca[0]), float(bca[1])],
                boot_median=float(np.median(tb)), z0=float(z0), accel=a), tb


def logit(p):
    return np.log(p / (1 - p))


def grid_info(x, g):
    k = (x - g["lo"]) / g["step"]
    on = (np.abs(k - np.round(k)) < 1e-6) & (x >= g["lo"] - 1e-9) & (x <= g["hi"] + 1e-9)
    vals, cnts = np.unique(np.round(x, 4), return_counts=True)
    return dict(grid=[g["lo"], g["hi"], g["step"]], grid_code=g["code"], n_on_grid=int(on.sum()),
                n_at_lower_edge=int(np.sum(np.abs(x - g["lo"]) < 1e-6)), n_at_upper_edge=int(np.sum(np.abs(x - g["hi"]) < 1e-6)),
                n_unique=int(len(vals)), mode=float(vals[np.argmax(cnts)]), mode_count=int(cnts.max()))


def fmt_p(p):
    if p < 0.001:
        return "p < 0.001"
    if p < 0.01:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"


# ----------------------------------------------------------------- 1. distribution-aware spectrum
spectrum, BOOT_SD = [], {}
for qi, (k, lab, layer, kind, cls) in enumerate(SPECTRUM):
    x_all = M[k]
    ok = ~np.isnan(x_all)
    x = x_all[ok]
    n = len(x)
    rng = np.random.default_rng(SEED + qi)
    idx = rng.integers(0, n, size=(B, n))
    s = float(x.std(ddof=1))
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    sw = stats.shapiro(x)
    bsd, tb_sd = boot(x, sd_, idx)
    BOOT_SD[k] = tb_sd
    row = dict(key=k, label=lab, layer=layer, kind=kind, scale_class=cls, n=n,
               missing_runs=[RUN_IDS[i] for i in np.where(~ok)[0]],
               mean=float(x.mean()), sd=s, sd_ci_chi2=chi2_sd_ci(s, n),
               sd_ci_boot_percentile=bsd["ci_percentile"], sd_ci_boot_bca=bsd["ci_bca"], sd_boot_median=bsd["boot_median"],
               sd_bca_z0=bsd["z0"], sd_bca_accel=bsd["accel"],
               median=float(med), mad_scaled=float(1.4826 * np.median(np.abs(x - med))), q1=float(q1), q3=float(q3),
               iqr=float(q3 - q1), min=float(x.min()), max=float(x.max()),
               skewness_G1=float(stats.skew(x, bias=False)), shapiro_W=float(sw.statistic), shapiro_p=float(sw.pvalue),
               early_mean=float(x[early[ok]].mean()), late_mean=float(x[~early[ok]].mean()))
    extra = {}
    if cls == "ratio":
        assert (x > 0).all()
        bcv, _ = boot(x, cv_, idx)
        lx = np.log(x)
        bsl, _ = boot(lx, sd_, idx)
        extra = dict(cv=bcv["est"], cv_ci_boot_percentile=bcv["ci_percentile"], cv_ci_boot_bca=bcv["ci_bca"],
                     sd_log=bsl["est"], sd_log_ci_boot_percentile=bsl["ci_percentile"], sd_log_ci_boot_bca=bsl["ci_bca"],
                     sd_log_ci_chi2=chi2_sd_ci(bsl["est"], n), shapiro_p_log=float(stats.shapiro(lx).pvalue),
                     skewness_G1_log=float(stats.skew(lx, bias=False)), geometric_mean=float(np.exp(lx.mean())))
    elif cls == "correlation":
        zx = np.arctanh(x)
        bz, _ = boot(zx, sd_, idx)
        extra = dict(cv=None, cv_note="not reported: a Spearman correlation is not ratio-scale",
                     sd_fisher_z=bz["est"], sd_fisher_z_ci_boot_percentile=bz["ci_percentile"], sd_fisher_z_ci_boot_bca=bz["ci_bca"],
                     sd_fisher_z_ci_chi2=chi2_sd_ci(bz["est"], n), mean_fisher_z=float(zx.mean()),
                     mean_back_transformed=float(np.tanh(zx.mean())), shapiro_p_fisher_z=float(stats.shapiro(zx).pvalue))
    elif cls == "threshold01":
        lx = logit(x)
        bl, _ = boot(lx, sd_, idx)
        extra = dict(cv=None, cv_note="not reported: bounded threshold on a selection grid in (0,1)",
                     sd_logit=bl["est"], sd_logit_ci_boot_percentile=bl["ci_percentile"], sd_logit_ci_boot_bca=bl["ci_bca"],
                     shapiro_p_logit=float(stats.shapiro(lx).pvalue), **grid_info(x, GRIDS[k]))
    elif cls == "positive_grid":
        lx = np.log(x)
        bl, _ = boot(lx, sd_, idx)
        extra = dict(cv=None, cv_note="not reported: positive but chosen on a bounded grid (lower edge 0.05)",
                     sd_log=bl["est"], sd_log_ci_boot_percentile=bl["ci_percentile"], sd_log_ci_boot_bca=bl["ci_bca"],
                     shapiro_p_log=float(stats.shapiro(lx).pvalue), **grid_info(x, GRIDS[k]))
    elif cls == "censored":
        assert x.max() == CAP, "stopping epochs exceed the assumed cap"
        extra = dict(cv=None, cv_note="not reported: right-censored at the epoch cap and bimodal",
                     cap=CAP, n_at_cap=int(np.sum(x == CAP)), n_early_le98=int(np.sum(x <= EARLY_CUT)),
                     n_late_gt98=int(np.sum(x > EARLY_CUT)), early_range=[float(x[x <= EARLY_CUT].min()), float(x[x <= EARLY_CUT].max())],
                     late_range=[float(x[x > EARLY_CUT].min()), float(x[x > EARLY_CUT].max())])
    elif cls == "count":
        bvm, _ = boot(x, vm_, idx)
        vals, cnts = np.unique(x, return_counts=True)
        extra = dict(cv=None, cv_note="not reported: small integer count; dispersion index given instead",
                     variance=float(x.var(ddof=1)), var_over_mean=bvm["est"], var_over_mean_ci_boot_percentile=bvm["ci_percentile"],
                     var_over_mean_ci_boot_bca=bvm["ci_bca"], value_counts={str(int(v)): int(c) for v, c in zip(vals, cnts)})
    row.update(extra)
    spectrum.append(row)
SP = {r["key"]: r for r in spectrum}

# ----------------------------------------------------------------- 2. detection thresholds
mult_known = {m: float(Z * np.sqrt(2.0 / m)) for m in (1, 3, 5)}


def t_mult(m, df):
    """delta / sigma at which a two-sided two-sample t test (alpha, power) is reached; ncp = delta / (sigma sqrt(2/m))."""
    tc = stats.t.ppf(1 - ALPHA / 2, df)

    def lower(ncp):  # P(T < -tc | ncp) = P(T > tc | -ncp); negligible far in the tail, where scipy can return nan
        v = stats.nct.sf(tc, df, -ncp)
        return v if np.isfinite(v) else 0.0

    f = lambda ncp: stats.nct.sf(tc, df, ncp) + lower(ncp) - POWER
    ncp = optimize.brentq(f, 1e-3, 30.0, xtol=1e-12)
    return float(ncp * np.sqrt(2.0 / m)), float(ncp), float(tc)


def t_power_mc(m, mult, reps=200000, seed=SEED + 2000):
    """Monte Carlo check of the noncentral-t solution: empirical power of the pooled two-sample t test."""
    g = np.random.default_rng(seed)
    a = g.standard_normal((reps, m)) + mult
    b = g.standard_normal((reps, m))
    sp = np.sqrt((a.var(1, ddof=1) + b.var(1, ddof=1)) / 2)
    t = (a.mean(1) - b.mean(1)) / (sp * np.sqrt(2.0 / m))
    return float(np.mean(np.abs(t) > stats.t.ppf(1 - ALPHA / 2, 2 * m - 2)))


T_MULT = {}
for m in (2, 3, 5, 10):
    mu_, ncp_, tc_ = t_mult(m, 2 * m - 2)
    T_MULT[str(m)] = dict(m=m, df=2 * m - 2, t_crit=tc_, ncp=ncp_, mdd_over_sigma=mu_,
                          ratio_to_known_sigma=mu_ / float(Z * np.sqrt(2.0 / m)), power_check_monte_carlo=t_power_mc(m, mu_))
detect = {}
for r in spectrum:
    if r["kind"] != "metric":
        continue
    k, s, n = r["key"], r["sd"], r["n"]
    c = Z * np.sqrt(2.0)
    d = dict(n=n, sd=s, mdd_known_sigma={str(m): mult_known[m] * s for m in (1, 3, 5)},
             mdd1_ci_chi2=[c * v for v in r["sd_ci_chi2"]], mdd1_ci_boot_percentile=[c * v for v in r["sd_ci_boot_percentile"]],
             mdd1_ci_boot_bca=[c * v for v in r["sd_ci_boot_bca"]],
             mdd_t_test={str(m): T_MULT[str(m)]["mdd_over_sigma"] * s for m in (2, 3, 5, 10)},
             shapiro_p=r["shapiro_p"], scale_class=r["scale_class"])
    # m = 1 is testable only if sigma is imported from an independent variance estimate (here: this audit, df = n - 1)
    mu1, ncp1, tc1 = t_mult(1, n - 1)
    d["mdd1_sigma_from_audit_t"] = dict(df=n - 1, mdd_over_sigma=mu1, mdd=mu1 * s)
    if r["scale_class"] == "ratio":   # multiplicative MDD on the log scale (relevant for skewed quantities)
        d["mdd_log_scale_factor"] = {str(m): float(np.exp(mult_known[m] * r["sd_log"])) for m in (1, 5)}
        d["mdd_log_scale_factor_t"] = {str(m): float(np.exp(T_MULT[str(m)]["mdd_over_sigma"] * r["sd_log"])) for m in (2, 5)}
    if r["scale_class"] == "correlation":
        d["mdd_fisher_z_known_sigma"] = {str(m): mult_known[m] * r["sd_fisher_z"] for m in (1, 5)}
    detect[k] = d
detection = dict(
    z_sum=float(Z), alpha=ALPHA, power=POWER, multipliers_known_sigma={str(m): v for m, v in mult_known.items()},
    t_test_multipliers=T_MULT,
    m1_note=("With m = 1 run per configuration the two compared configurations give df = 2m - 2 = 0, so sigma cannot be "
             "estimated from them and no t test exists. A single-run comparison can only be tested against a sigma "
             "imported from an independent variance study such as this audit (mdd1_sigma_from_audit_t, df = n - 1), "
             "or used for planning with sigma treated as known (mdd_known_sigma)."),
    per_quantity=detect)

# ----------------------------------------------------------------- 3. paired image-sampling term
EXT = ["run1", "run2", "run5", "run6"]
per_img, ext_info = {}, {}
for e in EXT:
    rows = list(csv.DictReader(open(os.path.join(DATA, "external", e, "dice_par_image_test.csv"), encoding="utf-8")))
    per_img[e] = {row["image"]: float(row["dice"]) for row in rows}
    tr = json.load(open(os.path.join(DATA, "external", e, "test_results.json"), encoding="utf-8"))
    v = np.array(list(per_img[e].values()))
    match = []
    for rid, rr in list(zip(RUN_IDS, R)) + list(zip(EX_IDS, EX)):
        same_d = abs(rr.get("dice_img", np.nan) - round(v.mean(), 2)) < 0.006
        same_t = rr.get("seg_threshold") is None or abs(rr["seg_threshold"] - tr["threshold"]) < 1e-6
        if same_d and same_t:
            match.append(dict(id=rid, set="runs29" if rid in D["runs29"] else "extra",
                              tag=rr.get("tag"), stop_epoch=rr.get("stop_epoch")))
    ext_info[e] = dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)), median=float(np.median(v)),
                       marginal_se=float(v.std(ddof=1) / np.sqrt(len(v))), run_name=tr["run"], seed=tr["seed"],
                       seg_threshold=tr["threshold"], temperature=tr["temperature"], matched_run=match)
names = sorted(per_img[EXT[0]])
assert all(sorted(per_img[e]) == names for e in EXT) and len(names) == N_TEST
X = {e: np.array([per_img[e][nm] for nm in names]) for e in EXT}
sigma_r = SP["dice"]["sd"]
pairs = []
for a, b in itertools.combinations(EXT, 2):
    xa, xb = X[a], X[b]
    dd = xa - xb
    s1, s2 = xa.std(ddof=1), xb.std(ddof=1)
    rp = stats.pearsonr(xa, xb)[0]
    rs = stats.spearmanr(xa, xb)[0]
    var_formula = (s1 ** 2 + s2 ** 2 - 2 * rp * s1 * s2) / N_TEST
    se = dd.std(ddof=1) / np.sqrt(N_TEST)
    sa = ext_info[a]["matched_run"][0]["set"] if ext_info[a]["matched_run"] else None
    sb = ext_info[b]["matched_run"][0]["set"] if ext_info[b]["matched_run"] else None
    pairs.append(dict(pair=f"{a}-{b}", stacks=f"{sa}/{sb}", pearson_r=float(rp), spearman_rho=float(rs), s1=float(s1), s2=float(s2),
                      mean_diff=float(dd.mean()), sd_diff=float(dd.std(ddof=1)), se_mean_diff=float(se),
                      var_formula=float(var_formula), se_formula=float(np.sqrt(var_formula)),
                      n_abs_diff_gt10=int(np.sum(np.abs(dd) > 10)), n_abs_diff_lt1=int(np.sum(np.abs(dd) < 1)),
                      sqrt2_sigma_r_over_se=float(np.sqrt(2) * sigma_r / se)))
se_all = np.array([p["se_mean_diff"] for p in pairs])
se_mean = float(se_all.mean())
same_stack = [p for p in pairs if p["stacks"] in ("runs29/runs29", "extra/extra")]
dice_img_sd_mean = float(np.nanmean(arr(lambda r: r["dice_img_sd"])))
marg_se_old = dice_img_sd_mean / np.sqrt(N_TEST)
kb = BOOT_SD["dice"] / se_mean
paired = dict(
    images=N_TEST, runs=ext_info, pairs=pairs,
    se_paired_mean=se_mean, se_paired_min=float(se_all.min()), se_paired_max=float(se_all.max()),
    se_paired_mean_same_stack=float(np.mean([p["se_mean_diff"] for p in same_stack])),
    pearson_r_mean=float(np.mean([p["pearson_r"] for p in pairs])),
    sigma_r_dice=sigma_r,
    kappa_paired=float(sigma_r / se_mean),
    kappa_paired_ci_boot_percentile_sigma_only=[float(v) for v in np.percentile(kb, [2.5, 97.5])],
    kappa_paired_same_stack=float(sigma_r / np.mean([p["se_mean_diff"] for p in same_stack])),
    kappa_paired_difference_scale=float(np.sqrt(2) * sigma_r / se_mean),
    marginal_old=dict(dice_img_sd_mean_29runs=dice_img_sd_mean, se_marginal=float(marg_se_old), kappa_marginal=float(sigma_r / marg_se_old),
                      se_paired_equivalent_if_r0=float(np.sqrt(2) * marg_se_old)),
    se_paired_over_marginal_diff_se=float(se_mean / (np.sqrt(2) * marg_se_old)),
    definitions=("se_mean_diff = SD(per-image differences)/sqrt(101); var_formula = (s1^2 + s2^2 - 2 r s1 s2)/n (identical "
                 "to se_mean_diff^2); kappa_paired = sigma_r / mean paired SE (same form as the article's kappa); "
                 "kappa_paired_difference_scale = sqrt(2) sigma_r / mean paired SE compares the training SD of a difference "
                 "between two single runs with the image-sampling SE of that same difference; marginal_old reproduces "
                 "the article's kappa from the mean per-image SD of the 29 runs. Because the 4 models share one "
                 "configuration, their per-image differences are pure training jitter: if that jitter were independent "
                 "across images, the run-to-run variance of a mean difference (2 sigma_r^2) would equal se_mean_diff^2, "
                 "so sqrt2_sigma_r_over_se near 1 indicates independence and values above 1 a run-level component shared "
                 "by all images. For two different methods the per-image differences also contain systematic method "
                 "effects, so the same-configuration paired SE is best read as a lower reference for the image term."),
)

# ----------------------------------------------------------------- 4. ranking-flip probability
def p_flip(delta, s1, s2, rho=0.0):
    return float(stats.norm.cdf(-delta / np.sqrt(s1 ** 2 + s2 ** 2 - 2 * rho * s1 * s2)))


dv = M["dice"]
flip = dict(formula="P_flip = Phi(-delta / sqrt(s1^2 + s2^2 - 2 rho s1 s2)); rho = correlation of the two configurations' run-level errors",
            sigma_r=sigma_r, cases=[])
for s2f in (1.0, 1.5):
    for delta in (1.0, 2.0):
        flip["cases"].append(dict(delta=delta, s1=sigma_r, s2=s2f * sigma_r, s2_over_sigma_r=s2f, rho=0.0,
                                  p_flip=p_flip(delta, sigma_r, s2f * sigma_r)))
pb = stats.norm.cdf(-1.0 / (BOOT_SD["dice"] * np.sqrt(2)))
pb15 = stats.norm.cdf(-1.0 / (BOOT_SD["dice"] * np.sqrt(1 + 1.5 ** 2)))
flip["p_flip_1pt_ci_boot_percentile"] = [float(v) for v in np.percentile(pb, [2.5, 97.5])]
flip["p_flip_1pt_ci_boot_bca_mapped"] = [p_flip(1.0, v, v) for v in SP["dice"]["sd_ci_boot_bca"]]
flip["p_flip_1pt_ci_chi2_mapped"] = [p_flip(1.0, v, v) for v in SP["dice"]["sd_ci_chi2"]]
flip["p_flip_1pt_s2_1.5_ci_boot_percentile"] = [float(v) for v in np.percentile(pb15, [2.5, 97.5])]
# distribution-free check: location-shift model, single runs drawn from the 29 observed values (pairs i != j)
emp = {}
for delta in (1.0, 2.0):
    diffs = np.array([dv[i] - dv[j] for i in range(N) for j in range(N) if i != j])
    emp[str(delta)] = float(np.mean(diffs < -delta) + 0.5 * np.mean(diffs == -delta))
flip["p_flip_empirical_shift_model"] = emp
flip["note"] = ("Bootstrap CI propagates only the uncertainty of sigma_r (runs resampled, B = 20000); the mapped BCa and "
                "chi-square intervals use the monotonicity of P_flip in sigma. The empirical value assumes a pure location "
                "shift of the observed 29-run Dice distribution.")

# ----------------------------------------------------------------- 5. Q-Q panel
QQ = [("dice", "Dice, per image (%)"), ("hd95", "HD95 (px)"), ("auc", "Classification AUC"), ("ece_cal", "ECE, after temperature"),
      ("eaurc", "Deferral E-AURC"), ("fnr", "CRC realized FNR"), ("lam", "CRC threshold λ"), ("stop", "Stopping epoch")]
rng_env = np.random.default_rng(SEED + 1000)
fig, axs = plt.subplots(2, 4, figsize=(PAGE, 3.9))
fig.subplots_adjust(left=0.072, right=0.99, bottom=0.105, top=0.865, wspace=0.36, hspace=0.62)  # exact 7.16 in width
qq_info = {}
for ax, (k, lab), letter in zip(axs.flat, QQ, "abcdefgh"):
    xa = M[k]
    ok = ~np.isnan(xa)
    xv, ev = xa[ok], early[ok]
    n = len(xv)
    order = np.argsort(xv, kind="stable")
    xs, es = xv[order], ev[order]
    osm, osr = stats.probplot(xv, dist="norm", fit=False)
    assert np.allclose(osr, xs)
    mu, sd = xv.mean(), xv.std(ddof=1)
    sim = np.sort(rng_env.standard_normal((5000, n)), axis=1)
    sim = (sim - sim.mean(1, keepdims=True)) / sim.std(1, ddof=1, keepdims=True)
    lo, hi = np.percentile(sim, [2.5, 97.5], axis=0)
    ax.fill_between(osm, mu + sd * lo, mu + sd * hi, color="#efeee9", lw=0, zorder=1)
    ax.plot(osm, mu + sd * osm, color=MUTED, lw=0.8, zorder=2)
    ax.scatter(osm[es], xs[es], s=11, color=ORANGE, edgecolor="white", linewidth=0.35, zorder=3)
    ax.scatter(osm[~es], xs[~es], s=11, color=BLUE, edgecolor="white", linewidth=0.35, zorder=3)
    p = SP[k]["shapiro_p"]
    ax.text(0.97, 0.04, f"Shapiro–Wilk\n{fmt_p(p)}, n = {n}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.3, color=INK2, linespacing=1.25)
    out_env = int(np.sum((xs < mu + sd * lo) | (xs > mu + sd * hi)))
    qq_info[k] = dict(n=n, shapiro_p=p, n_outside_envelope=out_env)
    if k == "stop":
        ax.axhline(CAP, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=2)
        ax.text(-2.3, CAP - 4, f"epoch cap ({CAP})", ha="left", va="top", fontsize=6.0, color=INK2)
    ax.set_title(f"({letter}) {lab}", loc="left", fontsize=7.5, pad=3)
    ax.set_xlim(-2.45, 2.45)
    ax.set_xticks([-2, -1, 0, 1, 2])
    if letter in "efgh":
        ax.set_xlabel("Normal quantile")
    if letter in "ae":
        ax.set_ylabel("Observed value")
handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=ORANGE, mec="white", mew=0.35, label=f"stopped by epoch {EARLY_CUT}"),
           Line2D([], [], marker="o", ls="", ms=3.6, color=BLUE, mec="white", mew=0.35, label="stopped later"),
           Line2D([], [], color=MUTED, lw=0.8, label="normal fit (mean, SD)"),
           Patch(color="#efeee9", label="95% pointwise envelope (normal, estimated parameters)")]
fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 0.995), handletextpad=0.4, columnspacing=1.6)
fig.savefig(os.path.join(FIG, "qq_panel.pdf"))   # no tight bbox: keeps the 7.16 in double-column width
fig.savefig(os.path.join(FIG, "qq_panel.png"), dpi=200)
plt.close(fig)


# ----------------------------------------------------------------- output
def tojson(o):
    if isinstance(o, dict):
        return {k: tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, np.ndarray):
        return [tojson(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return None if not np.isfinite(o) else o
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


out = dict(
    meta=dict(script="code/analysis/m1_spectrum.py", inputs=["code/data/runs_extracted.json",
                                                          "code/data/external/run{1,2,5,6}/dice_par_image_test.csv",
                                                          "code/data/external/run{1,2,5,6}/test_results.json"],
              n_runs=N, n_early=int(early.sum()), n_late=int((~early).sum()), bootstrap_B=B, seed_base=SEED,
              seed_rule="quantity i of the spectrum list uses numpy default_rng(seed_base + i); Q-Q envelope uses seed_base + 1000",
              bootstrap_ci="percentile and BCa (half-ties bias correction, jackknife acceleration), resampling runs with replacement",
              skewness="adjusted Fisher-Pearson G1 (scipy.stats.skew, bias=False)", mad="1.4826 * median|x - median|",
              iqr="numpy linear-interpolation quartiles", cap_epoch=CAP, early_cut=EARLY_CUT, grids=GRIDS),
    spectrum=spectrum, detection=detection, paired_image_sampling=paired, ranking_flip=flip,
    qq_figure=dict(pdf="figures/analysis/qq_panel.pdf", png="figures/analysis/qq_panel.png", panels=qq_info,
                   envelope="5000 simulated normal samples of size n, each standardized by its own mean and SD, pointwise 2.5-97.5%"),
)
json.dump(tojson(out), open(RES_PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ----------------------------------------------------------------- console summary
print(f"{'key':<10}{'n':>3}{'mean':>10}{'sd':>9}{'chi2 CI':>20}{'boot pct CI':>20}{'BCa CI':>20}{'skew':>7}{'SW p':>8}  extra")
for r in spectrum:
    f = lambda v: f"[{v[0]:.4g},{v[1]:.4g}]"
    ex = ""
    if r["scale_class"] == "ratio":
        ex = f"cv={r['cv']:.4f} {f(r['cv_ci_boot_bca'])} sdlog={r['sd_log']:.4f} SWlog={r['shapiro_p_log']:.3f}"
    elif r["scale_class"] == "correlation":
        ex = f"sdz={r['sd_fisher_z']:.4f} {f(r['sd_fisher_z_ci_boot_bca'])}"
    elif r["scale_class"] in ("threshold01", "positive_grid"):
        ex = (f"sdT={r.get('sd_logit', r.get('sd_log')):.4f} edges lo/hi={r['n_at_lower_edge']}/{r['n_at_upper_edge']} "
              f"on_grid={r['n_on_grid']} mode={r['mode']}x{r['mode_count']}")
    elif r["scale_class"] == "censored":
        ex = f"cap={r['n_at_cap']} early={r['n_early_le98']} iqr={r['iqr']}"
    elif r["scale_class"] == "count":
        ex = f"var={r['variance']:.3f} v/m={r['var_over_mean']:.3f} {f(r['var_over_mean_ci_boot_bca'])}"
    print(f"{r['key']:<10}{r['n']:>3}{r['mean']:>10.4g}{r['sd']:>9.4g}{f(r['sd_ci_chi2']):>20}{f(r['sd_ci_boot_percentile']):>20}"
          f"{f(r['sd_ci_boot_bca']):>20}{r['skewness_G1']:>7.2f}{r['shapiro_p']:>8.3f}  {ex}")
print("t multipliers", {m: round(v["mdd_over_sigma"], 4) for m, v in T_MULT.items()}, "known", {m: round(v, 4) for m, v in mult_known.items()})
for k in ("dice", "hd95", "auc", "ece_cal", "eaurc", "fnr"):
    d = detect[k]
    print(k, "MDD1", round(d["mdd_known_sigma"]["1"], 4), "BCa", [round(v, 4) for v in d["mdd1_ci_boot_bca"]],
          "t:", {m: round(v, 4) for m, v in d["mdd_t_test"].items()}, "audit-t m1", round(d["mdd1_sigma_from_audit_t"]["mdd"], 4))
for e, v in ext_info.items():
    print(e, round(v["mean"], 3), round(v["sd"], 3), [m_["id"] for m_ in v["matched_run"]])
for p_ in pairs:
    print(p_["pair"], p_["stacks"], "r=%.3f rho=%.3f sd_d=%.3f se=%.3f se_f=%.3f mean_d=%.3f" % (
        p_["pearson_r"], p_["spearman_rho"], p_["sd_diff"], p_["se_mean_diff"], p_["se_formula"], p_["mean_diff"]))
print("paired SE mean", se_mean, "kappa_paired", paired["kappa_paired"], paired["kappa_paired_ci_boot_percentile_sigma_only"],
      "diff-scale", paired["kappa_paired_difference_scale"], "old kappa", paired["marginal_old"]["kappa_marginal"])
print("flip", [(c["delta"], c["s2_over_sigma_r"], round(c["p_flip"], 4)) for c in flip["cases"]],
      flip["p_flip_1pt_ci_boot_percentile"], flip["p_flip_1pt_ci_boot_bca_mapped"], flip["p_flip_empirical_shift_model"])
print("qq", qq_info)
print("written", RES_PATH)
