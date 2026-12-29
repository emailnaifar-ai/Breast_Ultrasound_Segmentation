"""M7 - paired external evaluation: preprocessing (CLAHE) effect on the SAME models.

23 runs were evaluated on BUS-BRA without the training-time CLAHE. The effect of the preprocessing is estimated here on
the same models evaluated without and with CLAHE, so that preprocessing and model membership are not confounded.

Inputs (all read, nothing typed by hand):
  data/runs5.json                       5 audit models, BUS-BRA without ("sans") and with ("avec") CLAHE.
                                        Its BUS-UCLM fields come from a faulty mask reading: NOT used.
  data/uclm_corrige.json                corrected BUS-UCLM values (264 lesions), models 1, 2, 5, 6.
  data/external/run{1,2,5,6}/resultats_audit_q1.json
                                        same notebooks: both conditions, both datasets (Dice, curves,
                                        CRC recalibration with k target images).
  data/external/run{1,2,5,6}/external_seg.json
                                        CRC recalibration (with-CLAHE condition, the last one saved).
  data/external/run{1,2,5,6}/test_results.json   internal test Dice of each model.
  data/runs_extracted.json              29 runs + 6 extra; "busbra_noclahe" for 23 runs.
  optional: notebook text outputs (audit-uclm-fix-*.ipynb.txt) for a cross-check of the corrected
            BUS-UCLM values; directory given by env var M7_NBTEXT, or the default below; skipped if absent.
Outputs:
  results/m7_external_paired.json
  ../figures/analysis/m7_external_paired.pdf (+ .png preview)

Run:  python -I -X utf8 m7_external_paired.py      (numpy, scipy, matplotlib only)
"""
import itertools
import json
import os
import re

import numpy as np
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "..", "figures", "analysis")
os.makedirs(FIG, exist_ok=True)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

SEED = 2026
B = 20000
ALPHA = 0.10          # CRC target FNR used in all notebooks
CRC_B = 1.0           # loss bound B of the CRC rule (n*Rhat + B)/(n+1) <= alpha (notebook crc_threshold)
N_REP = 20            # draws per k in the notebook function crc_degradation(n_rep=20); fnr_sd = np.std (ddof=0)

NBTEXT_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "nbtext")
NBTEXT = os.environ.get("M7_NBTEXT", NBTEXT_DEFAULT)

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
COL, PAGE = 3.5, 7.16


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom")


def load(*p):
    return json.load(open(os.path.join(*p), encoding="utf-8"))


# ----------------------------------------------------------------- statistics helpers
def desc(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    s = x.std(ddof=1)
    lo = s * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1))
    hi = s * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    return dict(n=n, mean=x.mean(), sd=s, sd_ci_chi2=[lo, hi], min=x.min(), max=x.max(), values=x.tolist())


def paired_t(a, b):
    """a - b, t-based 95% CI; also the exact Wilcoxon signed-rank p (min. attainable p reported)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    m, s = d.mean(), d.std(ddof=1)
    se = s / np.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    t = m / se
    p = 2 * stats.t.sf(abs(t), n - 1)
    try:
        w = stats.wilcoxon(a, b, method="exact")
        pw = float(w.pvalue)
    except Exception:  # noqa: BLE001
        pw = None
    return dict(n=n, mean_diff=m, sd_diff=s, se=se, ci95=[m - tc * se, m + tc * se], t=t, df=n - 1, p=p,
                wilcoxon_exact_p=pw, wilcoxon_min_attainable_p=2.0 / 2 ** n, n_positive=int((d > 0).sum()),
                diffs=d.tolist())


def pitman_morgan(x, y):
    """Test of equal variances for PAIRED samples x, y (same units).
    Ratio = var(x)/var(y). t = r(x+y, x-y) sqrt(n-2)/sqrt(1-r^2), df = n-2.
    CI of the variance ratio by inverting t = (F/theta - 1) sqrt(n-2) / (2 sqrt(F/theta (1 - r_xy^2)))."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    F = x.var(ddof=1) / y.var(ddof=1)
    r_xy = np.corrcoef(x, y)[0, 1]
    r_sd = np.corrcoef(x + y, x - y)[0, 1]
    df = n - 2
    t = r_sd * np.sqrt(df) / np.sqrt(1 - r_sd ** 2)
    t_alt = (F - 1) * np.sqrt(df) / (2 * np.sqrt(F * (1 - r_xy ** 2)))
    assert abs(t - t_alt) < 1e-6 * max(1, abs(t)), (t, t_alt)
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(0.975, df)
    K = 1 + 2 * tc ** 2 * (1 - r_xy ** 2) / df
    root = np.sqrt(K ** 2 - 1)
    lo, hi = F / (K + root), F / (K - root)
    return dict(n=n, var_ratio=F, sd_ratio=np.sqrt(F), r_xy=r_xy, r_sum_diff=r_sd, t=t, df=df, p=p,
                var_ratio_ci95=[lo, hi], sd_ratio_ci95=[np.sqrt(lo), np.sqrt(hi)])


def exact_paired_boot_sd_ratio(x, y):
    """Exact (fully enumerated) nonparametric bootstrap of SD(x)/SD(y), resampling models (pairs kept)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    idx = np.array(list(itertools.product(range(n), repeat=n)))
    sx, sy = x[idx].std(1, ddof=1), y[idx].std(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = sx / sy
    ok = np.isfinite(r) & (sy > 0)
    rv = r[ok]
    q = np.quantile(rv, [0.025, 0.5, 0.975])
    return dict(n_models=n, n_resamples=len(idx), n_degenerate=int((~ok).sum()), percentile_ci95=[q[0], q[2]],
                median=q[1], p_ratio_le_1=float((rv <= 1).mean()), p_ratio_le_2=float((rv <= 2).mean()),
                n_distinct_values=int(len(np.unique(np.round(rv, 10)))),
                ci_width_log10=float(np.log10(q[2]) - np.log10(q[0])))


def jackknife_sd_ratio(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    return [float(np.delete(x, i).std(ddof=1) / np.delete(y, i).std(ddof=1)) for i in range(n)]


def f_test(x, y):
    """Unpaired F-test of var(x)/var(y) with 95% CI of the variance ratio from the F distribution."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d1, d2 = len(x) - 1, len(y) - 1
    F = x.var(ddof=1) / y.var(ddof=1)
    p = 2 * min(stats.f.cdf(F, d1, d2), stats.f.sf(F, d1, d2))
    lo, hi = F / stats.f.ppf(0.975, d1, d2), F / stats.f.ppf(0.025, d1, d2)
    bf = stats.levene(x, y, center="median")
    return dict(n1=len(x), n2=len(y), var_ratio=F, sd_ratio=np.sqrt(F), df=[d1, d2], p_F=p,
                var_ratio_ci95_F=[lo, hi], sd_ratio_ci95_F=[np.sqrt(lo), np.sqrt(hi)],
                brown_forsythe_W=float(bf.statistic), brown_forsythe_p=float(bf.pvalue))


def boot_unpaired_sd_ratio(x, y, rng):
    """Independent resampling within each group; SD(x*)/SD(y*). Degenerate y* (all equal) -> excluded."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ix = rng.integers(0, len(x), size=(B, len(x)))
    iy = rng.integers(0, len(y), size=(B, len(y)))
    sx, sy = x[ix].std(1, ddof=1), y[iy].std(1, ddof=1)
    ok = sy > 0
    r = sx[ok] / sy[ok]
    q = np.quantile(r, [0.025, 0.5, 0.975])
    return dict(B=B, seed=SEED, n_degenerate=int((~ok).sum()), sd_ratio_ci95=[q[0], q[2]], median=q[1],
                var_ratio_ci95=[q[0] ** 2, q[2] ** 2], p_sd_ratio_le_1=float((r <= 1).mean()))


def spearman_boot(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho, p = stats.spearmanr(x, y)
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    rx = stats.rankdata(x[idx], axis=1)
    ry = stats.rankdata(y[idx], axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    ok = den > 0
    rb = (rx * ry).sum(1)[ok] / den[ok]
    q = np.quantile(rb, [0.025, 0.975])
    return dict(n=n, rho=rho, p=p, boot_ci95=[q[0], q[1]], B=B, seed=SEED, n_degenerate=int((~ok).sum()))


# ----------------------------------------------------------------- data
R5 = load(DATA, "runs5.json")
UC = load(DATA, "uclm_corrige.json")["modeles"]
DX = load(DATA, "runs_extracted.json")
RUNS29, EXTRA = DX["runs29"], DX["extra"]
EXT_IDS = ["1", "2", "5", "6"]
EXT = {}
for m in EXT_IDS:
    d = os.path.join(DATA, "external", "run" + m)
    EXT[m] = dict(q1=load(d, "resultats_audit_q1.json"), seg=load(d, "external_seg.json"), tr=load(d, "test_results.json"))
COND = {"noclahe": "externe_sans_clahe", "clahe": "externe_avec_clahe"}
DS = ["BUS-BRA", "BUS-UCLM"]
COVS = ["90", "75"]

res = {"meta": dict(alpha=ALPHA, crc_B=CRC_B, n_rep_per_k=N_REP, seed=SEED, bootstrap_B=B,
                    notes=["runs5.json BUS-UCLM fields not used (faulty mask reading)",
                           "paired difference = with CLAHE minus without CLAHE",
                           "SD ratio in the paired section = SD(without CLAHE)/SD(with CLAHE) unless stated",
                           "k = 0: BUSI-calibrated CRC threshold transferred without reweighting (covariate shift); "
                           "k > 0: lambda recalibrated on k labelled target images, mean over 20 patient-grouped draws"])}


# ---------- model identity: match by internal Dice (2 dp) and BUS-BRA no-CLAHE Dice (2 dp)
def find_run(internal, ext_noclahe):
    hits = []
    for src, dd in [("runs29", RUNS29), ("extra", EXTRA)]:
        for k, r in dd.items():
            b = r.get("busbra_noclahe")
            if abs(r["dice_img"] - internal) < 0.006 and b and abs(b["dice"] - ext_noclahe) < 0.006:
                hits.append(dict(source=src, notebook=k, tag=r.get("tag"), stop_epoch=r["stop_epoch"],
                                 crc_lambda=r.get("crc_lambda")))
    return hits


M5 = sorted(R5, key=int)
model_map = {}
for m in M5:
    h = find_run(R5[m]["test"], R5[m]["BUS-BRA_sans_curve"]["100"])
    assert len(h) == 1, (m, h)
    model_map["runs5_" + m] = h[0]
ext_to_r5 = {}
for m in EXT_IDS:
    q = EXT[m]["q1"]
    i_d = EXT[m]["tr"]["dice_img_mean"]
    e_d = q[COND["noclahe"]]["external_meta"]["BUS-BRA"]["dice"]
    match = [k for k in M5 if abs(R5[k]["test"] - i_d) < 0.006 and abs(R5[k]["BUS-BRA_sans_curve"]["100"] - e_d) < 0.006]
    ext_to_r5[m] = match[0] if match else None
    h = find_run(round(i_d, 2), round(e_d, 2))
    assert len(h) == 1, (m, h)
    model_map["external_run" + m] = dict(h[0], runs5_key=ext_to_r5[m])
res["model_map"] = model_map
STACK = {m: ("older stack (one of the 29 runs)" if model_map["runs5_" + m]["source"] == "runs29" else
             "newer stack (" + str(model_map["runs5_" + m]["tag"]) + ")") for m in M5}

# ---------- cross-checks between sources
cc = {"runs5_vs_external_json": [], "uclm_corrige_vs_external_json": [], "external_seg_vs_q1_clahe": [], "nbtext": None}
for m in EXT_IDS:
    q = EXT[m]["q1"]
    k5 = ext_to_r5[m]
    if k5 is not None:
        for c, tag in [("noclahe", "sans"), ("clahe", "avec")]:
            a = q[COND[c]]["external_meta"]["BUS-BRA"]["dice"]
            b = R5[k5]["BUS-BRA_%s_curve" % tag]["100"]
            fa = q[COND[c]]["external"]["BUS-BRA"][0]["fnr"]
            fb = R5[k5]["BUS-BRA_%s_fnr0" % tag]
            cc["runs5_vs_external_json"].append(dict(model=m, cond=c, dice_q1=a, dice_runs5=b, fnr0_q1=fa, fnr0_runs5=fb,
                                                     ok=bool(abs(a - b) < 0.006 and abs(fa - fb) < 6e-5)))
    u = UC[m]
    qa = q[COND["clahe"]]
    curve = {str(int(round(c_["coverage"] * 100))): c_["dice"] for c_ in qa["external_selective"]["BUS-UCLM"]["curve"]}
    ok_curve = all(abs(curve[k] - v) < 0.006 for k, v in u["BUS-UCLM_avec_curve"].items())
    ok_fnr = (abs(q[COND["noclahe"]]["external"]["BUS-UCLM"][0]["fnr"] - u["BUS-UCLM_sans_fnr0"]) < 6e-5 and
              abs(qa["external"]["BUS-UCLM"][0]["fnr"] - u["BUS-UCLM_avec_fnr0"]) < 6e-5 and
              abs(q[COND["noclahe"]]["external"]["BUS-BRA"][0]["fnr"] - u["BUS-BRA_sans_fnr0"]) < 6e-5 and
              abs(qa["external"]["BUS-BRA"][0]["fnr"] - u["BUS-BRA_avec_fnr0"]) < 6e-5)
    cc["uclm_corrige_vs_external_json"].append(dict(model=m, curve_ok=bool(ok_curve), fnr0_ok=bool(ok_fnr),
                                                    n_uclm=qa["external_meta"]["BUS-UCLM"]["n"]))
    seg = EXT[m]["seg"]["per_dataset"]
    ok_seg = all(abs(a_["fnr"] - b_["fnr"]) < 1e-12 and a_["k"] == b_["k"]
                 for ds in DS for a_, b_ in zip(seg[ds], qa["external"][ds]))
    cc["external_seg_vs_q1_clahe"].append(dict(model=m, identical=bool(ok_seg)))
# optional: notebook printed table "SEGMENTATION EXTERNE : SANS CLAHE -> AVEC CLAHE"
NB = {"1": "audit-uclm-fix-run1.ipynb.txt", "2": "audit-uclm-fix-run2.ipynb.txt",
      "5": "audit-uclm-fix-run5.ipynb.txt", "6": "audit-uclm-fix-run6-reentrainement.ipynb.txt"}
if os.path.isdir(NBTEXT):
    rows = []
    for m, fn in NB.items():
        p = os.path.join(NBTEXT, fn)
        if not os.path.exists(p):
            continue
        txt = open(p, encoding="utf-8", errors="replace").read()
        i = txt.find("SEGMENTATION EXTERNE : SANS CLAHE")
        blk = txt[i:i + 600]
        for ds in DS:
            mm = re.search(r"^\s+" + re.escape(ds) + r"\s+([\d.]+)\s+([\d.]+)\s", blk, re.M)
            a, b = float(mm.group(1)), float(mm.group(2))
            qa = EXT[m]["q1"]
            ja = qa[COND["noclahe"]]["external_meta"][ds]["dice"]
            jb = qa[COND["clahe"]]["external_meta"][ds]["dice"]
            rows.append(dict(model=m, dataset=ds, nb_noclahe=a, nb_clahe=b, ok=bool(abs(a - ja) < 0.006 and abs(b - jb) < 0.006)))
    cc["nbtext"] = rows
else:
    cc["nbtext"] = "skipped (directory not found)"
res["crosscheck"] = cc
assert all(r["ok"] for r in cc["runs5_vs_external_json"])
assert all(r["curve_ok"] and r["fnr0_ok"] for r in cc["uclm_corrige_vs_external_json"])
assert all(r["identical"] for r in cc["external_seg_vs_q1_clahe"])
if isinstance(cc["nbtext"], list):
    assert all(r["ok"] for r in cc["nbtext"])


# ================================================================= 1. paired BUS-BRA (n = 5, runs5.json)
def paired_block(internal, ext0, ext1, f0, f1, rc0, rc1, lam=None):
    out = dict(internal=desc(internal), ext_noclahe=desc(ext0), ext_clahe=desc(ext1),
               diff_clahe_minus_noclahe=paired_t(ext1, ext0),
               drop_internal_minus_ext=dict(noclahe=desc(np.subtract(internal, ext0)), clahe=desc(np.subtract(internal, ext1))),
               sd_ratio_noclahe_over_clahe=float(np.std(ext0, ddof=1) / np.std(ext1, ddof=1)),
               sd_ratio_noclahe_over_internal=float(np.std(ext0, ddof=1) / np.std(internal, ddof=1)),
               sd_ratio_clahe_over_internal=float(np.std(ext1, ddof=1) / np.std(internal, ddof=1)),
               pitman_morgan_noclahe_vs_clahe=pitman_morgan(ext0, ext1),
               pitman_morgan_noclahe_vs_internal=pitman_morgan(ext0, internal),
               pitman_morgan_clahe_vs_internal=pitman_morgan(ext1, internal),
               bootstrap_sd_ratio_noclahe_over_clahe=exact_paired_boot_sd_ratio(ext0, ext1),
               jackknife_sd_ratio_noclahe_over_clahe=jackknife_sd_ratio(ext0, ext1),
               zero_shot_fnr=dict(noclahe=desc(f0), clahe=desc(f1), diff_clahe_minus_noclahe=paired_t(f1, f0),
                                  n_gt_alpha_noclahe=int((np.asarray(f0) > ALPHA).sum()),
                                  n_gt_alpha_clahe=int((np.asarray(f1) > ALPHA).sum()),
                                  sd_ratio_noclahe_over_clahe=float(np.std(f0, ddof=1) / np.std(f1, ddof=1)),
                                  pitman_morgan=pitman_morgan(f0, f1)),
               risk_coverage={})
    for c in COVS:
        a, b = np.asarray(rc0[c]), np.asarray(rc1[c])
        out["risk_coverage"][c] = dict(noclahe=desc(a), clahe=desc(b), diff_clahe_minus_noclahe=paired_t(b, a),
                                       gain_vs_full_noclahe=desc(a - np.asarray(ext0)), gain_vs_full_clahe=desc(b - np.asarray(ext1)),
                                       pitman_morgan=pitman_morgan(a, b))
    if lam is not None:
        out["busi_lambda"] = list(map(float, lam))
        out["spearman_lambda_vs_fnr0"] = dict(noclahe=list(map(float, stats.spearmanr(lam, f0))),
                                              clahe=list(map(float, stats.spearmanr(lam, f1))),
                                              note="n is tiny; descriptive only")
    return out


ii = [R5[m]["test"] for m in M5]
e0 = [R5[m]["BUS-BRA_sans_curve"]["100"] for m in M5]
e1 = [R5[m]["BUS-BRA_avec_curve"]["100"] for m in M5]
f0 = [R5[m]["BUS-BRA_sans_fnr0"] for m in M5]
f1 = [R5[m]["BUS-BRA_avec_fnr0"] for m in M5]
lam5 = [R5[m]["BUS-BRA_sans_lam"] for m in M5]
assert all(R5[m]["BUS-BRA_sans_lam"] == R5[m]["BUS-BRA_avec_lam"] for m in M5)
rc0 = {c: [R5[m]["BUS-BRA_sans_curve"][c] for m in M5] for c in COVS}
rc1 = {c: [R5[m]["BUS-BRA_avec_curve"][c] for m in M5] for c in COVS}
bb5 = paired_block(ii, e0, e1, f0, f1, rc0, rc1, lam5)
bb5["models"] = [dict(runs5_key=m, stack=STACK[m], internal=R5[m]["test"], ext_noclahe=a, ext_clahe=b, fnr0_noclahe=c, fnr0_clahe=d,
                      busi_lambda=l_, rc90_noclahe=rc0["90"][i], rc90_clahe=rc1["90"][i], rc75_noclahe=rc0["75"][i], rc75_clahe=rc1["75"][i])
                 for i, (m, a, b, c, d, l_) in enumerate(zip(M5, e0, e1, f0, f1, lam5))]
res["busbra_paired_n5"] = bb5

# ---------- sensitivity: add model 6 (newer-stack retraining evaluated both ways in its own notebook)
q6 = EXT["6"]["q1"]
cur6 = {c: {str(int(round(x["coverage"] * 100))): x["dice"] for x in q6[COND[c]]["external_selective"]["BUS-BRA"]["curve"]} for c in COND}
ii6 = ii + [EXT["6"]["tr"]["dice_img_mean"]]
e06 = e0 + [q6[COND["noclahe"]]["external_meta"]["BUS-BRA"]["dice"]]
e16 = e1 + [q6[COND["clahe"]]["external_meta"]["BUS-BRA"]["dice"]]
f06 = f0 + [q6[COND["noclahe"]]["external"]["BUS-BRA"][0]["fnr"]]
f16 = f1 + [q6[COND["clahe"]]["external"]["BUS-BRA"][0]["fnr"]]
lam6 = lam5 + [q6[COND["clahe"]]["external"]["BUS-BRA"][0]["lambda"]]
rc06 = {c: rc0[c] + [cur6["noclahe"][c]] for c in COVS}
rc16 = {c: rc1[c] + [cur6["clahe"][c]] for c in COVS}
res["busbra_paired_n6_sensitivity"] = paired_block(ii6, e06, e16, f06, f16, rc06, rc16, lam6)
res["busbra_paired_n6_sensitivity"]["added_model"] = model_map["external_run6"]

# ================================================================= 2. corrected BUS-UCLM paired (models 1, 2, 5, 6)
def ext_vals(ds, c, m):
    q = EXT[m]["q1"][COND[c]]
    cur = {str(int(round(x["coverage"] * 100))): x["dice"] for x in q["external_selective"][ds]["curve"]}
    return q["external_meta"][ds]["dice"], q["external"][ds][0]["fnr"], cur, q["external_meta"][ds]["n"], \
        q["external_meta"][ds]["rho"], q["external_meta"][ds]["empty_pct"], q["external"][ds][0]["lambda"]


uc = {c: [ext_vals("BUS-UCLM", c, m) for m in EXT_IDS] for c in COND}
iu = [EXT[m]["tr"]["dice_img_mean"] for m in EXT_IDS]
u0, u1 = [x[0] for x in uc["noclahe"]], [x[0] for x in uc["clahe"]]
uf0, uf1 = [x[1] for x in uc["noclahe"]], [x[1] for x in uc["clahe"]]
urc0 = {c: [x[2][c] for x in uc["noclahe"]] for c in COVS}
urc1 = {c: [x[2][c] for x in uc["clahe"]] for c in COVS}
ulam = [x[6] for x in uc["clahe"]]
assert all(x[3] == 264 for c in COND for x in uc[c])
ub = paired_block(iu, u0, u1, uf0, uf1, urc0, urc1, ulam)
ub["n_lesion_images"] = 264
ub["models"] = [dict(ext_id=m, runs5_key=ext_to_r5[m], internal=iu[i], ext_noclahe=u0[i], ext_clahe=u1[i], fnr0_noclahe=uf0[i],
                     fnr0_clahe=uf1[i], rho_noclahe=uc["noclahe"][i][4], rho_clahe=uc["clahe"][i][4],
                     empty_pct_noclahe=uc["noclahe"][i][5], empty_pct_clahe=uc["clahe"][i][5])
                for i, m in enumerate(EXT_IDS)]
res["busuclm_paired_n4"] = ub
# BUS-BRA for the same four models (for a like-for-like comparison with BUS-UCLM)
bra4 = {c: [ext_vals("BUS-BRA", c, m) for m in EXT_IDS] for c in COND}
res["busbra_paired_models1256"] = dict(
    ext_noclahe=desc([x[0] for x in bra4["noclahe"]]), ext_clahe=desc([x[0] for x in bra4["clahe"]]),
    diff_clahe_minus_noclahe=paired_t([x[0] for x in bra4["clahe"]], [x[0] for x in bra4["noclahe"]]),
    pitman_morgan_noclahe_vs_clahe=pitman_morgan([x[0] for x in bra4["noclahe"]], [x[0] for x in bra4["clahe"]]))

# ================================================================= 3. unpaired auxiliary comparison
rng = np.random.default_rng(SEED)
bb23 = [(k, r["dice_img"], r["busbra_noclahe"]["dice"], r.get("crc_lambda"), r["busbra_noclahe"].get("fnr0"))
        for k, r in RUNS29.items() if r.get("busbra_noclahe")]
x23i = np.array([b[1] for b in bb23])
x23e = np.array([b[2] for b in bb23])
overlap = [model_map["runs5_" + m]["notebook"] for m in M5 if model_map["runs5_" + m]["source"] == "runs29"]
keep21 = np.array([b[0] not in overlap for b in bb23])
x_all_sans = np.concatenate([x23e, [r["busbra_noclahe"]["dice"] for r in EXTRA.values() if r.get("busbra_noclahe")]])
un = {"n23": len(bb23), "overlap_with_aligned_models": overlap,
      "A_23noclahe_vs_5clahe": dict(f_test(x23e, e1), bootstrap=boot_unpaired_sd_ratio(x23e, e1, rng),
                                    note="original comparison; preprocessing confounded with model membership and software stack"),
      "B_21noclahe_disjoint_vs_5clahe": dict(f_test(x23e[keep21], e1), bootstrap=boot_unpaired_sd_ratio(x23e[keep21], e1, rng),
                                             note="the 2 aligned models that are among the 23 runs removed"),
      "C_23noclahe_vs_same5noclahe": dict(f_test(x23e, e0), bootstrap=boot_unpaired_sd_ratio(x23e, e0, rng),
                                          note="membership check: are the 5 aligned models typical of the 23 under the mismatch?"),
      "C2_21noclahe_disjoint_vs_same5noclahe": dict(f_test(x23e[keep21], e0), bootstrap=boot_unpaired_sd_ratio(x23e[keep21], e0, rng)),
      "D_all_noclahe_vs_all_clahe": dict(f_test(x_all_sans, e16), bootstrap=boot_unpaired_sd_ratio(x_all_sans, e16, rng),
                                         n_noclahe=len(x_all_sans), n_clahe=len(e16),
                                         note="all models with a no-CLAHE BUS-BRA value (23 runs + 4 newer-stack runs) vs all 6 with CLAHE; overlapping")}
un["runs23"] = dict(internal=desc(x23i), ext_noclahe=desc(x23e),
                    pitman_morgan_ext_vs_internal=pitman_morgan(x23e, x23i),
                    spearman_internal_vs_external=spearman_boot(x23i, x23e, rng))
l23 = np.array([b[3] for b in bb23], float)
fz23 = np.array([b[4] for b in bb23], float)
okl = ~np.isnan(l23) & ~np.isnan(fz23)
un["runs23"]["spearman_busi_lambda_vs_fnr0"] = spearman_boot(l23[okl], fz23[okl], rng)
un["runs23"]["fnr0"] = dict(desc(fz23[~np.isnan(fz23)]), n_gt_alpha=int((fz23 > ALPHA).sum()))
res["unpaired"] = un

# ================================================================= 4. target recalibration (CRC with k target images)
rec = {"source_clahe": "external/run*/external_seg.json (identical to externe_avec_clahe in resultats_audit_q1.json)",
       "source_noclahe": "external/run*/resultats_audit_q1.json externe_sans_clahe (supplementary)",
       "crc_rule": "lambda = largest grid threshold with (k*Rhat + B)/(k+1) <= alpha, B = 1; infeasible -> lowest grid threshold",
       "max_calibration_risk_for_feasibility": {str(k): (ALPHA * (k + 1) - CRC_B) / k for k in [10, 20, 40, 80]},
       "min_attainable_alpha": {str(k): CRC_B / (k + 1) for k in [10, 20, 40, 80]},
       "per_model": {}, "summary": {}}
tc19 = stats.t.ppf(0.975, N_REP - 1)
for c, getter in [("clahe", lambda m, ds: EXT[m]["seg"]["per_dataset"][ds]),
                  ("noclahe", lambda m, ds: EXT[m]["q1"][COND["noclahe"]]["external"][ds])]:
    rec["per_model"][c] = {}
    rec["summary"][c] = {}
    for ds in DS:
        rec["per_model"][c][ds] = {}
        allrows = {}
        for m in EXT_IDS:
            rows = []
            for w in getter(m, ds):
                se = w["fnr_sd"] / np.sqrt(N_REP - 1) if w["k"] > 0 else None
                rows.append(dict(k=w["k"], lambda_mean=w["lambda"], fnr_mean=w["fnr"], fnr_sd_draws=w["fnr_sd"], mc_se=se,
                                 mc_ci95=None if se is None else [w["fnr"] - tc19 * se, w["fnr"] + tc19 * se],
                                 le_alpha=bool(w["fnr"] <= ALPHA),
                                 violation_beyond_mc_error=None if se is None else bool(w["fnr"] - tc19 * se > ALPHA)))
                allrows.setdefault(w["k"], []).append(w["fnr"])
            rec["per_model"][c][ds][m] = rows
        rec["summary"][c][ds] = {str(k): dict(n_models=len(v), fnr_mean_over_models=float(np.mean(v)), fnr_min=float(np.min(v)),
                                              fnr_max=float(np.max(v)), n_le_alpha=int((np.array(v) <= ALPHA).sum()))
                                 for k, v in sorted(allrows.items())}
    cells = [(ds, m, r_) for ds in DS for m in EXT_IDS for r_ in rec["per_model"][c][ds][m] if r_["k"] > 0]
    rec["summary"][c]["k_gt0_cells"] = dict(n=len(cells), n_le_alpha=sum(r_["le_alpha"] for _, _, r_ in cells),
                                            n_violation_beyond_mc_error=sum(r_["violation_beyond_mc_error"] for _, _, r_ in cells),
                                            max_fnr=max(r_["fnr_mean"] for _, _, r_ in cells))
    k0 = [(ds, m, r_) for ds in DS for m in EXT_IDS for r_ in rec["per_model"][c][ds][m] if r_["k"] == 0]
    rec["summary"][c]["k0_cells"] = dict(n=len(k0), n_le_alpha=sum(r_["le_alpha"] for _, _, r_ in k0))
res["recalibration"] = rec


# ----------------------------------------------------------------- write JSON
def tojson(o):
    if isinstance(o, dict):
        return {str(k): tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


OUT = os.path.join(ROOT, "results", "m7_external_paired.json")
json.dump(tojson(res), open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ================================================================= FIGURE
fig, axs = plt.subplots(1, 3, figsize=(PAGE, 2.45), gridspec_kw=dict(width_ratios=[1.2, 0.95, 0.95], wspace=0.95))
fig.subplots_adjust(left=0.07, right=0.97)
# (a) paired Dice, same models
ax = axs[0]
xs = np.array([0, 1, 2])
rng_j = np.random.default_rng(SEED)
jit = rng_j.uniform(-0.07, 0.07, len(x23e))
ax.scatter(0.72 + jit, x23e, s=5, color=MUTED, alpha=0.55, linewidth=0, zorder=2, label=f"{len(x23e)} runs, no CLAHE")
old = [m for m in M5 if model_map["runs5_" + m]["source"] == "runs29"]
for i, m in enumerate(M5):
    c_ = BLUE if m in old else ORANGE
    ax.plot(xs, [ii[i], e0[i], e1[i]], color=c_, lw=0.8, marker="o", ms=3.0, mec="white", mew=0.4, zorder=3)
ax.plot(xs, [ii6[-1], e06[-1], e16[-1]], color=ORANGE, lw=0.8, ls="--", marker="o", ms=3.0, mfc="white", mec=ORANGE, mew=0.7, zorder=3)
ax.plot([], [], color=BLUE, lw=0.8, marker="o", ms=3.0, label=f"one of the 29 runs (n = {len(old)})")
ax.plot([], [], color=ORANGE, lw=0.8, marker="o", ms=3.0, label=f"newer stack (n = {len(M5) - len(old)})")
ax.plot([], [], color=ORANGE, lw=0.8, ls="--", marker="o", ms=3.0, mfc="white", label="newer stack, sensitivity")
ax.set_xticks(xs)
ax.set_xticklabels(["BUSI\ntest", "BUS-BRA\nno CLAHE", "BUS-BRA\nCLAHE"], fontsize=6.5)
ax.set_xlim(0.45 - 0.75, 2.3)
ax.set_ylabel("Dice, per image (%)")
ax.set_ylim(55, 84)
ax.grid(axis="x", visible=False)
h_, l_ = ax.get_legend_handles_labels()
fig.legend(h_, l_, loc="lower left", bbox_to_anchor=(0.06, 0.93), ncol=4, fontsize=6.5, handlelength=1.8, columnspacing=1.4)
panel(ax, "(a)")

# (b) SD across models with chi-square 95% CI
ax = axs[1]
rowsb = [(f"BUSI test ({len(ii)})", desc(ii), BLUE, True),
         (f"BRA, no CLAHE ({len(e0)})", desc(e0), ORANGE, True),
         (f"BRA, CLAHE ({len(e1)})", desc(e1), AQUA, True),
         (f"UCLM, no CLAHE ({len(u0)})", desc(u0), ORANGE, True),
         (f"UCLM, CLAHE ({len(u1)})", desc(u1), AQUA, True),
         (f"BUSI test ({len(x23i)} runs)", desc(x23i), BLUE, False),
         (f"BRA, no CLAHE ({len(x23e)} runs)", desc(x23e), ORANGE, False)]
yb = np.arange(len(rowsb))[::-1]
for y_, (lab, dd, c_, filled) in zip(yb, rowsb):
    ax.plot(dd["sd_ci_chi2"], [y_, y_], color=c_, lw=1.0, solid_capstyle="butt")
    ax.plot(dd["sd"], y_, "o", ms=3.6, color=c_, mfc=c_ if filled else "white", mec=c_, mew=0.8, zorder=3)
    ax.text(dd["sd_ci_chi2"][1] * 1.08, y_, f"{dd['sd']:.2f}", va="center", fontsize=6.2, color=INK2)
ax.set_xscale("log")
ax.set_xlim(0.25, 30)
ax.set_xticks([0.3, 1, 3, 10, 30])
ax.set_xticklabels(["0.3", "1", "3", "10", "30"])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_yticks(yb)
ax.set_yticklabels([r[0] for r in rowsb], fontsize=6.5)
ax.set_ylim(-0.6, len(rowsb) - 0.4)
ax.axhline(1.5, color=AXIS, lw=0.5)
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("SD across models, Dice points (95% CI)")
panel(ax, "(b)")

# (c) CRC FNR on the target vs number of target calibration images (with CLAHE)
ax = axs[2]
KS = [0, 10, 20, 40, 80]
xk = np.arange(len(KS))
_add = json.load(open(os.path.join(ROOT, "results", "additional_analyses.json"), encoding="utf-8"))["busbra_recalibration"]
for m, r_ in _add["with_clahe"].items():   # BUS-UCLM draws were grouped by image, not by patient: not reported
    ax.plot(xk, [r_[str(k)]["fnr"] for k in KS], color=BLUE, lw=0.7, alpha=0.8, marker="o", ms=2.4, mec="white", mew=0.3)
ax.plot([], [], color=BLUE, lw=0.8, marker="o", ms=2.4, label=f"{len(_add['with_clahe'])} models, CLAHE")
_add = _add["runs"]
R23 = {k: [v[str(k)]["fnr"] for v in _add.values()] for k in KS}
ax.errorbar(xk, [np.mean(R23[k]) for k in KS], yerr=[np.std(R23[k], ddof=1) for k in KS], color=MUTED, lw=0.9, ls="--", marker="s",
            ms=2.8, mec="white", mew=0.3, capsize=1.8, elinewidth=0.7, zorder=1, label=f"{len(_add)} runs, no CLAHE")
ax.axhline(ALPHA, color=INK2, lw=0.7)
ax.text(0.95, ALPHA + 0.002, "α = 0.10", fontsize=6.3, color=INK2, ha="center", va="bottom")
ax.set_xticks(xk)
ax.set_xticklabels([str(k) for k in KS])
ax.set_xlim(-0.3, len(KS) - 0.7)
ax.set_ylim(0, 0.2)
ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
ax.set_xlabel("Target images used to\nrecalibrate λ (k)")
ax.set_ylabel("BUS-BRA FNR (mean of 20 draws)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", handlelength=1.6, fontsize=6.0)
panel(ax, "(c)")
save(fig, "m7_external_paired")


# ----------------------------------------------------------------- console summary
def f2(x):
    return f"{x:.4g}"


p5 = res["busbra_paired_n5"]
print("BUS-BRA n=5: no-CLAHE", f2(p5["ext_noclahe"]["mean"]), "+/-", f2(p5["ext_noclahe"]["sd"]),
      "| CLAHE", f2(p5["ext_clahe"]["mean"]), "+/-", f2(p5["ext_clahe"]["sd"]),
      "| internal", f2(p5["internal"]["mean"]), "+/-", f2(p5["internal"]["sd"]))
print("  diff", f2(p5["diff_clahe_minus_noclahe"]["mean_diff"]), p5["diff_clahe_minus_noclahe"]["ci95"])
pm = p5["pitman_morgan_noclahe_vs_clahe"]
print("  SD ratio", f2(pm["sd_ratio"]), "PM t", f2(pm["t"]), "p", f2(pm["p"]), "CI", pm["sd_ratio_ci95"])
print("  exact bootstrap", p5["bootstrap_sd_ratio_noclahe_over_clahe"])
print("  jackknife", p5["jackknife_sd_ratio_noclahe_over_clahe"])
print("UCLM n=4:", f2(ub["ext_noclahe"]["mean"]), f2(ub["ext_noclahe"]["sd"]), f2(ub["ext_clahe"]["mean"]), f2(ub["ext_clahe"]["sd"]),
      ub["diff_clahe_minus_noclahe"]["ci95"], ub["pitman_morgan_noclahe_vs_clahe"]["p"])
print("unpaired A:", {k: v for k, v in un["A_23noclahe_vs_5clahe"].items() if k != "note"})
print("unpaired C:", {k: v for k, v in un["C_23noclahe_vs_same5noclahe"].items() if k != "note"})
print("spearman 23:", un["runs23"]["spearman_internal_vs_external"])
print("recal summary clahe:", json.dumps(tojson(rec["summary"]["clahe"]), indent=0)[:1500])
print("written", OUT)
