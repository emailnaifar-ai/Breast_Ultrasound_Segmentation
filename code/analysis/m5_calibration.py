"""Module M5 -- calibration: estimator noise versus run-to-run instability.

Question: the ten-bin ECE on 101 test images is a noisy, biased, bin-dependent
estimator; part of the "calibration instability" may be estimator instability.
The fitted temperature (0.05-0.70) needs inspection.

Inputs (read only)
  ../data/runs_extracted.json                29 retrainings + 6 extra runs (per-run printed values)
  ../data/test_per_image_run5.npz            per-image test predictions of ONE model (label, prob_mal, pred, conf)
  ../data/external/run{1,2,5,6}/test_results.json, resultats_audit_q1.json   (raw vs temperature-scaled NLL/ECE/AUC)
  ../data/runs5.json                          (raw / calibrated ECE of the 5 audit models, used for identification)
  <nbtext>/<notebook>.txt                     raw notebook text, for the validation temperature log lines
Outputs
  ../results/m5_calibration.json
  ../../figures/analysis/reliability_run5.pdf (+ .png preview)

Run:  python -I -X utf8 m5_calibration.py [nbtext_dir]
Dependencies: numpy, scipy, matplotlib only. All random draws use numpy default_rng with fixed seeds.
No number is typed by hand: everything is read from the inputs or computed here.
"""
import json, os, re, sys

import numpy as np
from scipy import stats
from scipy.special import expit, logit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
DATA = os.path.join(CODE, "data")
RESDIR = os.path.join(CODE, "results")
FIG = os.path.join(CODE, "..", "figures", "analysis")
os.makedirs(FIG, exist_ok=True)

NBTEXT_DEFAULT = os.path.join(CODE, "data", "nbtext")   # notebook text dumps (code/dump_notebook_outputs.py)
NBTEXT = sys.argv[1] if len(sys.argv) > 1 else NBTEXT_DEFAULT

B_BOOT = 10000          # bootstrap replicates (test images and runs)
B_NULL = 10000          # consistency-resampling replicates (perfect-calibration null)
B_PERT = 1000           # logit-perturbation draws per noise level
SEED_RUNS, SEED_IMG, SEED_NULL, SEED_PERT = 20261, 20262, 20263, 20264

D = json.load(open(os.path.join(DATA, "runs_extracted.json"), encoding="utf-8"))
R_NAMES = list(D["runs29"].keys())
R = [D["runs29"][k] for k in R_NAMES]
EX_NAMES = list(D["extra"].keys())
EX = [D["extra"][k] for k in EX_NAMES]
N = len(R)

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


# ================================================================= estimators
def compute_ece(confs, accs, n_bins=10):
    """Verbatim copy of compute_ece in the training notebook (train_and_evaluate.py, line 2285)."""
    c, a = np.asarray(confs), np.asarray(accs)
    bins = np.linspace(0, 1, n_bins + 1); ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (c > lo) & (c <= hi)
        if m.sum() > 0:
            ece += m.mean() * abs(c[m].mean() - a[m].mean())
    return float(ece)


def nll_binary(p1, y):
    """Verbatim copy of nll_binary in the notebook (line 5239): clip at 1e-6."""
    p = np.clip(np.asarray(p1), 1e-6, 1 - 1e-6); y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p1, y):
    """Verbatim copy of brier in the notebook (line 5235): positive-class squared error."""
    return float(np.mean((np.asarray(p1) - np.asarray(y)) ** 2))


def ew_binid(c, n_bins, include_zero=False):
    """Bin index with the notebook convention (lo, hi] on np.linspace edges; -1 = not binned (c == 0)."""
    edges = np.linspace(0, 1, n_bins + 1)
    j = np.searchsorted(edges, c, side="left") - 1
    if include_zero:
        j = np.maximum(j, 0)
    return j


def em_groups(n, n_bins):
    """Group label of each sorted position for equal-mass bins (np.array_split sizes)."""
    sizes = [len(a) for a in np.array_split(np.arange(n), n_bins)]
    return np.repeat(np.arange(n_bins), sizes)


def binned_gap(conf, hit, binid, nb):
    """Vectorised sum_b |sum conf - sum hit| / n over rows. conf, hit, binid: (B, n)."""
    Bn, n = conf.shape
    valid = binid >= 0
    flat = (np.arange(Bn)[:, None] * nb + np.where(valid, binid, 0)).ravel()
    w = valid.ravel().astype(float)
    sc = np.bincount(flat, weights=conf.ravel() * w, minlength=Bn * nb).reshape(Bn, nb)
    sa = np.bincount(flat, weights=hit.ravel() * w, minlength=Bn * nb).reshape(Bn, nb)
    return np.abs(sc - sa).sum(1) / n


def ece_ew_rows(p1, y, nb):
    """Top-label equal-width ECE (notebook definition) for each row of (B, n) arrays."""
    conf = np.maximum(p1, 1 - p1)
    hit = ((p1 > 0.5).astype(int) == y).astype(float)
    return binned_gap(conf, hit, ew_binid(conf, nb), nb)


def ece_em_rows(p1, y, nb):
    """Top-label equal-mass (adaptive) ECE: sort by confidence, np.array_split into nb groups."""
    conf = np.maximum(p1, 1 - p1)
    hit = ((p1 > 0.5).astype(int) == y).astype(float)
    o = np.argsort(conf, axis=1, kind="stable")
    cs = np.take_along_axis(conf, o, 1); hs = np.take_along_axis(hit, o, 1)
    g = np.broadcast_to(em_groups(conf.shape[1], nb), cs.shape)
    return binned_gap(cs, hs, g, nb)


def ece_classwise_rows(p1, y, nb):
    """Classwise ECE (Kull et al. 2019): mean over the two classes of the equal-width ECE of p_k vs 1[y=k].
    Returns (classwise, class-1 only)."""
    e1 = binned_gap(p1, (y == 1).astype(float), ew_binid(p1, nb, include_zero=True), nb)
    p0 = 1 - p1
    e0 = binned_gap(p0, (y == 0).astype(float), ew_binid(p0, nb, include_zero=True), nb)
    return 0.5 * (e0 + e1), e1


def nll_rows(p1, y):
    p = np.clip(p1, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(1)


def brier_rows(p1, y):
    return ((p1 - y) ** 2).mean(1)


def auc_rows(p1, y):
    rk = stats.rankdata(p1, axis=1)
    n1 = y.sum(1); n0 = y.shape[1] - n1
    return ((rk * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def logistic_rows(p1, y, iters=100, tol=1e-10):
    """Calibration intercept and slope: logistic regression y ~ a + b*logit(p), Newton iterations,
    vectorised over rows. Returns a, b, converged mask, inverse Hessian of the last iterate."""
    x = logit(np.clip(p1, 1e-6, 1 - 1e-6))
    Bn = x.shape[0]
    a = np.zeros(Bn); b = np.ones(Bn); conv = np.zeros(Bn, bool)
    for _ in range(iters):
        mu = expit(a[:, None] + b[:, None] * x); w = mu * (1 - mu)
        g0 = (y - mu).sum(1); g1 = ((y - mu) * x).sum(1)
        h00 = w.sum(1); h01 = (w * x).sum(1); h11 = (w * x * x).sum(1)
        det = h00 * h11 - h01 ** 2
        da = (h11 * g0 - h01 * g1) / det; db = (-h01 * g0 + h00 * g1) / det
        da[conv] = 0; db[conv] = 0
        a += da; b += db
        conv |= (np.abs(da) < tol) & (np.abs(db) < tol)
        if conv.all():
            break
    mu = expit(a[:, None] + b[:, None] * x); w = mu * (1 - mu)
    h00 = w.sum(1); h01 = (w * x).sum(1); h11 = (w * x * x).sum(1)
    det = h00 * h11 - h01 ** 2
    cov = np.stack([h11 / det, -h01 / det, h00 / det], 1)  # var(a), cov(a,b), var(b)
    return a, b, conv & np.isfinite(a) & np.isfinite(b), cov


def spiegelhalter(p1, y):
    """Spiegelhalter (1986) z-test of calibration (binning-free)."""
    p = np.asarray(p1, float)
    z = ((y - p) * (1 - 2 * p)).sum() / np.sqrt(((1 - 2 * p) ** 2 * p * (1 - p)).sum())
    return float(z), float(2 * stats.norm.sf(abs(z)))


def all_estimators(p1, y):
    """Every estimator on (B, n) arrays; returns dict of (B,) arrays."""
    out = {}
    for nb in (5, 10, 15, 20):
        out[f"ece_ew_{nb}"] = ece_ew_rows(p1, y, nb)
        out[f"ece_em_{nb}"] = ece_em_rows(p1, y, nb)
    out["ece_classwise_10"], out["ece_class1_10"] = ece_classwise_rows(p1, y, 10)
    out["brier"] = brier_rows(p1, y)
    out["nll"] = nll_rows(p1, y)
    out["auc"] = auc_rows(p1, y)
    a, b, conv, _ = logistic_rows(p1, y)
    out["cal_intercept"] = np.where(conv, a, np.nan)
    out["cal_slope"] = np.where(conv, b, np.nan)
    out["cal_in_the_large"] = p1.mean(1) - y.mean(1)
    return out


# ================================================================= helpers
def fnum(v):
    return None if v is None else float(v)


def arr(fn, rows=R):
    out = []
    for r in rows:
        try:
            v = fn(r)
        except (KeyError, TypeError):
            v = None
        out.append(np.nan if v is None else float(v))
    return np.array(out)


def pct_ci(v, q=(2.5, 97.5)):
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))]


def summ_boot(x, rng, B=B_BOOT):
    """Mean, SD, CV over runs with percentile bootstrap CIs (resampling runs) and chi-square CI of SD."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x); m = x.mean(); s = x.std(ddof=1)
    idx = rng.integers(0, n, size=(B, n)); xb = x[idx]
    mb = xb.mean(1); sb = xb.std(1, ddof=1); cb = sb / np.abs(mb)
    lo = s * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)); hi = s * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    return dict(n=n, mean=m, sd=s, cv=s / abs(m), min=x.min(), max=x.max(), median=float(np.median(x)),
                mean_ci_boot=pct_ci(mb), sd_ci_boot=pct_ci(sb), cv_ci_boot=pct_ci(cb), sd_ci_chi2=[lo, hi])


def spear_boot(x, y, rng, B=B_BOOT):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]; n = len(x)
    rho, p = stats.spearmanr(x, y)
    idx = rng.integers(0, n, size=(B, n))
    rx = stats.rankdata(x[idx], axis=1); ry = stats.rankdata(y[idx], axis=1)
    rx -= rx.mean(1, keepdims=True); ry -= ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    rb = np.where(den > 0, (rx * ry).sum(1) / np.where(den > 0, den, 1), np.nan)
    return dict(n=n, rho=float(rho), p=float(p), rho_ci_boot=pct_ci(rb))


def tojson(o):
    if isinstance(o, dict):
        return {str(k): tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, np.ndarray):
        return tojson(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


res = {"meta": dict(
    script="code/analysis/m5_calibration.py", nbtext_dir=os.path.basename(os.path.normpath(NBTEXT)), B_boot=B_BOOT, B_null=B_NULL, B_pert=B_PERT,
    seeds=dict(runs=SEED_RUNS, images=SEED_IMG, null=SEED_NULL, perturbation=SEED_PERT),
    early_regime="stop_epoch <= 98 (as in analyze.py)",
    note="ECE definitions: 'ew' = equal-width bins on (lo, hi] edges as in the notebook compute_ece; 'em' = equal-mass "
         "bins (np.array_split of the confidence-sorted images); top-label confidence max(p,1-p) with correctness of "
         "argmax, as in the notebook; classwise = mean over the two classes of the equal-width ECE of p_k vs 1[y=k]; "
         "Brier and NLL = notebook definitions (positive-class squared error; binary NLL with clip 1e-6).")}

# ================================================================= 0. facts from the notebook source
TGRID = np.concatenate([np.arange(0.05, 2.0, 0.01), np.arange(2.0, 6.0, 0.05)])
# algebraic check of the parameterisation alpha = e/T + 1 (identity p_k = (e_k + T) / (e_0 + e_1 + 2T))
_rng = np.random.default_rng(1)
_e = _rng.gamma(0.7, 5.0, size=(1000, 2)); _T = _rng.uniform(0.05, 5.95, size=(1000, 1))
_a = _e / _T + 1; _p = _a / _a.sum(1, keepdims=True)
_q = (_e + _T) / (_e.sum(1, keepdims=True) + 2 * _T)
res["source_facts"] = dict(
    compute_ece="10 equal-width bins on np.linspace(0,1,11), membership (lo, hi], weight = bin fraction, |mean conf - mean acc|; "
                "applied to top-label confidence max_k p_k and correctness argmax == label",
    fit_temperature="grid concat(arange(0.05,2.0,0.01), arange(2.0,6.0,0.05)); alpha = evidence / T + 1; minimises "
                    "validation NLL of the true class (clamped at 1e-6); T_CRITERION = 'nll'",
    t_grid_lower=float(TGRID[0]), t_grid_upper=float(TGRID[-1]), t_grid_n=int(len(TGRID)),
    identity="p_k(T) = (e_k/T + 1)/(sum_j e_j/T + 2) = (e_k + T)/(sum_j e_j + 2T): T acts as the per-class Dirichlet "
             "prior pseudo-count; T < 1 removes prior mass (sharpens), T -> 0 gives p_k -> e_k / sum_j e_j (finite limit)",
    identity_max_abs_error_random_check=float(np.abs(_p - _q).max()),
    ranking_note="unlike logit temperature scaling, p_1(T) is not a common monotone map of a single score across images "
                 "(it depends on e_1 and e_0 separately), so AUC can change with T; see temperature.test_raw_vs_T_4models",
)

# ================================================================= 1. across runs
rngR = np.random.default_rng(SEED_RUNS)
M = {
    "ece_raw": arr(lambda r: r["ece_raw"]), "ece_cal": arr(lambda r: r["ece_cal"]),
    "nll": arr(lambda r: r["edlT"]["nll"]), "brier": arr(lambda r: r["edlT"]["brier"]),
    "ece_edlT": arr(lambda r: r["edlT"]["ece"]), "auc": arr(lambda r: r["auc"]),
    "T": arr(lambda r: r["temperature"]), "stop": arr(lambda r: r["stop_epoch"]),
}
has_edl = np.isfinite(M["nll"])
early = M["stop"] <= 98
consist = np.nanmax(np.abs(M["ece_edlT"] - M["ece_cal"]))
A = dict(n_runs=N, n_with_edlT=int(has_edl.sum()), runs_without_edlT=[R_NAMES[i] for i in np.where(~has_edl)[0]],
         edlT_ece_minus_ece_cal_max_abs=float(consist))
summ = {}
for k in ["ece_raw", "ece_cal", "nll", "brier", "auc", "T"]:
    summ[k] = summ_boot(M[k], rngR)
summ["ece_cal_27"] = summ_boot(M["ece_cal"][has_edl], rngR)
summ["ece_raw_27"] = summ_boot(M["ece_raw"][has_edl], rngR)
A["summary"] = summ
pairs = [("ece_cal", "nll"), ("ece_cal", "brier"), ("ece_cal", "auc"), ("ece_cal", "ece_raw"),
         ("ece_raw", "nll"), ("ece_raw", "brier"), ("ece_raw", "auc"),
         ("nll", "brier"), ("nll", "auc"), ("brier", "auc")]
A["spearman"] = [dict(a=a, b=b, **spear_boot(M[a], M[b], rngR)) for a, b in pairs]
reg = []
for k in ["ece_raw", "ece_cal", "nll", "brier", "auc", "T"]:
    x = M[k]; a_, b_ = x[early & np.isfinite(x)], x[~early & np.isfinite(x)]
    reg.append(dict(key=k, n_early=len(a_), n_late=len(b_), early_mean=a_.mean(), early_sd=a_.std(ddof=1),
                    late_mean=b_.mean(), late_sd=b_.std(ddof=1), p_mwu=stats.mannwhitneyu(a_, b_).pvalue))
A["by_regime"] = reg
res["across_runs"] = A

# ================================================================= 2. temperature
PAT_T = re.compile(r"Temperature : T\(NLL\)=([\d.]+) \(NLL=([\d.]+), ECE_val=([\d.]+)\)\s*\n\s*T\(ECE\)=([\d.]+) \(ECE_val=([\d.]+)\)")
PAT_RET = re.compile(r"Retenu : T = ([\d.]+)\s+\(critere '(\w+)'\)")
PAT_CLS = re.compile(r"-> classification\s+:\s+(\w+)")


def parse_temp(fn):
    p = os.path.join(NBTEXT, fn + ".txt")
    txt = open(p, encoding="utf-8").read()
    ms = PAT_T.findall(txt)
    if len(ms) != 1:
        raise RuntimeError(f"{fn}: {len(ms)} temperature blocks")
    t_nll, nll_v, ece_v, t_ece, ece_vmin = map(float, ms[0])
    mr = PAT_RET.findall(txt); mc = PAT_CLS.findall(txt)
    return dict(T_nll=t_nll, nll_val=nll_v, ece_val_at_T_nll=ece_v, T_ece=t_ece, ece_val_min=ece_vmin,
                T_retained=float(mr[0][0]) if mr else None, criterion=mr[0][1] if mr else None,
                cls_ckpt=mc[0] if mc else None)


TP = []
for fn, r in zip(R_NAMES, R):
    d = parse_temp(fn)
    d.update(notebook=fn, T_extracted=r["temperature"], ece_raw=r["ece_raw"], ece_cal=r["ece_cal"],
             nll_test=(r.get("edlT") or {}).get("nll"), brier_test=(r.get("edlT") or {}).get("brier"),
             auc=r["auc"], stop_epoch=r["stop_epoch"], early=bool(r["stop_epoch"] <= 98))
    TP.append(d)
TX = []
for fn, r in zip(EX_NAMES, EX):
    d = parse_temp(fn)
    d.update(notebook=fn, tag=r["tag"], T_extracted=r["temperature"], ece_raw=r["ece_raw"], ece_cal=r["ece_cal"],
             nll_test=(r.get("edlT") or {}).get("nll"), brier_test=(r.get("edlT") or {}).get("brier"), auc=r["auc"],
             stop_epoch=r["stop_epoch"])
    TX.append(d)
V = {k: np.array([d[k] if d[k] is not None else np.nan for d in TP], float)
     for k in ["T_nll", "nll_val", "ece_val_at_T_nll", "T_ece", "ece_val_min", "T_retained"]}
lower = float(TGRID[0]); upper = float(TGRID[-1])
hit = np.isclose(V["T_nll"], lower, atol=1e-9)
hit_ece = np.isclose(V["T_ece"], lower, atol=1e-9)
T = dict(per_run=TP, extra_runs=TX)
T["checks"] = dict(
    all_criterion_nll=all(d["criterion"] == "nll" for d in TP),
    T_retained_equals_T_nll=bool(np.allclose(V["T_retained"], V["T_nll"])),
    T_retained_equals_extracted=bool(np.allclose(V["T_retained"], M["T"])),
    upper_bound_hits=int(np.isclose(V["T_nll"], upper).sum()),
    n_T_below_1=int((M["T"] < 1).sum()), n_extra_T_below_1=int(sum(d["T_nll"] < 1 for d in TX)),
    direction_note="for the top class k (e_k >= e_j), dp_k/dT = (e_j - e_k)/(e_k + e_j + 2T)^2 <= 0, so T < 1 raises every "
                   "top-label confidence: an NLL-optimal T < 1 means the raw evidential probabilities were UNDER-confident "
                   "on validation")
rank_raw = stats.rankdata(-M["ece_raw"]); rank_cal = stats.rankdata(-M["ece_cal"])  # 1 = largest
bnd = []
for i in np.where(hit)[0]:
    bnd.append(dict(notebook=R_NAMES[i], T=M["T"][i], T_ece=V["T_ece"][i], nll_val=V["nll_val"][i],
                    ece_val=V["ece_val_at_T_nll"][i], ece_raw=M["ece_raw"][i], ece_raw_rank_desc=rank_raw[i],
                    ece_cal=M["ece_cal"][i], ece_cal_rank_desc=rank_cal[i], nll_test=M["nll"][i], brier_test=M["brier"][i],
                    nll_test_rank_asc=stats.rankdata(M["nll"][has_edl])[np.where(np.where(has_edl)[0] == i)[0][0]] if has_edl[i] else None,
                    brier_test_rank_asc=stats.rankdata(M["brier"][has_edl])[np.where(np.where(has_edl)[0] == i)[0][0]] if has_edl[i] else None,
                    n_with_edlT=int(has_edl.sum()),
                    auc=M["auc"][i], auc_rank_desc=stats.rankdata(-M["auc"])[i], stop_epoch=M["stop"][i]))
oth = ~hit
T["boundary"] = dict(
    grid_lower=lower, n_hits_T_nll=int(hit.sum()), n_hits_T_ece=int(hit_ece.sum()), runs=bnd,
    others=dict(n=int(oth.sum()), ece_raw_median=float(np.median(M["ece_raw"][oth])), ece_raw_mean=float(M["ece_raw"][oth].mean()),
                ece_raw_range=[float(M["ece_raw"][oth].min()), float(M["ece_raw"][oth].max())],
                ece_cal_median=float(np.median(M["ece_cal"][oth])), ece_cal_mean=float(M["ece_cal"][oth].mean()),
                ece_cal_range=[float(M["ece_cal"][oth].min()), float(M["ece_cal"][oth].max())],
                nll_test_median=float(np.nanmedian(M["nll"][oth])), nll_val_median=float(np.median(V["nll_val"][oth]))),
    n_T_le_0p10=int((M["T"] <= 0.10 + 1e-9).sum()),
    T_le_0p10_runs=[dict(notebook=R_NAMES[i], T=M["T"][i], ece_raw=M["ece_raw"][i], ece_cal=M["ece_cal"][i],
                         stop_epoch=M["stop"][i]) for i in np.where(M["T"] <= 0.10 + 1e-9)[0]])
low = M["T"] <= 0.10 + 1e-9
T["T_le_0p10_vs_rest"] = {k: dict(low_mean=float(np.nanmean(M[k][low])), rest_mean=float(np.nanmean(M[k][~low])),
                                  p_mwu=float(stats.mannwhitneyu(M[k][low & np.isfinite(M[k])], M[k][~low & np.isfinite(M[k])]).pvalue))
                          for k in ["ece_raw", "ece_cal", "nll", "brier", "auc"]}
T["val_summary"] = {k: summ_boot(V[k], rngR) for k in ["T_nll", "T_ece", "nll_val", "ece_val_at_T_nll", "ece_val_min"]}
T["T_nll_vs_T_ece"] = dict(n_equal=int(np.isclose(V["T_nll"], V["T_ece"]).sum()),
                           ratio_ece_over_nll_median=float(np.median(V["T_ece"] / V["T_nll"])),
                           ratio_range=[float((V["T_ece"] / V["T_nll"]).min()), float((V["T_ece"] / V["T_nll"]).max())],
                           **spear_boot(V["T_nll"], V["T_ece"], rngR))
T["spearman_T"] = [dict(a="T", b=b, **spear_boot(M["T"], y, rngR)) for b, y in
                   [("ece_raw_test", M["ece_raw"]), ("ece_cal_test", M["ece_cal"]), ("nll_test", M["nll"]),
                    ("brier_test", M["brier"]), ("auc_test", M["auc"]), ("nll_val", V["nll_val"]),
                    ("ece_val_at_T", V["ece_val_at_T_nll"]), ("stop_epoch", M["stop"])]]
# validation vs test agreement across runs (both at the run's own T, independent 101-image sets)
T["val_vs_test"] = [dict(a="ece_val_at_T", b="ece_cal_test", **spear_boot(V["ece_val_at_T_nll"], M["ece_cal"], rngR)),
                    dict(a="ece_val_min(T_ece)", b="ece_cal_test", **spear_boot(V["ece_val_min"], M["ece_cal"], rngR)),
                    dict(a="nll_val", b="nll_test", **spear_boot(V["nll_val"], M["nll"], rngR))]
T["val_vs_test_pearson"] = dict(
    ece=list(map(float, stats.pearsonr(V["ece_val_at_T_nll"], M["ece_cal"]))),
    nll=list(map(float, stats.pearsonr(V["nll_val"][has_edl], M["nll"][has_edl]))))
T["T_by_regime"] = dict(early_median=float(np.median(M["T"][early])), late_median=float(np.median(M["T"][~early])),
                        early_range=[float(M["T"][early].min()), float(M["T"][early].max())],
                        late_range=[float(M["T"][~early].min()), float(M["T"][~early].max())],
                        p_mwu=float(stats.mannwhitneyu(M["T"][early], M["T"][~early]).pvalue))
T["cls_checkpoint_counts"] = {k: int(sum(d["cls_ckpt"] == k for d in TP)) for k in sorted({d["cls_ckpt"] for d in TP})}
T["by_cls_checkpoint"] = {k: dict(n=int(sum(d["cls_ckpt"] == k for d in TP)),
                                  T_median=float(np.median([d["T_nll"] for d in TP if d["cls_ckpt"] == k])),
                                  ece_raw_median=float(np.median([d["ece_raw"] for d in TP if d["cls_ckpt"] == k])),
                                  ece_cal_median=float(np.median([d["ece_cal"] for d in TP if d["cls_ckpt"] == k])))
                          for k in sorted({d["cls_ckpt"] for d in TP})}
# test NLL / ECE / AUC before vs after temperature: four models re-evaluated in the audit notebooks
tr4 = []
for rn in ["run1", "run2", "run5", "run6"]:
    q = json.load(open(os.path.join(DATA, "external", rn, "resultats_audit_q1.json"), encoding="utf-8"))["C_calibration"]
    t_ = json.load(open(os.path.join(DATA, "external", rn, "test_results.json"), encoding="utf-8"))
    raw, cal = q["EDL brut"], q["EDL + temperature"]
    # match to the 29 runs / extra runs by temperature and raw / calibrated ECE (4 decimals as printed)
    match = [fn for fn, r in list(zip(R_NAMES, R)) + list(zip(EX_NAMES, EX))
             if abs(r["temperature"] - t_["temperature"]) < 1e-6 and abs(r["ece_raw"] - raw["ece"]) < 6e-5
             and abs(r["ece_cal"] - cal["ece"]) < 6e-5]
    tr4.append(dict(folder=rn, matches=match, in_29=any(m in R_NAMES for m in match), T=t_["temperature"],
                    nll_raw=raw["nll"], nll_T=cal["nll"], ece_raw=raw["ece"], ece_T=cal["ece"],
                    auc_raw=raw["auc"], auc_T=cal["auc"], nll_change=cal["nll"] - raw["nll"], auc_change=cal["auc"] - raw["auc"]))
T["test_raw_vs_T_4models"] = tr4
res["temperature"] = T

# ================================================================= 3. one fixed model
Z = np.load(os.path.join(DATA, "test_per_image_run5.npz"), allow_pickle=False)
y = Z["label"].astype(int); p1_32 = Z["prob_mal"]; conf_np = Z["conf"]; pred_np = Z["pred"]
p1 = p1_32.astype(np.float64)
n = len(y)
tr5 = json.load(open(os.path.join(DATA, "external", "run5", "test_results.json"), encoding="utf-8"))
q5 = json.load(open(os.path.join(DATA, "external", "run5", "resultats_audit_q1.json"), encoding="utf-8"))["C_calibration"]
r5 = json.load(open(os.path.join(DATA, "runs5.json"), encoding="utf-8"))
# argmax as in the notebook: class 1 iff conf (max prob) equals prob_mal and prob_mal > 0.5
pred_arg = ((conf_np == p1_32) & (p1_32 > 0.5)).astype(int)
ece_nb_exact = compute_ece(conf_np, (pred_arg == y).astype(float))
conf64 = np.maximum(p1, 1 - p1)
ece_derived = compute_ece(conf64, ((p1 > 0.5).astype(int) == y).astype(float))
id_ = dict(
    n=n, n_malignant=int(y.sum()), cls_threshold=tr5["cls_threshold"], temperature=tr5["temperature"], run=tr5["run"],
    ece_recomputed_from_npz_conf=ece_nb_exact, ece_recomputed_from_prob_mal=ece_derived,
    ece_cal_test_results=tr5["ece_cal"], ece_raw_test_results=tr5["ece_raw"],
    abs_diff_to_ece_cal=abs(ece_nb_exact - tr5["ece_cal"]), abs_diff_to_ece_raw=abs(ece_nb_exact - tr5["ece_raw"]),
    conf_equals_max_p=bool(np.allclose(conf_np, np.maximum(p1_32, 1 - p1_32), atol=1e-6)),
    pred_equals_prob_ge_cls_threshold=bool(np.array_equal(pred_np, (p1_32 >= tr5["cls_threshold"]).astype(int))),
    nll_recomputed=nll_binary(p1, y), brier_recomputed=brier(p1, y), auc_recomputed=float(auc_rows(p1[None], y[None])[0]),
    nll_T_audit=q5["EDL + temperature"]["nll"], nll_raw_audit=q5["EDL brut"]["nll"],
    auc_T_audit=q5["EDL + temperature"]["auc"], auc_test_results=tr5["auc"],
)
mx = [fn for fn, r in zip(EX_NAMES, EX) if abs(r["ece_cal"] - ece_nb_exact) < 6e-5 and abs(r["temperature"] - tr5["temperature"]) < 1e-6]
id_["matching_extra_run"] = mx
id_["matching_extra_run_edlT"] = [D["extra"][m].get("edlT") for m in mx]
id_["matching_runs5_model"] = [k for k, v in r5.items() if abs(v["EDL + temperature"] - ece_nb_exact) < 6e-5]
id_["prob_mal_is_temperature_scaled"] = bool(id_["abs_diff_to_ece_cal"] < 1e-6 and id_["abs_diff_to_ece_raw"] > 1e-3)
id_["matching_run_T_log"] = [d for d in TX if d["notebook"] in mx]
res_fixed = dict(identification=id_)

# point estimates
P0 = all_estimators(p1[None], y[None])
point = {k: float(v[0]) for k, v in P0.items()}
a_, b_, cv_, cov_ = logistic_rows(p1[None], y[None])
point["cal_intercept_wald_se"] = float(np.sqrt(cov_[0, 0])); point["cal_slope_wald_se"] = float(np.sqrt(cov_[0, 2]))
point["cal_slope_wald_ci"] = [float(b_[0] - 1.959964 * np.sqrt(cov_[0, 2])), float(b_[0] + 1.959964 * np.sqrt(cov_[0, 2]))]
point["cal_intercept_wald_ci"] = [float(a_[0] - 1.959964 * np.sqrt(cov_[0, 0])), float(a_[0] + 1.959964 * np.sqrt(cov_[0, 0]))]
point["spiegelhalter_z"], point["spiegelhalter_p"] = spiegelhalter(p1, y)
point["ece_ew_10_notebook_function"] = ece_derived
res_fixed["point"] = point

# bin tables (top-label)
def bin_table(kind, nb=10):
    conf = conf64; hitv = ((p1 > 0.5).astype(int) == y).astype(float)
    if kind == "ew":
        bid = ew_binid(conf, nb); edges = np.linspace(0, 1, nb + 1)
    else:
        o = np.argsort(conf, kind="stable"); bid = np.empty(n, int); bid[o] = em_groups(n, nb)
    rows = []
    for b in range(nb):
        m = bid == b
        if m.sum() == 0:
            rows.append(dict(bin=b, n=0)); continue
        k = int(hitv[m].sum()); nn = int(m.sum())
        ci = stats.binomtest(k, nn).proportion_ci(method="wilson")
        rows.append(dict(bin=b, n=nn, lo=float(edges[b]) if kind == "ew" else float(conf[m].min()),
                         hi=float(edges[b + 1]) if kind == "ew" else float(conf[m].max()),
                         mean_conf=float(conf[m].mean()), acc=float(hitv[m].mean()), n_correct=k,
                         acc_wilson95=[float(ci.low), float(ci.high)], gap=float(hitv[m].mean() - conf[m].mean()),
                         contribution=float(nn / n * abs(hitv[m].mean() - conf[m].mean()))))
    return rows


res_fixed["bins_ew10"] = bin_table("ew"); res_fixed["bins_em10"] = bin_table("em")
res_fixed["n_nonempty_ew10_bins"] = int(sum(r["n"] > 0 for r in res_fixed["bins_ew10"]))
res_fixed["top_label_conf_min"] = float(conf64.min())
# classwise (positive-class) equal-width table, for the record
bid1 = ew_binid(p1, 10, include_zero=True)
res_fixed["bins_class1_ew10"] = [dict(bin=b, n=int((bid1 == b).sum()),
                                      mean_p=float(p1[bid1 == b].mean()) if (bid1 == b).any() else None,
                                      frac_malignant=float(y[bid1 == b].mean()) if (bid1 == b).any() else None)
                                 for b in range(10)]

# bootstrap over the 101 test images
rngI = np.random.default_rng(SEED_IMG)
idx = rngI.integers(0, n, size=(B_BOOT, n))
BS = all_estimators(p1[idx], y[idx])
boot = {}
for k, v in BS.items():
    ok = np.isfinite(v)
    boot[k] = dict(point=point[k], boot_mean=float(v[ok].mean()), boot_sd=float(v[ok].std(ddof=1)),
                   ci95_percentile=pct_ci(v), n_valid=int(ok.sum()),
                   cv_boot=float(v[ok].std(ddof=1) / abs(point[k])) if point[k] != 0 else None)
res_fixed["bootstrap"] = boot

# perfect-calibration null (consistency resampling): labels drawn from the model's own probabilities
rngN = np.random.default_rng(SEED_NULL)
ystar = (rngN.random((B_NULL, n)) < p1[None]).astype(int)
Pn = np.broadcast_to(p1, (B_NULL, n))
null = {}
for k, fn_ in [("ece_ew_10", lambda P, Y: ece_ew_rows(P, Y, 10)), ("ece_em_10", lambda P, Y: ece_em_rows(P, Y, 10)),
               ("ece_ew_5", lambda P, Y: ece_ew_rows(P, Y, 5)), ("ece_ew_20", lambda P, Y: ece_ew_rows(P, Y, 20)),
               ("ece_classwise_10", lambda P, Y: ece_classwise_rows(P, Y, 10)[0]), ("brier", brier_rows), ("nll", nll_rows)]:
    v = fn_(Pn, ystar)
    null[k] = dict(observed=point[k], null_mean=float(v.mean()), null_sd=float(v.std(ddof=1)),
                   null_q95=float(np.percentile(v, 95)), null_q50=float(np.percentile(v, 50)),
                   p_upper=float((1 + (v >= point[k]).sum()) / (B_NULL + 1)))
res_fixed["null_perfect_calibration"] = null

# sensitivity to tiny probability perturbations (logit-scale Gaussian noise)
rngP = np.random.default_rng(SEED_PERT)
lg = logit(np.clip(p1, 1e-6, 1 - 1e-6))
bid10 = ew_binid(conf64, 10)
pert = {}
for s in [0.01, 0.02, 0.05, 0.10, 0.20]:
    pp = expit(lg[None] + rngP.normal(0, s, size=(B_PERT, n)))
    Y = np.broadcast_to(y, pp.shape)
    e_ew = ece_ew_rows(pp, Y, 10); e_em = ece_em_rows(pp, Y, 10); e_cw = ece_classwise_rows(pp, Y, 10)[0]
    nl = nll_rows(pp, Y); br = brier_rows(pp, Y)
    cpp = np.maximum(pp, 1 - pp)
    moved = (ew_binid(cpp, 10) != bid10[None]).sum(1)
    flips = ((pp > 0.5) != (p1 > 0.5)[None]).sum(1)
    row = dict(logit_sd=s, mean_images_changing_ew10_bin=float(moved.mean()), max_images_changing_ew10_bin=int(moved.max()),
               mean_argmax_flips=float(flips.mean()), max_abs_prob_change_median=float(np.median(np.abs(pp - p1[None]).max(1))))
    for nm, v, base in [("ece_ew_10", e_ew, point["ece_ew_10"]), ("ece_em_10", e_em, point["ece_em_10"]),
                        ("ece_classwise_10", e_cw, point["ece_classwise_10"]), ("nll", nl, point["nll"]), ("brier", br, point["brier"])]:
        row[nm] = dict(sd=float(v.std(ddof=1)), mean_abs_change=float(np.abs(v - base).mean()),
                       q95_abs_change=float(np.percentile(np.abs(v - base), 95)), mean_shift=float(v.mean() - base))
    pert[str(s)] = row
res_fixed["perturbation"] = pert

# comparison with the across-run spread (same test set, 29 or 27 runs)
sd_run = dict(ece_ew_10=summ["ece_cal"]["sd"], nll=summ["nll"]["sd"], brier=summ["brier"]["sd"], auc=summ["auc"]["sd"])
cmpd = {}
for k in sd_run:
    cmpd[k] = dict(across_run_sd=sd_run[k], fixed_model_boot_sd=boot[k]["boot_sd"],
                   ratio_across_run_over_boot=sd_run[k] / boot[k]["boot_sd"],
                   pert_sd_logit0p01=pert["0.01"].get(k, {}).get("sd") if k != "auc" else None,
                   pert_sd_logit0p02=pert["0.02"].get(k, {}).get("sd") if k != "auc" else None)
    if k != "auc":
        cmpd[k]["pert0p02_sd_over_across_run_sd"] = pert["0.02"][k]["sd"] / sd_run[k]
cmpd["ece_em_10_vs_across_run_ece"] = dict(fixed_model_boot_sd=boot["ece_em_10"]["boot_sd"], across_run_sd_ece_ew10=sd_run["ece_ew_10"])
cmpd["n_runs_ece_cal_below_null_q95"] = int((M["ece_cal"] <= null["ece_ew_10"]["null_q95"]).sum())
cmpd["n_runs_ece_cal_below_null_mean"] = int((M["ece_cal"] <= null["ece_ew_10"]["null_mean"]).sum())
cmpd["note"] = ("bootstrap SD = precision of one run's ECE as an estimate of that model's population ECE (test-sampling noise). "
                "It is NOT a component of the across-run SD, because all runs share the same 101 test images. "
                "Null quantiles are for THIS model's confidence distribution; other runs' null levels are not available.")
res_fixed["comparison"] = cmpd
res["fixed_model"] = res_fixed

json.dump(tojson(res), open(os.path.join(RESDIR, "m5_calibration.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ================================================================= 4. figure
fig, axs = plt.subplots(1, 3, figsize=(PAGE, 2.45), gridspec_kw=dict(width_ratios=[1, 1, 1.1], wspace=0.32))
NSTRIP = 1.10  # y position of the bin-count strip (data units, above accuracy 1)
# (a) classic reliability diagram, 10 equal-width bins (notebook ECE); only non-empty bins drawn
ax = axs[0]
rows = [r for r in res_fixed["bins_ew10"] if r["n"] > 0]
ax.plot([0.5, 1.0], [0.5, 1.0], color=MUTED, lw=0.7, ls="--", zorder=1)
for r in rows:
    ax.add_patch(plt.Rectangle((r["lo"], r["acc_wilson95"][0]), r["hi"] - r["lo"], r["acc_wilson95"][1] - r["acc_wilson95"][0],
                               facecolor=BLUE, alpha=0.12, edgecolor="none", zorder=1))
    ax.plot([r["lo"], r["hi"]], [r["acc"]] * 2, color=BLUE, lw=1.4, solid_capstyle="butt", zorder=3)
    ax.plot([r["mean_conf"]], [r["mean_conf"]], "D", ms=2.8, color="white", mec=INK2, mew=0.7, zorder=4)
    ax.text(0.5 * (r["lo"] + r["hi"]), NSTRIP, f"{r['n']}", ha="center", va="center", fontsize=6.0, color=INK2)
for e in np.linspace(0.5, 1.0, 6):
    ax.axvline(e, ymax=(1.0 + 0.02) / 1.2, color=AXIS, lw=0.4, zorder=0)
ax.text(0.503, NSTRIP, "n", ha="left", va="center", fontsize=6.0, color=MUTED)
ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.4, label="accuracy"),
                   Patch(facecolor=BLUE, alpha=0.12, label="95% Wilson CI"),
                   Line2D([], [], ls="none", marker="D", ms=2.8, mfc="white", mec=INK2, mew=0.7, label="mean confidence")],
          loc="lower right", fontsize=6.0, handlelength=1.2, handletextpad=0.3, borderaxespad=0.15, labelspacing=0.25,
          frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
ax.set_xlim(0.5, 1.0); ax.set_ylim(-0.02, 1.18)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_xlabel("Top-label confidence (bin)"); ax.set_ylabel("Accuracy in bin")
ax.set_title(f"10 equal-width bins: ECE = {point['ece_ew_10']:.3f}", fontsize=7.2, color=INK2, loc="left", pad=3)
ax.grid(axis="x", visible=False)
panel(ax, "(a)")
# (b) equal-mass bins: bins crowd in 0.89-0.96, so they are drawn by rank (x = bin), accuracy vs mean confidence
ax = axs[1]
rows = [r for r in res_fixed["bins_em10"] if r["n"] > 0]
xb = np.arange(1, len(rows) + 1)
ax.plot(xb, [r["mean_conf"] for r in rows], color=INK2, lw=0.7, ls="--", zorder=2)
ax.plot(xb, [r["mean_conf"] for r in rows], "D", ms=2.8, color="white", mec=INK2, mew=0.7, zorder=4, label="mean confidence")
for x_, r in zip(xb, rows):
    ax.plot([x_, x_], r["acc_wilson95"], color=AQUA, lw=1.0, alpha=0.6, zorder=2)
    ax.text(x_, NSTRIP, f"{r['n']}", ha="center", va="center", fontsize=6.0, color=INK2)
ax.plot(xb, [r["acc"] for r in rows], "o", ms=3.6, color=AQUA, mec="white", mew=0.5, zorder=5, label="accuracy (95% Wilson CI)")
ax.text(0.12, NSTRIP, "n", ha="left", va="center", fontsize=6.0, color=MUTED)
ax.set_xlim(0.05, len(rows) + 0.7); ax.set_ylim(-0.02, 1.18)
ax.set_yticks(np.linspace(0, 1, 6))
ax.set_xticks(xb)
ax.set_xlabel("Equal-mass bin, ordered by confidence"); ax.set_ylabel("Probability")
ax.set_title(f"10 equal-mass bins: ECE = {point['ece_em_10']:.3f}", fontsize=7.2, color=INK2, loc="left", pad=3)
ax.legend(loc="lower right", fontsize=6.0, handletextpad=0.3, borderaxespad=0.2)
ax.grid(axis="x", visible=False)
panel(ax, "(b)")
# (c) sampling distributions of the estimator for the fixed model vs the spread over 29 retrainings
ax = axs[2]
cats = [("Bootstrap of test images, 10-bin ECE", BS["ece_ew_10"], BLUE),
        ("Bootstrap of test images, equal-mass ECE", BS["ece_em_10"], AQUA),
        ("Perfectly calibrated model (labels drawn from p)", ece_ew_rows(Pn, ystar, 10), MUTED)]
for j, (lab, v, c) in enumerate(cats):
    yy = len(cats) - j
    q = np.percentile(v, [2.5, 25, 50, 75, 97.5])
    ax.plot([q[0], q[4]], [yy, yy], color=c, lw=0.9)
    ax.plot([q[1], q[3]], [yy, yy], color=c, lw=4.0, solid_capstyle="butt")
    ax.plot([q[2]], [yy], "o", ms=3.2, color="white", mec=c, mew=0.9)
    ax.text(0.0, yy + 0.30, lab, ha="left", va="center", fontsize=6.0, color=INK2)
jit = np.random.default_rng(5).uniform(-0.15, 0.15, N)
ax.scatter(M["ece_cal"], 0 + jit, s=9, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=3)
ax.text(0.0, 0.36, "29 retrainings, 10-bin ECE after T", ha="left", va="center", fontsize=6.0, color=INK2)
ax.axvline(point["ece_ew_10"], color=INK2, lw=0.6, ls=":", zorder=1)
ax.text(point["ece_ew_10"] + 0.002, -0.5, f"fixed model, observed {point['ece_ew_10']:.3f}", ha="left", va="center",
        fontsize=5.8, color=INK2)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_ylim(-0.68, 3.6); ax.set_xlim(0.0, 0.16)
ax.set_xlabel("Expected calibration error")
ax.set_title("Fixed model vs. retrainings", fontsize=7.2, color=INK2, loc="left", pad=3)
ax.grid(axis="y", visible=False)
panel(ax, "(c)")
save(fig, "reliability_run5")

print(json.dumps(tojson(dict(
    identification={k: id_[k] for k in ["ece_recomputed_from_npz_conf", "ece_cal_test_results", "ece_raw_test_results",
                                        "prob_mal_is_temperature_scaled", "nll_recomputed", "nll_T_audit", "brier_recomputed",
                                        "auc_recomputed", "matching_extra_run", "matching_runs5_model"]},
    across_sd_ece_cal=summ["ece_cal"]["sd"], boundary=T["boundary"]["n_hits_T_nll"])), indent=1))
print("written:", os.path.join(RESDIR, "m5_calibration.json"))
