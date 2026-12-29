"""Module m4: conformal risk control (CRC) and Proposition 2 (reparametrisation invariance).

Points addressed
  (1) Proposition 2 predicts that, if a retraining acts on the probability maps as a strictly increasing
      transform g, the test operating curve FNR-versus-region-area is unchanged whereas FNR-versus-lambda
      moves. We test this partially with the five logged operating points of every run (crc_alpha_table).
  (2) The threshold grid {0.02,...,0.98} is fixed, not mapped through g: we bound the grid-resolution error
      with per-run local slopes and with the calibration-risk slack at alpha = 0.10.
  (3) The internal experiment fixes the calibration and test sets: we separate the between-calibration-draw
      variance from the between-model variance where the data allow it, i.e. in the external recalibration
      experiment (BUS-BRA, BUS-UCLM; 4 models; 20 calibration draws of k target images per model).
Pixel-level probability maps were not saved, so no pixel-rank analysis is possible: everything below uses
per-run summary values logged by the notebooks.

Inputs  : ../data/runs_extracted.json, ../data/external/run{1,2,5,6}/{external_seg,test_results}.json,
          ../data/test_per_image_run5.npz
Outputs : ../results/m4_conformal.json, ../../figures/analysis/crc_invariance.pdf (+ .png preview)
Run     : python -I -X utf8 m4_conformal.py
Dependencies: numpy, scipy, matplotlib. Random seeds are fixed. No number is typed by hand except the
design constants of the notebooks (grid step, n_cal, n_rep), which are documented where they are defined
and, when the original repository is available, re-read from the notebook source.
"""
import json, os, re

import numpy as np
from scipy import stats
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
DATA = os.path.join(CODE, "data")
OUT_JSON = os.path.join(CODE, "results", "m4_conformal.json")
FIG = os.path.normpath(os.path.join(CODE, "..", "figures", "analysis"))
os.makedirs(FIG, exist_ok=True)
# Original repository (optional): used only to re-read design constants from the notebook source text.
REPO_NB = os.path.join(os.environ.get("BUSI_REPO", ""), "notebooks") if os.environ.get("BUSI_REPO") else ""

SEED = 20261204
N_BOOT = 5000
ALPHAS = ["0.05", "0.10", "0.15", "0.20", "0.30"]
GRID_STEP = 0.02          # THR_GRID = np.round(np.arange(0.02, 0.99, 0.02), 2) in every notebook
N_CAL = 101               # CRC_CAL_FRAC = 1.0 -> the whole validation set (101 images) calibrates lambda
B_LOSS = 1.0              # loss bound in the CRC rule
N_GRID = 201              # points of the common interpolation grids
N_LEV = 101               # points of the matched-level grids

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


def tojson(o):
    if isinstance(o, dict):
        return {str(k): tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, np.ndarray):
        return [tojson(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def ci(x, q=(2.5, 97.5)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, q[0])), float(np.percentile(x, q[1]))] if len(x) else [None, None]


def sd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1))


res = {"meta": dict(seed=SEED, n_boot=N_BOOT, grid_step=GRID_STEP, n_cal=N_CAL, loss_bound=B_LOSS,
                    n_grid=N_GRID, n_level=N_LEV)}

# =============================================================================================
# Data: per-run operating points (5 target levels) of the CRC outer region
# =============================================================================================
D = json.load(open(os.path.join(DATA, "runs_extracted.json"), encoding="utf-8"))


def run_curve(r):
    t = r.get("crc_alpha_table") or {}
    if not all(a in t for a in ALPHAS):
        return None
    g = lambda k: np.array([float(t[a][k]) for a in ALPHAS])
    return dict(lam=g("lambda"), fnr=g("fnr_test"), area=g("area_out"), dice=g("dice_at_lambda"))


def collect(items, source):
    out = []
    for name, r in items:
        c = run_curve(r)
        if c is None:
            continue
        c.update(name=name, source=source, tag=r.get("tag"), stop=float(r["stop_epoch"]),
                 early=bool(r["stop_epoch"] <= 98), cal_risk=r.get("crc_cal_risk"))
        out.append(c)
    return out


C29 = collect(D["runs29"].items(), "runs29")
CEX = collect(D["extra"].items(), "extra")
C34 = C29 + CEX
res["runs"] = dict(n_runs29_with_table=len(C29), n_extra_with_table=len(CEX),
                   missing=[k for k, r in D["runs29"].items() if run_curve(r) is None],
                   n_early=int(sum(c["early"] for c in C29)), n_late=int(sum(not c["early"] for c in C29)))

# consistency checks of the logged operating points
chk = dict(lambda_on_grid=0, lambda_nondecreasing_in_alpha=0, fnr_nondecreasing_in_lambda=0,
           area_nonincreasing_in_lambda=0, duplicated_lambda=0, lambda_at_grid_max=0)
for c in C34:
    lam = c["lam"]
    chk["lambda_on_grid"] += int(np.allclose(lam / GRID_STEP, np.round(lam / GRID_STEP), atol=1e-6)
                                 and lam.min() >= GRID_STEP - 1e-9 and lam.max() <= 0.98 + 1e-9)
    chk["lambda_nondecreasing_in_alpha"] += int(np.all(np.diff(lam) >= 0))
    o = np.argsort(lam, kind="stable")
    chk["fnr_nondecreasing_in_lambda"] += int(np.all(np.diff(c["fnr"][o]) >= 0))
    chk["area_nonincreasing_in_lambda"] += int(np.all(np.diff(c["area"][o]) <= 0))
    chk["duplicated_lambda"] += int(len(np.unique(lam)) < len(lam))
    chk["lambda_at_grid_max"] += int(np.isclose(lam.max(), 0.98))
chk["n_checked"] = len(C34)
res["runs"]["checks"] = chk


# =============================================================================================
# 1. Reparametrisation-invariance check on the test operating curve
# =============================================================================================
def uniq(x, *ys):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="stable")
    x = x[o]
    ys = [np.asarray(y, float)[o] for y in ys]
    keep = np.r_[True, np.diff(x) > 0]
    return (x[keep],) + tuple(y[keep] for y in ys)


def interp(x, y, xq, method):
    x, y = uniq(x, y)
    xq = np.asarray(xq, float)
    if method == "linear":
        v = np.interp(xq, x, y)
        v[(xq < x[0]) | (xq > x[-1])] = np.nan
        return v
    return PchipInterpolator(x, y, extrapolate=False)(xq)


def common(vals):
    return max(v.min() for v in vals), min(v.max() for v in vals)


def build(curves):
    lam_r = common([c["lam"] for c in curves])
    la_r = common([np.log(c["area"]) for c in curves])
    f_r = common([c["fnr"] for c in curves])
    lg = np.linspace(*lam_r, N_GRID)
    ag = np.linspace(*la_r, N_GRID)
    fg = np.linspace(*f_r, N_GRID)
    M = {}
    for m in ("linear", "pchip"):
        M[m] = dict(
            F_lam=np.array([interp(c["lam"], c["fnr"], lg, m) for c in curves]),
            F_area=np.array([interp(np.log(c["area"]), c["fnr"], ag, m) for c in curves]),
            A_lam=np.exp(np.array([interp(c["lam"], np.log(c["area"]), lg, m) for c in curves])),
            A_fnr=np.exp(np.array([interp(c["fnr"], np.log(c["area"]), fg, m) for c in curves])),
            D_lam=np.array([interp(c["lam"], c["dice"], lg, m) for c in curves]),
            D_area=np.array([interp(np.log(c["area"]), c["dice"], ag, m) for c in curves]),
        )
        for k, v in M[m].items():
            assert np.isfinite(v).all(), (m, k)
    return dict(lg=lg, ag=ag, fg=fg, M=M, ranges=dict(lambda_=list(lam_r), area_pct=[float(np.exp(la_r[0])), float(np.exp(la_r[1]))],
                                                        fnr=list(f_r)))


def matched(Ya, La, Yb, Lb, at=()):
    """Across-run SD of a quantity under parametrisation a (fixed lambda) and b (fixed area or FNR),
    compared at equal levels of the mean across runs (La, Lb: level of each grid point).
    Returns RMS SDs over the overlapping level range, their ratio b/a, and pointwise values."""
    sa, sb = Ya.std(0, ddof=1), Yb.std(0, ddof=1)
    oa, ob = np.argsort(La), np.argsort(Lb)
    la, sa_, lb, sb_ = La[oa], sa[oa], Lb[ob], sb[ob]
    lo, hi = max(la[0], lb[0]), min(la[-1], lb[-1])
    L = np.linspace(lo, hi, N_LEV)
    A, Bv = np.interp(L, la, sa_), np.interp(L, lb, sb_)
    out = dict(level_range=[lo, hi], rms_sd_fixed_lambda=float(np.sqrt(np.mean(A ** 2))),
               rms_sd_fixed_other=float(np.sqrt(np.mean(Bv ** 2))))
    out["ratio"] = out["rms_sd_fixed_other"] / out["rms_sd_fixed_lambda"]
    out["share_of_fixed_lambda_variance_removed"] = 1 - out["ratio"] ** 2
    out["unmatched_mean_sd_fixed_lambda"] = float(sa.mean())
    out["unmatched_mean_sd_fixed_other"] = float(sb.mean())
    out["unmatched_ratio"] = float(sb.mean() / sa.mean())
    pts = {}
    for name, v in at:
        if lo <= v <= hi:
            a_, b_ = float(np.interp(v, la, sa_)), float(np.interp(v, lb, sb_))
            pts[name] = dict(level=v, sd_fixed_lambda=a_, sd_fixed_other=b_, ratio=b_ / a_)
        else:
            pts[name] = dict(level=v, outside_overlap=True)
    out["points"] = pts
    out["_profile"] = dict(level=L, sd_fixed_lambda=A, sd_fixed_other=Bv)
    return out


def fixed_alpha(curves, a):
    i = ALPHAS.index(a)
    return dict(lam=np.array([c["lam"][i] for c in curves]), fnr=np.array([c["fnr"][i] for c in curves]),
                area=np.array([c["area"][i] for c in curves]), dice=np.array([c["dice"][i] for c in curves]))


def invariance(curves, label, rng, boot=True):
    B = build(curves)
    n = len(curves)
    fa = {a: fixed_alpha(curves, a) for a in ALPHAS}
    lev_f = [(f"alpha_{a}", float(fa[a]["fnr"].mean())) for a in ("0.10", "0.15", "0.20")]
    lev_a = [(f"alpha_{a}", float(fa[a]["area"].mean())) for a in ("0.10", "0.15", "0.20")]
    out = dict(label=label, n_runs=n, common_ranges=B["ranges"])

    def summaries(M, idx):
        F_lam, F_area = M["F_lam"][idx], M["F_area"][idx]
        A_lam, A_fnr = M["A_lam"][idx], M["A_fnr"][idx]
        D_lam, D_area = M["D_lam"][idx], M["D_area"][idx]
        s = {}
        s["fnr_fixed_area_vs_fixed_lambda"] = matched(F_lam, F_lam.mean(0), F_area, F_area.mean(0), lev_f)
        s["area_fixed_fnr_vs_fixed_lambda"] = matched(A_lam, A_lam.mean(0), A_fnr, A_fnr.mean(0), lev_a)
        # Dice at lambda is a function of the region only: matched on the mean region area
        s["dice_fixed_area_vs_fixed_lambda"] = matched(D_lam, A_lam.mean(0), D_area, np.exp(B["ag"]), lev_a)
        return s

    full = np.arange(n)
    for m in ("linear", "pchip"):
        s = summaries(B["M"][m], full)
        if boot:
            keys = list(s)
            bt = {k: dict(ratio=[], unmatched_ratio=[], share=[], **{p: [] for p in s[k]["points"]}) for k in keys}
            for _ in range(N_BOOT):
                idx = rng.integers(0, n, n)
                sb = summaries(B["M"][m], idx)
                for k in keys:
                    bt[k]["ratio"].append(sb[k]["ratio"])
                    bt[k]["unmatched_ratio"].append(sb[k]["unmatched_ratio"])
                    bt[k]["share"].append(sb[k]["share_of_fixed_lambda_variance_removed"])
                    for p, v in sb[k]["points"].items():
                        bt[k][p].append(v.get("ratio", np.nan))
            for k in keys:
                s[k]["ratio_ci95"] = ci(bt[k]["ratio"])
                s[k]["unmatched_ratio_ci95"] = ci(bt[k]["unmatched_ratio"])
                s[k]["share_removed_ci95"] = ci(bt[k]["share"])
                s[k]["p_boot_ratio_ge_1"] = float(np.mean(np.array(bt[k]["ratio"]) >= 1))
                for p in s[k]["points"]:
                    if "ratio" in s[k]["points"][p]:
                        s[k]["points"][p]["ratio_ci95"] = ci(bt[k][p])
        out[m] = s
    # SDs at the logged operating points (fixed alpha = fixed calibration-risk target), for reference
    out["sd_at_fixed_alpha"] = {a: dict(lam=sd(fa[a]["lam"]), fnr=sd(fa[a]["fnr"]), area=sd(fa[a]["area"]),
                                         dice=sd(fa[a]["dice"]), mean_fnr=float(fa[a]["fnr"].mean()),
                                         mean_area=float(fa[a]["area"].mean()), mean_lam=float(fa[a]["lam"].mean()))
                                for a in ALPHAS}
    # interpolation-method discrepancy (PCHIP minus linear), RMS over runs and grid
    out["interp_discrepancy_rms"] = {k: float(np.sqrt(np.mean((B["M"]["pchip"][k] - B["M"]["linear"][k]) ** 2)))
                                     for k in ("F_lam", "F_area", "A_lam", "A_fnr")}
    return out, B


rng = np.random.default_rng(SEED)
inv28, B28 = invariance(C29, "28 same-seed runs with the conformal block", rng)
inv34, _ = invariance(C34, "28 runs + 6 out-of-sample runs", rng)
res["invariance"] = {"runs28": inv28, "runs34": inv34}

# ---- reference points at the alpha = 0.10 operating level: SD and stopping-regime contrast
fa10 = fixed_alpha(C29, "0.10")
ref = dict(lambda_ref=float(fa10["lam"].mean()), area_ref=float(fa10["area"].mean()), fnr_ref=float(fa10["fnr"].mean()))
early = np.array([c["early"] for c in C29])
pt = {}
for m in ("linear", "pchip"):
    q = dict(
        fnr_at_lambda_ref=np.array([interp(c["lam"], c["fnr"], [ref["lambda_ref"]], m)[0] for c in C29]),
        fnr_at_area_ref=np.array([interp(np.log(c["area"]), c["fnr"], [np.log(ref["area_ref"])], m)[0] for c in C29]),
        area_at_lambda_ref=np.exp(np.array([interp(c["lam"], np.log(c["area"]), [ref["lambda_ref"]], m)[0] for c in C29])),
        area_at_fnr_ref=np.exp(np.array([interp(c["fnr"], np.log(c["area"]), [ref["fnr_ref"]], m)[0] for c in C29])),
        fnr_at_alpha_0p10=fa10["fnr"], area_at_alpha_0p10=fa10["area"],
    )
    pt[m] = {}
    for k, v in q.items():
        a_, b_ = v[early], v[~early]
        pt[m][k] = dict(n=int(np.isfinite(v).sum()), mean=float(np.nanmean(v)), sd=sd(v),
                        early_mean=float(a_.mean()), early_sd=sd(a_), late_mean=float(b_.mean()), late_sd=sd(b_),
                        diff_early_minus_late=float(a_.mean() - b_.mean()),
                        p_mwu=float(stats.mannwhitneyu(a_, b_).pvalue))
    for x, y in (("fnr_at_area_ref", "fnr_at_lambda_ref"), ("area_at_fnr_ref", "area_at_lambda_ref")):
        pt[m][f"sd_ratio_{x}_over_{y}"] = pt[m][x]["sd"] / pt[m][y]["sd"]
res["reference_points"] = dict(refs=ref, note="refs = means over the 28 runs of lambda, area and FNR at alpha=0.10",
                               values=pt)

# ---- leave-one-point-out check of the interpolation accuracy (interior target levels)
loo = {}
for a in ("0.10", "0.15", "0.20"):
    i = ALPHAS.index(a)
    loo[a] = {}
    for m in ("linear", "pchip"):
        e_area, e_lam, e_alam = [], [], []
        for c in C29:
            keep = np.arange(5) != i
            e_area.append(interp(np.log(c["area"][keep]), c["fnr"][keep], [np.log(c["area"][i])], m)[0] - c["fnr"][i])
            e_lam.append(interp(c["lam"][keep], c["fnr"][keep], [c["lam"][i]], m)[0] - c["fnr"][i])
            e_alam.append(np.exp(interp(c["lam"][keep], np.log(c["area"][keep]), [c["lam"][i]], m)[0]) - c["area"][i])
        e_area, e_lam, e_alam = map(np.array, (e_area, e_lam, e_alam))
        loo[a][m] = dict(fnr_given_area_rmse=float(np.sqrt(np.mean(e_area ** 2))), fnr_given_area_bias=float(e_area.mean()),
                         fnr_given_lambda_rmse=float(np.sqrt(np.mean(e_lam ** 2))), fnr_given_lambda_bias=float(e_lam.mean()),
                         area_given_lambda_rmse=float(np.sqrt(np.mean(e_alam ** 2))),
                         fnr_given_area_rmse_over_sd_fnr_at_alpha=float(np.sqrt(np.mean(e_area ** 2)) / sd(fixed_alpha(C29, a)["fnr"])))
res["interpolation_loo"] = dict(note="each interior point is dropped and predicted from the 4 others (gap doubled: pessimistic)",
                                values=loo)

# =============================================================================================
# 2. Grid-resolution bound
# =============================================================================================
def slopes(curves, a):
    i = ALPHAS.index(a)
    rows = []
    for c in curves:
        lam, F, A = c["lam"], c["fnr"], c["area"]
        r = {}
        for nm, y in (("fnr", F), ("area", A)):
            left = (y[i] - y[i - 1]) / (lam[i] - lam[i - 1]) if i > 0 and lam[i] > lam[i - 1] else np.nan
            right = (y[i + 1] - y[i]) / (lam[i + 1] - lam[i]) if i < 4 and lam[i + 1] > lam[i] else np.nan
            xu, yu = uniq(lam, y)
            pch = float(PchipInterpolator(xu, yu).derivative()(lam[i]))
            r[nm] = dict(left=abs(left), right=abs(right), pchip=abs(pch), max=np.nanmax([abs(left), abs(right)]))
        rows.append(r)
    return rows


grid = {}
for a in ("0.10", "0.05"):
    rows = slopes(C29, a)
    fa = fixed_alpha(C29, a)
    g = dict(across_run_sd=dict(fnr=sd(fa["fnr"]), area=sd(fa["area"]), lam=sd(fa["lam"])))
    for nm in ("fnr", "area"):
        g[nm] = {}
        for est in ("left", "right", "pchip", "max"):
            s_ = np.array([r[nm][est] for r in rows], float)
            if not np.isfinite(s_).any():
                continue
            s_ = s_[np.isfinite(s_)]
            max_err = s_ * GRID_STEP
            unif_sd = s_ * GRID_STEP / np.sqrt(12)
            # grid-induced across-run SD: offset_j = s_j * step * U_j, U_j ~ U(0,1) independent of s_j
            # Var = step^2 (E[s^2]/3 - E[s]^2/4)  (= (s step)^2/12 when all slopes are equal)
            grid_sd = float(GRID_STEP * np.sqrt(np.mean(s_ ** 2) / 3 - np.mean(s_) ** 2 / 4))
            tot = g["across_run_sd"][nm]
            g[nm][est] = dict(n=len(s_), slope_median=float(np.median(s_)), slope_mean=float(s_.mean()),
                              slope_min=float(s_.min()), slope_max=float(s_.max()),
                              max_error_one_step_median=float(np.median(max_err)), max_error_one_step_max=float(max_err.max()),
                              uniform_sd_median=float(np.median(unif_sd)), uniform_sd_max=float(unif_sd.max()),
                              grid_induced_sd_rms=grid_sd, ratio_to_across_run_sd=grid_sd / tot,
                              variance_share=(grid_sd / tot) ** 2)
        # slope at which one grid step (uniform offset) would account for the whole across-run SD
        g[nm]["slope_needed_to_explain_across_run_sd"] = g["across_run_sd"][nm] * np.sqrt(12) / GRID_STEP
        if a != "0.05":
            lr = np.array([[r[nm]["left"], r[nm]["right"]] for r in rows], float)
            g[nm]["n_runs_left_secant_ge_right"] = int((lr[:, 0] >= lr[:, 1]).sum())
    g["note"] = ("slopes are secants between the logged operating points of each run; left = towards the "
                 "previous alpha, right = towards the next alpha, pchip = derivative of the monotone PCHIP "
                 "interpolant at the node, max = max(left, right). The grid error is one-sided: the continuous "
                 "threshold lies in [lambda_hat, lambda_hat + 0.02), so the relevant slope is the one just right of "
                 "the node. When the slope magnitude decreases with lambda (left secant >= right secant), the right "
                 "secant is a lower bound and the left secant an upper bound of that slope; PCHIP is the central "
                 "estimate. For alpha=0.05 only the right secant exists (a lower bound under the same shape) and the "
                 "PCHIP end-derivative is a 3-point extrapolation. grid_induced_sd_rms = step * sqrt(E[s^2]/3 - E[s]^2/4), "
                 "the across-run SD of offsets s_j * step * U_j with U_j ~ U(0,1); with the left secant (which spans the "
                 "steep low-lambda tail) this can exceed the observed SD, i.e. that upper bound is not informative.")
    grid[a] = g

# empirical calibration-side check at alpha = 0.10: slack between the CRC bound and the calibration risk at lambda_hat
alpha = 0.10
bound = (alpha * (N_CAL + 1) - B_LOSS) / N_CAL
cal = np.array([c["cal_risk"] for c in C29], float)
fnr10 = fa10["fnr"]
slack = bound - cal
rho_s = stats.spearmanr(slack, fnr10)
# translate each run's measured slack into an area offset with the invariant test-curve slope |dA/dFNR| at alpha=0.10
dAdF = []
for c in C29:
    xu, yu = uniq(c["fnr"], np.log(c["area"]))
    i10 = ALPHAS.index("0.10")
    dAdF.append(abs(float(PchipInterpolator(xu, yu).derivative()(c["fnr"][i10]))) * c["area"][i10])
dAdF = np.array(dAdF)
area_off = dAdF * slack
grid["calibration_slack_alpha_0.10"] = dict(
    risk_bound=bound, n=int(np.isfinite(cal).sum()), cal_risk_mean=float(cal.mean()), cal_risk_sd=sd(cal),
    slack_mean=float(slack.mean()), slack_sd=sd(slack), slack_min=float(slack.min()), slack_max=float(slack.max()),
    any_negative_slack=bool((slack < -1e-4).any()),
    slack_sd_over_test_fnr_sd=sd(slack) / sd(fnr10),
    spearman_slack_vs_test_fnr=[float(rho_s[0]), float(rho_s[1])],
    dA_dFNR_median=float(np.median(dAdF)), dA_dFNR_range=[float(dAdF.min()), float(dAdF.max())],
    area_offset_mean=float(area_off.mean()), area_offset_sd=sd(area_off), area_offset_max=float(area_off.max()),
    area_offset_sd_over_area_sd=sd(area_off) / sd(fa10["area"]),
    note=("risk_bound = (alpha (n+1) - B) / n: the calibration risk a continuous threshold would reach. The slack is "
          "the risk lost because lambda_hat must be a grid point (calibration risk printed to 4 decimals). The area "
          "offset multiplies each run's slack by |dArea/dFNR| of its own test curve at alpha=0.10 (PCHIP of log area "
          "vs FNR), assuming the calibration slack transfers one-to-one to the test FNR."))
res["grid_resolution"] = grid

# =============================================================================================
# 3. Calibration-draw versus model variability in the external recalibration experiment
# =============================================================================================
N_REP = 20       # crc_degradation(ext, alpha=0.10, sizes=[0,10,20,40,80], n_rep=20), called with defaults
prov = dict(n_rep=N_REP, verified_from_notebook_source=False)
if os.path.isdir(REPO_NB):
    found = {}
    for fn in ("audit-uclm-fix-run1.ipynb", "audit-uclm-fix-run2.ipynb", "audit-uclm-fix-run5.ipynb",
               "audit-uclm-fix-run6-reentrainement.ipynb"):
        nb = json.load(open(os.path.join(REPO_NB, fn), encoding="utf-8"))
        src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        m1 = re.findall(r"def crc_degradation\(ext, alpha=CRC_ALPHA_FNR, sizes=RECAL_SIZES, n_rep=(\d+)\)", src)
        m2 = re.findall(r"^EXT_GROUP_BY_PATIENT\s*=\s*(\w+)", src, re.M)
        m3 = re.findall(r"^RECAL_SIZES\s*=\s*(\[[^\]]*\])", src, re.M)
        m4 = re.findall(r"rng = \[\], np\.random\.RandomState\(SEED\)|rows, rng = \[\], np\.random\.RandomState\(SEED\)", src)
        m5 = re.findall(r"rows = crc_degradation\(r\)", src)
        found[fn] = dict(n_rep=sorted(set(m1)), group_by_patient=sorted(set(m2)), recal_sizes=sorted(set(m3)),
                         rng_reset_per_call=len(m4) > 0, called_with_defaults=len(m5) > 0)
    prov["notebook_source"] = found
    prov["verified_from_notebook_source"] = all(v["n_rep"] == [str(N_REP)] and v["group_by_patient"] == ["True"]
                                                and v["rng_reset_per_call"] and v["called_with_defaults"]
                                                for v in found.values())
prov["design"] = (
    "Per model and target dataset, the per-image FNR curve R[t, i] is computed on the grid. k = 0: the BUSI lambda_hat "
    "(calibrated on the 101 BUSI validation images) is applied to all n target images. k > 0: 20 draws; in each, whole "
    "patients are taken in random order (np.random.RandomState(42).permutation of the sorted unique patient ids) until "
    ">= k images, the list is truncated to k images, lambda is recalibrated by CRC (alpha = 0.10, B = 1, n = k, same grid) "
    "on these k images, and fnr = mean per-image FNR (1 - |region and lesion| / |lesion|) on the remaining n - k images. "
    "Stored: fnr = mean over the 20 draws, fnr_sd = np.std (ddof = 0) over the 20 draws, lambda = mean lambda_hat. "
    "The generator is re-seeded with SEED = 42 at each call, and the dataset order and patient ids are the same for all "
    "models, so the 20 calibration subsets are identical across the 4 models (common random numbers). Truncation to k "
    "images can leave the remaining images of the last drawn patient in the evaluation set (at most one patient per draw). "
    "Patient ids: BUS-BRA from bus_data.csv (1064 patients, at most 2 images each); BUS-UCLM from the image "
    "number in the file name, which is NOT a patient identifier, so its k > 0 rows are not patient-disjoint and are not "
    "used in the article (see proposed_experiments/patient_disjoint_crc.py). Empty masks excluded. Images CLAHE-equalised as in training "
    "(the json files are the second, CLAHE-aligned pass of the uclm-fix notebooks).")
res["external_provenance"] = prov

EXT = {}
for rn in ("run1", "run2", "run5", "run6"):
    e = json.load(open(os.path.join(DATA, "external", rn, "external_seg.json"), encoding="utf-8"))
    tr = json.load(open(os.path.join(DATA, "external", rn, "test_results.json"), encoding="utf-8"))
    # identify the model among the 29 + 6 runs by its internal Dice and its BUSI lambda
    match = [k for k, r in list(D["runs29"].items()) + list(D["extra"].items())
             if r.get("dice_img") is not None and abs(r["dice_img"] - tr["dice_img_mean"]) < 0.01
             and r.get("crc_lambda") is not None and abs(r["crc_lambda"] - e["lambda_outer"]) < 1e-6]
    src = None
    if match:
        src = "runs29" if match[0] in D["runs29"] else "extra"
    stop = (D["runs29"].get(match[0]) or D["extra"].get(match[0]))["stop_epoch"] if match else None
    EXT[rn] = dict(json=e, internal_dice=tr["dice_img_mean"], match=match, match_source=src, stop=stop)

ext_out = dict(models={rn: dict(internal_dice=v["internal_dice"], busi_lambda=v["json"]["lambda_outer"],
                                matched_run=v["match"], matched_source=v["match_source"], stop_epoch=v["stop"])
                       for rn, v in EXT.items()})
for ds in ("BUS-BRA", "BUS-UCLM"):
    rows_by_k = {}
    ks = sorted({w["k"] for v in EXT.values() for w in v["json"]["per_dataset"][ds]})
    n_img = EXT["run1"]["json"]["selective"][ds]["curve"][0]["n"]
    for k in ks:
        W = {rn: next(w for w in v["json"]["per_dataset"][ds] if w["k"] == k) for rn, v in EXT.items()}
        f = np.array([W[rn]["fnr"] for rn in EXT])
        s = np.array([W[rn]["fnr_sd"] for rn in EXT])
        lam = np.array([W[rn]["lambda"] for rn in EXT])
        row = dict(k=k, per_model=dict(fnr=dict(zip(EXT, f)), fnr_sd_ddof0=dict(zip(EXT, s)), mean_lambda=dict(zip(EXT, lam))),
                   mean_fnr=float(f.mean()), between_model_sd_of_mean_fnr=sd(f))
        if k == 0:
            row["note"] = "zero-shot: BUSI lambda, all n images, no draw (fnr_sd = 0)"
            row["n_models_fnr_gt_alpha"] = int((f > alpha).sum())
        else:
            m_ = len(f)
            s2w_raw = float(np.mean(s ** 2))
            s2w = s2w_raw * N_REP / (N_REP - 1)               # unbiased within-model between-draw variance
            s2b = float(np.var(f, ddof=1))                     # between-model variance of the 20-draw means
            s2m = s2b - s2w / N_REP                            # minus the draw noise of a 20-draw mean
            df_w = m_ * (N_REP - 1)
            row.update(
                crc_effective_target=(alpha * (k + 1) - B_LOSS) / k,
                within_draw_var=s2w, within_draw_sd=float(np.sqrt(s2w)),
                within_draw_sd_ci95=[float(np.sqrt(s2w * df_w / stats.chi2.ppf(0.975, df_w))),
                                     float(np.sqrt(s2w * df_w / stats.chi2.ppf(0.025, df_w)))],
                within_draw_sd_per_model_range=[float(s.min() * np.sqrt(N_REP / (N_REP - 1))), float(s.max() * np.sqrt(N_REP / (N_REP - 1)))],
                between_model_var_uncorrected=s2b,
                between_model_sd_uncorrected_ci95=[float(np.sqrt(s2b * (m_ - 1) / stats.chi2.ppf(0.975, m_ - 1))),
                                                   float(np.sqrt(s2b * (m_ - 1) / stats.chi2.ppf(0.025, m_ - 1)))],
                between_model_var_corrected=s2m,
                between_model_sd_corrected=float(np.sqrt(s2m)) if s2m > 0 else 0.0,
                ratio_within_draw_to_between_model_uncorrected=s2w / s2b,
                ratio_within_draw_to_between_model_corrected=(s2w / s2m) if s2m > 0 else None,
                share_of_single_draw_variance_due_to_draw=s2w / (s2w + max(s2m, 0.0)),
                share_due_to_draw_lower_bound=s2w / (s2w + s2b),
            )
            # limited repeated-sampling validity check: over random calibration draws from the target pool,
            # CRC promises E[FNR] <= alpha; the 20-draw mean estimates that expectation per model.
            se = s * np.sqrt(N_REP / (N_REP - 1)) / np.sqrt(N_REP)
            z = (f - alpha) / se
            row["validity_check"] = dict(
                per_model_mean_minus_alpha=dict(zip(EXT, f - alpha)), per_model_mc_se=dict(zip(EXT, se)),
                per_model_t=dict(zip(EXT, z)), n_models_mean_gt_alpha=int((f > alpha).sum()),
                max_t=float(z.max()), p_one_sided_at_max_t_uncorrected=float(stats.t.sf(z.max(), N_REP - 1)))
        rows_by_k[str(k)] = row
    ext_out[ds] = dict(n_images=n_img, rows=rows_by_k)
ext_out["note"] = (
    "within_draw_var = mean over models of fnr_sd^2 x 20/19 (fnr_sd was np.std with ddof = 0). between_model_var_uncorrected "
    "= sample variance (ddof = 1) of the 4 per-model mean FNRs. corrected = uncorrected - within_draw_var / 20, the "
    "expected draw noise of a 20-draw mean if draws were independent across models. Because the 20 calibration subsets "
    "are identical across models (common random numbers), the draw main effect cancels between models; the subtraction "
    "therefore over-corrects and the corrected value is a lower bound of the between-model variance, the uncorrected "
    "value an upper bound. share_of_single_draw_variance_due_to_draw = within / (within + corrected between): for one "
    "model and one calibration draw of k images. 4 models only: between-model SDs have 3 degrees of freedom.")
res["external_decomposition"] = ext_out

# ---- internal analogue (approximate): calibration-draw SD of the realised FNR with n_cal = 101
NPZ = np.load(os.path.join(DATA, "test_per_image_run5.npz"), allow_pickle=False)
pf = NPZ["fn"] / np.maximum(NPZ["tp"] + NPZ["fn"], 1)
has_les = (NPZ["tp"] + NPZ["fn"]) > 0
mu = float(fa10["fnr"].mean())
res["internal_calibration_draw_reference"] = dict(
    per_image_fnr_proxy_mean=float(pf[has_les].mean()), per_image_fnr_proxy_sd=float(pf[has_les].std(ddof=1)),
    n_images_with_lesion=int(has_les.sum()),
    approx_draw_sd_proxy=float(pf[has_les].std(ddof=1) / np.sqrt(N_CAL)),
    approx_draw_sd_bernoulli_bound=float(np.sqrt(mu * (1 - mu) / N_CAL)),
    across_run_sd_fnr_alpha_0p10=sd(fa10["fnr"]),
    note=("Not a measurement. If lambda_hat fixes the calibration risk at the CRC bound, a new calibration draw of n_cal "
          "images moves the true risk at lambda_hat by about sd_img / sqrt(n_cal). sd_img is proxied by the per-image FNR "
          "of one model at its binarisation threshold (not at lambda_hat); the Bernoulli bound uses sd_img <= sqrt(mu (1 - mu)) "
          "for a loss in [0, 1] with mean mu = mean realised FNR at alpha = 0.10."))

# =============================================================================================
# 4. Figure: per-run operating curves, FNR vs lambda and FNR vs region area
# =============================================================================================
def panel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom")


fig, axs = plt.subplots(1, 2, figsize=(PAGE, 2.5), sharey=True, gridspec_kw=dict(wspace=0.12))
rng_lam, rng_area = B28["ranges"]["lambda_"], B28["ranges"]["area_pct"]
SHADE = "#efeee8"
axs[0].axvspan(*rng_lam, color=SHADE, zorder=0, lw=0)
axs[1].axvspan(*rng_area, color=SHADE, zorder=0, lw=0)
order = sorted(range(len(C29)), key=lambda j: C29[j]["early"])      # draw late runs first, early on top
for j in order:
    c = C29[j]
    col = ORANGE if c["early"] else BLUE
    xu, yu = uniq(c["lam"], c["fnr"])
    xs = np.linspace(xu[0], xu[-1], 200)
    axs[0].plot(xs, PchipInterpolator(xu, yu)(xs), color=col, lw=0.6, alpha=0.65, zorder=2)
    axs[0].plot(c["lam"], c["fnr"], "o", ms=2.3, color=col, mec="white", mew=0.3, zorder=3)
    xu, yu = uniq(np.log(c["area"]), c["fnr"])
    xs = np.linspace(xu[0], xu[-1], 200)
    axs[1].plot(np.exp(xs), PchipInterpolator(xu, yu)(xs), color=col, lw=0.6, alpha=0.65, zorder=2)
    axs[1].plot(c["area"], c["fnr"], "o", ms=2.3, color=col, mec="white", mew=0.3, zorder=3)
axs[0].set_xlim(0, 1.0)
axs[0].set_xlabel("CRC threshold λ (probability scale)")
axs[0].set_ylabel("Realized test FNR")
axs[1].set_xscale("log")
axs[1].set_xlim(7.0, 40.0)
axs[1].xaxis.set_major_locator(FixedLocator([8, 10, 15, 20, 30, 40]))
axs[1].xaxis.set_minor_locator(NullLocator())
axs[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
axs[1].set_xlabel("Conformal region area (% of image, log scale)")
axs[0].set_ylim(0, 0.28)
s_p = inv28["pchip"]["fnr_fixed_area_vs_fixed_lambda"]["points"]["alpha_0.10"]
txt_l = (f"SD across runs at fixed λ\n(mean FNR {s_p['level']:.3f}): {s_p['sd_fixed_lambda']:.4f}")
txt_a = (f"SD across runs at fixed area\n(mean FNR {s_p['level']:.3f}): {s_p['sd_fixed_other']:.4f}")
axs[0].text(0.03, 0.97, txt_l, transform=axs[0].transAxes, ha="left", va="top", fontsize=6.6, color=INK2, linespacing=1.3)
axs[1].text(0.97, 0.97, txt_a, transform=axs[1].transAxes, ha="right", va="top", fontsize=6.6, color=INK2, linespacing=1.3)
ne, nl = int(early.sum()), int((~early).sum())
h1, = axs[0].plot([], [], color=ORANGE, lw=1.2, marker="o", ms=2.5, label=f"stopped by epoch 98 (n = {ne})")
h2, = axs[0].plot([], [], color=BLUE, lw=1.2, marker="o", ms=2.5, label=f"stopped later (n = {nl})")
h3 = Patch(facecolor=SHADE, edgecolor=AXIS, linewidth=0.4, label="range covered by all runs")
fig.legend(handles=[h1, h2, h3], loc="lower center", bbox_to_anchor=(0.5, 0.965), ncol=3, handlelength=1.6,
           columnspacing=2.0)
panel(axs[0], "(a)")
panel(axs[1], "(b)")
fig.savefig(os.path.join(FIG, "crc_invariance.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(FIG, "crc_invariance.png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
plt.close(fig)
res["figure"] = dict(pdf="figures/analysis/crc_invariance.pdf", png="figures/analysis/crc_invariance.png",
                     annotated_values=dict(level=s_p["level"], sd_fixed_lambda=s_p["sd_fixed_lambda"],
                                           sd_fixed_area=s_p["sd_fixed_other"]))


# =============================================================================================
# write results (profiles dropped from the json except a coarse version for the main comparison)
# =============================================================================================
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_profile"}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


prof = inv28["pchip"]["fnr_fixed_area_vs_fixed_lambda"]["_profile"]
sel = np.linspace(0, N_LEV - 1, 11).astype(int)
out = strip(res)
out["invariance"]["runs28"]["pchip"]["fnr_fixed_area_vs_fixed_lambda"]["profile_11pts"] = {
    k: np.asarray(v)[sel] for k, v in prof.items()}
json.dump(tojson(out), open(OUT_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ----------------------------------------------------------------- console summary
p = lambda *a: print(*a)
p("runs:", res["runs"]["n_runs29_with_table"], "+", res["runs"]["n_extra_with_table"], "| checks", chk)
for lab, inv in (("28", inv28), ("34", inv34)):
    p(f"\n== invariance ({lab} runs); common ranges", {k: [round(x, 4) for x in v] for k, v in inv["common_ranges"].items()})
    for m in ("linear", "pchip"):
        for k in ("fnr_fixed_area_vs_fixed_lambda", "area_fixed_fnr_vs_fixed_lambda", "dice_fixed_area_vs_fixed_lambda"):
            s = inv[m][k]
            p(f"  {m:6s} {k:34s} levels [{s['level_range'][0]:.4f},{s['level_range'][1]:.4f}] rmsSD lam {s['rms_sd_fixed_lambda']:.4f}"
              f" other {s['rms_sd_fixed_other']:.4f} ratio {s['ratio']:.3f} CI {np.round(s.get('ratio_ci95', [np.nan]*2), 3)}"
              f" share {s['share_of_fixed_lambda_variance_removed']:.3f} unmatched {s['unmatched_ratio']:.3f}")
            for pn, v in s["points"].items():
                if "ratio" in v:
                    p(f"         @{pn} level {v['level']:.4f}: sd lam {v['sd_fixed_lambda']:.4f} other {v['sd_fixed_other']:.4f} ratio {v['ratio']:.3f} CI {np.round(v.get('ratio_ci95', [np.nan]*2), 3)}")
    p("  interp discrepancy", inv["interp_discrepancy_rms"])
p("\nsd at fixed alpha:", {a: {k: round(v, 4) for k, v in d.items()} for a, d in inv28["sd_at_fixed_alpha"].items()})
p("\nreference points", ref)
for m in ("pchip", "linear"):
    for k, v in pt[m].items():
        p(f"  {m} {k}: {v if not isinstance(v, dict) else {kk: round(vv, 4) for kk, vv in v.items()}}")
p("\nLOO", json.dumps(tojson(loo), indent=0)[:2000])
p("\n== grid")
for a in ("0.10", "0.05"):
    p(a, "across-run SD", grid[a]["across_run_sd"])
    for nm in ("fnr", "area"):
        p(f"   {nm} slope needed {grid[a][nm]['slope_needed_to_explain_across_run_sd']:.3f}; left>=right in "
          f"{grid[a][nm].get('n_runs_left_secant_ge_right')} runs")
        for est, v in grid[a][nm].items():
            if not isinstance(v, dict):
                continue
            p(f"   {nm} {est:5s} slope med {v['slope_median']:.4f} [{v['slope_min']:.4f},{v['slope_max']:.4f}] maxerr med {v['max_error_one_step_median']:.4f}"
              f" max {v['max_error_one_step_max']:.4f} unifSD med {v['uniform_sd_median']:.4f} gridSD {v['grid_induced_sd_rms']:.4f}"
              f" ratio {v['ratio_to_across_run_sd']:.3f} var share {v['variance_share']:.3f}")
p("slack", grid["calibration_slack_alpha_0.10"])
p("\n== external provenance verified:", prov["verified_from_notebook_source"], prov.get("notebook_source"))
p("models", ext_out["models"])
for ds in ("BUS-BRA", "BUS-UCLM"):
    p(ds, "n =", ext_out[ds]["n_images"])
    for k, r in ext_out[ds]["rows"].items():
        if k == "0":
            p("  k=0", {kk: round(vv, 4) for kk, vv in r["per_model"]["fnr"].items()}, "lam", r["per_model"]["mean_lambda"],
              "between SD", round(r["between_model_sd_of_mean_fnr"], 4), "n>alpha", r["n_models_fnr_gt_alpha"])
        else:
            p(f"  k={k} target {r['crc_effective_target']:.4f} mean {r['mean_fnr']:.4f} withinSD {r['within_draw_sd']:.4f} "
              f"betweenSD unc {np.sqrt(r['between_model_var_uncorrected']):.4f} corr {r['between_model_sd_corrected']:.4f} "
              f"ratio unc {r['ratio_within_draw_to_between_model_uncorrected']:.2f} corr {r['ratio_within_draw_to_between_model_corrected']} "
              f"share {r['share_of_single_draw_variance_due_to_draw']:.3f}")
            v = r["validity_check"]
            p(f"        validity: mean-alpha {({kk: round(vv, 4) for kk, vv in v['per_model_mean_minus_alpha'].items()})} "
              f"t {({kk: round(vv, 2) for kk, vv in v['per_model_t'].items()})} n>alpha {v['n_models_mean_gt_alpha']} "
              f"p@max {v['p_one_sided_at_max_t_uncorrected']:.3f}")
p("internal ref", res["internal_calibration_draw_reference"])
p("written", OUT_JSON)
