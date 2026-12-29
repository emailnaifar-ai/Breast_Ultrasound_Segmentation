"""Table cells and prediction intervals computed from the logged per-run values.

A. Spectrum cells used by make_tables.py (logit SDs of AUC, accuracy, F1; log SD of the
   stopping epoch; pre-guard decision threshold), and the Shapiro-Wilk tests, Holm-adjusted over the 24 quantities
   of Tables 2 and 3 (lesion coverage equals 100(1 - FNR) and is not listed).
B. Conformal risk control across target levels on the scales of Table 2 (logit SD for lambda-hat, SD of logs for
   the realized FNR and the region area), with the grid ceiling at alpha = 0.30.
C. Dispersion of the group-conditional (tercile) thresholds on the logit scale.
D. 95% prediction intervals from the same-seed runs for the six further runs, with lambda-hat on the logit scale.

Reads ../data/runs_extracted.json, ../results/m1_spectrum.json, ../results/m0_decision_threshold.json;
writes ../results/m9_table_cells.json.
"""
import json, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
D = json.load(open(os.path.join(ROOT, "data", "runs_extracted.json"), encoding="utf-8"))
R = list(D["runs29"].values())
EX = list(D["extra"].values())
M1 = {s["key"]: s for s in json.load(open(os.path.join(ROOT, "results", "m1_spectrum.json"), encoding="utf-8"))["spectrum"]}
DT = json.load(open(os.path.join(ROOT, "results", "m0_decision_threshold.json"), encoding="utf-8"))
out = {}


def logit(p):
    p = np.asarray(p, float)
    return np.log(p / (1 - p))


def chi2_ci(sd, n):
    return [float(sd * np.sqrt((n - 1) / stats.chi2.ppf(q, n - 1))) for q in (0.975, 0.025)]


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
    return adj


# ---------------------------------------------------------------- A. spectrum cells
A = {}
for key, scale in [("auc", 1.0), ("acc", 100.0), ("f1", 100.0)]:
    x = np.array([r[key] for r in R if r.get(key) is not None], float) / scale
    z = logit(x); sd = float(z.std(ddof=1))
    A[key] = dict(n=len(x), sd_logit=sd, sd_logit_ci_chi2=chi2_ci(sd, len(x)), shapiro_p_logit=float(stats.shapiro(z).pvalue))
st = np.array([r["stop_epoch"] for r in R], float)
A["stop"] = dict(n=len(st), sd_log=float(np.log(st).std(ddof=1)), note="computed despite right-censoring at 180 (one run)")
pre = np.array([x["pre_guard"] for x in DT["runs"]], float)
sdp = float(pre.std(ddof=1))
A["clsthr_pre_guard"] = dict(n=len(pre), mean=float(pre.mean()), sd=sdp, sd_ci_chi2=chi2_ci(sdp, len(pre)),
                             min=float(pre.min()), max=float(pre.max()), sd_logit=float(logit(pre).std(ddof=1)),
                             shapiro_p=float(stats.shapiro(pre).pvalue))
TABLE_KEYS = ["dice", "dice_agg", "iou", "hd95", "auc", "acc", "f1", "ece_raw", "ece_cal", "nll", "brier", "rho_band", "eaurc",
              "dice90", "dice75", "fnr", "area_out", "nfail", "lam", "segthr", "clsthr", "T", "stop"]
items = [(k, M1[k]["shapiro_p"]) for k in TABLE_KEYS] + [("clsthr_pre_guard", A["clsthr_pre_guard"]["shapiro_p"])]
adj = holm([p for _, p in items])
A["shapiro_holm_table"] = dict(n_tests=len(items), holm_p={k: float(a) for (k, _), a in zip(items, adj)},
                               holm_below_0_05=[k for (k, _), a in zip(items, adj) if a < 0.05],
                               raw_p={k: float(p) for k, p in items},
                               note="Quantities of Tables 2 and 3; lesion coverage = 100(1-FNR) dropped (Shapiro-Wilk is affine invariant)")
gt = np.array([r["gt_coverage_outer"] for r in R if r.get("gt_coverage_outer") is not None], float)
fn = np.array([r["crc_fnr_test"] for r in R if r.get("gt_coverage_outer") is not None], float)
A["coverage_equals_1_minus_fnr_max_abs_diff"] = float(np.max(np.abs(gt - 100 * (1 - fn))))
out["spectrum_cells"] = A

# ---------------------------------------------------------------- B. CRC across target levels
B = {}
crc_runs = [r for r in R if r.get("crc_alpha_table")]
for a in ["0.05", "0.10", "0.15", "0.20", "0.30"]:
    lam = np.array([r["crc_alpha_table"][a]["lambda"] for r in crc_runs], float)
    fnr = np.array([r["crc_alpha_table"][a]["fnr_test"] for r in crc_runs], float)
    area = np.array([r["crc_alpha_table"][a]["area_out"] for r in crc_runs], float)
    capped = lam >= 0.98 - 1e-9
    B[a] = dict(n=len(lam), lam_mean=float(lam.mean()), lam_min=float(lam.min()), lam_max=float(lam.max()),
                lam_sd_logit=float(logit(lam).std(ddof=1)),
                fnr_mean=float(fnr.mean()), fnr_sd_log_x100=float(100 * np.log(fnr).std(ddof=1)),
                area_mean=float(area.mean()), area_min=float(area.min()), area_max=float(area.max()),
                area_sd_log_x100=float(100 * np.log(area).std(ddof=1)),
                n_fnr_above_alpha=int((fnr > float(a)).sum()), n_lambda_at_grid_max=int(capped.sum()))
    if capped.any() and (~capped).any():
        B[a]["capped"] = dict(fnr_mean=float(fnr[capped].mean()), area_mean=float(area[capped].mean()))
        B[a]["uncapped"] = dict(n=int((~capped).sum()), fnr_mean=float(fnr[~capped].mean()),
                                area_sd_log_x100=float(100 * np.log(area[~capped]).std(ddof=1)))
out["crc_by_alpha"] = B

# ---------------------------------------------------------------- C. group-conditional thresholds
C = {}
grp_runs = [r for r in R if r.get("crc_groups") and len(r["crc_groups"]) >= 3]
for g in range(3):
    lam = np.array([r["crc_groups"][g]["lambda"] for r in grp_runs], float)
    lam_c = np.clip(lam, 0.02, 0.98)
    C[f"tercile_{g + 1}"] = dict(n=len(lam), mean=float(lam.mean()), min=float(lam.min()), max=float(lam.max()),
                                 sd_logit=float(logit(lam_c).std(ddof=1)),
                                 n_fnr_above_0_10=int(sum(r["crc_groups"][g]["fnr_test_cond"] > 0.10 for r in grp_runs)),
                                 n_cal_median=float(np.median([r["crc_groups"][g]["n_cal"] for r in grp_runs])))
C["marginal_sd_logit"] = float(logit(np.array([r["crc_lambda"] for r in grp_runs], float)).std(ddof=1))
out["crc_groups"] = C

# ---------------------------------------------------------------- D. prediction intervals for the six further runs
def pi(x, scale="raw"):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    y = logit(x) if scale == "logit" else x
    t = stats.t.ppf(0.975, n - 1); s = y.std(ddof=1); m = y.mean(); h = t * s * np.sqrt(1 + 1 / n)
    lo, hi = m - h, m + h
    if scale == "logit":
        lo, hi = 1 / (1 + np.exp(-lo)), 1 / (1 + np.exp(-hi))
    return n, [float(lo), float(hi)]


SPEC = [("dice", "dice_img", "raw"), ("lam", "crc_lambda", "logit"), ("fnr", "crc_fnr_test", "raw"),
        ("ece_cal", "ece_cal", "raw"), ("auc", "auc", "raw"), ("hd95", "hd95_px", "raw")]
Dd = {}
n_in = n_tot = 0
for k, f, sc in SPEC:
    n, (lo, hi) = pi([np.nan if r.get(f) is None else r[f] for r in R], sc)
    vals = [(e["tag"], e.get(f)) for e in EX if e.get(f) is not None]
    outside = [dict(tag=t, value=v) for t, v in vals if not (lo <= v <= hi)]
    same = np.array([r[f] for r in R if r.get(f) is not None], float)
    Dd[k] = dict(scale=sc, n_same_seed=n, pi95=[lo, hi], extra_values=[v for _, v in vals],
                 extra_min=float(min(v for _, v in vals)), extra_max=float(max(v for _, v in vals)),
                 n_inside=len(vals) - len(outside), n_extra=len(vals), outside=outside,
                 same_seed_min=float(same.min()), same_seed_max=float(same.max()))
    n_in += len(vals) - len(outside); n_tot += len(vals)
Dd["total_inside"] = n_in; Dd["total_values"] = n_tot
Dd["extra_stops"] = [e["stop_epoch"] for e in EX]
out["out_of_sample_pi"] = Dd

json.dump(out, open(os.path.join(ROOT, "results", "m9_table_cells.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
