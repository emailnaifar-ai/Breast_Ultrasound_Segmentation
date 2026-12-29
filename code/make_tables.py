"""Write LaTeX table bodies from the result files, so that table numbers cannot drift from the analysis.

Outputs: ../tables/tab_test_quantities.tex (Table 2) and ../tables/tab_validation_parameters.tex (Table 3).
"""
import json, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tables")
os.makedirs(OUT, exist_ok=True)
M1 = {s["key"]: s for s in json.load(open(os.path.join(HERE, "results", "m1_spectrum.json"), encoding="utf-8"))["spectrum"]}
M9 = json.load(open(os.path.join(HERE, "results", "m9_table_cells.json"), encoding="utf-8"))["spectrum_cells"]

K_PLAN = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)          # 2.80
F1 = K_PLAN * np.sqrt(2.0)                                       # planning MDD, m = 1, sigma known


def nct_factor(m, alpha=0.05, power=0.80):
    """Smallest delta/sigma detected by a two-sample t test with m runs per arm (noncentral t)."""
    from scipy.optimize import brentq
    df = 2 * m - 2
    tc = stats.t.ppf(1 - alpha / 2, df)
    f = lambda d: (stats.nct.sf(tc, df, d / np.sqrt(2 / m)) + stats.nct.cdf(-tc, df, d / np.sqrt(2 / m))) - power
    return brentq(f, 0.01, 10)


F5 = nct_factor(5)
ROWS = [  # key, layer, label, decimals for mean/SD, dispersion kind
    ("dice", "Overlap", "Dice, per image (\\%)", 2, "log"),
    ("dice_agg", "", "Dice, aggregate (\\%)", 2, "log"),
    ("iou", "", "IoU, per image (\\%)", 2, "log"),
    ("hd95", "Boundary", "HD95 (px)", 2, "log"),
    ("auc", "Classification", "AUC", 3, "logit"),
    ("acc", "", "Accuracy (\\%)", 2, "logit"),
    ("f1", "", "F1 score (\\%)", 2, "logit"),
    ("ece_raw", "Calibration", "ECE, before scaling", 3, "log"),
    ("ece_cal", "", "ECE, after temperature", 3, "log"),
    ("nll", "", "NLL, after temperature", 3, "log"),
    ("brier", "", "Brier score, after temperature", 4, "log"),
    ("rho_band", "Uncertainty", "Deferral score, Spearman $\\rho$", 3, "z"),
    ("eaurc", "", "Deferral score, E-AURC", 4, "log"),
    ("dice90", "Selective", "Dice at 90\\% coverage (\\%)", 2, "log"),
    ("dice75", "", "Dice at 75\\% coverage (\\%)", 2, "log"),
    ("fnr", "Conformal", "Realized FNR ($\\alpha=0.10$)", 4, "log"),
    ("area_out", "($\\alpha=0.10$)", "Region area (\\% of image)", 2, "log"),
    ("nfail", "Failures", "Gross failures per run", 2, "count"),
]


def fmt(x, d):
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if x < 0 else s



lines = []
for key, layer, label, d, kind in ROWS:
    s = M1[key]
    lo, hi = s["sd_ci_boot_bca"] if key == "acc" else s["sd_ci_chi2"]   # accuracy rejects normality: BCa interval
    if kind == "log":
        disp = f"{s['sd_log'] * 100:.1f} [{s['sd_log_ci_chi2'][0] * 100:.1f}, {s['sd_log_ci_chi2'][1] * 100:.1f}]"
    elif kind == "logit":
        disp = f"logit {M9[key]['sd_logit']:.3f}"
    elif kind == "z":
        disp = f"$z$: {s['sd_fisher_z']:.3f}"
    else:
        vlo, vhi = s["var_over_mean_ci_boot_bca"]
        disp = f"var/mean {s['var_over_mean']:.2f} [{vlo:.2f}, {vhi:.2f}]"
    mdd1 = F1 * s["sd"]; mdd5 = F5 * s["sd"]
    lines.append(f"{layer} & {label} & {s['n']} & {fmt(s['mean'], d)} & {fmt(s['sd'], d)} [{fmt(lo, d)}, {fmt(hi, d)}] & {disp} & "
                 f"{fmt(s['min'], d)} to {fmt(s['max'], d)} & {fmt(mdd1, d)} & {fmt(mdd5, d)}\\\\")
open(os.path.join(OUT, "tab_test_quantities.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
lines = []
OP = [("lam", "Operating", "CRC threshold $\\hat\\lambda$", 3, "logit", M1["lam"]["sd_logit"]),
      ("segthr", "parameters", "Binarization threshold", 3, "logit", M1["segthr"]["sd_logit"]),
      ("clsthr", "(validation)", "Decision threshold, retained", 3, "logit", M1["clsthr"]["sd_logit"]),
      (None, "", "Decision threshold, selected$^{\\dagger}$", 3, "logit", M9["clsthr_pre_guard"]["sd_logit"]),
      ("T", "", "Temperature $T$", 3, "log", M1["T"]["sd_log"]),
      ("stop", "", "Stopping epoch", 1, "log", M9["stop"]["sd_log"])]
for key, layer, label, d, kind, val in OP:
    if key is None:
        P = M9["clsthr_pre_guard"]
        n, mean, sd, mn, mx = P["n"], P["mean"], P["sd"], P["min"], P["max"]
        lo, hi = P["sd_ci_chi2"]
    else:
        s = M1[key]
        n, mean, sd, mn, mx = s["n"], s["mean"], s["sd"], s["min"], s["max"]
        lo, hi = s["sd_ci_boot_bca"] if key == "stop" else s["sd_ci_chi2"]   # stopping epoch rejects normality: BCa
    disp = f"{kind} {val:.3f}"
    lines.append(f"{label} & {n} & {fmt(mean, d)} & {fmt(sd, d)} [{fmt(lo, d)}, {fmt(hi, d)}] & {disp} & "
                 f"{fmt(mn, d)} to {fmt(mx, d)}\\\\")
open(os.path.join(OUT, "tab_validation_parameters.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("factors: planning m=1", round(F1, 3), "| t-test m=5", round(F5, 3))
