"""E4 -- variance components for the multi-split design (5 group-aware splits x 5 runs per split).

Model (balanced, one-way random effects, runs nested in splits):
    Y_sr = mu + S_s + e_r(s),   S_s ~ (0, sigma_split^2),  e_r(s) ~ (0, sigma_run^2)
ANOVA estimators: sigma_run^2 = MS_within, sigma_split^2 = (MS_between - MS_within) / n_runs
(truncated at 0 = REML for balanced data). Intervals: exact chi-square for sigma_run; Satterthwaite
and parametric bootstrap for sigma_split; exact F-based interval for the intraclass correlation
ICC = sigma_split^2 / (sigma_split^2 + sigma_run^2). The between-split component contains the
sampling of the 101 test images (each split has its own test set): its expected size,
mean(s_img^2) / n_test, is reported and subtracted to give the split effect beyond test sampling.

Inputs (real data): --results <dir> searched recursively for test_results.json written by the
notebook (RUN_NAME "v63_split{k}_s{seed}_..." identifies split and run); outcomes: Dice, aggregate
Dice, HD95, AUC, ECE (raw, after T), CRC lambda, FNR, region area.
Without --results: design precision/power study and a self-test on simulated data with known
components (fixed seed), to show the estimators and intervals behave as stated.

Usage:
  python -I -X utf8 e4_variance_components.py                 # design study + self-test
  python -I -X utf8 e4_variance_components.py --results <dir>
Outputs: results/e4_design_and_selftest.json (or results/e4_variance_components.json)
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SEED = 20261204
SIGMA_R = 0.95


def _j(o):
    if isinstance(o, dict):
        return {str(k): _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_j(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def anova(Y):
    """Y: (n_splits, n_runs) balanced."""
    a, n = Y.shape
    gm = Y.mean(); m = Y.mean(1)
    msb = n * ((m - gm) ** 2).sum() / (a - 1)
    msw = ((Y - m[:, None]) ** 2).sum() / (a * (n - 1))
    return a, n, gm, msb, msw


def components(Y, rng=None, n_boot=2000, test_sampling_var=None):
    a, n, gm, msb, msw = anova(Y)
    s2r = msw
    s2s = max(0.0, (msb - msw) / n)
    dfw, dfb = a * (n - 1), a - 1
    ci_r = [np.sqrt(dfw * msw / stats.chi2.ppf(0.975, dfw)), np.sqrt(dfw * msw / stats.chi2.ppf(0.025, dfw))]
    # Satterthwaite for sigma_split^2 = (msb - msw)/n
    if s2s > 0:
        nu = (n * s2s) ** 2 / (msb ** 2 / dfb + msw ** 2 / dfw)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            ci_s_satt = [np.sqrt(nu * s2s / stats.chi2.ppf(0.975, nu)), np.sqrt(nu * s2s / stats.chi2.ppf(0.025, nu))]
    else:
        nu, ci_s_satt = np.nan, [0.0, np.nan]
    # exact F interval for the ICC (Searle 1971)
    F = msb / msw if msw > 0 else np.inf
    fl, fu = F / stats.f.ppf(0.975, dfb, dfw), F / stats.f.ppf(0.025, dfb, dfw)
    icc_ci = [max(0.0, (fl - 1) / (fl - 1 + n)), min(1.0, (fu - 1) / (fu - 1 + n))]
    out = {"n_splits": a, "n_runs_per_split": n, "grand_mean": gm, "ms_between": msb, "ms_within": msw,
           "sd_run": np.sqrt(s2r), "sd_run_ci95": ci_r, "sd_split": np.sqrt(s2s), "sd_split_ci95_satterthwaite": ci_s_satt,
           "satterthwaite_df": nu, "icc_split": s2s / (s2s + s2r) if s2s + s2r > 0 else np.nan, "icc_ci95": icc_ci,
           "F": F, "p_split_effect": float(stats.f.sf(F, dfb, dfw)),
           "sd_total_single_run": np.sqrt(s2s + s2r)}
    if rng is not None and n_boot:
        bs = []
        for _ in range(n_boot):                     # parametric bootstrap under the fitted normal model
            Yb = gm + np.sqrt(s2s) * rng.standard_normal((a, 1)) + np.sqrt(s2r) * rng.standard_normal((a, n))
            _, _, _, b1, b2 = anova(Yb)
            bs.append(np.sqrt(max(0.0, (b1 - b2) / n)))
        out["sd_split_ci95_param_boot"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if test_sampling_var is not None:
        out["sd_test_sampling_expected"] = np.sqrt(test_sampling_var)
        out["sd_split_beyond_test_sampling"] = np.sqrt(max(0.0, s2s - test_sampling_var))
    return out


def design_study(rng):
    """Power of the F test for a split effect and expected precision of sigma_split, 5 x 5 design."""
    D = json.load(open(os.path.join(HERE, "..", "data", "runs_extracted.json"), encoding="utf-8"))
    img_sd = np.mean([r["dice_img_sd"] for r in D["runs29"].values()])
    se_test = img_sd / np.sqrt(101)
    out = {"sigma_run": SIGMA_R, "per_image_sd_dice_mean_29runs": float(img_sd), "test_sampling_se_101": float(se_test),
           "scenarios": {}}
    a, n = 5, 5
    for lab, ss in (("0", 0.0), ("0.5", 0.5), ("1.0", 1.0), ("test_sampling_se", se_test), ("2 x test_sampling_se", 2 * se_test)):
        lam = 1 + n * ss ** 2 / SIGMA_R ** 2
        pw = float(stats.f.sf(stats.f.ppf(0.95, a - 1, a * (n - 1)) / lam, a - 1, a * (n - 1)))
        est, cov_r, cov_s = [], 0, 0
        for _ in range(4000):
            Y = 80 + ss * rng.standard_normal((a, 1)) + SIGMA_R * rng.standard_normal((a, n))
            c = components(Y)
            est.append(c["sd_split"])
            cov_r += c["sd_run_ci95"][0] <= SIGMA_R <= c["sd_run_ci95"][1]
            if np.isfinite(c["sd_split_ci95_satterthwaite"][1]):
                cov_s += c["sd_split_ci95_satterthwaite"][0] <= ss <= c["sd_split_ci95_satterthwaite"][1]
            else:
                cov_s += ss == 0
        est = np.array(est)
        out["scenarios"][f"sigma_split={lab}"] = {
            "sigma_split": float(ss), "power_F_test_split_effect": pw, "mean_estimate_sd_split": float(est.mean()),
            "q05_q95_estimate_sd_split": [float(np.percentile(est, 5)), float(np.percentile(est, 95))],
            "share_estimates_zero": float((est == 0).mean()), "coverage_ci_sd_run": cov_r / 4000,
            "coverage_ci_sd_split_satterthwaite": cov_s / 4000}
    # alternative allocations with the same 25 runs
    alloc = {}
    for a2, n2 in ((5, 5), (25, 1), (8, 3), (12, 2)):
        if n2 == 1:
            alloc[f"{a2}x{n2}"] = "sigma_split and sigma_run not separable with one run per split"
            continue
        lam = 1 + n2 * se_test ** 2 / SIGMA_R ** 2
        alloc[f"{a2}x{n2}"] = float(stats.f.sf(stats.f.ppf(0.95, a2 - 1, a2 * (n2 - 1)) / lam, a2 - 1, a2 * (n2 - 1)))
    out["power_split_effect_equal_to_test_sampling_se_by_allocation"] = alloc
    return out


def selftest(rng):
    """Known components: sigma_split = 2.0, sigma_run = 0.95; 2000 simulated 5 x 5 studies."""
    ss, sr = 2.0, SIGMA_R
    e_s, e_r, cr, cs, ci_icc = [], [], 0, 0, 0
    icc_true = ss ** 2 / (ss ** 2 + sr ** 2)
    for _ in range(2000):
        Y = 80 + ss * rng.standard_normal((5, 1)) + sr * rng.standard_normal((5, 5))
        c = components(Y)
        e_s.append(c["sd_split"] ** 2); e_r.append(c["sd_run"] ** 2)
        cr += c["sd_run_ci95"][0] <= sr <= c["sd_run_ci95"][1]
        cs += c["sd_split_ci95_satterthwaite"][0] <= ss <= c["sd_split_ci95_satterthwaite"][1]
        ci_icc += c["icc_ci95"][0] <= icc_true <= c["icc_ci95"][1]
    res = {"true": {"sd_split": ss, "sd_run": sr, "icc": icc_true},
           "mean_var_split_estimate": float(np.mean(e_s)), "true_var_split": ss ** 2,
           "mean_var_run_estimate": float(np.mean(e_r)), "true_var_run": sr ** 2,
           "coverage_sd_run_ci": cr / 2000, "coverage_sd_split_ci_satterthwaite": cs / 2000, "coverage_icc_ci": ci_icc / 2000}
    res["ok"] = bool(abs(res["mean_var_run_estimate"] - sr ** 2) < 0.05 and abs(res["mean_var_split_estimate"] - ss ** 2) < 0.4
                     and 0.93 <= res["coverage_sd_run_ci"] <= 0.97 and 0.93 <= res["coverage_icc_ci"] <= 0.97)
    return res


OUTCOMES = {"dice": lambda R: R["dice_img_mean"], "dice_agg": lambda R: R["dice_aggregate"], "hd95": lambda R: R["hd95_mean"],
            "auc": lambda R: R["auc"], "ece_raw": lambda R: R["ece_raw"], "ece_cal": lambda R: R["ece_cal"],
            "crc_lambda": lambda R: R["conformal"]["lambda_outer"], "crc_fnr": lambda R: R["conformal"]["fnr_test"]}


def collect(root):
    rows = []
    for f in glob.glob(os.path.join(root, "**", "test_results.json"), recursive=True):
        R = json.load(open(f, encoding="utf-8"))
        m = re.search(r"split(\d+)_s(\d+)", R.get("run", ""))
        if not m:
            continue
        row = {"split": int(m.group(1)), "seed": int(m.group(2)), "dice_img_std": R.get("dice_img_std")}
        for k, fn in OUTCOMES.items():
            try:
                row[k] = float(fn(R))
            except (KeyError, TypeError):
                row[k] = np.nan
        rows.append(row)
    return rows


def analyse(rows, rng):
    splits = sorted({r["split"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    res = {"splits": splits, "seeds": seeds, "n_rows": len(rows), "outcomes": {}}
    for k in OUTCOMES:
        Y = np.full((len(splits), len(seeds)), np.nan)
        for r in rows:
            Y[splits.index(r["split"]), seeds.index(r["seed"])] = r[k]
        if np.isnan(Y).any():
            keep = ~np.isnan(Y).any(0)            # keep seeds observed in every split (balanced)
            Y = Y[:, keep]
        if Y.shape[1] < 2 or Y.shape[0] < 2:
            continue
        tsv = None
        if k == "dice":
            sd_img = np.array([r["dice_img_std"] for r in rows if r.get("dice_img_std") is not None], float)
            tsv = float(np.mean(sd_img ** 2) / 101) if len(sd_img) else None
        res["outcomes"][k] = components(Y, rng, 2000, tsv)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="folder searched recursively for test_results.json of the E4 runs")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    if a.results:
        res = analyse(collect(a.results), rng)
        json.dump(_j(res), open(os.path.join(HERE, "results", "e4_variance_components.json"), "w", encoding="utf-8"), indent=1)
        for k, c in res["outcomes"].items():
            print(f"{k:<10} mean {c['grand_mean']:.4g}  sd_run {c['sd_run']:.4g} {np.round(c['sd_run_ci95'], 4).tolist()}  "
                  f"sd_split {c['sd_split']:.4g}  ICC {c['icc_split']:.2f} {np.round(c['icc_ci95'], 2).tolist()}  p {c['p_split_effect']:.3g}")
        return
    d = design_study(rng)
    s = selftest(rng)
    json.dump(_j({"design": d, "selftest": s}), open(os.path.join(HERE, "results", "e4_design_and_selftest.json"), "w",
                                                     encoding="utf-8"), indent=1)
    print(f"per-image Dice SD (mean of 29 runs) {d['per_image_sd_dice_mean_29runs']:.2f} -> test-sampling SE (n=101) "
          f"{d['test_sampling_se_101']:.2f}; sigma_run {SIGMA_R}")
    for lab, v in d["scenarios"].items():
        print(f"  {lab:<28} power F {v['power_F_test_split_effect']:.3f}  mean est {v['mean_estimate_sd_split']:.2f}  "
              f"5-95% {np.round(v['q05_q95_estimate_sd_split'], 2).tolist()}  P(est=0) {v['share_estimates_zero']:.2f}  "
              f"cov(sd_run CI) {v['coverage_ci_sd_run']:.3f}  cov(sd_split CI) {v['coverage_ci_sd_split_satterthwaite']:.3f}")
    print("  power for sigma_split = test-sampling SE, by allocation of 25 runs:", d["power_split_effect_equal_to_test_sampling_se_by_allocation"])
    print("self-test (sigma_split 2.0, sigma_run 0.95, 2000 studies 5x5):", json.dumps(_j(s)))
    if not s["ok"]:
        raise SystemExit("E4 self-test FAILED")


if __name__ == "__main__":
    main()
