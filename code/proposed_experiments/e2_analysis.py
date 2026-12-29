"""E2 -- paired analysis of the preprocessing test (same checkpoints, BUS-BRA, raw vs CLAHE vs histmatch).

Pre-specified analysis (unit = checkpoint; variants are paired within checkpoint):
  1. Level: paired difference of the mean external Dice between variants (t and bootstrap CIs,
     Wilcoxon, exact sign-flip p), primary contrast clahe - raw.
  2. Dispersion across checkpoints: SD per variant, Pitman-Morgan test for paired variances
     (correlation of X+Y with X-Y), bootstrap CI of the SD ratio. Primary: SD(raw) / SD(clahe).
  3. Rankings: Spearman between internal and external Dice per variant, and between variants.
  4. Guarantee: zero-shot CRC FNR (internal lambda) per variant, number of checkpoints above alpha,
     paired differences.
  5. Per-image (when e2_*.json rows carry per-image Dice): paired per-image differences within each
     checkpoint, with a patient-cluster bootstrap CI.
  Holm correction within each family (level, dispersion).
Sample size: Monte-Carlo power of the Pitman-Morgan test for n checkpoints, SD ratio and correlation.

Pilot: the 5 audit models of data/runs5.json were already evaluated on BUS-BRA with ("avec") and
without ("sans") CLAHE -- a paired n = 5 dataset (models 1-2: checkpoints of two of the 29 runs;
3-5: newer-stack runs). --pilot (default when no --rows) runs the analysis on it.

Usage:
  python -I -X utf8 e2_analysis.py                 # pilot on runs5.json + power
  python -I -X utf8 e2_analysis.py --rows <dir with e2_*.json>
Outputs: results/e2_pilot_runs5.json (or results/e2_analysis.json), results/e2_power.json
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stats_helpers import holm, paired_summary, pitman_morgan, boot_sd_ratio_paired  # noqa: E402

SEED = 20261204
ALPHA = 0.10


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


def load_pilot():
    R = json.load(open(os.path.join(HERE, "..", "data", "runs5.json"), encoding="utf-8"))
    out = []
    for k in sorted(R, key=int):
        r = R[k]
        out.append({"run_tag": f"model{k}", "internal_dice": r["test"], "variants": {
            "raw": {"dice": r["BUS-BRA_sans_curve"]["100"], "fnr0": r["BUS-BRA_sans_fnr0"]},
            "clahe": {"dice": r["BUS-BRA_avec_curve"]["100"], "fnr0": r["BUS-BRA_avec_fnr0"]}}})
    return out


def load_rows(d):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(d, "e2_*.json")))]


def cluster_boot_mean(diff, groups, rng, n_boot=5000):
    g = np.asarray(groups); u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}
    sums = np.array([diff[idx[k]].sum() for k in u]); cnts = np.array([len(idx[k]) for k in u])
    b = rng.integers(0, len(u), (n_boot, len(u)))
    m = sums[b].sum(1) / cnts[b].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def analyse(rows, primary=("clahe", "raw"), n_boot=10000):
    rng = np.random.default_rng(SEED)
    variants = [v for v in ("raw", "clahe", "histmatch", "clahe_clip1", "clahe_clip4")
                if all(v in r["variants"] for r in rows)]
    res = {"n_checkpoints": len(rows), "checkpoints": [r["run_tag"] for r in rows], "variants": variants}
    X = {v: np.array([r["variants"][v]["dice"] for r in rows], float) for v in variants}
    F = {v: np.array([r["variants"][v].get("fnr0", np.nan) for r in rows], float) for v in variants}
    internal = np.array([r.get("internal_dice", np.nan) for r in rows], float)
    res["per_variant"] = {v: {"dice_mean": float(X[v].mean()), "dice_sd": float(X[v].std(ddof=1)),
                              "dice_min": float(X[v].min()), "dice_max": float(X[v].max()),
                              "fnr0_mean": float(np.nanmean(F[v])), "fnr0_sd": float(np.nanstd(F[v], ddof=1)),
                              "n_fnr0_above_alpha": int(np.nansum(F[v] > ALPHA)),
                              "spearman_internal_external": (float(stats.spearmanr(internal, X[v]).statistic)
                                                             if np.isfinite(internal).all() else None)}
                          for v in variants}
    if np.isfinite(internal).all():
        res["internal"] = {"mean": float(internal.mean()), "sd": float(internal.std(ddof=1))}
    pairs = [(a, b) for a, b in itertools.combinations(variants, 2)]
    pairs = [primary] + [p for p in pairs if set(p) != set(primary)]
    lev, disp = {}, {}
    for a, b in pairs:
        key = f"{a}-{b}"
        lev[key] = paired_summary(X[a] - X[b], rng, n_boot)
        lev[key]["fnr0_diff"] = paired_summary(F[a] - F[b], rng, n_boot) if np.isfinite(F[a] - F[b]).all() else None
        pm = pitman_morgan(X[b], X[a])                     # variance ratio SD_b^2 / SD_a^2
        disp[f"sd({b})/sd({a})"] = {**pm, "sd_ratio": float(np.sqrt(pm["var_ratio"])) if pm.get("var_ratio") else None,
                                    "sd_ratio_ci_boot": boot_sd_ratio_paired(X[b], X[a], rng, n_boot),
                                    "spearman_between_variants": float(stats.spearmanr(X[a], X[b]).statistic)}
    for fam in (lev, disp):
        ks = list(fam)
        ps = [fam[k].get("p_t", fam[k].get("p", np.nan)) for k in ks]
        if all(np.isfinite(ps)):
            for k, p in zip(ks, holm(ps)):
                fam[k]["p_holm"] = float(p)
    res["level_paired_differences"] = lev
    res["dispersion_pitman_morgan"] = disp
    # per-image paired differences within checkpoint (only with notebook rows)
    if all("dice_per_image" in r["variants"][variants[0]] for r in rows):
        pi = {}
        for a, b in pairs:
            per = []
            for r in rows:
                va, vb = r["variants"][a], r["variants"][b]
                pos = {n: i for i, n in enumerate(vb["names"])}
                ia = [i for i, n in enumerate(va["names"]) if n in pos]
                d = np.array([va["dice_per_image"][i] - vb["dice_per_image"][pos[va["names"][i]]] for i in ia])
                g = [va["patients"][i] for i in ia]
                per.append({"run_tag": r["run_tag"], "n_images": len(d), "mean_diff": float(d.mean()),
                            "ci_patient_cluster": cluster_boot_mean(d, g, rng),
                            "share_images_improved": float((d > 0).mean())})
            pi[f"{a}-{b}"] = per
        res["per_image_within_checkpoint"] = pi
    return res


def power_pm(rng, reps=20000):
    """Power of the Pitman-Morgan test (two-sided, 0.05) for paired bivariate-normal checkpoints."""
    out = {}
    for n in (5, 8, 10, 15, 23, 29):
        for ratio in (1.5, 2.0, 3.0, 4.0):
            for rho in (0.0, 0.5):
                cov = np.array([[ratio ** 2, rho * ratio], [rho * ratio, 1.0]])
                Z = rng.multivariate_normal([0, 0], cov, size=(reps, n))
                S, D = Z[..., 0] + Z[..., 1], Z[..., 0] - Z[..., 1]
                Sc, Dc = S - S.mean(1, keepdims=True), D - D.mean(1, keepdims=True)
                r = (Sc * Dc).sum(1) / np.sqrt((Sc ** 2).sum(1) * (Dc ** 2).sum(1))
                t = r * np.sqrt((n - 2) / (1 - r ** 2))
                out[f"n{n}|sd_ratio{ratio}|rho{rho}"] = float((2 * stats.t.sf(np.abs(t), n - 2) < 0.05).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", help="directory holding e2_<run_tag>.json files written by the notebook cell")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    pw = power_pm(np.random.default_rng(SEED + 5))
    json.dump(_j(pw), open(os.path.join(HERE, "results", "e2_power.json"), "w", encoding="utf-8"), indent=1)
    print("Pitman-Morgan power (alpha 0.05):")
    for ratio in (1.5, 2.0, 3.0, 4.0):
        print(f"  SD ratio {ratio}: " + "  ".join(f"n={n}:{pw[f'n{n}|sd_ratio{ratio}|rho0.0']:.2f}/{pw[f'n{n}|sd_ratio{ratio}|rho0.5']:.2f}"
                                                for n in (5, 8, 10, 15, 23, 29)) + "   (rho 0 / 0.5)")
    if a.rows:
        rows = load_rows(a.rows); out = "e2_analysis.json"
    else:
        rows = load_pilot(); out = "e2_pilot_runs5.json"
    res = analyse(rows)
    res["source"] = a.rows or "data/runs5.json (pilot, BUS-BRA, sans = raw, avec = clahe)"
    json.dump(_j(res), open(os.path.join(HERE, "results", out), "w", encoding="utf-8"), indent=1)
    print(f"\n{res['source']}: {res['n_checkpoints']} checkpoints, variants {res['variants']}")
    for v, s in res["per_variant"].items():
        print(f"  {v:<10} Dice {s['dice_mean']:.2f} +/- {s['dice_sd']:.2f} ({s['dice_min']:.2f}-{s['dice_max']:.2f})  "
              f"FNR0 {s['fnr0_mean']:.4f} +/- {s['fnr0_sd']:.4f}  >alpha: {s['n_fnr0_above_alpha']}  "
              f"rho(int,ext) {s['spearman_internal_external']}")
    for k, s in res["level_paired_differences"].items():
        print(f"  level {k}: {s['mean']:+.2f} [{s['ci_t'][0]:+.2f}, {s['ci_t'][1]:+.2f}] (t), boot "
              f"[{s['ci_boot'][0]:+.2f}, {s['ci_boot'][1]:+.2f}], p_t {s['p_t']:.3g}, sign-flip {s['p_signflip']:.3g}")
        if s.get("fnr0_diff"):
            f = s["fnr0_diff"]
            print(f"        FNR0 {f['mean']:+.4f} [{f['ci_t'][0]:+.4f}, {f['ci_t'][1]:+.4f}], sign-flip p {f['p_signflip']:.3g}")
    for k, s in res["dispersion_pitman_morgan"].items():
        print(f"  dispersion {k}: SD ratio {s['sd_ratio']:.2f} (boot CI {s['sd_ratio_ci_boot'][0]:.2f}-"
              f"{s['sd_ratio_ci_boot'][1]:.2f}), r(X,Y) {s['r_xy']:+.2f}, Pitman-Morgan t({s['df']}) = {s['t']:.2f}, "
              f"p = {s['p']:.3g}; Spearman between variants {s['spearman_between_variants']:+.2f}")


if __name__ == "__main__":
    main()
