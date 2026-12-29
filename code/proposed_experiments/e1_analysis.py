"""E1 -- sample-size justification and pre-specified analysis of the early-stopping intervention.

1. Inputs taken from the 29 seed-identical runs (data/runs_extracted.json): run-to-run SD of the
   test Dice (sigma_r, 0.95 points), the regime split (stop epoch <= 98: early), the regime means
   and the pooled within-regime SD; SDs of the secondary outcomes; and, from
   results/e1_replay_existing_logs.json, the share of early and late runs whose stopping epoch
   each alternative rule would change.
2. Sample size (sigma_r = 0.95, two-sided alpha = 0.05, power 0.80):
   - independent arms (4 rules x m runs): minimum detectable difference for m = 8, and m needed
     for the effect predicted if early stopping TRUNCATES training (mean shift = p_early x gap);
   - shadow design (one 180-epoch trajectory gives the four rules, paired): Monte-Carlo power of
     the paired test over n trajectories and of the pre-specified early-trajectory subgroup test.
3. analyse(rows): the pre-specified analysis, run on rows written by e1_notebook_cells.py
   (results/e1_rows_*.json). Without real rows, --demo runs it on SYNTHETIC rows generated from
   the model above (clearly flagged) to show that it runs end to end.

Usage:
  python -I -X utf8 e1_analysis.py                     # power + demo (synthetic rows)
  python -I -X utf8 e1_analysis.py --rows <dir with e1_rows_*.json>
Outputs: results/e1_power.json, results/e1_demo_analysis_SYNTHETIC.json (or results/e1_analysis.json),
         figures/e1_power.pdf/.png
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stats_helpers import (holm, paired_summary, pitman_morgan, boot_sd_ratio_paired, boot_sd_ratio_indep,  # noqa: E402
                           welch, brown_forsythe)

SEED = 20261204
RULES = ["patience", "fixed180", "reset_at_phase_boundary", "min_one_phase3_cycle"]
ALT = RULES[1:]
OUTCOMES = [("dice", "Test Dice, per image (%)", "primary"), ("ece_cal", "ECE after temperature", "secondary"),
            ("crc_fnr", "CRC realised FNR (alpha 0.10)", "secondary"), ("crc_area_pct", "CRC region area (%)", "secondary"),
            ("crc_lambda", "CRC threshold lambda", "secondary")]
SIGMA_R = 0.95          # run-to-run SD of the per-image Dice over the 29 runs (Table 2 of the article)
EARLY_MAX = 98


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


# ------------------------------------------------------------------ inputs from the 29 runs
def inputs():
    D = json.load(open(os.path.join(HERE, "..", "data", "runs_extracted.json"), encoding="utf-8"))
    R = list(D["runs29"].values())
    dice = np.array([r["dice_img"] for r in R]); stop = np.array([r["stop_epoch"] for r in R])
    early = stop <= EARLY_MAX
    de, dl = dice[early], dice[~early]
    sw = np.sqrt(((len(de) - 1) * de.var(ddof=1) + (len(dl) - 1) * dl.var(ddof=1)) / (len(dice) - 2))

    def sd(f):
        v = np.array([f(r) for r in R if f(r) is not None], float)
        return float(v.std(ddof=1))
    rep = json.load(open(os.path.join(HERE, "results", "e1_replay_existing_logs.json"), encoding="utf-8"))["summary"]
    ch = {m: {"early": rep["early_runs29"]["runs_whose_stop_would_change"][m] / rep["early_runs29"]["n"],
              "late": rep["late_runs29"]["runs_whose_stop_would_change"][m] / rep["late_runs29"]["n"]} for m in ALT}
    return {"n_runs": len(R), "sigma_r_data": float(dice.std(ddof=1)), "sigma_r": SIGMA_R,
            "n_early": int(early.sum()), "p_early": float(early.mean()), "mean_early": float(de.mean()),
            "mean_late": float(dl.mean()), "gap": float(dl.mean() - de.mean()), "sd_within": float(sw),
            "sd_secondary": {"ece_cal": sd(lambda r: r.get("ece_cal")), "crc_fnr": sd(lambda r: r.get("crc_fnr_test")),
                             "crc_area_pct": sd(lambda r: r.get("area_outer")), "crc_lambda": sd(lambda r: r.get("crc_lambda"))},
            "share_changed": ch}


# ------------------------------------------------------------------ analytic sample size
def mdd_two_sample(sigma, m, alpha=0.05, power=0.80):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    # exact (noncentral t, equal variances) by bisection on delta
    df = 2 * m - 2
    tc = stats.t.ppf(1 - alpha / 2, df)

    def pw(delta):
        nc = delta / (sigma * np.sqrt(2 / m))
        return stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
    lo, hi = 0.0, 10 * sigma
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pw(mid) < power else (lo, mid)
    return {"z_approx": float(z * sigma * np.sqrt(2 / m)), "exact_t": float(hi)}


def m_needed(sigma, delta, alpha=0.05, power=0.80):
    for m in range(2, 2000):
        df = 2 * m - 2; tc = stats.t.ppf(1 - alpha / 2, df); nc = delta / (sigma * np.sqrt(2 / m))
        if stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc) >= power:
            return m
    return None


# ------------------------------------------------------------------ Monte-Carlo power
def sim_shadow(n, p_early, gap_h1, tau, ch_early, ch_late, rng, reps=20000, alpha=0.05):
    """Paired differences Delta_j = Dice(rule) - Dice(patience) on the same trajectory.
    Early trajectory (prob p_early): changed with prob ch_early; mean gap_h1 under H1, 0 under H0; SD tau.
    Late trajectory: changed with prob ch_late; mean 0; SD tau. Unchanged trajectory: Delta = 0 exactly.
    Returns power of the paired t-test over all trajectories and of the early-subgroup t-test."""
    E = rng.random((reps, n)) < p_early
    C = np.where(E, rng.random((reps, n)) < ch_early, rng.random((reps, n)) < ch_late)
    D = np.where(C, np.where(E, gap_h1, 0.0) + tau * rng.standard_normal((reps, n)), 0.0)
    m = D.mean(1); s = D.std(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = m / (s / np.sqrt(n))
    p_all = np.where(s > 0, 2 * stats.t.sf(np.abs(t), n - 1), 1.0)
    ne = E.sum(1)
    pe = np.ones(reps)
    for k in range(2, n + 1):
        sel = ne == k
        if not sel.any():
            continue
        De = np.where(E[sel], D[sel], np.nan)
        me = np.nanmean(De, 1); se_ = np.nanstd(De, 1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            te = me / (se_ / np.sqrt(k))
        pe[sel] = np.where(se_ > 0, 2 * stats.t.sf(np.abs(te), k - 1), 1.0)
    return {"power_all": float((p_all < alpha).mean()), "power_early_subgroup": float((pe < alpha).mean()),
            "mean_n_early": float(ne.mean())}


def sim_independent(m, p_early, mu_e, mu_l, sw, rng, reps=20000, alpha=0.05):
    """Patience arm = regime mixture; alternative arm under H1 = late regime only (truncation removed)."""
    E = rng.random((reps, m)) < p_early
    a = np.where(E, mu_e, mu_l) + sw * rng.standard_normal((reps, m))
    b = mu_l + sw * rng.standard_normal((reps, m))
    va, vb = a.var(1, ddof=1) / m, b.var(1, ddof=1) / m
    t = (b.mean(1) - a.mean(1)) / np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (m - 1) + vb ** 2 / (m - 1))
    pw_mean = float((2 * stats.t.sf(np.abs(t), df) < alpha).mean())
    # variance: Brown-Forsythe (Levene on medians), vectorised
    za = np.abs(a - np.median(a, 1, keepdims=True)); zb = np.abs(b - np.median(b, 1, keepdims=True))
    zbar = (za.sum(1) + zb.sum(1)) / (2 * m)
    ssb = m * ((za.mean(1) - zbar) ** 2 + (zb.mean(1) - zbar) ** 2)
    ssw = ((za - za.mean(1, keepdims=True)) ** 2).sum(1) + ((zb - zb.mean(1, keepdims=True)) ** 2).sum(1)
    F = ssb / (ssw / (2 * m - 2))
    pw_var = float((stats.f.sf(F, 1, 2 * m - 2) < alpha).mean())
    return {"power_mean_welch": pw_mean, "power_variance_brown_forsythe": pw_var,
            "expected_sd_patience": float(np.sqrt(sw ** 2 + p_early * (1 - p_early) * (mu_l - mu_e) ** 2)),
            "expected_sd_alternative": float(sw)}


def power_study(I):
    rng = np.random.default_rng(SEED)
    out = {"inputs": I}
    out["independent_analytic"] = {
        "mdd_m8_alpha05": mdd_two_sample(I["sigma_r"], 8),
        "mdd_m8_alpha05_bonferroni3": mdd_two_sample(I["sigma_r"], 8, alpha=0.05 / 3),
        "predicted_mean_shift_if_truncation": I["p_early"] * I["gap"],
        "m_per_arm_needed_for_predicted_shift": m_needed(I["sigma_r"], I["p_early"] * I["gap"]),
        "m_per_arm_needed_for_full_gap": m_needed(I["sigma_r"], I["gap"]),
        "mdd_secondary_m8": {k: mdd_two_sample(v, 8)["exact_t"] for k, v in I["sd_secondary"].items()}}
    out["independent_mc"] = {f"m{m}": sim_independent(m, I["p_early"], I["mean_early"], I["mean_late"], I["sd_within"], rng)
                             for m in (8, 16, 32)}
    shadow = {}
    for rule in ALT:
        ch = I["share_changed"][rule]
        for pe_lab, pe in (("p_early_seed42", I["p_early"]), ("p_early_0.25", 0.25)):
            for tau_lab, tau in (("tau_within", I["sd_within"]), ("tau_within_x_sqrt2", I["sd_within"] * np.sqrt(2))):
                for gl, g in (("full_gap", I["gap"]), ("half_gap", I["gap"] / 2), ("null", 0.0)):
                    for n in (8, 16, 24, 32):
                        shadow[f"{rule}|{pe_lab}|{tau_lab}|{gl}|n{n}"] = sim_shadow(n, pe, g, tau, ch["early"], ch["late"], rng)
    out["shadow_mc"] = shadow
    # decisive mechanism test: paired t on the early-stopped trajectories only (fixed180 changes all of
    # them, 13/13 in the replay), exact power for a given number of early trajectories
    sub = {}
    for tau_lab, tau in (("tau_within", I["sd_within"]), ("tau_within_x_sqrt2", I["sd_within"] * np.sqrt(2))):
        for gl, g in (("full_gap", I["gap"]), ("half_gap", I["gap"] / 2)):
            for ne in (4, 6, 8, 10, 12, 16):
                df = ne - 1; tc = stats.t.ppf(0.975, df); nc = g / (tau / np.sqrt(ne))
                sub[f"{tau_lab}|{gl}|n_early{ne}"] = float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))
    out["early_subgroup_exact_power"] = sub
    out["trajectories_needed_for_8_early_at_seed42_rate"] = float(8 / I["p_early"])
    return out


# ------------------------------------------------------------------ pre-specified analysis
def analyse(rows, half_gap_margin=np.inf, n_boot=10000):
    """rows: dicts with at least run_tag (trajectory), block, rule, stop_epoch, censored and the outcomes."""
    rng = np.random.default_rng(SEED + 7)
    by = {}
    for r in rows:
        by.setdefault(r["run_tag"], {})[r["rule"]] = r
    trajs = sorted(by)
    paired = all(len(v) > 1 for v in by.values())
    res = {"n_trajectories": len(trajs), "design": "paired (shadow)" if paired else "independent arms",
           "blocks": sorted({r.get("block", "all") for r in rows}), "outcomes": {}}
    pat = {t: by[t].get("patience") for t in trajs}
    early = {t: (pat[t] is not None and pat[t].get("stop_epoch") is not None and pat[t]["stop_epoch"] <= EARLY_MAX)
             for t in trajs}
    res["patience_early_share"] = {b: float(np.mean([early[t] for t in trajs if by[t][next(iter(by[t]))].get("block") == b]))
                                   for b in res["blocks"]}
    for key, label, kind in OUTCOMES:
        o = {"label": label, "kind": kind, "contrasts": {}}
        for rule in ALT:
            if paired:
                tt = [t for t in trajs if rule in by[t] and "patience" in by[t] and not by[t][rule].get("censored")
                      and by[t][rule].get(key) is not None and by[t]["patience"].get(key) is not None]
                x = np.array([by[t][rule][key] for t in tt], float); y = np.array([by[t]["patience"][key] for t in tt], float)
                d = x - y
                c = {"n": len(tt), "mean_rule": float(x.mean()), "mean_patience": float(y.mean()),
                     "diff": paired_summary(d, rng, n_boot),
                     "sd_rule": float(x.std(ddof=1)), "sd_patience": float(y.std(ddof=1)),
                     "pitman_morgan": pitman_morgan(x, y), "sd_ratio_ci_boot": boot_sd_ratio_paired(x, y, rng, n_boot)}
                de = np.array([d[i] for i, t in enumerate(tt) if early[t]]); dl = np.array([d[i] for i, t in enumerate(tt) if not early[t]])
                c["mechanism"] = {"diff_early_traj": paired_summary(de, rng, n_boot) if len(de) else {"n": 0},
                                  "diff_late_traj": paired_summary(dl, rng, n_boot) if len(dl) else {"n": 0},
                                  "early_minus_late": welch(de, dl) if len(de) > 1 and len(dl) > 1 else None}
                blk = {}
                for b in res["blocks"]:
                    db = np.array([d[i] for i, t in enumerate(tt) if by[t][rule].get("block") == b])
                    blk[b] = paired_summary(db, rng, n_boot) if len(db) else {"n": 0}
                c["by_block"] = blk
                c["p_primary"] = c["diff"].get("p_t", np.nan)
            else:
                x = np.array([r[key] for r in rows if r["rule"] == rule and r.get(key) is not None], float)
                y = np.array([r[key] for r in rows if r["rule"] == "patience" and r.get(key) is not None], float)
                c = {"n_rule": len(x), "n_patience": len(y), "diff": welch(x, y), "sd_rule": float(x.std(ddof=1)),
                     "sd_patience": float(y.std(ddof=1)), "p_brown_forsythe": brown_forsythe(x, y),
                     "sd_ratio_ci_boot": boot_sd_ratio_indep(x, y, rng, n_boot)}
                c["p_primary"] = c["diff"]["p"]
            o["contrasts"][rule] = c
        ph = holm([o["contrasts"][r]["p_primary"] for r in ALT])
        for r, p in zip(ALT, ph):
            o["contrasts"][r]["p_holm_within_outcome"] = float(p)
        res["outcomes"][key] = o
    # pre-specified reading of the primary outcome (fixed180 vs patience), see e1_early_stopping_patch.md
    if paired:
        m = res["outcomes"]["dice"]["contrasts"]["fixed180"]["mechanism"]
        ci_e = m["diff_early_traj"].get("ci_t"); ci_l = m["diff_late_traj"].get("ci_t")
        verdict = "undetermined"
        if ci_e is not None:
            if ci_e[0] > 0:
                verdict = "truncation: continuing early-stopped trajectories raises test Dice"
            elif ci_e[1] < half_gap_margin:
                verdict = "flag: continuing early-stopped trajectories does not raise test Dice (CI below half the regime gap)"
        res["verdict_fixed180_vs_patience"] = {"ci_early_traj": ci_e, "ci_late_traj": ci_l, "half_gap_margin": half_gap_margin, "verdict": verdict}
    return res


def synthetic_rows(I, rng, n_per_block=8):
    """SYNTHETIC rows from the power model (truncation hypothesis, full gap) -- for the demo only."""
    rows = []
    for b, pe in (("seed42", I["p_early"]), ("multiseed", 0.25)):
        for k in range(n_per_block):
            tag = f"SYNTH_{b}_{k + 1}"
            e = rng.random() < pe
            base = (I["mean_early"] if e else I["mean_late"]) + I["sd_within"] * rng.standard_normal()
            stop = int(rng.integers(88, 99)) if e else int(rng.integers(104, 181))
            lam = rng.normal(0.51 if e else 0.31, 0.1)
            for rule in RULES:
                ch = rule != "patience" and (rng.random() < I["share_changed"][rule]["early" if e else "late"])
                d = (I["gap"] if e else 0.0) + I["sd_within"] * rng.standard_normal() if ch else 0.0
                rows.append({"run_tag": tag, "block": b, "rule": rule, "censored": False,
                             "stop_epoch": stop if not ch else min(180, stop + int(rng.integers(20, 60))),
                             "dice": base + d, "ece_cal": abs(rng.normal(0.05, 0.02)),
                             "crc_fnr": rng.normal(0.09, 0.008), "crc_area_pct": rng.normal(12.8, 0.38),
                             "crc_lambda": float(np.clip(lam + (rng.normal(-0.15, 0.05) if ch and e else 0.0), 0.02, 0.98))})
    return rows


def figure(P, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6, "axes.grid": True,
        "grid.color": "#e1e0d9", "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False,
        "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.3))
    ns = [8, 16, 24, 32]
    for rule, c in zip(ALT, (BLUE, ORANGE, AQUA)):
        for pe_lab, ls in (("p_early_seed42", "-"), ("p_early_0.25", "--")):
            v = [P["shadow_mc"][f"{rule}|{pe_lab}|tau_within_x_sqrt2|full_gap|n{n}"]["power_all"] for n in ns]
            ax[0].plot(ns, v, ls, color=c, marker="o", ms=3, lw=1.0)
    ax[0].axhline(0.8, color="#898781", lw=0.7, ls=":")
    ax[0].set_xticks(ns); ax[0].set_ylim(0, 1.3); ax[0].set_yticks(np.arange(0, 1.01, 0.2))
    ax[0].set_xlabel("Trajectories (one 180-epoch run each)"); ax[0].set_ylabel("Power, paired test")
    ax[0].set_title("a  Shadow design (paired)", loc="left", fontweight="bold")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.2) for c in (BLUE, ORANGE, AQUA)] + \
        [Line2D([], [], color="#52514e", ls=ls, lw=1.0) for ls in ("-", "--")]
    ax[0].legend(h, ["fixed 180", "reset at phase", "min. one cycle", "p(early) = 0.45", "p(early) = 0.25"],
                 loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0)
    ms = [8, 16, 32]
    vm = [P["independent_mc"][f"m{m}"]["power_mean_welch"] for m in ms]
    vv = [P["independent_mc"][f"m{m}"]["power_variance_brown_forsythe"] for m in ms]
    ax[1].plot(ms, vm, "-o", color=BLUE, ms=3, lw=1.0, label="mean (Welch)")
    ax[1].plot(ms, vv, "-o", color=ORANGE, ms=3, lw=1.0, label="variance (Brown-Forsythe)")
    ax[1].axhline(0.8, color="#898781", lw=0.7, ls=":")
    ax[1].set_xticks(ms); ax[1].set_ylim(0, 1.3); ax[1].set_yticks(np.arange(0, 1.01, 0.2))
    ax[1].set_xlabel("Runs per arm"); ax[1].set_ylabel("Power, independent arms")
    ax[1].set_title("b  Independent arms (fixed 180 vs patience)", loc="left", fontweight="bold")
    ax[1].legend(loc="upper left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(path + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path + ".png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", help="directory holding e1_rows_*.json written by the notebooks")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    I = inputs()
    P = power_study(I)
    json.dump(_j(P), open(os.path.join(HERE, "results", "e1_power.json"), "w", encoding="utf-8"), indent=1)
    figure(P, os.path.join(HERE, "figures", "e1_power"))
    ia = P["independent_analytic"]
    print(f"inputs: sigma_r(data) = {I['sigma_r_data']:.3f} (used: {I['sigma_r']}); early {I['n_early']}/{I['n_runs']} "
          f"(p = {I['p_early']:.3f}); means {I['mean_early']:.2f} / {I['mean_late']:.2f} (gap {I['gap']:.2f}); "
          f"within-regime SD {I['sd_within']:.2f}")
    print(f"independent arms, m = 8: MDD {ia['mdd_m8_alpha05']['z_approx']:.2f} (z) / {ia['mdd_m8_alpha05']['exact_t']:.2f} (t) "
          f"Dice points; Bonferroni(3) {ia['mdd_m8_alpha05_bonferroni3']['exact_t']:.2f}")
    print(f"  predicted shift if truncation = {ia['predicted_mean_shift_if_truncation']:.2f} -> m per arm needed "
          f"{ia['m_per_arm_needed_for_predicted_shift']}; for the full gap: {ia['m_per_arm_needed_for_full_gap']}")
    print("  secondary MDD (m=8): " + ", ".join(f"{k} {v:.4f}" for k, v in ia["mdd_secondary_m8"].items()))
    for m in (8, 16, 32):
        v = P["independent_mc"][f"m{m}"]
        print(f"  MC independent m={m}: power mean {v['power_mean_welch']:.3f}, variance {v['power_variance_brown_forsythe']:.3f}")
    for rule in ALT:
        for n in (8, 16, 24, 32):
            k1 = f"{rule}|p_early_seed42|tau_within_x_sqrt2|full_gap|n{n}"
            k2 = f"{rule}|p_early_seed42|tau_within_x_sqrt2|null|n{n}"
            print(f"  shadow {rule:<24} n={n:>2}: power all {P['shadow_mc'][k1]['power_all']:.3f}, "
                  f"early subgroup {P['shadow_mc'][k1]['power_early_subgroup']:.3f} | type I {P['shadow_mc'][k2]['power_all']:.3f}")
    print("  early-subgroup paired t, exact power by number of early-stopped trajectories (fixed180 vs patience):")
    for tau_lab in ("tau_within", "tau_within_x_sqrt2"):
        for gl in ("full_gap", "half_gap"):
            print(f"    {tau_lab:<19} {gl:<9} " + "  ".join(
                f"nE={ne}:{P['early_subgroup_exact_power'][f'{tau_lab}|{gl}|n_early{ne}']:.2f}" for ne in (4, 6, 8, 10, 12, 16)))
    print(f"  seed-42 trajectories needed for 8 early-stopped ones (expected): {P['trajectories_needed_for_8_early_at_seed42_rate']:.1f}")
    if a.rows:
        rows = []
        for f in sorted(glob.glob(os.path.join(a.rows, "e1_rows_*.json"))):
            rows += json.load(open(f, encoding="utf-8"))
        res = analyse(rows, half_gap_margin=I["gap"] / 2)
        json.dump(_j(res), open(os.path.join(HERE, "results", "e1_analysis.json"), "w", encoding="utf-8"), indent=1)
        print(f"analysis of {len(rows)} rows -> results/e1_analysis.json")
    else:
        rows = synthetic_rows(I, np.random.default_rng(SEED + 99))
        res = analyse(rows, half_gap_margin=I["gap"] / 2)
        res["WARNING"] = "SYNTHETIC rows generated from the power model; demonstrates that the analysis runs. Not data."
        json.dump(_j(res), open(os.path.join(HERE, "results", "e1_demo_analysis_SYNTHETIC.json"), "w", encoding="utf-8"),
                  indent=1)
        c = res["outcomes"]["dice"]["contrasts"]["fixed180"]
        print(f"demo (SYNTHETIC rows, {res['n_trajectories']} trajectories, {res['design']}): fixed180 - patience "
              f"Dice {c['diff']['mean']:+.2f} [{c['diff']['ci_t'][0]:+.2f}, {c['diff']['ci_t'][1]:+.2f}], "
              f"Holm p {c['p_holm_within_outcome']:.3g}; PM p {c['pitman_morgan']['p']:.3g}; "
              f"verdict: {res['verdict_fixed180_vs_patience']['verdict']}")


if __name__ == "__main__":
    main()
