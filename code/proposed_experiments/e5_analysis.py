"""E5: comparison of run-to-run dispersion between seed-varied runs, seed-identical runs, and a second architecture.

Usage: python e5_analysis.py                      design calculations and self-test on mock data
       python e5_analysis.py --rows <csv>         analysis; columns: group, ckpt_epoch (epoch of the evaluated checkpoint), and
                                                  one column per quantity; one row per run (groups: present_seeds, unet_seeds)

The 29 seed-identical runs are read from ../data/runs_extracted.json, ../results/m0_decision_threshold.json, and
../results/m2_stopping.json.
"""
import argparse
import csv
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
QUANTITIES = {   # name -> value in a run of runs_extracted.json: the 18 quantities of Table 2 and the 6 of Table 3
    "dice": lambda r: r["dice_img"], "dice_agg": lambda r: r["dice_agg"], "iou": lambda r: r["iou_img"], "hd95": lambda r: r["hd95_px"],
    "auc": lambda r: r["auc"], "acc": lambda r: r["acc"], "f1": lambda r: r["f1"], "ece_raw": lambda r: r["ece_raw"], "ece_cal": lambda r: r["ece_cal"],
    "nll": lambda r: r["edlT"]["nll"], "brier": lambda r: r["edlT"]["brier"], "rho_band": lambda r: r["rho_test"]["band_frac"],
    "eaurc": lambda r: r["eaurc_test"]["band_frac_seg"]["eaurc"], "dice90": lambda r: r["rc_test"]["90"]["dice"],
    "dice75": lambda r: r["rc_test"]["75"]["dice"], "crc_fnr": lambda r: r["crc_fnr_test"], "crc_area": lambda r: r["area_outer"],
    "n_fail": lambda r: r["n_fail20"], "crc_lambda": lambda r: r["crc_lambda"], "seg_threshold": lambda r: r["seg_threshold"],
    "temperature": lambda r: r["temperature"], "cls_threshold_selected": lambda r: r["cls_threshold_selected"],
    "cls_threshold": lambda r: r["cls_threshold"], "stop_epoch": lambda r: r["stop_epoch"]}
ASSOCIATIONS = [("dice", "ckpt_epoch"), ("auc", "ece_raw")]


def sd_interval(x, conf=0.95):
    """SD with chi-square interval."""
    x = np.asarray(x, float); n = len(x); s = x.std(ddof=1)
    q = stats.chi2.ppf([0.5 + conf / 2, 0.5 - conf / 2], n - 1)
    return s, s * np.sqrt((n - 1) / q[0]), s * np.sqrt((n - 1) / q[1])


def compare(x, y):
    """SD ratio x/y with F interval, Brown-Forsythe p, and Welch p for the means."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = x.std(ddof=1) / y.std(ddof=1); a, b = len(x) - 1, len(y) - 1
    return dict(sd_ratio=r, lo=r / np.sqrt(stats.f.ppf(0.975, a, b)), hi=r / np.sqrt(stats.f.ppf(0.025, a, b)),
                p_brown_forsythe=stats.levene(x, y, center="median").pvalue, p_welch=stats.ttest_ind(x, y, equal_var=False).pvalue)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def f_power(ratio, n1, n2, a=0.05):
    """Power of the two-sided F test when the true SD ratio is `ratio`."""
    d1, d2 = n1 - 1, n2 - 1; lo, hi = stats.f.ppf([a / 2, 1 - a / 2], d1, d2)
    return stats.f.cdf(lo / ratio ** 2, d1, d2) + stats.f.sf(hi / ratio ** 2, d1, d2)


def analyse(groups):
    """groups: name -> {quantity: values}. Prints SDs and pairwise comparisons, Holm-adjusted over the quantities."""
    for g, d in groups.items():
        for q in QUANTITIES:
            if len(d.get(q, [])) > 2:
                s, lo, hi = sd_interval(d[q]); print(f"{g:16s} {q:14s} n={len(d[q]):2d} mean={np.mean(d[q]):9.4f} SD={s:.4f} [{lo:.4f}, {hi:.4f}]")
    for a, b in [("present_seeds", "same_seed_29"), ("unet_seeds", "present_seeds")]:
        if a in groups and b in groups:
            qs = [q for q in QUANTITIES if len(groups[a].get(q, [])) > 2 and len(groups[b].get(q, [])) > 2]
            res = [compare(groups[a][q], groups[b][q]) for q in qs]; adj = holm([r["p_brown_forsythe"] for r in res])
            for q, r, h in zip(qs, res, adj):
                print(f"{a} / {b}  {q:14s} SD ratio {r['sd_ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]  p(BF)={r['p_brown_forsythe']:.3f}  Holm={h:.3f}  p(means)={r['p_welch']:.3f}")


def associations(groups):
    """Spearman correlations across runs with a Fisher-z interval (variance 1.06/(n - 3))."""
    for g, d in groups.items():
        for x, y in ASSOCIATIONS:
            if min(len(d.get(x, [])), len(d.get(y, []))) > 3 and len(d[x]) == len(d[y]):
                rho = stats.spearmanr(d[x], d[y])[0]; h = 1.96 * np.sqrt(1.06 / (len(d[x]) - 3)); z = np.arctanh(rho)
                print(f"{g:16s} Spearman {x} / {y}: {rho:.2f} [{np.tanh(z - h):.2f}, {np.tanh(z + h):.2f}]  n={len(d[x])}")


def read(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        g = out.setdefault(r["group"], {})
        for q in [*QUANTITIES, "ckpt_epoch"]:
            if r.get(q) not in (None, ""): g.setdefault(q, []).append(float(r[q]))
    return out


def same_seed_runs():
    """The 29 seed-identical runs of the article (some runs lack one block of values)."""
    runs = json.load(open(os.path.join(HERE, "..", "data", "runs_extracted.json"), encoding="utf-8"))["runs29"]
    epochs = {r["notebook"]: r["seg_ckpt_epoch"] for r in json.load(open(os.path.join(HERE, "..", "results", "m2_stopping.json"), encoding="utf-8"))["per_run"]}
    selected = {r["notebook"]: r["pre_guard"] for r in json.load(open(os.path.join(HERE, "..", "results", "m0_decision_threshold.json"), encoding="utf-8"))["runs"]}
    out = {}
    for name, r in runs.items():
        r["cls_threshold_selected"] = selected[name]
        for q, f in QUANTITIES.items():
            try: v = f(r)
            except KeyError: v = None          # block not printed in this run
            if v is not None: out.setdefault(q, []).append(float(v))
        out.setdefault("ckpt_epoch", []).append(float(epochs[name]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rows"); a = ap.parse_args()
    base = same_seed_runs()
    if a.rows:
        groups = {"same_seed_29": base, **read(a.rows)}; analyse(groups); associations(groups)
    else:
        f = np.sqrt(9 / stats.chi2.ppf([0.975, 0.025], 9)); print(f"95% interval of an SD from 10 runs: {f[0]:.2f} to {f[1]:.2f} times the estimate")
        for r in (1.5, 2.0, 2.5, 3.0):
            print(f"true SD ratio {r}: power {f_power(r, 10, 29):.2f} (10 against 29 runs), {f_power(r, 10, 10):.2f} (10 against 10)")
        rng = np.random.default_rng(5); mock = {g: {q: list(rng.normal(np.mean(base[q]), k * np.std(base[q], ddof=1), 10)) for q in [*QUANTITIES, "ckpt_epoch"]}
                                                for g, k in [("present_seeds", 1.5), ("unet_seeds", 1.5)]}
        print("self-test on mock data (seed-varied runs simulated with 1.5 times the same-seed SD)"); analyse({"same_seed_29": base, **mock}); associations({"same_seed_29": base, **mock})
