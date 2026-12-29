"""Compute-cost estimates for the proposed experiments, read from the executed notebooks.

The Kaggle notebooks keep, for every executed cell, the Jupyter execution timestamps
(metadata.execution["shell.execute_reply.started"] and ["shell.execute_reply"]).
This script reads them as JSON data (nothing is executed) and derives, for each of the
35 training runs of the article (29 seed-identical + 6 out-of-sample):
  - the duration of the training cell (the cell that calls `BEST_VAL = train_model()`),
  - seconds per epoch = training-cell duration / stop epoch,
  - the evaluation overhead = sum of all other timed cells,
and, for the evaluation-only audit notebooks (no training), their total duration.
It also parses the profiling estimate printed by every notebook ("avec 1 vue : X s").

Usage:
  python -I -X utf8 cost_from_logs.py --notebooks <repo>/notebooks
Output: results/cost_estimates.json
Dependencies: numpy only.
"""
import argparse
import glob
import json
import os
import re
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

# evaluation-only notebooks (checkpoint re-evaluation, no training): used for E2/E3 costs
EVAL_ONLY = ["audit-q1-inference-run1.ipynb", "audit-q1-inference-run2.ipynb",
             "audit-uclm-fix-run1.ipynb", "audit-uclm-fix-run2.ipynb", "audit-uclm-fix-run5.ipynb"]


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def cell_timings(nb):
    """[(index, seconds, source)] for every cell carrying execution timestamps."""
    out = []
    for i, c in enumerate(nb.get("cells", [])):
        ex = c.get("metadata", {}).get("execution", {})
        a, b = ex.get("shell.execute_reply.started"), ex.get("shell.execute_reply")
        if a and b:
            out.append((i, (_ts(b) - _ts(a)).total_seconds(), "".join(c.get("source", ""))))
    return out


def wall_clock(nb):
    st, en = [], []
    for c in nb.get("cells", []):
        ex = c.get("metadata", {}).get("execution", {})
        if ex.get("shell.execute_reply.started") and ex.get("shell.execute_reply"):
            st.append(_ts(ex["shell.execute_reply.started"])); en.append(_ts(ex["shell.execute_reply"]))
    return (max(en) - min(st)).total_seconds() if st else float("nan")


def profiling_estimate(nb):
    """Parse 'Epoch avec TTA 4 vues : X s | avec 1 vue : Y s' from the cell outputs."""
    pat = re.compile(r"Epoch avec TTA 4 vues : ([\d.]+)s\s+\|\s+avec 1 vue : ([\d.]+)s")
    for c in nb.get("cells", []):
        for o in c.get("outputs", []):
            txt = o.get("text", "")
            txt = "".join(txt) if isinstance(txt, list) else str(txt)
            m = pat.search(txt)
            if m:
                return float(m.group(1)), float(m.group(2))
    return None, None


def summ(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                min=float(x.min()), max=float(x.max()), q25=float(np.percentile(x, 25)), q75=float(np.percentile(x, 75)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebooks", required=True, help="folder holding the executed .ipynb files (searched recursively)")
    args = ap.parse_args()
    idx = {os.path.basename(p): p for p in glob.glob(os.path.join(args.notebooks, "**", "*.ipynb"), recursive=True)}
    D = json.load(open(os.path.join(DATA, "runs_extracted.json"), encoding="utf-8"))
    runs = [(k, v, "runs29") for k, v in D["runs29"].items()] + [(k, v, v.get("tag", "extra")) for k, v in D["extra"].items()]

    rows, missing = [], []
    for name, r, grp in runs:
        p = idx.get(name)
        if p is None:
            missing.append(name); continue
        nb = json.load(open(p, encoding="utf-8"))
        cells = cell_timings(nb)
        tr = [c for c in cells if "train_model()" in c[2] and "BEST_VAL" in c[2]]
        if not tr:
            tr = [max(cells, key=lambda c: c[1])]
        t_train = tr[0][1]
        t_total = sum(c[1] for c in cells)
        ep = r.get("stop_epoch")
        p4, p1 = profiling_estimate(nb)
        rows.append(dict(notebook=name, group=grp, stop_epoch=ep, n_cells=len(nb.get("cells", [])), n_timed=len(cells),
                         train_h=t_train / 3600, eval_h=(t_total - t_train) / 3600, total_h=t_total / 3600,
                         wall_h=wall_clock(nb) / 3600, s_per_epoch=t_train / ep if ep else None,
                         profile_s_epoch_1view=p1, profile_s_epoch_4views=p4,
                         all_cells_timed=len(cells) == len(nb.get("cells", []))))

    ev_rows = []
    for name in EVAL_ONLY:
        p = idx.get(name)
        if p is None:
            missing.append(name); continue
        nb = json.load(open(p, encoding="utf-8"))
        cells = cell_timings(nb)
        ev_rows.append(dict(notebook=name, total_h=sum(c[1] for c in cells) / 3600, wall_h=wall_clock(nb) / 3600,
                            longest_cell_h=max(c[1] for c in cells) / 3600, n_timed=len(cells), n_cells=len(nb["cells"])))

    r29 = [r for r in rows if r["group"] == "runs29"]
    spe = [r["s_per_epoch"] for r in rows]
    s = dict(
        n_training_notebooks=len(rows), missing=missing,
        s_per_epoch_all35=summ(spe), s_per_epoch_runs29=summ([r["s_per_epoch"] for r in r29]),
        profile_s_epoch_1view_all35=summ([r["profile_s_epoch_1view"] for r in rows]),
        train_h_all35=summ([r["train_h"] for r in rows]), train_h_runs29=summ([r["train_h"] for r in r29]),
        total_h_all35=summ([r["total_h"] for r in rows]), total_h_runs29=summ([r["total_h"] for r in r29]),
        eval_h_all35=summ([r["eval_h"] for r in rows]),
        eval_h_fully_timed=summ([r["eval_h"] for r in rows if r["all_cells_timed"]]),
        eval_only_notebooks=summ([r["total_h"] for r in ev_rows]),
        stop_epoch_all35=summ([r["stop_epoch"] for r in rows]),
    )
    # ---- projections (hours on one Kaggle GPU) ----
    med_spe = s["s_per_epoch_all35"]["median"]; max_spe = s["s_per_epoch_all35"]["max"]
    train180_med = med_spe * 180 / 3600; train180_max = max_spe * 180 / 3600
    eval_med = s["eval_h_fully_timed"]["median"] if s["eval_h_fully_timed"] else s["eval_h_all35"]["median"]
    eval_only_med = s["eval_only_notebooks"]["median"]
    full_run_med = s["total_h_all35"]["median"]
    # a compact E1 evaluation (val calibration + test Dice/ECE/CRC, no MC dropout, no external) is a few
    # forward passes over 202 images; we bound it by the evaluation-only notebooks (upper bound).
    proj = {
        "assumptions": {
            "median_s_per_epoch": med_spe, "max_s_per_epoch": max_spe,
            "train_180_epochs_h_median": train180_med, "train_180_epochs_h_max": train180_max,
            "full_notebook_eval_overhead_h_median": eval_med,
            "eval_only_notebook_h_median": eval_only_med,
            "full_run_h_median_observed": full_run_med,
            "kaggle_session_limit_h": 12.0,
        },
        "E1_shadow_16_trajectories": {
            "runs": 16, "per_run_h": train180_med + eval_med,
            "total_gpu_h": 16 * (train180_med + eval_med),
            "note": "ES_MODE='fixed180' with shadow snapshots of the 3 other rules; 4 compact evaluations per run "
                    "are bounded above by the full evaluation overhead of the article notebooks.",
        },
        "E1_shadow_extended_26_trajectories": {
            "runs": 26, "total_gpu_h": 26 * (train180_med + eval_med),
            "note": "block A extended to 18 seed-42 trajectories (expected >= 8 early-stopped ones at the observed "
                    "13/29 rate) + 8 multi-seed trajectories.",
        },
        "E1_independent_4x8": {
            "runs": 32, "total_gpu_h_upper": 32 * (train180_med + eval_med),
            "note": "upper bound (every arm trained to 180 epochs); patience arms stop earlier in practice.",
        },
        "E2_per_checkpoint": {"per_checkpoint_h_upper": eval_only_med,
                              "all_35_checkpoints_gpu_h_upper": 35 * eval_only_med,
                              "note": "evaluation-only session (no training); 3 preprocessing variants of BUS-BRA."},
        "E3_export_per_checkpoint": {"per_checkpoint_h_upper": eval_only_med,
                                     "note": "free if appended to E1/E4 runs; analysis is CPU-only."},
        "E4_5x5": {"runs": 25, "total_gpu_h_median_runs": 25 * full_run_med,
                   "total_gpu_h_if_all_180": 25 * (train180_med + eval_med)},
    }
    out = dict(summary=s, projections=proj, training_runs=rows, eval_only=ev_rows)
    json.dump(out, open(os.path.join(OUT, "cost_estimates.json"), "w", encoding="utf-8"), indent=1)

    print(f"training notebooks found: {len(rows)} (missing: {missing})")
    for k in ["s_per_epoch_all35", "profile_s_epoch_1view_all35", "train_h_all35", "total_h_all35",
              "eval_h_all35", "eval_h_fully_timed", "eval_only_notebooks", "stop_epoch_all35"]:
        v = s[k]
        print(f"  {k:<30} median {v['median']:.2f}  IQR {v['q25']:.2f}-{v['q75']:.2f}  mean {v['mean']:.2f}  "
              f"range {v['min']:.2f}-{v['max']:.2f}  (n={v['n']})")
    print(f"  projected 180-epoch training: {train180_med:.2f} h (median s/epoch), {train180_max:.2f} h (max)")
    print(f"  180-epoch run incl. full evaluation overhead: {train180_med + eval_med:.2f} h")
    print(f"  E1 shadow extended, 26 runs: {proj['E1_shadow_extended_26_trajectories']['total_gpu_h']:.0f} GPU-h | "
          f"E2 all 35 checkpoints (upper): {proj['E2_per_checkpoint']['all_35_checkpoints_gpu_h_upper']:.0f} GPU-h")
    print(f"  E1 shadow, 16 runs: {proj['E1_shadow_16_trajectories']['total_gpu_h']:.0f} GPU-h | "
          f"E1 independent 4x8 (upper): {proj['E1_independent_4x8']['total_gpu_h_upper']:.0f} GPU-h")
    print(f"  E2/E3 per checkpoint (upper): {eval_only_med:.2f} h | E4 25 runs: {proj['E4_5x5']['total_gpu_h_median_runs']:.0f} GPU-h "
          f"(median observed run), {proj['E4_5x5']['total_gpu_h_if_all_180']:.0f} GPU-h (all 180 epochs)")


if __name__ == "__main__":
    main()
