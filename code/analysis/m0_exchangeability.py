"""Exchangeability check: do run outcomes drift with notebook version (a proxy for execution order)?

Reads data/runs_extracted.json; writes results/m0_exchangeability.json.
"""
import json, os, re
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "data", "runs_extracted.json"), encoding="utf-8"))
R = D["runs29"]
rows = []
for nb, r in R.items():
    m = re.match(r"v(\d+)_", r["run_name"] or "")
    rows.append((int(m.group(1)) if m else None, r["dice_img"], r["stop_epoch"], r["ece_cal"], r.get("crc_lambda")))
ver = np.array([x[0] for x in rows], float)
out = {"versions": sorted(set(int(v) for v in ver)), "n_per_version": {str(int(v)): int((ver == v).sum()) for v in sorted(set(ver))}}
for j, name in [(1, "dice"), (2, "stop_epoch"), (3, "ece_cal"), (4, "crc_lambda")]:
    y = np.array([np.nan if x[j] is None else x[j] for x in rows], float)
    ok = ~np.isnan(y)
    rho, p = stats.spearmanr(ver[ok], y[ok])
    out[name] = {"spearman_vs_version": rho, "p": p}
# Kruskal-Wallis of Dice across version groups with >= 2 runs
groups = [np.array([x[1] for x in rows if x[0] == v]) for v in sorted(set(ver)) if (ver == v).sum() >= 2]
out["kruskal_dice_by_version"] = list(map(float, stats.kruskal(*groups)))
out["v63_only"] = {"n": int((ver == 63).sum()), "dice_sd": float(np.std([x[1] for x in rows if x[0] == 63], ddof=1)),
                   "all_sd": float(np.std([x[1] for x in rows], ddof=1))}
# Drift against the recorded start time of each run (first executed cell; results/environment.json)
import datetime as _dt
ENV = json.load(open(os.path.join(HERE, "..", "results", "environment.json"), encoding="utf-8"))
start = {e["notebook"]: e["timing"]["first_cell_start"] for e in ENV["runs"] if e["group"] == "runs29" and e.get("timing")}
t0 = None; trows = []
for nb, r in R.items():
    if nb in start and start[nb]:
        t = _dt.datetime.fromisoformat(start[nb])
        m = re.match(r"v(\d+)_", r["run_name"] or "")
        trows.append((t, r["dice_img"], r["stop_epoch"], r["ece_cal"], r.get("crc_lambda"), int(m.group(1)) if m else None))
days = np.array([(x[0] - min(y[0] for y in trows)).total_seconds() / 86400 for x in trows])
out["start_time"] = {"n_runs_with_time": len(trows),
                     "first": min(x[0] for x in trows).isoformat(), "last": max(x[0] for x in trows).isoformat(),
                     "spearman_version_vs_start": float(stats.spearmanr([x[5] for x in trows], days)[0])}
for j, name in [(1, "dice"), (2, "stop_epoch"), (3, "ece_cal"), (4, "crc_lambda")]:
    y = np.array([np.nan if x[j] is None else x[j] for x in trows], float); ok = ~np.isnan(y)
    rho, p = stats.spearmanr(days[ok], y[ok])
    out["start_time"][name] = {"spearman_vs_start": float(rho), "p": float(p)}
v63 = np.array([x[5] == 63 for x in trows])
rho, p = stats.spearmanr(days[v63], np.array([x[1] for x in trows])[v63])
out["start_time"]["dice_within_v63"] = {"n": int(v63.sum()), "spearman_vs_start": float(rho), "p": float(p)}
json.dump(out, open(os.path.join(HERE, "..", "results", "m0_exchangeability.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
