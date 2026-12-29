"""Follow-up statistics for modules m1, m2 and m5.

1. Holm adjustment of the Shapiro-Wilk tests over all spectrum quantities (m1).
2. Rank partial correlations of calibrated ECE with NLL and Brier, controlling for AUC (m5).
3. How many of the eight reported associations survive Bonferroni over all 105 pairs of the 15-quantity matrix (m2).
Writes results/m8_followups.json.
"""
import json, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
M1 = json.load(open(os.path.join(RES, "m1_spectrum.json"), encoding="utf-8"))
R = list(json.load(open(os.path.join(HERE, "..", "data", "runs_extracted.json"), encoding="utf-8"))["runs29"].values())
BASE = json.load(open(os.path.join(RES, "results.json"), encoding="utf-8"))
out = {}

# 1. Holm over Shapiro-Wilk p-values
items = [(s["key"], s["shapiro_p"]) for s in M1["spectrum"] if s.get("shapiro_p") is not None]
p = np.array([x[1] for x in items]); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, (m - rank) * p[i]); adj[i] = min(1, run)
out["shapiro_holm"] = {"n_tests": m, "raw_below_0.05": [k for (k, pv) in items if pv < 0.05],
                       "holm_below_0.05": [items[i][0] for i in range(m) if adj[i] < 0.05],
                       "holm_p": {items[i][0]: float(adj[i]) for i in range(m)}}

# 2. rank partial correlation (Spearman on ranks, linear residualisation on the control's ranks)
def rank_partial(x, y, z):
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz); ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    r = np.corrcoef(ex, ey)[0, 1]; n = len(x); t = r * np.sqrt((n - 3) / (1 - r ** 2))
    return float(r), float(2 * stats.t.sf(abs(t), n - 3))
rows = [r for r in R if r.get("edlT")]
ece = np.array([r["ece_cal"] for r in rows]); auc = np.array([r["auc"] for r in rows])
nll = np.array([r["edlT"]["nll"] for r in rows]); bri = np.array([r["edlT"]["brier"] for r in rows])
out["ece_vs_proper_scores"] = {"n": len(rows),
    "raw": {"nll": list(map(float, stats.spearmanr(ece, nll))), "brier": list(map(float, stats.spearmanr(ece, bri)))},
    "partial_on_auc": {"nll": rank_partial(ece, nll, auc), "brier": rank_partial(ece, bri, auc)},
    "nll_vs_auc": list(map(float, stats.spearmanr(nll, auc)))}

# 3. Bonferroni over the full 15 x 15 matrix (105 pairs) for the 8 reported associations
P = np.array(BASE["corr"]["p"]); K = P.shape[0]
iu = np.triu_indices(K, 1)
out["matrix_pairs"] = int(len(iu[0])); out["matrix_pairs_p_below_0.01"] = int((P[iu] < 0.01).sum())
thr = 0.05 / len(iu[0])
out["family_bonferroni_105"] = {f"{f['a']}-{f['b']}": {"p": f["p"], "survives": bool(f["p"] < thr)} for f in BASE["corr_family"]}
json.dump(out, open(os.path.join(RES, "m8_followups.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
