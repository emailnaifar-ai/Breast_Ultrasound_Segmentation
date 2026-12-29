"""Decision threshold before and after the notebook guard-rail.

The notebooks select the classification threshold on validation by balanced accuracy; if the selected value lies
more than 0.15 from 0.50, they print "/!\\ seuil X a plus de 0.15 de 0.50" and fall back to 0.50.
This script recovers the validation-selected (pre-guard) value of each of the 29 runs from the logged text.

Usage: python m0_decision_threshold.py <nbtext_dir>   -> results/m0_decision_threshold.json
"""
import json, os, re, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
nbtext = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "nbtext")
R = json.load(open(os.path.join(HERE, "..", "data", "runs_extracted.json"), encoding="utf-8"))["runs29"]
rows = []
for nb, r in R.items():
    txt = open(os.path.join(nbtext, nb + ".txt"), encoding="utf-8").read()
    m = re.search(r"seuil ([\d.]+) a plus de 0\.15 de 0\.50", txt)
    pre = float(m.group(1)) if m else r["cls_threshold"]
    rows.append({"notebook": nb, "retained": r["cls_threshold"], "pre_guard": pre, "fallback": bool(m)})
pre = np.array([x["pre_guard"] for x in rows])
ret = np.array([x["retained"] for x in rows])
logit = lambda p: np.log(p / (1 - p))
out = {
    "n": len(rows), "n_fallback": int(sum(x["fallback"] for x in rows)),
    "retained": {"sd": float(ret.std(ddof=1)), "sd_logit": float(logit(ret).std(ddof=1)), "min": float(ret.min()), "max": float(ret.max())},
    "pre_guard": {"sd": float(pre.std(ddof=1)), "sd_logit": float(logit(pre).std(ddof=1)), "min": float(pre.min()), "max": float(pre.max()),
                  "sd_logit_ci_chi2": [float(logit(pre).std(ddof=1) * np.sqrt(28 / stats.chi2.ppf(q, 28))) for q in (0.975, 0.025)]},
    "runs": rows,
}
json.dump(out, open(os.path.join(HERE, "..", "results", "m0_decision_threshold.json"), "w"), indent=1)
print({k: v for k, v in out.items() if k != "runs"})
