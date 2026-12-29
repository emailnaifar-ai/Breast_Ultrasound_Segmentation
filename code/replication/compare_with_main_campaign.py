"""Added after the results of the replication: the ratios of P1 and P2 and the failure count of P5 for the 29 runs of the main campaign, computed with the
functions of the replication, and the images that fail in both studies.
Usage: python compare_with_main_campaign.py <per_run_metrics.csv> <runs_extracted.json> <replication_results.json> <output json>"""
import csv, json, sys
import numpy as np
import analyze_replication_v2 as v2

rows = [r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if r["set"] == "29 seed-identical runs"]; assert len(rows) == 29
J = json.load(open(sys.argv[2], encoding="utf-8")); J = {k: v for part in J.values() for k, v in part.items()} if len(J) == 2 else J
R = json.load(open(sys.argv[3], encoding="utf-8")); rng = np.random.default_rng(20261228); has = [r for r in rows if r["crc_lambda"]]


def col(k, rr=rows): return np.array([float(r[k]) for r in rr])


L = dict(ece=np.log(col("ece_raw")), hd=np.log(col("hd95_px")), dice=np.log(col("dice_img")), lam=np.log(col("crc_lambda", has)), area=np.log(col("area_outer", has)))


def ratio(a, b):
    x, y = L[a], L[b]; return [float(x.std(ddof=1) / y.std(ddof=1)), v2.pct(v2.boot(len(x), lambda i: x[i].std(ddof=1) / y[i].std(ddof=1), rng)), v2.pitman_morgan(x, y)]


def worst(name): return J[name if name in J else name[:-4]]["worst15"]


F = [{w["name"] for w in worst(r["log"]) if w["dice"] < 20} for r in rows]; assert all(len(f) == int(float(r["n_fail20"])) for f, r in zip(F, rows))
ever = sorted(set().union(*F)); X = np.zeros((29, 101), bool)
for i, f in enumerate(F): X[i, [ever.index(n) for n in f]] = True
freq = {n: float(np.mean([n in f for f in F])) for n in ever}; p5 = v2.p5_added(X, rng)


def half(d): return {n for n, f in d.items() if f >= 0.5}


B = {b: R["blocks"][b]["predictions"]["P5"]["failing"] for b in R["blocks"]}
out = dict(n_crc=len(has), P1_ece_over_hd95=ratio("ece", "hd"), P1_hd95_over_dice=ratio("hd", "dice"), P2_lambda_over_area=ratio("lam", "area"), P5={k: p5[k] for k in ("var_ratio", "var_ratio_null", "var_ratio_p")}, failing_main=freq, shared={})
for b, d in B.items():
    out["shared"][b] = dict(ever=len(d), half=len(half(d)), main_ever=len(freq), main_half=len(half(freq)), main_ever_failing_here=sorted(set(freq) & set(d)), half_in_both=sorted(half(freq) & half(d)), main_all_runs=[n for n, f in freq.items() if f == 1])
out["shared"]["half_in_both_networks"] = sorted(half(B["resnet18_unet"]) & half(B["unet"])); out["shared"]["half_in_all_three"] = sorted(half(B["resnet18_unet"]) & half(B["unet"]) & half(freq))
json.dump(out, open(sys.argv[4], "w"), indent=1); print(json.dumps(out))
