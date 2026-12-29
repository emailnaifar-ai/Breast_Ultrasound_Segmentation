"""Statistical analysis and figures of the repeatability study.

Inputs  : data/runs_extracted.json  (produced by extract_runs.py from the notebook outputs)
          data/test_per_image_run5.npz (per-image test predictions of one retraining)
Outputs : results/results.json, ../figures/jarra1 to jarra5 and jarra7 (.pdf, + .png previews)

Run from this folder:  python analyze.py
Dependencies: numpy, scipy, matplotlib.
No number used in the article is typed by hand here: everything is read from the inputs.
"""
import json, itertools, os
from collections import Counter, defaultdict
from math import comb

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

D = json.load(open(os.path.join(HERE, "data", "runs_extracted.json"), encoding="utf-8"))
NPZ = np.load(os.path.join(HERE, "data", "test_per_image_run5.npz"), allow_pickle=False)
R = list(D["runs29"].values())
EX = list(D["extra"].values())
N = len(R)
N_TEST = 101
Z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)  # 2.80

# ----------------------------------------------------------------- style
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
    "legend.frameon": False,
})
COL, PAGE = 3.5, 7.16


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom")


def arr(fn):
    out = []
    for r in R:
        try:
            v = fn(r)
        except (KeyError, TypeError):
            v = None
        out.append(np.nan if v is None else float(v))
    return np.array(out)


res = {}

# ----------------------------------------------------------------- per-run arrays
M = {
    "dice": arr(lambda r: r["dice_img"]), "dice_agg": arr(lambda r: r["dice_agg"]), "iou": arr(lambda r: r["iou_img"]),
    "hd95": arr(lambda r: r["hd95_px"]), "hd95_pct": arr(lambda r: r["hd95_pct"]),
    "auc": arr(lambda r: r["auc"]), "acc": arr(lambda r: r["acc"]), "f1": arr(lambda r: r["f1"]),
    "cls_sens": arr(lambda r: r["cls_sens"]),
    "ece_raw": arr(lambda r: r["ece_raw"]), "ece_cal": arr(lambda r: r["ece_cal"]),
    "rho_band": arr(lambda r: r["rho_test"]["band_frac"]), "eaurc": arr(lambda r: r["eaurc_test"]["band_frac_seg"]["eaurc"]),
    "dice90": arr(lambda r: r["rc_test"]["90"]["dice"]), "dice75": arr(lambda r: r["rc_test"]["75"]["dice"]),
    "fnr": arr(lambda r: r["crc_fnr_test"]), "area_out": arr(lambda r: r["area_outer"]),
    "gtcov": arr(lambda r: r["gt_coverage_outer"]), "lam": arr(lambda r: r["crc_lambda"]),
    "segthr": arr(lambda r: r["seg_threshold"]), "T": arr(lambda r: r["temperature"]),
    "clsthr": arr(lambda r: r["cls_threshold"]), "stop": arr(lambda r: r["stop_epoch"]),
    "nfail": arr(lambda r: r["n_fail20"]), "cost": arr(lambda r: r["fail_cost"]),
    "bestval": arr(lambda r: r["best_val_dice"] * 100), "valthr": arr(lambda r: r["val_dice_at_thr"]),
    "bseg": arr(lambda r: r["best_seg_epoch"]), "bcls": arr(lambda r: r["best_cls_epoch"]),
    "trim5": arr(lambda r: r["trimmed_dice"]["5"]), "trim10": arr(lambda r: r["trimmed_dice"]["10"]),
    "empty": arr(lambda r: r["empty_pct"]),
}
M["dice_nofail"] = M["dice"] + M["cost"]


def summ(x):
    x = x[~np.isnan(x)]
    n = len(x); m = x.mean(); s = x.std(ddof=1)
    lo = s * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)); hi = s * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))
    return dict(n=n, mean=m, sd=s, cv=s / abs(m), min=x.min(), max=x.max(), ratio=x.max() / x.min() if x.min() > 0 else None,
                sd_ci=[lo, hi], mdd1=Z * s * np.sqrt(2), mdd3=Z * s * np.sqrt(2 / 3), mdd5=Z * s * np.sqrt(2 / 5),
                rel_mdd1=Z * s * np.sqrt(2) / abs(m))


SPECTRUM = [  # key, label, layer, kind ('metric' = test quantity, 'param' = chosen on validation)
    ("dice", "Dice, per image (%)", "Overlap", "metric"),
    ("dice_agg", "Dice, aggregate (%)", "Overlap", "metric"),
    ("iou", "IoU, per image (%)", "Overlap", "metric"),
    ("hd95", "HD95 (px)", "Boundary", "metric"),
    ("auc", "Classification AUC", "Classification", "metric"),
    ("acc", "Classification accuracy (%)", "Classification", "metric"),
    ("f1", "Classification F1 (%)", "Classification", "metric"),
    ("ece_raw", "ECE, before scaling", "Calibration", "metric"),
    ("ece_cal", "ECE, after temperature", "Calibration", "metric"),
    ("rho_band", "Deferral score, Spearman", "Uncertainty", "metric"),
    ("eaurc", "Deferral score, E-AURC", "Uncertainty", "metric"),
    ("dice90", "Selective Dice, 90% cov. (%)", "Selective", "metric"),
    ("dice75", "Selective Dice, 75% cov. (%)", "Selective", "metric"),
    ("fnr", "CRC realised FNR", "Conformal", "metric"),
    ("area_out", "CRC region area (%)", "Conformal", "metric"),
    ("gtcov", "CRC lesion coverage (%)", "Conformal", "metric"),
    ("nfail", "Gross failures (count)", "Failures", "metric"),
    ("lam", "CRC threshold λ", "Operating point", "param"),
    ("segthr", "Binarization threshold", "Operating point", "param"),
    ("T", "Temperature", "Operating point", "param"),
    ("clsthr", "Decision threshold", "Operating point", "param"),
    ("stop", "Stopping epoch", "Operating point", "param"),
]
res["spectrum"] = [dict(key=k, label=l, layer=ly, kind=kd, **summ(M[k])) for k, l, ly, kd in SPECTRUM]
res["trimmed"] = {k: summ(M[k]) for k in ["dice", "trim5", "trim10", "dice_nofail"]}

# sampling SEs (per-image dispersion of one run) -> noise ratio
pf = NPZ["fn"] / np.maximum(NPZ["tp"] + NPZ["fn"], 1)
res["sampling"] = dict(
    dice_img_sd_mean=float(np.mean(arr(lambda r: r["dice_img_sd"]))),
    dice_se=float(np.mean(arr(lambda r: r["dice_img_sd"])) / np.sqrt(N_TEST)),
    fnr_img_sd_proxy=float(pf.std(ddof=1)), fnr_se_proxy=float(pf.std(ddof=1) / np.sqrt(N_TEST)),
    fnr_se_bound=float(np.sqrt(0.0904 * (1 - 0.0904)) / np.sqrt(N_TEST)),
)
res["sampling"]["kappa_dice"] = summ(M["dice"])["sd"] / res["sampling"]["dice_se"]
res["sampling"]["kappa_fnr"] = summ(M["fnr"])["sd"] / res["sampling"]["fnr_se_proxy"]

# ----------------------------------------------------------------- stopping regime
early = M["stop"] <= 98
res["regime"] = {"n_early": int(early.sum()), "n_late": int((~early).sum()),
                 "stop_early_range": [float(M["stop"][early].min()), float(M["stop"][early].max())],
                 "stop_late_range": [float(M["stop"][~early].min()), float(M["stop"][~early].max())]}
d = M["dice"]
gm = d.mean()
ssb = early.sum() * (d[early].mean() - gm) ** 2 + (~early).sum() * (d[~early].mean() - gm) ** 2
res["regime"]["eta2"] = float(ssb / ((d - gm) ** 2).sum())
res["regime"]["welch"] = list(map(float, stats.ttest_ind(d[early], d[~early], equal_var=False)))
res["regime"]["pooled_within_sd"] = float(np.sqrt((((d[early] - d[early].mean()) ** 2).sum() + ((d[~early] - d[~early].mean()) ** 2).sum()) / (N - 2)))
REG_KEYS = [("dice", "Dice, per image (%)"), ("dice_nofail", "Dice without gross failures (%)"), ("nfail", "Gross failures (count)"),
            ("hd95", "HD95 (px)"), ("auc", "Classification AUC"), ("ece_raw", "ECE, before scaling"), ("ece_cal", "ECE, after temperature"),
            ("bestval", "Best validation Dice (%)"), ("bseg", "Epoch of segmentation checkpoint"),
            ("lam", "CRC threshold λ"), ("fnr", "CRC realised FNR"), ("area_out", "CRC region area (%)"), ("eaurc", "Deferral E-AURC")]
rows, pv = [], []
for k, lab in REG_KEYS:
    a, b = M[k][early], M[k][~early]
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    p = stats.mannwhitneyu(a, b).pvalue
    rows.append(dict(key=k, label=lab, early_mean=a.mean(), early_sd=a.std(ddof=1), late_mean=b.mean(), late_sd=b.std(ddof=1), p=p))
    pv.append(p)
# Holm correction over the table
order = np.argsort(pv); m = len(pv); adj = np.empty(m); run_max = 0
for rank, i in enumerate(order):
    run_max = max(run_max, (m - rank) * pv[i]); adj[i] = min(1.0, run_max)
for r_, a_ in zip(rows, adj):
    r_["p_holm"] = a_
res["regime"]["table"] = rows
# extra runs
ex_stop = np.array([r["stop_epoch"] for r in EX]); ex_d = np.array([r["dice_img"] for r in EX])
D2 = np.concatenate([d, ex_d]); S2 = np.concatenate([M["stop"], ex_stop]); e2 = S2 <= 98
res["regime"]["with_extra"] = dict(n_early=int(e2.sum()), n_late=int((~e2).sum()), early_mean=D2[e2].mean(), late_mean=D2[~e2].mean(),
                                   p_mwu=stats.mannwhitneyu(D2[e2], D2[~e2]).pvalue, extra_stops=ex_stop.tolist())


def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b; n, p = X.shape
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    se = np.sqrt(np.diag((e ** 2).sum() / (n - p) * np.linalg.inv(X.T @ X)))
    return dict(coef=b[1:].tolist(), se=se[1:].tolist(), p=(2 * stats.t.sf(np.abs(b / se), n - p))[1:].tolist(),
                r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - p))


ef = early.astype(float)
res["models"] = {"regime": ols(d, [ef]), "nfail": ols(d, [M["nfail"]]), "regime+nfail": ols(d, [ef, M["nfail"]]),
                 "log_stop": ols(d, [np.log(M["stop"])]), "bestval": ols(d, [M["bestval"]])}

# ----------------------------------------------------------------- failure persistence
fail_sets, worst15 = [], []
for r in R:
    fail_sets.append({w["name"] for w in r["worst15"] if w["dice"] < 20})
    worst15.append({w["name"] for w in r["worst15"]})
cnt = Counter(itertools.chain.from_iterable(fail_sets))
imgs = [k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
p_hat = np.array([cnt[k] / N for k in imgs])
var_pred = float((p_hat * (1 - p_hat)).sum()); var_obs = float(np.var(M["nfail"], ddof=1))
# parametric bootstrap of the sample variance under independent flips
rng = np.random.default_rng(2026)
sims = rng.random((20000, N, len(p_hat))) < p_hat
sv = sims.sum(2).var(1, ddof=1)
p_disp = float((sv >= var_obs).mean())
jac = np.array([len(a & b) / len(a | b) for a, b in itertools.combinations(fail_sets, 2)])
k_mean = M["nfail"].mean(); e_int = k_mean ** 2 / N_TEST
j15 = np.array([len(a & b) / len(a | b) for a, b in itertools.combinations(worst15, 2)])
e15 = 225 / N_TEST
c15 = Counter(itertools.chain.from_iterable(worst15))
# flip cost per image: Dice when not failing (lower bound: 15th-worst of the run when absent from the list)
delta = []
for k in imgs:
    ok_vals, f_vals = [], []
    for r in R:
        dl = {w["name"]: w["dice"] for w in r["worst15"]}
        if k in dl and dl[k] < 20:
            f_vals.append(dl[k])
        elif k in dl:
            ok_vals.append(dl[k])
        else:
            ok_vals.append(max(w["dice"] for w in r["worst15"]))
    delta.append((np.mean(ok_vals) if ok_vals else np.nan) - np.mean(f_vals))
delta = np.array(delta)
var_flip_dice = float(np.nansum(p_hat * (1 - p_hat) * delta ** 2) / N_TEST ** 2)
res["failures"] = dict(images=imgs, counts=[cnt[k] for k in imgs], p=p_hat.tolist(), n_distinct=len(imgs),
                       n_always=int((p_hat == 1).sum()), var_pred=var_pred, var_obs=var_obs, dispersion=var_obs / var_pred,
                       p_overdispersion=p_disp, jaccard_mean=jac.mean(), jaccard_min=jac.min(), jaccard_null=e_int / (2 * k_mean - e_int),
                       worst15_jaccard=j15.mean(), worst15_null=e15 / (30 - e15), worst15_distinct=len(c15),
                       worst15_all=int(sum(v == N for v in c15.values())), flip_delta=delta.tolist(),
                       var_flip_dice=var_flip_dice, var_dice=float(np.var(d, ddof=1)))
# failure probability by regime
byreg = {}
for k in imgs:
    fe = np.mean([k in s for s, e in zip(fail_sets, early) if e]); fl = np.mean([k in s for s, e in zip(fail_sets, early) if not e])
    byreg[k] = [fe, fl]
res["failures"]["by_regime"] = byreg

# ----------------------------------------------------------------- correlations
CORR = [("dice", "Dice"), ("hd95", "HD95"), ("auc", "AUC"), ("ece_raw", "ECE raw"), ("ece_cal", "ECE cal."),
        ("eaurc", "E-AURC"), ("dice75", "Dice@75%"), ("fnr", "CRC FNR"), ("area_out", "CRC area"), ("lam", "λ"),
        ("segthr", "Bin. thr."), ("T", "Temp."), ("bestval", "Val. Dice"), ("stop", "Stop ep."), ("nfail", "Failures")]
K = len(CORR)
C = np.full((K, K), np.nan); P = np.full((K, K), np.nan)
for i, (a, _) in enumerate(CORR):
    for j, (b, _) in enumerate(CORR):
        x, y = M[a], M[b]; ok = ~np.isnan(x) & ~np.isnan(y)
        C[i, j], P[i, j] = stats.spearmanr(x[ok], y[ok])
res["corr"] = dict(labels=[l for _, l in CORR], rho=C.tolist(), p=P.tolist())
FAMILY = [("bestval", "dice"), ("stop", "dice"), ("dice", "auc"), ("auc", "ece_raw"), ("dice", "eaurc"),
          ("lam", "area_out"), ("lam", "segthr"), ("dice", "fnr")]
fam = []
for a, b in FAMILY:
    x, y = M[a], M[b]; ok = ~np.isnan(x) & ~np.isnan(y)
    rr, pp = stats.spearmanr(x[ok], y[ok]); fam.append([a, b, rr, pp, int(ok.sum())])
pv = np.array([f[3] for f in fam]); order = np.argsort(pv); adj = np.empty(len(pv)); run_max = 0
for rank, i in enumerate(order):
    run_max = max(run_max, (len(pv) - rank) * pv[i]); adj[i] = min(1, run_max)
res["corr_family"] = [dict(a=f[0], b=f[1], rho=f[2], p=f[3], n=f[4], p_holm=a_) for f, a_ in zip(fam, adj)]
# Dice-AUC partial on regime
rx = M["auc"] - np.polyval(np.polyfit(ef, M["auc"], 1), ef); ry = d - np.polyval(np.polyfit(ef, d, 1), ef)
res["partial_dice_auc_given_regime"] = list(map(float, stats.pearsonr(rx, ry)))

# ----------------------------------------------------------------- uncertainty ranking concordance
SC = ["epistemic", "entropy", "band_frac", "tta_disag", "inv_area", "edl_cls"]
E = np.array([[r["eaurc_test"][s + "_seg"]["eaurc"] for s in SC] for r in R])
rk = np.array([stats.rankdata(row) for row in E]); m_, n_ = rk.shape
W = 12 * ((rk.sum(0) - rk.sum(0).mean()) ** 2).sum() / (m_ ** 2 * (n_ ** 3 - n_))
Ev = np.array([[r["val_score_selection"][s]["eaurc_val"] for s in SC] for r in R])
res["ranking"] = dict(W=W, chi2=m_ * (n_ - 1) * W, p=stats.chi2.sf(m_ * (n_ - 1) * W, n_ - 1), mean_rank=dict(zip(SC, rk.mean(0).tolist())),
                      best_test=int((E.argmin(1) == 2).sum()), best_val=int((Ev.argmin(1) == 2).sum()),
                      eaurc_mean=dict(zip(SC, E.mean(0).tolist())), eaurc_sd=dict(zip(SC, E.std(0, ddof=1).tolist())))

# ----------------------------------------------------------------- conformal across alpha
crc = {}
for a in ["0.05", "0.10", "0.15", "0.20", "0.30"]:
    rows_ = [r["crc_alpha_table"][a] for r in R if a in r.get("crc_alpha_table", {})]
    L = np.array([x["lambda"] for x in rows_]); Fv = np.array([x["fnr_test"] for x in rows_]); A = np.array([x["area_out"] for x in rows_])
    Dl = np.array([x["dice_at_lambda"] for x in rows_])
    crc[a] = dict(n=len(L), lam=summ(L), fnr=summ(Fv), area=summ(A), dice_at_lambda=summ(Dl), viol=int((Fv > float(a)).sum()), fnr_max=Fv.max())
res["crc"] = crc
res["crc_cal_risk"] = summ(arr(lambda r: r["crc_cal_risk"]))
G = [(r["crc_groups"][:3], r["crc_groups_marginal_fnr"]) for r in R if len(r.get("crc_groups", [])) >= 3]
grp = []
for g in range(3):
    cf = np.array([x[0][g]["fnr_test_cond"] for x in G]); mf = np.array([x[1][str(g)] for x in G]); lg = np.array([x[0][g]["lambda"] for x in G])
    grp.append(dict(g=g, n=len(cf), lam=summ(lg), cond_fnr=summ(cf), cond_viol=int((cf > 0.1).sum()), marg_fnr=summ(mf), marg_viol=int((mf > 0.1).sum())))
res["crc_groups"] = grp
res["mcd_vs_sigmoid_lambda"] = dict(sig=summ(arr(lambda r: r["crc_sigmoid"]["lambda"])), mcd=summ(arr(lambda r: r["crc_mcd"]["lambda"])),
                                    sig_area=summ(arr(lambda r: r["crc_sigmoid"]["area"])), mcd_area=summ(arr(lambda r: r["crc_mcd"]["area"])))

# ----------------------------------------------------------------- best-of-k
def best_of_k(x, k, larger=True):
    x = np.sort(x if larger else -x); n = len(x)
    w = np.array([comb(i, k - 1) for i in range(n)], float) / comb(n, k)
    v = (w * x).sum()
    return v if larger else -v


def e_k(k):  # expected maximum of k standard normals
    xs = np.linspace(-8, 8, 20001)
    return float(np.trapezoid(xs * k * stats.norm.pdf(xs) * stats.norm.cdf(xs) ** (k - 1), xs))


BK = [("dice", "Dice (%)", True), ("dice_agg", "Aggregate Dice (%)", True), ("hd95", "HD95 (px)", False), ("auc", "AUC", True),
      ("acc", "Accuracy (%)", True), ("ece_raw", "ECE raw", False), ("ece_cal", "ECE after temperature", False),
      ("eaurc", "E-AURC", False), ("dice75", "Selective Dice@75% (%)", True), ("fnr", "CRC FNR", False)]
bk = []
for k_, lab, larger in BK:
    x = M[k_][~np.isnan(M[k_])]
    infl = [abs(best_of_k(x, k, larger) - x.mean()) for k in range(1, 11)]
    bk.append(dict(key=k_, label=lab, mean=x.mean(), sd=x.std(ddof=1), infl=infl, infl_sd=[v / x.std(ddof=1) for v in infl],
                   rel=[v / abs(x.mean()) for v in infl]))
res["best_of_k"] = bk
res["e_k"] = [e_k(k) for k in range(1, 11)]
res["flip_prob_1pt"] = float(stats.norm.cdf(-1.0 / (summ(d)["sd"] * np.sqrt(2))))
res["flip_prob_2pt"] = float(stats.norm.cdf(-2.0 / (summ(d)["sd"] * np.sqrt(2))))

# ----------------------------------------------------------------- out-of-sample runs
def pi(x):
    x = x[~np.isnan(x)]; n = len(x); t = stats.t.ppf(0.975, n - 1); s = x.std(ddof=1)
    return [x.mean() - t * s * np.sqrt(1 + 1 / n), x.mean() + t * s * np.sqrt(1 + 1 / n)]


res["pi"] = {k: pi(M[k]) for k in ["dice", "lam", "fnr", "ece_cal", "auc", "hd95"]}
res["extra"] = [dict(tag=r["tag"], dice=r["dice_img"], lam=r.get("crc_lambda"), fnr=r.get("crc_fnr_test"), ece_cal=r.get("ece_cal"),
                     auc=r.get("auc"), hd95=r.get("hd95_px"), stop=r["stop_epoch"]) for r in EX]
inside = {}
for k, kk in [("dice", "dice"), ("lam", "lam"), ("fnr", "fnr"), ("ece_cal", "ece_cal"), ("auc", "auc"), ("hd95", "hd95")]:
    lo, hi = res["pi"][k]
    inside[k] = int(sum(lo <= e[kk] <= hi for e in res["extra"] if e[kk] is not None))
res["extra_inside_pi"] = inside

# ----------------------------------------------------------------- stress test (preprocessing mismatch)
bb = [(r["dice_img"], r["busbra_noclahe"]) for r in R if r.get("busbra_noclahe")]
xi = np.array([b[0] for b in bb]); xe = np.array([b[1]["dice"] for b in bb])
fz = np.array([b[1].get("fnr0", np.nan) for b in bb]); rh = np.array([b[1].get("rho", np.nan) for b in bb]); em = np.array([b[1]["empty_pct"] for b in bb])
res["stress"] = dict(n=len(bb), internal=summ(xi), external=summ(xe), drop=summ(xi - xe), sd_ratio=xe.std(ddof=1) / xi.std(ddof=1),
                     rank_rho=list(map(float, stats.spearmanr(xi, xe))), fnr0=summ(fz), fnr0_viol=int((fz > 0.1).sum()), rho=summ(rh), empty=summ(em))
# aligned-preprocessing reference: the five audit trainings (runs5.json)
RUNS5 = os.path.join(HERE, "data", "runs5.json")
if os.path.exists(RUNS5):
    r5 = json.load(open(RUNS5, encoding="utf-8"))
    ai = np.array([v["test"] for v in r5.values()]); ae = np.array([v["BUS-BRA_avec_curve"]["100"] for v in r5.values()])
    res["stress"]["aligned"] = dict(n=len(ai), internal=summ(ai), external=summ(ae), sd_ratio=ae.std(ddof=1) / ai.std(ddof=1),
                                    fnr0=[v["BUS-BRA_avec_fnr0"] for v in r5.values()])


def tojson(o):
    if isinstance(o, dict):
        return {k: tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


json.dump(tojson(res), open(os.path.join(HERE, "results", "results.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ================================================================= FIGURES
# ---------- Fig. 1: study design
fig, ax = plt.subplots(figsize=(PAGE, 2.35))
ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")


def box(x, y, w, h, title, lines, fc="#f4f3ef", ec=AXIS, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=7.0, fontweight="bold", color=tc)
    ax.text(x + w / 2, y + h - 5.8, "\n".join(lines), ha="center", va="top", fontsize=6.1, color=INK2, linespacing=1.35)


def arrow(x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=7))


box(0.5, 2, 20, 30, "Fixed experiment", ["BUSI lesion images", "split 444 / 101 / 101", "same code, data, seed 42", "same hyperparameters",
                                          "deterministic flags on", "", "29 retrainings", "+ 6 out-of-sample runs", "(2 seeds, newer stack)"])
arrow(21.3, 23.6, 17)
box(24.1, 2, 24.2, 30, "Selected on validation", ["checkpoints (3 candidates;", "early stopping, patience 30)", "binarization threshold",
                                                   "temperature (evidential)", "decision threshold (guard-rail)", "deferral score (6 candidates)",
                                                   "CRC threshold λ (α = 0.10)", "group-wise λ (area terciles)"])
arrow(49.1, 51.4, 17)
box(51.9, 2, 23.4, 30, "Measured on test", ["overlap: Dice, IoU", "boundary: HD95", "classification: AUC, accuracy",
                                            "calibration: ECE", "uncertainty: ρ, E-AURC", "selective Dice at coverage", "CRC: FNR, region area",
                                            "gross failures (Dice < 20%)"])
# external evaluation is not on the 101 test images: separate item under a rule
ax.plot([53.4, 73.8], [6.9, 6.9], color=AXIS, lw=0.5, ls=(0, (2, 1.5)))
ax.text(51.9 + 23.4 / 2, 6.0, "external (selected runs):\nBUS-BRA, BUS-UCLM", ha="center", va="top", fontsize=6.1,
        color=INK2, style="italic", linespacing=1.2)
arrow(76.1, 78.4, 17)
box(78.9, 2, 20.6, 30, "Analyses", ["run-to-run repeatability", "stopping & checkpoint timing", "failure flips, duplicates",
                                     "coupling of metrics", "CRC operating curves", "ECE estimator noise", "best-of-k inflation",
                                     "ranking concordance", "paired preprocessing test"],
    fc="#eaf1fb", ec="#9ec5f4")
save(fig, "jarra1")

# ---------- Fig. 3: repeatability spectrum on scale-appropriate dispersions
# (a) strictly positive test-set quantities: SD of log values (x100, close to a CV in %), BCa 95% CI over runs
# (b) operating parameters chosen on validation: SD on the logit scale (thresholds in (0,1)) or log scale
M1 = {s["key"]: s for s in json.load(open(os.path.join(HERE, "results", "m1_spectrum.json"), encoding="utf-8"))["spectrum"]}
DT = json.load(open(os.path.join(HERE, "results", "m0_decision_threshold.json"), encoding="utf-8"))
LAB_A = {"dice": "Dice, per image", "dice_agg": "Dice, aggregate", "iou": "IoU, per image", "hd95": "HD95",
         "auc": "Classification AUC", "acc": "Classification accuracy", "f1": "Classification F1",
         "ece_raw": "ECE, before scaling", "ece_cal": "ECE, after temperature", "nll": "NLL, after temperature",
         "brier": "Brier score, after temperature", "eaurc": "Deferral E-AURC", "dice90": "Selective Dice, 90% cov.",
         "dice75": "Selective Dice, 75% cov.", "fnr": "CRC realized FNR", "area_out": "CRC region area"}   # lesion coverage = 100(1-FNR): not a separate quantity
ka = sorted([k for k in LAB_A if k in M1], key=lambda k: M1[k]["sd_log"])
ls = np.log(M["stop"])
ls_sd = ls.std(ddof=1)
ls_ci = [ls_sd * np.sqrt((N - 1) / stats.chi2.ppf(q, N - 1)) for q in (0.975, 0.025)]
PB = [("CRC threshold λ (logit)", M1["lam"]["sd_logit"], M1["lam"]["sd_logit_ci_boot_bca"]),
      ("Binarization threshold (logit)", M1["segthr"]["sd_logit"], M1["segthr"]["sd_logit_ci_boot_bca"]),
      ("Decision threshold, selected (logit)", DT["pre_guard"]["sd_logit"], DT["pre_guard"]["sd_logit_ci_chi2"]),
      ("Temperature (log)", M1["T"]["sd_log"], M1["T"]["sd_log_ci_boot_bca"]),
      ("Stopping epoch (log)", ls_sd, ls_ci)]
PB = sorted(PB, key=lambda t: t[1])
fig, axs = plt.subplots(2, 1, figsize=(COL, 4.55), gridspec_kw=dict(height_ratios=[len(ka), len(PB) + 0.6], hspace=0.42))
ax = axs[0]
y = np.arange(len(ka))
v = np.array([M1[k]["sd_log"] * 100 for k in ka])
lo = np.array([M1[k]["sd_log_ci_boot_bca"][0] * 100 for k in ka]); hi = np.array([M1[k]["sd_log_ci_boot_bca"][1] * 100 for k in ka])
ax.barh(y, v, color=BLUE, height=0.6)
ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.6)
ax.set_xscale("log"); ax.set_xlim(0.5, 100)
ax.set_yticks(y); ax.set_yticklabels([LAB_A[k] for k in ka])
for yi, val, h in zip(y, v, hi):
    ax.text(h * 1.12, yi, f"{val:.1f}", va="center", fontsize=6.0, color=INK2)
ax.set_xlabel("Run-to-run SD of log value × 100 (≈ CV, %), log axis")
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
panel(ax, "(a)")
ax = axs[1]
y = np.arange(len(PB))
v = np.array([t[1] for t in PB]); lo = np.array([t[2][0] for t in PB]); hi = np.array([t[2][1] for t in PB])
ax.barh(y, v, color=ORANGE, height=0.6)
ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.6)
ax.set_yticks(y); ax.set_yticklabels([t[0] for t in PB]); ax.set_xlim(0, 1.15)
for yi, val, h in zip(y, v, hi):
    ax.text(h + 0.02, yi, f"{val:.2f}", va="center", fontsize=6.0, color=INK2)
ax.set_xlabel("Run-to-run SD on the logit or log scale")
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
panel(ax, "(b)")
save(fig, "jarra2")

# ---------- Fig. 4: stopping regime
fig, axs = plt.subplots(1, 3, figsize=(PAGE, 2.45), gridspec_kw=dict(width_ratios=[1.45, 1, 1], wspace=0.34))
ax = axs[0]
for r, e in zip(R, early):
    ep = np.array(r["epoch_log"])
    ax.plot(ep[:, 0], ep[:, 3] * 100, color=ORANGE if e else BLUE, lw=0.55, alpha=0.55)
    ax.plot(ep[-1, 0], ep[-1, 3] * 100, "o", ms=2.6, color=ORANGE if e else BLUE, mec="white", mew=0.4)
for x_, t_ in [(50, "phase 2"), (90, "phase 3")]:
    ax.axvline(x_ + 0.5, color=AXIS, lw=0.7)
    ax.text(x_ + 2, 84.6, t_, fontsize=6.5, color=INK2, va="bottom")
for x_ in (40, 80, 120, 160):
    ax.plot([x_, x_], [64, 64.9], color=MUTED, lw=0.8)
ax.text(161.5, 65.0, "LR\nrestarts", fontsize=6.0, color=MUTED, ha="left", va="bottom", linespacing=1.0)
ax.set_xlim(0, 182); ax.set_ylim(64, 86)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Dice, EMA weights (%)")
ax.plot([], [], color=ORANGE, lw=1.2, label=f"stopped by epoch 98 (n = {early.sum()})")
ax.plot([], [], color=BLUE, lw=1.2, label=f"stopped later (n = {(~early).sum()})")
ax.legend(loc="lower center", bbox_to_anchor=(0.62, 0.02), handlelength=1.4)
panel(ax, "(a)")
ax = axs[1]
ax.scatter(M["stop"][early], d[early], s=16, color=ORANGE, edgecolor="white", linewidth=0.5, zorder=3)
ax.scatter(M["stop"][~early], d[~early], s=16, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
ax.scatter(ex_stop, ex_d, s=18, marker="D", facecolor="white", edgecolor=INK2, linewidth=0.7, zorder=3, label="out-of-sample runs")
for msk, c_, x0, x1 in [(early, ORANGE, 86, 100), (~early, BLUE, 102, 182)]:
    ax.plot([x0, x1], [d[msk].mean()] * 2, color=c_, lw=1.0)
ax.text(101.5, 78.72, f"mean {d[early].mean():.2f}", fontsize=6.5, color=INK2, va="center")
ax.text(131, d[~early].mean() - 0.2, f"mean {d[~early].mean():.2f}", fontsize=6.5, color=INK2)
ax.set_xlabel("Stopping epoch"); ax.set_ylabel("Test Dice, per image (%)")
ax.set_xlim(84, 184)
panel(ax, "(b)")   # no legend: the caption explains the diamonds
# (c) epoch of the EVALUATED segmentation checkpoint (chosen among best_seg / best_cls / best_combined), from module m2
M2 = json.load(open(os.path.join(HERE, "results", "m2_stopping.json"), encoding="utf-8"))
ax = axs[2]
mk = {"best_seg": "o", "best_cls": "s", "best_combined": "^"}
for r_ in M2["per_run"]:
    ax.scatter(r_["seg_ckpt_epoch"], r_["dice"], s=15, marker=mk[r_["seg_ckpt_selected"]],
               color=ORANGE if r_["stop"] <= 98 else BLUE, edgecolor="white", linewidth=0.4, zorder=3)
for nm_, m_ in mk.items():
    ax.scatter([], [], marker=m_, s=15, facecolor="white", edgecolor=INK2, linewidth=0.7, label=nm_.replace("_", " "))
rr = M2["mechanism"].get("spearman_dice_vs_seg_ckpt_epoch") or {}
ax.set_xlabel("Checkpoint epoch"); ax.set_ylabel("Test Dice, per image (%)")
ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)
panel(ax, "(c)")
save(fig, "jarra3")

# ---------- Fig. 5: failure persistence
ordr = np.argsort(M["stop"], kind="stable")
mat = np.array([[1 if k in fail_sets[j] else 0 for j in ordr] for k in imgs])
fig, axs = plt.subplots(1, 2, figsize=(PAGE, 2.05), gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.32))
ax = axs[0]
cm = LinearSegmentedColormap.from_list("f", ["#f0efec", "#256abf"])
ax.imshow(mat, aspect="auto", cmap=cm, vmin=0, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(imgs))); ax.set_yticklabels(imgs)
ax.set_xticks([]); ax.grid(False)
for sp_ in ax.spines.values():
    sp_.set_visible(False)
ne = int(early.sum())
ax.axvline(ne - 0.5, color="white", lw=2.0)
ax.set_xlabel(f"Retrainings ordered by stopping epoch  (left: {ne} stopped by epoch 98; right: {N - ne} later)")
for i, k in enumerate(imgs):
    ax.text(N - 0.1, i, f"  {cnt[k]}/{N}", va="center", fontsize=6.5, color=INK2, clip_on=False)
ax.set_xlim(-0.5, N - 0.5)
ax.tick_params(axis="y", length=0)
panel(ax, "(a)")
ax = axs[1]
kk = np.arange(0, 11)
# Poisson-binomial pmf
pmf = np.zeros(len(p_hat) + 1); pmf[0] = 1
for p_ in p_hat:
    pmf = np.concatenate([pmf[:-1] * (1 - p_), [0]]) + np.concatenate([[0], pmf[:-1] * p_])
obs = np.array([(M["nfail"] == k).sum() for k in kk])
ax.bar(kk[:10] - 0.18, obs[:10], width=0.36, color=BLUE, label="observed runs")
ax.bar(kk[:10] + 0.18, N * pmf[:10], width=0.36, color=AXIS, label="independent-flip model")
ax.set_xlim(2.4, 9.6); ax.set_xticks(range(3, 10))
ax.set_xlabel("Gross failures per run"); ax.set_ylabel("Number of runs")
ax.legend(loc="upper left", handlelength=1.0)
ax.set_ylim(0, 17)
ax.grid(axis="x", visible=False)
panel(ax, "(b)")
save(fig, "jarra4")

# ---------- Fig. 7: correlation matrix
fig, ax = plt.subplots(figsize=(3.5, 3.25))   # single-column figure
div = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a8f", "#c23a3a"])
mask = np.triu(np.ones_like(C, bool), 1)
Cm = np.ma.array(C, mask=mask)
im = ax.imshow(Cm, cmap=div, vmin=-1, vmax=1)
ax.set_xticks(range(K)); ax.set_yticks(range(K))
ax.set_xticklabels([l for _, l in CORR], rotation=60, ha="right", rotation_mode="anchor")
ax.set_yticklabels([l for _, l in CORR])
ax.grid(False)
for sp_ in ax.spines.values():
    sp_.set_visible(False)
ax.tick_params(length=0)
n_corr = 0
for i in range(K):
    for j in range(i):
        if P[i, j] < 0.01:
            corrected = P[i, j] < 0.05 / (K * (K - 1) / 2)
            n_corr += int(corrected)
            ax.text(j, i, f"{C[i, j]:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center", fontsize=6.0,
                    fontweight="bold" if corrected else "normal", color="white" if abs(C[i, j]) > 0.6 and corrected else INK)
            if corrected:
                ax.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=INK, lw=0.9, zorder=4))
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Spearman correlation across runs", fontsize=6.5); cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
print("pairs surviving Bonferroni:", n_corr, "of", K * (K - 1) // 2)
save(fig, "jarra5")

# ---------- Fig. 9: best-of-k
fig, ax = plt.subplots(figsize=(COL, 2.35))
ks = np.arange(1, 11)
ax.plot(ks, res["e_k"], color=INK2, lw=1.0, label="Gaussian expectation e$_k$")
show = [("dice", BLUE, "o"), ("hd95", ORANGE, "s"), ("ece_cal", AQUA, "^")]
for key, c_, mk in show:
    b = next(x for x in bk if x["key"] == key)
    ax.plot(ks, b["infl_sd"], color=c_, lw=1.0, marker=mk, ms=3.2, mec="white", mew=0.4, label=b["label"])
ax.set_xlabel("Retrainings, best one reported (k)"); ax.set_ylabel("Inflation (in run-to-run SDs)")
ax.set_xticks(ks); ax.set_xlim(0.7, 10.3); ax.set_ylim(-0.05, 1.75)
ax.legend(loc="lower right")
save(fig, "jarra7")

# The conformal and external figures are written by analysis/m4_conformal.py and analysis/m7_external_paired.py.
print("done; results written")
