"""Additional analyses computed from the logged per-run values.

A. Retraining spread of two other architectures trained twice each (U-Net++ and DeepLabV3+) and single matched trainings.
B. Test quantities by near-duplicate status of the test image (training set actually used, i.e. after the removal of
   training image benign (395), whose only cross-split twin is test image benign (411)).
C. Session throughput as a proxy for heterogeneous hardware.
D. Agreement of the calibration error of the same models on validation and test images.
E. Conformal recalibration on random patient-grouped BUS-BRA draws: 23 runs without CLAHE, six models with CLAHE.
F. Repeated evaluation of stored checkpoints.
G. Validation curves of the later-stopping runs, cut at epoch 98.

Inputs : data/runs_extracted.json, results of the other modules, data/nbtext/*.txt (text of the executed notebooks)
Output : results/additional_analyses.json
"""
import csv, glob, json, os, re, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
NBTEXT = os.environ.get("NBTEXT_DIR", os.path.join(DATA, "nbtext"))
SEED = 20261228
rng = np.random.default_rng(SEED)


def load(name):
    for n in (name,):
        p = os.path.join(RES, n)
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    raise FileNotFoundError(name)


ALL = json.load(open(os.path.join(DATA, "runs_extracted.json"), encoding="utf-8"))
RUNS, EXTRA = ALL["runs29"], ALL["extra"]
NB = list(RUNS)
out = {"meta": dict(seed=SEED, n_runs=len(NB))}


def text(nb):
    return open(os.path.join(NBTEXT, nb + ".txt"), encoding="utf-8").read()


def sd(x):
    return float(np.std(np.asarray(x, float), ddof=1))


def sd_ci(s, df):
    return [float(s * np.sqrt(df / stats.chi2.ppf(q, df))) for q in (0.975, 0.025)]


def spear(x, y, B=10000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = stats.spearmanr(x, y)
    b = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if len(set(i)) > 3:
            b.append(stats.spearmanr(x[i], y[i])[0])
    return dict(n=len(x), rho=float(r[0]), p=float(r[1]), ci95=[float(v) for v in np.nanpercentile(b, [2.5, 97.5])])


def partial_spear(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    Z = np.column_stack([np.ones(len(rz)), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(rx) - 3
    t = r * np.sqrt(df / (1 - r * r))
    return dict(r=r, p=float(2 * stats.t.sf(abs(t), df)))


# ------------------------------------------------------------------ A. other architectures
def baseline_row(nb, arch):
    m = re.search(r"^\s*%s\s+(\d+\.\d+)\s+(0\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\S+)\s*$" % arch,
                  text(nb), re.M)
    k = ["params_M", "thr", "dice", "dice_img_sd", "dice_agg", "iou", "hd95", "empty"]
    return dict(zip(k, map(float, m.groups())), notebook=nb)


PAIRS = {"U-Net++": ("unetpp", ["run-baseline-unetpp__1_.ipynb", "run-baseline-unetpp-2 (1).ipynb"]),
         "DeepLabV3+": ("deeplabv3p", ["run-baseline-deeplabv3p__1_.ipynb", "run-baseline-deeplabv3p-2 (1).ipynb"])}
A = {"repeated_80_epochs": {}, "matched_protocol": {}}
for name, (key, nbs) in PAIRS.items():
    A["repeated_80_epochs"][name] = [baseline_row(n, key) for n in nbs]
A["repeated_80_epochs"]["U-Net"] = [baseline_row("run-baseline-unet__1_.ipynb", "unet")]
for q in ["dice", "dice_agg", "iou", "hd95"]:
    ss = sum((v[0][q] - v[1][q]) ** 2 / 2 for k, v in A["repeated_80_epochs"].items() if len(v) == 2)
    s = float(np.sqrt(ss / 2))
    ref = {"dice": "dice_img", "dice_agg": "dice_agg", "iou": "iou_img", "hd95": "hd95_px"}[q]
    s29 = sd([RUNS[n][ref] for n in NB])
    F = (s / s29) ** 2
    A.setdefault("pooled_sd", {})[q] = dict(sd=s, df=2, ci95=sd_ci(s, 2), sd_29_runs=s29, ratio=s / s29,
                                            F_p=float(2 * min(stats.f.cdf(F, 2, 28), stats.f.sf(F, 2, 28))))
for name, nb in [("U-Net++", "baseline-apparie-1-unetpp.ipynb"), ("U-Net", "baseline-apparie-2-unet.ipynb"),
                 ("DeepLabV3+", "baseline-apparie-3-deeplabv3p.ipynb")]:
    t = text(nb)
    m = re.search(r"4 vues\s+seuil (\S+) \| Dice (\S+) \| agrege (\S+) \| IoU (\S+) \| HD95 (\S+) px \| vides\s+(\S+)", t)
    d = re.search(r"ecart ([+-]\S+) \[IC 95 % ([+-]?\S+) ; ([+-]?\S+)\],\s+Wilcoxon p = (\S+),\s+r = (\S+)", t)
    e = re.search(r"Arret precoce ep (\d+)", t); b = re.search(r"meilleure epoque (\d+)", t)
    A["matched_protocol"][name] = dict(notebook=nb, thr=float(m[1]), dice=float(m[2]), dice_agg=float(m[3]), iou=float(m[4]),
                                       hd95=float(m[5]), empty_pct=float(m[6]), stop=int(e[1]), best_epoch=int(b[1]),
                                       ref_minus_arch=float(d[1]), ci95=[float(d[2]), float(d[3])], wilcoxon_p=float(d[4]),
                                       r=float(d[5]))
dice29 = np.array([RUNS[n]["dice_img"] for n in NB])
A["range_29"] = [float(dice29.min()), float(dice29.max())]
out["other_architectures"] = A

# ------------------------------------------------------------------ B. near-duplicate status
cat = {r["image"]: r["categorie"] for r in csv.DictReader(open(os.path.join(DATA, "test_contamination_tau10.csv"), encoding="utf-8"))}
assert cat["benign (411)"] != "propre"
cat["benign (411)"] = "propre"
CONTRA = {k for k, c in cat.items() if c == "masque_contradictoire"}
CLEAN = {k for k, c in cat.items() if c == "propre"}
TWIN = set(cat) - CLEAN
STR = {"all": set(cat), "clean": CLEAN, "twin": TWIN, "twin_not_contradictory": TWIN - CONTRA, "contradictory": CONTRA}
B_ = {"n": {k: len(v) for k, v in STR.items()}, "categories": {c: sum(v == c for v in cat.values()) for c in set(cat.values())}}
fails = {n: {w["name"] for w in RUNS[n]["worst15"] if w["dice"] < 20} for n in NB}
assert all(len(fails[n]) == RUNS[n]["n_fail20"] for n in NB)
early = np.array([RUNS[n]["stop_epoch"] <= 98 for n in NB])
B_["failures_29"] = {}
for k, S in STR.items():
    c = np.array([len(fails[n] & S) for n in NB])
    ev = set().union(*fails.values()) & S
    B_["failures_29"][k] = dict(mean=float(c.mean()), sd=sd(c), var_over_mean=float(c.var(ddof=1) / c.mean()), min=int(c.min()),
                                max=int(c.max()), ever=len(ev), always=len(set.intersection(*fails.values()) & S),
                                rate_pct=float(100 * c.mean() / len(S)), early=float(c[early].mean()), later=float(c[~early].mean()),
                                mwu_p=float(stats.mannwhitneyu(c[early], c[~early]).pvalue) if len(set(c)) > 1 else None)
ev = set().union(*fails.values())
B_["fisher_twin_vs_clean"] = dict(table=[[len(ev & TWIN), len(TWIN - ev)], [len(ev & CLEAN), len(CLEAN - ev)]],
                                  p=float(stats.fisher_exact([[len(ev & TWIN), len(TWIN - ev)], [len(ev & CLEAN), len(CLEAN - ev)]])[1]))
rest = set(cat) - CONTRA
B_["fisher_contradictory"] = float(stats.fisher_exact([[len(ev & CONTRA), len(CONTRA - ev)], [len(ev & rest), len(rest - ev)]])[1])


def excl(S):
    """Mean Dice of each run without the images in S; bounds when a value was not logged (image not among the 15 worst)."""
    lo, hi, unk = [], [], 0
    for n in NB:
        w = {x["name"]: x["dice"] for x in RUNS[n]["worst15"]}
        floor = max(w.values())
        kn = sum(w[i] for i in S if i in w); u = [i for i in S if i not in w]
        unk += bool(u)
        tot = 101 * RUNS[n]["dice_img"] - kn
        lo.append((tot - 100 * len(u)) / (101 - len(S))); hi.append((tot - floor * len(u)) / (101 - len(S)))
    return np.array(lo), np.array(hi), unk


ls = np.log([RUNS[n]["stop_epoch"] for n in NB])


def r2(y):
    return stats.linregress(ls, y)


CKPT = {r["notebook"]: r["seg_ckpt_epoch"] for r in load("m2_stopping.json")["per_run"]}
ck = np.array([CKPT[n] for n in NB], float)


def bounds(S, n_rand=4000):
    """Range of SD, R2, p and early/later gap over the unknown values (vertices when few, random interior points otherwise)."""
    lo, hi, unk = excl(S)
    idx = np.where(hi - lo > 1e-9)[0]
    cand = []
    if len(idx) <= 12:
        for m in range(2 ** len(idx)):
            y = lo.copy()
            for j, i in enumerate(idx):
                if m >> j & 1: y[i] = hi[i]
            cand.append(y)
    for _ in range(n_rand if len(idx) else 0):
        y = lo.copy(); y[idx] = lo[idx] + rng.random(len(idx)) * (hi - lo)[idx]; cand.append(y)
    st = np.array([[y.mean(), sd(y), r2(y).rvalue ** 2, r2(y).pvalue, y[~early].mean() - y[early].mean(),
                    stats.spearmanr(ck, y)[0], stats.spearmanr(ck, y)[1]] for y in cand])
    return dict(runs_with_unknown=unk, **{k: [float(st[:, j].min()), float(st[:, j].max())]
                                          for j, k in enumerate(["mean", "sd", "r2_log_stop", "p", "gap_later_minus_early", "rho_checkpoint_epoch",
                                                                                 "p_checkpoint_epoch"])})


B_["mean_dice_29_excluding"] = {"none": bounds(set()), "contradictory": bounds(CONTRA), "benign (94)": bounds({"benign (94)"}),
                                "benign (116)": bounds({"benign (116)"}), "malignant (116)": bounds({"malignant (116)"}),
                                "contradictory + benign (61)": bounds(CONTRA | {"benign (61)"})}
D4 = {}
for r in ["run1", "run2", "run5", "run6"]:
    D4[r] = {x["image"]: float(x["dice"]) for x in csv.DictReader(open(os.path.join(DATA, "external", r, "dice_par_image_test.csv"), encoding="utf-8"))}
B_["dice_4_models"] = {}
for k, S in STR.items():
    m = [float(np.mean([D4[r][i] for i in S])) for r in D4]
    B_["dice_4_models"][k] = dict(per_model=m, mean=float(np.mean(m)), sd=sd(m), median_per_model=[float(np.median([D4[r][i] for i in S])) for r in D4])
psd = {i: sd([D4[r][i] for r in D4]) for i in cat}
B_["per_image_sd_4_models"] = {k: dict(mean=float(np.mean([psd[i] for i in S])), median=float(np.median([psd[i] for i in S]))) for k, S in STR.items()}
B_["per_image_sd_4_models"]["mwu_p_clean_vs_twin"] = float(stats.mannwhitneyu([psd[i] for i in CLEAN], [psd[i] for i in TWIN]).pvalue)
B_["dice_mwu_p_clean_vs_twin"] = {r: float(stats.mannwhitneyu([D4[r][i] for i in CLEAN], [D4[r][i] for i in TWIN]).pvalue) for r in D4}
z = np.load(os.path.join(DATA, "test_per_image_run5.npz"), allow_pickle=True)
nm = [str(x).replace(".png", "") for x in z["name"]]
nm = [x.split("/")[-1] for x in nm]
assert set(nm) == set(cat), (sorted(set(nm) - set(cat))[:3], sorted(set(cat) - set(nm))[:3])


def ece10(conf, ok):
    b = np.minimum((np.asarray(conf) * 10).astype(int), 9)   # bins [0,.1),...; conf = max prob
    return float(sum(abs(ok[b == j].mean() - conf[b == j].mean()) * (b == j).mean() for j in range(10) if (b == j).any()))


B_["model5"] = {}
y, pm, pr = z["label"].astype(int), z["prob_mal"].astype(float), z["pred"].astype(int)
dc = z["dice"].astype(float); dc = dc * 100 if dc.max() <= 1.0001 else dc
io = z["iou"].astype(float); io = io * 100 if io.max() <= 1.0001 else io
cf = np.maximum(pm, 1 - pm)
for k, S in STR.items():
    i = np.array([x in S for x in nm])
    if k == "contradictory": continue
    pos, neg = pm[i & (y == 1)], pm[i & (y == 0)]
    auc = float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))
    ok = (((pm > 0.5).astype(int)) == y).astype(float)
    okp = (pr == y).astype(float)
    tp = ((pr == 1) & (y == 1) & i).sum(); fp = ((pr == 1) & (y == 0) & i).sum(); fn = ((pr == 0) & (y == 1) & i).sum()
    hd = z["hd95"][i].astype(float); hd = hd[np.isfinite(hd) & ~z["empty"][i].astype(bool)]
    agg = 100 * 2 * z["tp"][i].sum() / (2 * z["tp"][i].sum() + z["fp"][i].sum() + z["fn"][i].sum())
    B_["model5"][k] = dict(n=int(i.sum()), n_malignant=int((i & (y == 1)).sum()), dice=float(dc[i].mean()), iou=float(io[i].mean()),
                           dice_agg=float(agg), hd95=float(hd.mean()), auc=auc, acc=float(100 * okp[i].mean()),
                           f1=float(200 * tp / (2 * tp + fp + fn)), ece_cal=ece10(cf[i], ok[i]),
                           nll=float(-np.mean(np.log(np.clip(np.where(y[i] == 1, pm[i], 1 - pm[i]), 1e-12, 1)))),
                           brier=float(np.mean((pm[i] - y[i]) ** 2)), failures=int((dc[i] < 20).sum()))
out["near_duplicates"] = B_

# ------------------------------------------------------------------ C. throughput as a hardware proxy
env = {r["notebook"]: r for r in load("environment.json")["runs"]}
thr = np.array([env[n]["outputs"]["S1_profile"]["train"]["s_per_batch"] for n in NB])
stop = np.array([RUNS[n]["stop_epoch"] for n in NB], float)
C = dict(min=float(thr.min()), max=float(thr.max()), mean=float(thr.mean()), cv_pct=float(100 * sd(thr) / thr.mean()))
QTY = {"dice": "dice_img", "ece_raw": "ece_raw", "ece_cal": "ece_cal", "hd95": "hd95_px", "auc": "auc", "lambda": "crc_lambda", "fnr": "crc_fnr_test"}
C["spearman"] = {}
C["partial_given_stop"] = {}
for k, f in QTY.items():
    v = np.array([np.nan if RUNS[n].get(f) is None else RUNS[n][f] for n in NB], float); ok = ~np.isnan(v)
    C["spearman"][k] = spear(thr[ok], v[ok], 5000)
    C["partial_given_stop"][k] = partial_spear(thr[ok], v[ok], stop[ok])
C["spearman"]["stop"] = spear(thr, stop, 5000)
mid = (thr >= 2.335) & (thr <= 2.425)
C["narrow_band_2.34_2.42"] = dict(n=int(mid.sum()), dice_sd=sd(dice29[mid]), dice_range=float(np.ptp(dice29[mid])))
out["throughput"] = C

# ------------------------------------------------------------------ D. calibration error on validation and on test
m2 = {r["notebook"]: r for r in load("m2_stopping.json")["per_run"]}
m5 = {r["notebook"]: r for r in load("m5_calibration.json")["temperature"]["per_run"]}
raw_val, raw_test, cal_val, cal_test = [], [], [], []
for n in NB:
    ep = m2[n]["cls_ckpt_epoch"]
    col = RUNS[n]["epoch_log_cols"].index("valECE")
    row = [e for e in RUNS[n]["epoch_log"] if e[0] == ep]
    raw_val.append(row[0][col] if row else np.nan); raw_test.append(RUNS[n]["ece_raw"])
    cal_val.append(m5[n]["ece_val_at_T_nll"] if m5[n]["T_retained"] == m5[n]["T_nll"] else np.nan); cal_test.append(RUNS[n]["ece_cal"])
raw_val, raw_test, cal_val, cal_test = map(lambda v: np.array(v, float), (raw_val, raw_test, cal_val, cal_test))
D = {}
for k, a, b in [("raw", raw_val, raw_test), ("calibrated", cal_val, cal_test)]:
    ok = ~np.isnan(a) & ~np.isnan(b)
    D[k] = dict(spear(a[ok], b[ok]), pearson=float(np.corrcoef(a[ok], b[ok])[0, 1]), pearson_p=float(stats.pearsonr(a[ok], b[ok])[1]),
                val_mean=float(a[ok].mean()), test_mean=float(b[ok].mean()))
out["ece_validation_vs_test"] = D

# ------------------------------------------------------------------ E. BUS-BRA recalibration, runs evaluated without CLAHE
E = {"runs": {}}
for n in NB:
    t = text(n)
    i = t.find("[BUS-BRA] n=1875")
    if i < 0: continue
    pre = t[max(0, i - 700):i]
    assert "1064 patientes (metadonnees)" in pre, n
    rows = re.findall(r"^\s+(0|10|20|40|80)\s+(0\.\d+)\s+(0\.\d+)\s+(0\.\d+)\s", t[i:i + 1500], re.M)[:5]
    assert [r[0] for r in rows] == ["0", "10", "20", "40", "80"], (n, rows)
    E["runs"][n] = {r[0]: dict(lam=float(r[1]), fnr=float(r[2]), sd=float(r[3])) for r in rows}
E["n_runs"] = len(E["runs"])
E["by_k"] = {}
for k in ["0", "10", "20", "40", "80"]:
    f = np.array([v[k]["fnr"] for v in E["runs"].values()]); l = np.array([v[k]["lam"] for v in E["runs"].values()])
    s = np.array([v[k]["sd"] for v in E["runs"].values()])
    d = dict(lambda_mean=float(l.mean()), lambda_min=float(l.min()), lambda_max=float(l.max()), fnr_mean=float(f.mean()), fnr_sd_between_runs=sd(f),
             fnr_min=float(f.min()), fnr_max=float(f.max()), n_le_alpha=int((f <= 0.10).sum()))
    if k != "0":
        d["fnr_sd_between_draws_rms"] = float(np.sqrt(np.mean(s ** 2) * 20 / 19))
        d["max_t"] = float(np.max((f - 0.10) / (s / np.sqrt(19))))
        # worst case effect of removing the at most one evaluation image that belongs to a calibration patient
        nE = 1875 - int(k)
        d["max_change_strict_patient_disjoint"] = float(max(np.max(f - (nE * f - 1) / (nE - 1)), np.max(nE * f / (nE - 1) - f)))
    E["by_k"][k] = d
f80 = [v["80"]["fnr"] for v in E["runs"].values()]; l80 = [v["80"]["lam"] for v in E["runs"].values()]
E["cv_lambda_k80_pct"] = float(100 * sd(l80) / np.mean(l80))
# models evaluated with CLAHE, BUS-BRA only: result files of models 1, 2, 5, 6; second BUS-BRA block of the logs of models 3 and 4
al = {}
for m, r in [("1", "run1"), ("2", "run2"), ("5", "run5"), ("6", "run6")]:
    rows = json.load(open(os.path.join(DATA, "external", r, "external_seg.json"), encoding="utf-8"))["per_dataset"]["BUS-BRA"]
    al[m] = {str(w["k"]): dict(lam=w.get("lam", w.get("lambda")), fnr=w["fnr"], sd=w["fnr_sd"]) for w in rows}
for m, nb in [("3", "audit-entrainement-run3.ipynb"), ("4", "audit-entrainement-run4.ipynb")]:
    t = text(nb)
    i = t.find("[BUS-BRA] n=1875", t.index("Pretraitement CLAHE des jeux externes"))
    assert "1064 patientes (metadonnees)" in t[i - 700:i]
    rows = re.findall(r"^\s+(0|10|20|40|80)\s+(0\.\d+)\s+(0\.\d+)\s+(0\.\d+)\s", t[i:i + 1500], re.M)[:5]
    assert [r[0] for r in rows] == ["0", "10", "20", "40", "80"]
    al[m] = {r[0]: dict(lam=float(r[1]), fnr=float(r[2]), sd=float(r[3])) for r in rows}
E["with_clahe"] = {m: al[m] for m in sorted(al)}


def summary(ms):
    s = {}
    for k in ["0", "10", "20", "40", "80"]:
        f = [al[m][k]["fnr"] for m in ms]; d = [al[m][k]["sd"] for m in ms]
        s[k] = dict(mean=float(np.mean(f)), sd_models=sd(f), sd_draws=float(np.sqrt(np.mean(np.square(d)) * 20 / 19)), n_le=int(sum(x <= 0.10 for x in f)),
                    max=float(max(f)), max_t=None if k == "0" else float(max((x - 0.1) / (y / np.sqrt(19)) for x, y in zip(f, d))))
    return s


E["with_clahe_summary_6_models"] = summary(sorted(al))
E["with_clahe_summary_models_1_2_5_6"] = summary(["1", "2", "5", "6"])
out["busbra_recalibration"] = E

# ------------------------------------------------------------------ F. repeated evaluation of stored checkpoints
pat = re.compile(r"[-+]?\d+\.\d+")


def test_line(nb, which=0):
    m = re.findall(r"Dice \(moyen par image\)\s*:\s*(\S+)%", text(nb))
    return m


out["repeated_evaluation"] = {g: {n: test_line(n) for n in v} for g, v in {
    "model1": ["run-ablation-session4-4 (1).ipynb", "audit-q1-inference-run1.ipynb", "audit-uclm-fix-run1.ipynb"],
    "model2": ["run-baseline-unetpp-2 (1).ipynb", "run-session-finale__3_.ipynb", "audit-q1-inference-run2.ipynb", "audit-uclm-fix-run2.ipynb",
               "audit-complements.ipynb", "audit-postprocessing.ipynb", "baseline-apparie-1-unetpp.ipynb", "baseline-apparie-2-unet.ipynb",
               "baseline-apparie-3-deeplabv3p.ipynb"],
    "model5": ["audit-entrainement-run5.ipynb", "audit-uclm-fix-run5.ipynb"]}.items()}

# ------------------------------------------------------------------ G. validation Dice of the later runs after epoch 98
G = {}
for n in NB:
    if RUNS[n]["stop_epoch"] <= 98: continue
    j = RUNS[n]["epoch_log_cols"].index("valD")
    v = [(r[0], 100 * r[j]) for r in RUNS[n]["epoch_log"]]
    G[n] = dict(best_until_98=max(x for e, x in v if e <= 98), best=max(x for _, x in v), last_segmentation_record=RUNS[n]["best_seg_epoch"])
gain = np.array([g["best"] - g["best_until_98"] for g in G.values()])
out["validation_after_epoch_98"] = dict(n_runs=len(G), n_last_record_by_98=int(sum(g["last_segmentation_record"] <= 98 for g in G.values())),
                                        mean_gain=float(gain.mean()), min_gain=float(gain.min()), max_gain=float(gain.max()), per_run=G)

json.dump(out, open(os.path.join(RES, "additional_analyses.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
if "-q" not in sys.argv:
    O = dict(out); O["busbra_recalibration"] = {k: v for k, v in E.items() if k != "runs"}
    print(json.dumps(O, indent=1, ensure_ascii=False))
