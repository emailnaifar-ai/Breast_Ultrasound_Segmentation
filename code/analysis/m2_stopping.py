"""Module m2: early-stopping regime, record/checkpoint mechanism, learned task weights,
bootstrap intervals for the 8-association family.

Inputs : ../data/runs_extracted.json, ../results/results.json (read only),
         raw notebook text outputs (<notebook>.txt, one per notebook)   [argv[1], default below]
         code of one retraining notebook (train_and_evaluate.py), used only to verify the training rule [argv[2]]
Outputs: ../results/m2_stopping.json
         ../../figures/analysis/records_timeline.pdf/.png, ../../figures/analysis/dice_vs_checkpoint.pdf/.png
Run    : python -I -X utf8 m2_stopping.py [NBTEXT_DIR] [SRC_PY]
Dependencies: numpy, scipy, matplotlib. No number is typed by hand: everything is read from the inputs.
Epochs are 1-based, as printed in the training logs (phase 1 = 1-50, phase 2 = 51-90, phase 3 = 91+).
"""
import json, os, re, sys, itertools, time
from math import comb

import numpy as np
from scipy import stats, optimize
from scipy.special import logsumexp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
FIG = os.path.abspath(os.path.join(CODE, "..", "figures", "analysis"))
os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(CODE, "results", "m2_stopping.json")
SCR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")  # nbtext/ and notebook code copied here
NBTEXT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SCR, "nbtext")
SRC = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CODE, "training", "train_and_evaluate.py")

D = json.load(open(os.path.join(CODE, "data", "runs_extracted.json"), encoding="utf-8"))
RES0 = json.load(open(os.path.join(CODE, "results", "results.json"), encoding="utf-8"))
NB29 = list(D["runs29"].keys())
R = [D["runs29"][k] for k in NB29]
NBX = list(D["extra"].keys())
EX = [D["extra"][k] for k in NBX]
N = len(R)
B_BOOT = 20000
B_PERM = 50000
B_PBLRT = 1000
EARLY_CUT = 98          # paper's cutoff (only used to reproduce / compare)
CKPT_WIN = 68           # = 98 - 30: last epoch at which an early-regime run can have had a SEG/CLS record


def rng_for(k):
    return np.random.default_rng([20261204, k])


# ============================================================ 0. training rule, verified in the source
src = open(SRC, encoding="utf-8").read()


def has(pat):
    return bool(re.search(pat, src, re.M))


rule = {
    "ES_PATIENCE": int(re.search(r"^ES_PATIENCE\s*=\s*(\d+)", src, re.M).group(1)),
    "EPOCHS_cap": int(re.search(r"^EPOCHS\s*=\s*(\d+)", src, re.M).group(1)),
    "PHASE1_END": int(re.search(r"PHASE1_END\s*=\s*(\d+)", src).group(1)),
    "PHASE2_END": int(re.search(r"PHASE2_END\s*=\s*(\d+)", src).group(1)),
    "cosine_T0": int(re.search(r"CosineAnnealingWarmRestarts\(\s*optimizer,\s*T_0=(\d+)", src).group(1)),
    "check_seg_record_is_new_best_val_dice": has(r'if v_dice > best\["dice"\]:'),
    "check_cls_record_only_phase_ge_2": has(r'if v_auc > best\["auc"\] and phase >= 2:'),
    "check_seg_and_cls_set_improved": has(r'saved\.append\("SEG"\); improved = True') and has(r'saved\.append\("CLS"\); improved = True'),
    "check_cmb_does_not_reset_patience": has(r'saved\.append\("CMB"\)\s*$') and not has(r'saved\.append\("CMB"\);\s*improved'),
    "check_counter_held_in_phase1_before_last_epoch": has(r"if phase == 1 and epoch < PHASE1_END - 1:\s*\n\s*es_counter = 0"),
    "check_counter_rule": has(r"es_counter = 0 if improved else es_counter \+ 1"),
    "check_val_on_ema": has(r"quick_validate\(\s*\n?\s*ema\.ema, val_loader, phase\)"),
    "check_val_single_view": has(r"^FAST_VAL_TTA\s*=\s*True") and has(r"n_ops=1 if FAST_VAL_TTA else 4"),
    "check_val_dice_best_threshold_grid": has(r"for t in VAL_THR_GRID:"),
    "check_seg_ckpt_selected_among_candidates_by_val_dice_at_0.5": has(r'SEG_CKPT_KEY = max\(val_scores, key=lambda k: val_scores\[k\]\["dice"\]\)')
    and has(r"seg_counts\(c\[\"prob\"\], c\[\"gt\"\], 0\.50\)"),
    "check_cls_ckpt_selected_by": re.search(r'^CLS_SELECT_METRIC = "(\w+)"', src, re.M).group(1),
    "candidates": re.findall(r'^\s+"(best_seg|best_cls|best_combined|swa)":\s+f"', src, re.M),
    "USE_SWA": re.search(r"^USE_SWA\s*=\s*(\w+)", src, re.M).group(1),
}
rule["implied_stop"] = "stop = min(max(last SEG or CLS record, %d) + %d, %d)" % (rule["PHASE1_END"] - 1, rule["ES_PATIENCE"], rule["EPOCHS_cap"])
rule["note"] = ("Per-epoch records use single-view validation Dice at the best grid threshold (SEG) and validation AUC from "
                "phase 2 (CLS); CMB (0.4 Dice + 0.35 AUC + 0.25 acc) saves a third candidate but does not reset patience. "
                "After training, the segmentation model evaluated on test is the candidate (best_seg / best_cls / best_combined) "
                "with the highest 4-view TTA validation Dice at threshold 0.5; the classification model is the candidate with the "
                "highest validation balanced accuracy. Both choices are printed in each notebook and parsed below.")

# ============================================================ 1. parse the notebook text outputs
LINE = re.compile(r"^\s*(\d+) P(\d)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+thr=([\d.]+)\s+"
                  r"w_seg=([\d.]+) w_bnd=([\d.]+) w_cls=([\d.]+)\s+([\d.]+e-\d\d)\s*(\S*)\s*$", re.M)
LOOSE = re.compile(r"^\s*(\d+) P\d\s.*?w_seg=", re.M)
KEYLET = {"best_seg": "S", "best_cls": "C", "best_combined": "M"}
TYPE_OF = {"best_seg": "SEG", "best_cls": "CLS", "best_combined": "CMB"}


def parse_nb(fn):
    txt = open(os.path.join(NBTEXT, fn + ".txt"), encoding="utf-8").read()
    ep = {}
    for m in LINE.finditer(txt):
        e = int(m.group(1))
        ep[e] = dict(phase=int(m.group(2)), valD=float(m.group(4)), valAUC=float(m.group(5)), w_seg=float(m.group(11)),
                     w_bnd=float(m.group(12)), w_cls=float(m.group(13)), lr=float(m.group(14)), save=m.group(15))
    n_loose = len(LOOSE.findall(txt))
    tab = re.search(r"SELECTION DES CHECKPOINTS.*?\n-{20,}\n(.*?)\n-{20,}", txt, re.S)
    cand = {}
    for line in tab.group(1).splitlines():
        m = re.match(r"\s+(\w+)\s+([\d.]+)%\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)%", line)
        if m:
            cand[m.group(1)] = dict(val_dice_tta_at_0p5=float(m.group(2)), val_auc=float(m.group(3)), val_acc=float(m.group(4)),
                                    val_bal_acc=float(m.group(5)))
    seg_key = re.findall(r"-> segmentation\s+: (\S+)", txt)
    cls_key = re.findall(r"-> classification\s+: (\S+)", txt)
    n_train = len(re.findall(r"Termine \[", txt))
    return dict(ep=ep, n_lines_strict=len(ep), n_lines_loose=n_loose, cand=cand, seg_key=seg_key, cls_key=cls_key, n_train=n_train)


def derive(fn, r):
    P = parse_nb(fn)
    assert P["n_train"] == 1 and len(P["seg_key"]) == 1 and len(P["cls_key"]) == 1, fn
    assert P["n_lines_strict"] == P["n_lines_loose"], fn
    ep, stop = P["ep"], r["stop_epoch"]
    obs = sorted(ep)
    missing = [e for e in range(1, stop + 1) if e not in ep]
    rec = {t: [e for e in obs if t in ep[e]["save"].split("+")] for t in ("SEG", "CLS", "CMB")}
    last = {t: (max(v) if v else None) for t, v in rec.items()}
    # cross-check with runs_extracted.json
    assert last["SEG"] == r["best_seg_epoch"] and last["CLS"] == r["best_cls_epoch"], fn
    last_rec = max(last["SEG"], last["CLS"] or 0)
    pred_stop = min(max(last_rec, rule["PHASE1_END"] - 1) + rule["ES_PATIENCE"], rule["EPOCHS_cap"])
    if not r["early_stopped"]:
        det = "cap_%d" % rule["EPOCHS_cap"]
    elif stop - rule["ES_PATIENCE"] == last["SEG"] == last["CLS"]:
        det = "SEG+CLS"
    elif stop - rule["ES_PATIENCE"] == last["SEG"]:
        det = "SEG"
    elif stop - rule["ES_PATIENCE"] == last["CLS"]:
        det = "CLS"
    elif stop - rule["ES_PATIENCE"] == rule["PHASE1_END"] - 1:
        det = "phase1_hold"
    else:
        det = "inconsistent"
    # a hidden (unprinted) SEG/CLS record can only sit before the last observed record (else the stop would be later);
    # a hidden CMB record can sit anywhere up to the stop
    amb = {}
    for t in ("SEG", "CLS"):
        lo = last[t] or (rule["PHASE1_END"] if t == "CLS" else 0)
        amb[t] = [e for e in missing if lo < e < last_rec and not (t == "CLS" and e <= rule["PHASE1_END"])]
    amb["CMB"] = [e for e in missing if (last["CMB"] or 0) < e <= stop]
    seg_key, cls_key = P["seg_key"][0], P["cls_key"][0]
    seg_ep, cls_ep = last[TYPE_OF[seg_key]], last[TYPE_OF[cls_key]]

    def w_at(e):
        if e in ep:
            return dict(epoch=e, w_seg=ep[e]["w_seg"], w_bnd=ep[e]["w_bnd"], w_cls=ep[e]["w_cls"], ratio_cls_seg=ep[e]["w_cls"] / ep[e]["w_seg"])
        return None

    last_line = max(obs)
    after = lambda t, a: sum(1 for e in rec[t] if e > a)
    resets = {}
    for a in (rule["PHASE1_END"], CKPT_WIN, rule["PHASE2_END"]):
        segonly = sum(1 for e in obs if e > a and "SEG" in ep[e]["save"] and "CLS" not in ep[e]["save"])
        clsonly = sum(1 for e in obs if e > a and "CLS" in ep[e]["save"] and "SEG" not in ep[e]["save"])
        both = sum(1 for e in obs if e > a and "SEG" in ep[e]["save"] and "CLS" in ep[e]["save"])
        resets["after_%d" % a] = dict(seg_only=segonly, cls_only=clsonly, both=both)
    return dict(
        notebook=fn, run_name=r["run_name"], stop=stop, early_stopped=r["early_stopped"], regime_paper=("early" if stop <= EARLY_CUT else "late"),
        last_seg=last["SEG"], last_cls=last["CLS"], last_cmb=last["CMB"], last_record=last_rec, stop_rule_predicted=pred_stop,
        stop_rule_ok=(pred_stop == stop), stop_determined_by=det,
        n_seg_records_after_90=after("SEG", rule["PHASE2_END"]), n_cls_records_after_90=after("CLS", rule["PHASE2_END"]),
        n_seg_records_after_68=after("SEG", CKPT_WIN), n_cls_records_after_68=after("CLS", CKPT_WIN),
        patience_resets=resets,
        seg_records=rec["SEG"], cls_records=rec["CLS"], cmb_records=rec["CMB"],
        seg_ckpt_selected=seg_key, seg_ckpt_epoch=seg_ep, cls_ckpt_selected=cls_key, cls_ckpt_epoch=cls_ep,
        seg_ckpt_is_last_seg_record=(seg_ep == last["SEG"]),
        candidates_val=P["cand"],
        missing_epoch_lines=missing, ambiguous_hidden_records=amb,
        seg_ckpt_epoch_ambiguous=bool(amb[TYPE_OF[seg_key]]), cls_ckpt_epoch_ambiguous=bool(amb[TYPE_OF[cls_key]]),
        w_at_seg_ckpt=w_at(seg_ep), w_at_cls_ckpt=w_at(cls_ep), w_at_last_seg=w_at(last["SEG"]), w_at_last_epoch=w_at(last_line),
        last_logged_epoch=last_line, w_epoch1=w_at(min(obs)),
        dice=r["dice_img"], auc=r.get("auc"), ece_raw=r.get("ece_raw"), ece_cal=r.get("ece_cal"), n_fail20=r.get("n_fail20"),
        _ep=ep,
    )


PR = [derive(fn, r) for fn, r in zip(NB29, R)]
PX = [derive(fn, r) for fn, r in zip(NBX, EX)]
for i, p in enumerate(PR):
    p["id"] = "r%02d" % (i + 1)
for i, p in enumerate(PX):
    p["id"] = "x%d" % (i + 1)
    p["tag"] = EX[i]["tag"]

A = lambda key: np.array([np.nan if p[key] is None else p[key] for p in PR], float)
stop, dice, auc, ece_raw = A("stop"), A("dice"), A("auc"), A("ece_raw")
last_seg, last_cls, last_cmb = A("last_seg"), A("last_cls"), A("last_cmb")
seg_ep, cls_ep = A("seg_ckpt_epoch"), A("cls_ckpt_epoch")
early = stop <= EARLY_CUT
res = {"meta": dict(inputs=["data/runs_extracted.json", "results/results.json", "notebook text outputs (<notebook>.txt)", "train_and_evaluate.py"],
                    n_runs=N, B_boot=B_BOOT, B_perm=B_PERM, B_parametric_lrt=B_PBLRT, seed="numpy default_rng([20261204, k]) per analysis",
                    numpy=np.__version__, scipy=__import__("scipy").__version__, ci="percentile bootstrap over runs"),
       "training_rule": rule}

# ============================================================ helpers
def rank_rows(a):
    return stats.rankdata(a, axis=1)


def pearson_rows(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def pct(v, lev=0.95):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    a = (1 - lev) / 2
    return [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]


def spear(x, y, k, B=B_BOOT, extra_levels=()):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y); x, y = x[ok], y[ok]; n = len(x)
    rho, p = stats.spearmanr(x, y)
    idx = rng_for(k).integers(0, n, (B, n))
    rb = pearson_rows(rank_rows(x[idx]), rank_rows(y[idx]))
    out = dict(rho=float(rho), p=float(p), n=n, ci95=pct(rb), B_valid=int((~np.isnan(rb)).sum()),
               boot_frac_same_sign=float(np.nanmean(np.sign(rb) == np.sign(rho))))
    for lev in extra_levels:
        out["ci_%g" % lev] = pct(rb, lev)
    return out


def partial_spear(x, y, Z):
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x)
    X = np.column_stack([np.ones(n)] + [stats.rankdata(z) for z in Z])
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    den = np.sqrt((ex @ ex) * (ey @ ey))
    return float(ex @ ey / den) if den > 0 else np.nan


def partial_spear_full(x, y, Z, k, B=B_BOOT):
    x = np.asarray(x, float); y = np.asarray(y, float); Z = [np.asarray(z, float) for z in Z]
    ok = ~np.isnan(x) & ~np.isnan(y)
    for z in Z:
        ok &= ~np.isnan(z)
    x, y, Z = x[ok], y[ok], [z[ok] for z in Z]
    n = len(x); r = partial_spear(x, y, Z); df = n - 2 - len(Z)
    t = r * np.sqrt(df / (1 - r ** 2)); p = 2 * stats.t.sf(abs(t), df)
    rng = rng_for(k); rb = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        rb[b] = partial_spear(x[i], y[i], [z[i] for z in Z])
    return dict(r=r, p_t=float(p), df=df, n=n, ci95=pct(rb), B_valid=int((~np.isnan(rb)).sum()))


def ols1(y, x):
    X = np.column_stack([np.ones(len(y)), x]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b; return b, 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))


def summ(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return dict(n=len(v), mean=float(v.mean()) if len(v) else None, sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                min=float(v.min()) if len(v) else None, max=float(v.max()) if len(v) else None)


def mwu_exact(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return None
    r = stats.mannwhitneyu(a, b, alternative="two-sided", method="exact")
    ties = len(np.unique(np.concatenate([a, b]))) < len(a) + len(b)
    return dict(U=float(r.statistic), p_exact=float(r.pvalue), n1=len(a), n2=len(b), ties_present=bool(ties),
                min_attainable_p=float(2 / comb(len(a) + len(b), len(a))))


# ============================================================ 2. regime without a manual cutoff
reg = {}
order = np.argsort(stop, kind="stable")
ss = stop[order]
gaps = np.diff(ss)
gi = int(np.argmax(gaps))
lg = np.diff(np.log(ss))
gl = int(np.argmax(lg))
reg["sorted_stops"] = ss.astype(int).tolist()
reg["largest_gap"] = dict(epochs=float(gaps[gi]), between=[int(ss[gi]), int(ss[gi + 1])], n_below=gi + 1,
                          gap_at_paper_cut=float(ss[(ss <= EARLY_CUT).sum()] - ss[(ss <= EARLY_CUT).sum() - 1]),
                          rank_of_paper_cut_gap=int((gaps > gaps[(ss <= EARLY_CUT).sum() - 1]).sum() + 1),
                          largest_gap_log=dict(value=float(lg[gl]), between=[int(ss[gl]), int(ss[gl + 1])]),
                          top3_gaps=[dict(epochs=float(gaps[j]), between=[int(ss[j]), int(ss[j + 1])]) for j in np.argsort(-gaps, kind="stable")[:3]])
reg["n_capped_at_180"] = int(sum(not p["early_stopped"] for p in PR))

# ---- Gaussian mixture on log(stop), EM in numpy
x = np.log(stop)
LOG2PI = np.log(2 * np.pi)


def ll_k1(x, floor):
    mu = x.mean(); sd = max(x.std(), floor)
    return float((-0.5 * ((x - mu) / sd) ** 2 - np.log(sd) - 0.5 * LOG2PI).sum()), mu, sd


def em2(x, floor, rng, n_rand=40, iters=4000, tol=1e-11):
    n = len(x); xs = np.sort(x)
    inits = []
    for i in range(1, n):  # every split of the sorted sample
        if xs[i] == xs[i - 1]:
            continue
        a, b = xs[:i], xs[i:]
        sa = a.std() if len(a) > 1 else x.std(); sb = b.std() if len(b) > 1 else x.std()
        inits.append(([a.mean(), b.mean()], [max(sa, floor), max(sb, floor)], [i / n, 1 - i / n]))
    for _ in range(n_rand):
        m = rng.choice(x, 2, replace=False)
        s = x.std() * rng.uniform(0.2, 1.0, 2)
        inits.append((m, np.maximum(s, floor), [0.5, 0.5]))
    mu = np.array([v[0] for v in inits], float); sd = np.array([v[1] for v in inits], float); w = np.array([v[2] for v in inits], float)
    X = x[None, :, None]
    prev = np.full(len(mu), -np.inf)
    for it in range(iters):
        lp = np.log(np.maximum(w, 1e-300))[:, None, :] - 0.5 * ((X - mu[:, None, :]) / sd[:, None, :]) ** 2 - np.log(sd)[:, None, :] - 0.5 * LOG2PI
        lli = logsumexp(lp, axis=2)
        ll = lli.sum(1)
        if np.all(np.abs(ll - prev) < tol):
            break
        prev = ll
        resp = np.exp(lp - lli[:, :, None])
        nk = np.maximum(resp.sum(1), 1e-300)
        w = nk / n
        mu = (resp * X).sum(1) / nk
        sd = np.maximum(np.sqrt((resp * (X - mu[:, None, :]) ** 2).sum(1) / nk), floor)
    lp = np.log(np.maximum(w, 1e-300))[:, None, :] - 0.5 * ((X - mu[:, None, :]) / sd[:, None, :]) ** 2 - np.log(sd)[:, None, :] - 0.5 * LOG2PI
    ll = logsumexp(lp, axis=2).sum(1)
    j = int(np.nanargmax(ll))
    o = np.argsort(mu[j])
    # how many initialisations reached the best optimum
    n_best = int((ll > ll[j] - 1e-6).sum())
    return dict(ll=float(ll[j]), mu=mu[j][o], sd=sd[j][o], w=w[j][o], n_init=len(ll), n_init_reaching_best=n_best, iters=it + 1)


def gmm_compare(x, floor, k):
    n = len(x)
    l1, m1, s1 = ll_k1(x, floor)
    f2 = em2(x, floor, rng_for(k))
    bic1 = -2 * l1 + 2 * np.log(n); bic2 = -2 * f2["ll"] + 5 * np.log(n)
    lp = np.log(f2["w"])[None, :] - 0.5 * ((x[:, None] - f2["mu"][None, :]) / f2["sd"][None, :]) ** 2 - np.log(f2["sd"])[None, :]
    post = np.exp(lp - logsumexp(lp, axis=1)[:, None])[:, 0]
    # epoch where the posterior of the low component crosses 0.5 (between the two means)
    g = np.linspace(f2["mu"][0], f2["mu"][1], 20001)
    lpg = np.log(f2["w"])[None, :] - 0.5 * ((g[:, None] - f2["mu"][None, :]) / f2["sd"][None, :]) ** 2 - np.log(f2["sd"])[None, :]
    pg = np.exp(lpg - logsumexp(lpg, axis=1)[:, None])[:, 0]
    cross = float(np.exp(g[np.argmax(pg < 0.5)])) if (pg < 0.5).any() else None
    return dict(sd_floor_log=floor, k1=dict(ll=l1, mu_epoch=float(np.exp(m1)), sd_log=float(s1), bic=float(bic1)),
                k2=dict(ll=f2["ll"], mu_epoch=np.exp(f2["mu"]).tolist(), sd_log=f2["sd"].tolist(), weights=f2["w"].tolist(), bic=float(bic2),
                        n_init=f2["n_init"], n_init_reaching_best=f2["n_init_reaching_best"]),
                delta_bic_k1_minus_k2=float(bic1 - bic2), lr_stat=float(2 * (f2["ll"] - l1)),
                posterior_low_component=post, posterior_cross_epoch=cross,
                n_low_component_post_gt_0p5=int((post > 0.5).sum()),
                n_ambiguous_post_0p1_0p9=int(((post > 0.1) & (post < 0.9)).sum()),
                low_component_equals_paper_early=bool(np.array_equal(post > 0.5, early)))


FLOOR = 0.01   # 1% in log units, about one epoch at epoch 100 (stop epochs are integers)
gm = gmm_compare(x, FLOOR, 11)
gm_sens = {}
for k_, fl in enumerate([0.003, 0.005, 0.02, 0.03]):
    g_ = gmm_compare(x, fl, 12 + k_)
    gm_sens[str(fl)] = dict(delta_bic_k1_minus_k2=g_["delta_bic_k1_minus_k2"], k2_mu_epoch=g_["k2"]["mu_epoch"], k2_sd_log=g_["k2"]["sd_log"],
                            k2_weights=g_["k2"]["weights"], n_low=g_["n_low_component_post_gt_0p5"], cross=g_["posterior_cross_epoch"],
                            low_equals_paper_early=g_["low_component_equals_paper_early"])

# parametric bootstrap of the likelihood-ratio statistic under the 1-component fit (integer stops)
rng = rng_for(20)
lr_null = np.empty(B_PBLRT)
mu1, sd1 = gm["k1"]["mu_epoch"], gm["k1"]["sd_log"]
for b in range(B_PBLRT):
    sb = np.maximum(np.round(np.exp(rng.normal(np.log(mu1), sd1, N))), 1)
    xb = np.log(sb)
    l1b = ll_k1(xb, FLOOR)[0]
    f2b = em2(xb, FLOOR, rng, n_rand=10, iters=600, tol=1e-9)
    lr_null[b] = 2 * (f2b["ll"] - l1b)
gm["parametric_bootstrap_lrt"] = dict(B=B_PBLRT, p=float((1 + (lr_null >= gm["lr_stat"]).sum()) / (B_PBLRT + 1)),
                                      null_lr_q95=float(np.quantile(lr_null, 0.95)), null_simulation="round(exp(N(mu1, sd1))) integer stops, same EM and floor")
gm["posterior_low_component"] = {p["id"]: float(v) for p, v in zip(PR, gm["posterior_low_component"])}


# discretised (interval) likelihood, capped runs right-censored: no degeneracy at tied integer stops
def nll_disc(theta, s, cens, k):
    if k == 1:
        mus, sds, ws = [theta[0]], [np.exp(theta[1])], [1.0]
    else:
        mus = [theta[0], theta[1]]; sds = [np.exp(theta[2]), np.exp(theta[3])]; w0 = 1 / (1 + np.exp(-theta[4])); ws = [w0, 1 - w0]
    pr = np.zeros(len(s))
    for m, sd_, w_ in zip(mus, sds, ws):
        hi = np.where(cens, np.inf, (np.log(s + 0.5) - m) / sd_); lo = (np.log(s - 0.5) - m) / sd_
        pr += w_ * (stats.norm.cdf(hi) - stats.norm.cdf(lo))
    return -np.log(np.maximum(pr, 1e-300)).sum()


cens = np.array([not p["early_stopped"] for p in PR])
best1 = optimize.minimize(nll_disc, [x.mean(), np.log(x.std())], args=(stop, cens, 1), method="Nelder-Mead",
                          options=dict(xatol=1e-9, fatol=1e-10, maxiter=20000))
best2 = None
xs_ = np.sort(x)
for i in range(2, N - 1):
    if xs_[i] == xs_[i - 1]:
        continue
    th0 = [xs_[:i].mean(), xs_[i:].mean(), np.log(max(xs_[:i].std(), 0.01)), np.log(max(xs_[i:].std(), 0.01)), np.log(i / (N - i))]
    o_ = optimize.minimize(nll_disc, th0, args=(stop, cens, 2), method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-10, maxiter=40000))
    if best2 is None or o_.fun < best2.fun:
        best2 = o_
th = best2.x
w0 = 1 / (1 + np.exp(-th[4]))
lo_c = int(np.argmin(th[:2]))
gm["discretised_likelihood_check"] = dict(
    k1_bic=float(2 * best1.fun + 2 * np.log(N)), k2_bic=float(2 * best2.fun + 5 * np.log(N)),
    delta_bic_k1_minus_k2=float(2 * best1.fun + 2 * np.log(N) - (2 * best2.fun + 5 * np.log(N))),
    k2_mu_epoch=np.exp(th[:2]).tolist(), k2_sd_log=np.exp(th[2:4]).tolist(), k2_weights=[float(w0), float(1 - w0)],
    note="interval likelihood P(stop in [s-0.5, s+0.5]) on log scale; runs that hit the 180-epoch cap are right-censored; Nelder-Mead from every split")
reg["gmm_log_stop"] = gm
reg["gmm_floor_sensitivity"] = gm_sens


# ---- change-point cutoff maximising eta^2 of test Dice (>= 4 runs per side, ties kept together)
def cut_positions(s_sorted, nmin=4):
    n = len(s_sorted)
    return np.array([i for i in range(nmin, n - nmin + 1) if s_sorted[i - 1] < s_sorted[i]])


def eta2_rows(Dm, n1s):
    n = Dm.shape[1]
    T = Dm.sum(1, keepdims=True)
    sst = ((Dm - Dm.mean(1, keepdims=True)) ** 2).sum(1, keepdims=True)
    cs = np.cumsum(Dm, 1)
    S1 = cs[:, n1s - 1]; n1 = n1s[None, :].astype(float); n2 = n - n1
    ssb = n1 * n2 / n * (S1 / n1 - (T - S1) / n2) ** 2
    return ssb / sst


ds = dice[order]
pos = cut_positions(ss)
e_obs = eta2_rows(ds[None, :], pos)[0]
jb = int(np.argmax(e_obs))
cp = dict(n_candidate_cutoffs=len(pos), selected_last_early_stop=int(ss[pos[jb] - 1]), selected_first_late_stop=int(ss[pos[jb]]),
          selected_n_early=int(pos[jb]), eta2_max=float(e_obs[jb]),
          eta2_at_paper_cut=float(e_obs[list(ss[pos - 1]).index(EARLY_CUT)]) if EARLY_CUT in ss[pos - 1] else None,
          profile=[dict(last_early_stop=int(ss[p_ - 1]), n_early=int(p_), eta2=float(v)) for p_, v in zip(pos, e_obs)])
a_ = ds[:pos[jb]]; b_ = ds[pos[jb]:]
cp["naive_tests_at_selected_cut"] = dict(welch=list(map(float, stats.ttest_ind(a_, b_, equal_var=False))),
                                          mwu_exact=mwu_exact(a_, b_), mean_early=float(a_.mean()), mean_late=float(b_.mean()))
# max-statistic permutation test (re-select the cutoff in every permutation)
rng = rng_for(30)
Pm = np.empty((B_PERM, N))
for b in range(B_PERM):
    Pm[b] = ds[rng.permutation(N)]
emax = eta2_rows(Pm, pos).max(1)
cp["max_stat_permutation"] = dict(B=B_PERM, p_selection_adjusted=float((1 + (emax >= e_obs[jb] - 1e-12).sum()) / (B_PERM + 1)),
                                  null_eta2max_q50=float(np.median(emax)), null_eta2max_q95=float(np.quantile(emax, 0.95)),
                                  null_eta2max_q99=float(np.quantile(emax, 0.99)))
# bootstrap over runs: re-select the cutoff and eta^2 in each resample
rng = rng_for(31)
sel_cut, sel_eta, eta98, diff98 = [], [], [], []
for b in range(B_BOOT):
    i = rng.integers(0, N, N)
    sb, db = stop[i], dice[i]
    o = np.argsort(sb, kind="stable"); sb, db = sb[o], db[o]
    pb = cut_positions(sb)
    if len(pb) == 0:
        continue
    eb = eta2_rows(db[None, :], pb)[0]
    j = int(np.argmax(eb))
    sel_cut.append(sb[pb[j] - 1]); sel_eta.append(eb[j])
    m = sb <= EARLY_CUT
    if 2 <= m.sum() <= N - 2:
        g = db.mean(); eta98.append((m.sum() * (db[m].mean() - g) ** 2 + (~m).sum() * (db[~m].mean() - g) ** 2) / ((db - g) ** 2).sum())
        diff98.append(db[~m].mean() - db[m].mean())
sel_cut = np.array(sel_cut)
vals, cnts = np.unique(sel_cut, return_counts=True)
cp["bootstrap"] = dict(B_valid=len(sel_cut), selected_cut_freq={str(int(v)): float(c / len(sel_cut)) for v, c in zip(vals, cnts) if c / len(sel_cut) >= 0.005},
                       selected_cut_ci95=pct(sel_cut), frac_selected_cut_in_88_to_104=float(((sel_cut >= 88) & (sel_cut < 104)).mean()),
                       frac_selected_cut_eq_98=float((sel_cut == 98).mean()),
                       eta2_max_ci95=pct(sel_eta), eta2_at_98_ci95=pct(eta98), late_minus_early_dice_at_98_ci95=pct(diff98),
                       note="eta2_max is optimistically biased (max over cutoffs in each resample)")
reg["changepoint"] = cp

# ---- continuous analysis, no cutoff
cont = {"spearman_dice_stop": spear(stop, dice, 40)}
b_, r2_ = ols1(dice, np.log(stop))
rng = rng_for(41); sl = np.empty(B_BOOT); r2b = np.empty(B_BOOT)
for b in range(B_BOOT):
    i = rng.integers(0, N, N)
    bb, rr = ols1(dice[i], np.log(stop[i])); sl[b] = bb[1]; r2b[b] = rr
cont["ols_dice_on_log_stop"] = dict(slope=float(b_[1]), intercept=float(b_[0]), r2=float(r2_), slope_ci95=pct(sl), r2_ci95=pct(r2b),
                                    slope_per_doubling=float(b_[1] * np.log(2)), slope_per_doubling_ci95=[v * np.log(2) for v in pct(sl)])
ts = stats.theilslopes(dice, np.log(stop), alpha=0.95)
cont["theil_sen_dice_on_log_stop"] = dict(slope=float(ts[0]), ci95=[float(ts[2]), float(ts[3])])
cont["within_regime_spearman"] = dict(early=spear(stop[early], dice[early], 42), late=spear(stop[~early], dice[~early], 43))
reg["continuous"] = cont
res["regime_without_cutoff"] = reg

# ============================================================ 3. mechanism decomposition
mech = {}
det = [p["stop_determined_by"] for p in PR]
mech["stop_rule_consistent_all"] = bool(all(p["stop_rule_ok"] for p in PR))
mech["stop_determined_by_counts"] = {k: int(det.count(k)) for k in sorted(set(det))}
mech["stop_determined_by_regime"] = {g: {k: int(sum(1 for p, e in zip(PR, early) if e == (g == "early") and p["stop_determined_by"] == k))
                                         for k in sorted(set(det))} for g in ("early", "late")}
mech["seg_ckpt_selected_counts"] = {k: int(sum(p["seg_ckpt_selected"] == k for p in PR)) for k in ("best_seg", "best_cls", "best_combined")}
mech["cls_ckpt_selected_counts"] = {k: int(sum(p["cls_ckpt_selected"] == k for p in PR)) for k in ("best_seg", "best_cls", "best_combined")}
mech["seg_ckpt_selected_by_regime"] = {g: {k: int(sum(1 for p, e in zip(PR, early) if e == (g == "early") and p["seg_ckpt_selected"] == k))
                                           for k in ("best_seg", "best_cls", "best_combined")} for g in ("early", "late")}
mech["n_seg_ckpt_not_last_seg_record"] = int(sum(not p["seg_ckpt_is_last_seg_record"] for p in PR))
mech["n_runs_with_missing_epoch_lines"] = int(sum(bool(p["missing_epoch_lines"]) for p in PR))
mech["n_seg_ckpt_epoch_ambiguous"] = int(sum(p["seg_ckpt_epoch_ambiguous"] for p in PR))
mech["n_cls_ckpt_epoch_ambiguous"] = int(sum(p["cls_ckpt_epoch_ambiguous"] for p in PR))
for nm, v in [("last_seg_record_epoch", last_seg), ("last_cls_record_epoch", last_cls), ("seg_ckpt_epoch_evaluated", seg_ep), ("cls_ckpt_epoch_evaluated", cls_ep)]:
    mech[nm] = dict(early=summ(v[early]), late=summ(v[~early]))
nsa = A("n_seg_records_after_90"); nca = A("n_cls_records_after_90")
mech["records_after_90"] = dict(seg=dict(early=summ(nsa[early]), late=summ(nsa[~early]), late_runs_with_any=int((nsa[~early] > 0).sum())),
                                cls=dict(early=summ(nca[early]), late=summ(nca[~early]), late_runs_with_any=int((nca[~early] > 0).sum())))
r68 = [p["patience_resets"]["after_68"] for p in PR]
mech["patience_resets_after_68_late_runs_total"] = {k: int(sum(r[k] for r, e in zip(r68, early) if not e)) for k in ("seg_only", "cls_only", "both")}
mech["late_runs_with_seg_record_after_68"] = int(sum(1 for p, e in zip(PR, early) if not e and p["n_seg_records_after_68"] > 0))
mech["late_runs_with_cls_record_after_68"] = int(sum(1 for p, e in zip(PR, early) if not e and p["n_cls_records_after_68"] > 0))
mech["late_runs_seg_ckpt_evaluated_after_98"] = int(((seg_ep > EARLY_CUT) & ~early).sum())
mech["late_runs_seg_ckpt_evaluated_after_68"] = int(((seg_ep > CKPT_WIN) & ~early).sum())
mech["early_runs_seg_ckpt_evaluated_after_68"] = int(((seg_ep > CKPT_WIN) & early).sum())


def groups(ck):
    g = np.where(early, "early", np.where(ck <= CKPT_WIN, "late_ckpt_le68", "late_ckpt_gt68"))
    out = {"members": {k: [p["id"] for p, gg in zip(PR, g) if gg == k] for k in ("early", "late_ckpt_le68", "late_ckpt_gt68")}}
    out["dice"] = {k: summ(dice[g == k]) for k in ("early", "late_ckpt_le68", "late_ckpt_gt68")}
    out["auc"] = {k: summ(auc[g == k]) for k in ("early", "late_ckpt_le68", "late_ckpt_gt68")}
    out["mwu_exact"] = {"early_vs_late_ckpt_le68": mwu_exact(dice[g == "early"], dice[g == "late_ckpt_le68"]),
                        "late_ckpt_le68_vs_late_ckpt_gt68": mwu_exact(dice[g == "late_ckpt_le68"], dice[g == "late_ckpt_gt68"]),
                        "early_vs_late_ckpt_gt68": mwu_exact(dice[g == "early"], dice[g == "late_ckpt_gt68"])}
    return out, g


gA, labA = groups(seg_ep)
gB, labB = groups(last_seg)
mech["groups_by_evaluated_seg_ckpt_epoch"] = gA
mech["groups_by_last_seg_record_epoch"] = gB
mech["groups_note"] = ("'evaluated' = epoch of the checkpoint actually used for test segmentation (parsed '-> segmentation' line); "
                       "'last_seg_record' = epoch of the last SEG record (the 'checkpoint epoch' of the article). "
                       "Early runs: evaluated epoch range %s." % [float(np.nanmin(seg_ep[early])), float(np.nanmax(seg_ep[early]))])
mech["spearman_dice_vs_seg_ckpt_epoch_evaluated"] = spear(seg_ep, dice, 50)
mech["spearman_dice_vs_last_seg_record_epoch"] = spear(last_seg, dice, 51)
mech["spearman_dice_vs_seg_ckpt_epoch_evaluated_late_only"] = spear(seg_ep[~early], dice[~early], 52)
mech["spearman_stop_vs_seg_ckpt_epoch_evaluated"] = spear(stop, seg_ep, 53)
cls_p1 = cls_ep <= rule["PHASE1_END"]
mech["cls_ckpt_in_phase1"] = dict(early=int((cls_p1 & early).sum()), late=int((cls_p1 & ~early).sum()),
                                  note="phase-1 classification loss is a focal loss; the evidential (EDL) loss with a KL ramp starts in phase 2 (compute_losses)")
mech["spearman_auc_vs_cls_ckpt_epoch"] = spear(cls_ep, auc, 60)
mech["spearman_ece_raw_vs_cls_ckpt_epoch"] = spear(cls_ep, ece_raw, 61)
mech["by_cls_ckpt_phase"] = {
    nm: dict(phase1=summ(v[cls_p1]), phase2plus=summ(v[~cls_p1]), mwu_all=mwu_exact(v[cls_p1], v[~cls_p1]),
             within_early=dict(phase1=summ(v[cls_p1 & early]), phase2plus=summ(v[~cls_p1 & early]), mwu=mwu_exact(v[cls_p1 & early], v[~cls_p1 & early])))
    for nm, v in [("auc", auc), ("ece_raw", ece_raw), ("dice", dice)]}
mech["by_cls_ckpt_phase_note"] = "exploratory, defined after inspecting the per-run checkpoint table"
mech["partial_spearman"] = {
    "dice_stop_given_evaluated_seg_ckpt_epoch": partial_spear_full(dice, stop, [seg_ep], 54),
    "dice_evaluated_seg_ckpt_epoch_given_stop": partial_spear_full(dice, seg_ep, [stop], 55),
    "dice_stop_given_last_seg_record_epoch": partial_spear_full(dice, stop, [last_seg], 56),
    "dice_last_seg_record_epoch_given_stop": partial_spear_full(dice, last_seg, [stop], 57),
}
mech["identification_note"] = (
    "Stop epoch and checkpoint epoch are both outcomes of the same training trajectory (records reset patience; the checkpoint is "
    "a record). Neither is assigned, so these analyses describe associations and cannot separate (i) truncation (stopping early "
    "removes training that would have produced a better checkpoint) from (ii) selection/marker (trajectories that keep producing "
    "validation records are better at test for other reasons). A late run whose evaluated weights were saved by epoch 68 had the "
    "same weights at epoch 98 (the later epochs could only change which candidate was selected), so its Dice cannot owe anything "
    "to extra training; comparing such runs with early runs is the only contrast here that speaks to truncation vs marker, and it "
    "rests on very few runs.")
res["mechanism"] = mech

# ============================================================ 4. learned task weights
tw = {}
WN = ["w_seg", "w_bnd", "w_cls", "ratio_cls_seg"]
TP = {"seg_ckpt": "w_at_seg_ckpt", "cls_ckpt": "w_at_cls_ckpt", "last_seg_record": "w_at_last_seg", "last_epoch": "w_at_last_epoch"}
W = {tp: {w: np.array([np.nan if p[key] is None else p[key][w] for p in PR], float) for w in WN} for tp, key in TP.items()}
tw["n_missing"] = {tp: int(np.isnan(W[tp]["w_seg"]).sum()) for tp in TP}
tw["epoch1"] = {w: summ([p["w_epoch1"][w] for p in PR]) for w in WN}
tw["summary"] = {tp: {w: summ(W[tp][w]) for w in WN} for tp in TP}
tw["note_scale"] = ("w_seg is printed as max(exp(-2 log_sigma_seg), 0.25) x a size boost computed from the last validation batch "
                    "(constant, so w_seg at epoch 1 equals the boost); weights are printed with 2 decimals, hence ties.")
OUTC = {"dice": dice, "auc": auc, "ece_raw": ece_raw, "stop": stop}
EPOCH_AT = {"seg_ckpt": seg_ep, "cls_ckpt": cls_ep, "last_seg_record": last_seg, "last_epoch": A("last_logged_epoch")}
kk = 100
corrs = {}
for tp in TP:
    corrs[tp] = {}
    for w in WN:
        corrs[tp][w] = {}
        for oc, v in list(OUTC.items()) + [("epoch_of_timepoint", EPOCH_AT[tp])]:
            corrs[tp][w][oc] = spear(W[tp][w], v, kk); kk += 1
tw["spearman"] = corrs
regf = early.astype(float)
ratio_cls = W["cls_ckpt"]["ratio_cls_seg"]
tw["partial_spearman_dice_auc"] = {
    "none": spear(dice, auc, 200),
    "given_regime": partial_spear_full(dice, auc, [regf], 201),
    "given_seg_and_cls_ckpt_epochs_evaluated": partial_spear_full(dice, auc, [seg_ep, cls_ep], 202),
    "given_last_seg_and_last_cls_record_epochs": partial_spear_full(dice, auc, [last_seg, last_cls], 203),
    "given_ratio_wcls_wseg_at_cls_ckpt": partial_spear_full(dice, auc, [ratio_cls], 204),
    "given_regime_epochs_ratio": partial_spear_full(dice, auc, [regf, seg_ep, cls_ep, ratio_cls], 205),
}
tw["partial_spearman_auc_ece_raw"] = {
    "none": spear(auc, ece_raw, 206),
    "given_regime": partial_spear_full(auc, ece_raw, [regf], 207),
    "given_cls_ckpt_epoch": partial_spear_full(auc, ece_raw, [cls_ep], 208),
    "given_ratio_wcls_wseg_at_cls_ckpt": partial_spear_full(auc, ece_raw, [ratio_cls], 209),
}


# influence
def loo(x, y):
    out = []
    for i in range(len(x)):
        m = np.ones(len(x), bool); m[i] = False
        out.append(stats.spearmanr(x[m], y[m])[0])
    out = np.array(out); return out


def l2o(x, y):
    best = (np.inf, None); worst = (-np.inf, None)
    for i, j in itertools.combinations(range(len(x)), 2):
        m = np.ones(len(x), bool); m[[i, j]] = False
        r_ = stats.spearmanr(x[m], y[m])[0]
        if r_ < best[0]:
            best = (r_, (i, j))
        if r_ > worst[0]:
            worst = (r_, (i, j))
    return best, worst


infl = {}
for nm, (xx, yy) in {"dice_auc": (dice, auc), "auc_ece_raw": (auc, ece_raw), "dice_stop": (dice, stop)}.items():
    lo_ = loo(xx, yy); b2, w2 = l2o(xx, yy)
    infl[nm] = dict(full=float(stats.spearmanr(xx, yy)[0]), loo_min=float(lo_.min()), loo_max=float(lo_.max()),
                    loo_min_drop=PR[int(lo_.argmin())]["id"], loo_max_drop=PR[int(lo_.argmax())]["id"],
                    l2o_min=float(b2[0]), l2o_min_drop=[PR[b2[1][0]]["id"], PR[b2[1][1]]["id"]],
                    l2o_max=float(w2[0]), l2o_max_drop=[PR[w2[1][0]]["id"], PR[w2[1][1]]["id"]])
ts1 = stats.theilslopes(auc, dice, alpha=0.95)
ts2 = stats.theilslopes(ece_raw, auc, alpha=0.95)
infl["theil_sen"] = {"auc_on_dice_per_dice_point": dict(slope=float(ts1[0]), ci95=[float(ts1[2]), float(ts1[3])]),
                     "ece_raw_on_auc": dict(slope=float(ts2[0]), ci95=[float(ts2[2]), float(ts2[3])]),
                     "ece_raw_on_auc_per_0.01_auc": dict(slope=float(ts2[0] * 0.01), ci95=[float(ts2[2] * 0.01), float(ts2[3] * 0.01)])}
tw["influence"] = infl
res["task_weights"] = tw

# ============================================================ 5. the 8-association family: bootstrap CIs
def arr(fn, RR=R):
    out = []
    for r in RR:
        try:
            v = fn(r)
        except (KeyError, TypeError):
            v = None
        out.append(np.nan if v is None else float(v))
    return np.array(out)


M = {"bestval": arr(lambda r: r["best_val_dice"] * 100), "stop": arr(lambda r: r["stop_epoch"]), "dice": arr(lambda r: r["dice_img"]),
     "auc": arr(lambda r: r["auc"]), "ece_raw": arr(lambda r: r["ece_raw"]),
     "eaurc": arr(lambda r: r["eaurc_test"]["band_frac_seg"]["eaurc"]), "lam": arr(lambda r: r["crc_lambda"]),
     "area_out": arr(lambda r: r["area_outer"]), "segthr": arr(lambda r: r["seg_threshold"]), "fnr": arr(lambda r: r["crc_fnr_test"])}
fam = []
for j, f in enumerate(RES0["corr_family"]):
    s_ = spear(M[f["a"]], M[f["b"]], 300 + j, extra_levels=(1 - 0.05 / len(RES0["corr_family"]),))
    fam.append(dict(a=f["a"], b=f["b"], rho=s_["rho"], rho_results_json=f["rho"], matches_results_json=bool(abs(s_["rho"] - f["rho"]) < 1e-12),
                    n=s_["n"], p=s_["p"], p_holm_results_json=f["p_holm"], ci95=s_["ci95"], ci_bonferroni_8=s_["ci_%g" % (1 - 0.05 / 8)],
                    boot_frac_same_sign=s_["boot_frac_same_sign"], B_valid=s_["B_valid"]))
res["corr_family_ci"] = fam

# ============================================================ per-run tables
KEEP = ["id", "notebook", "run_name", "stop", "early_stopped", "regime_paper", "last_seg", "last_cls", "last_cmb", "last_record",
        "stop_rule_ok", "stop_determined_by", "n_seg_records_after_90", "n_cls_records_after_90", "n_seg_records_after_68",
        "n_cls_records_after_68", "patience_resets", "seg_ckpt_selected", "seg_ckpt_epoch", "seg_ckpt_is_last_seg_record",
        "cls_ckpt_selected", "cls_ckpt_epoch", "candidates_val", "missing_epoch_lines", "ambiguous_hidden_records",
        "seg_ckpt_epoch_ambiguous", "cls_ckpt_epoch_ambiguous", "w_at_seg_ckpt", "w_at_cls_ckpt", "w_at_last_seg", "w_at_last_epoch",
        "dice", "auc", "ece_raw", "ece_cal", "n_fail20", "seg_records", "cls_records", "cmb_records"]
res["per_run"] = []
for p, la, lb in zip(PR, labA, labB):
    d_ = {k: p[k] for k in KEEP}
    d_["group_by_evaluated_ckpt"] = str(la); d_["group_by_last_seg_record"] = str(lb)
    d_["gmm_posterior_low_component"] = gm["posterior_low_component"][p["id"]]
    res["per_run"].append(d_)
res["extra_runs"] = [{k: p[k] for k in KEEP + ["tag"] if k in p} for p in PX]
res["extra_runs_summary"] = dict(
    stop_rule_ok=[p["stop_rule_ok"] for p in PX], stop_determined_by=[p["stop_determined_by"] for p in PX],
    seg_ckpt_selected=[p["seg_ckpt_selected"] for p in PX], seg_ckpt_epoch=[p["seg_ckpt_epoch"] for p in PX],
    last_seg=[p["last_seg"] for p in PX], stop=[p["stop"] for p in PX], dice=[p["dice"] for p in PX])

# ============================================================ FIGURES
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


# ---- records timeline
ordr = sorted(range(N), key=lambda i: (PR[i]["stop"], PR[i]["dice"]))
fig, ax = plt.subplots(figsize=(PAGE, 4.3))
for row, i in enumerate(ordr):
    p = PR[i]; y = row
    ax.plot([1, p["stop"]], [y, y], color=GRID, lw=0.6, zorder=1, solid_capstyle="butt")
    if p["early_stopped"]:
        ax.plot([p["stop"] - rule["ES_PATIENCE"], p["stop"]], [y, y], color="#d9d8d0", lw=3.2, zorder=1, solid_capstyle="butt")
    ax.plot(p["seg_records"], [y - 0.2] * len(p["seg_records"]), ls="none", marker="|", ms=3.6, mew=0.7, color=BLUE, zorder=2)
    ax.plot(p["cls_records"], [y + 0.2] * len(p["cls_records"]), ls="none", marker="|", ms=3.6, mew=0.7, color=ORANGE, zorder=2)
    ax.plot([p["cls_ckpt_epoch"]], [y], ls="none", marker="o", ms=3.4, mfc="white", mec=INK2, mew=0.6, zorder=3)
    ax.plot([p["seg_ckpt_epoch"]], [y], ls="none", marker="D", ms=3.3, mfc=AQUA, mec=INK, mew=0.5, zorder=4)
    ax.plot([p["stop"]], [y], ls="none", marker="|", ms=6.5, mew=1.3, color=INK, zorder=4)
    ax.text(187, y, f"{p['dice']:.2f}", va="center", ha="left", fontsize=6.0, color=INK2)
    ax.text(201, y, KEYLET[p["seg_ckpt_selected"]], va="center", ha="center", fontsize=6.0, color=INK2)
ne = int(early.sum())
ax.axhline(ne - 0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
ax.text(112, ne - 2.3, f"stopped by epoch 98 (n = {ne}) above the dashed line,\nlater (n = {N - ne}) below", fontsize=6.0,
        color=INK2, va="center", ha="left", linespacing=1.1)
for xv, t_ in [(50.5, "phase 2"), (90.5, "phase 3")]:
    ax.axvline(xv, color=AXIS, lw=0.7, zorder=0)
    ax.text(xv + 1.2, -1.05, t_, fontsize=6.3, color=INK2, va="bottom", ha="left")
for xv in (40, 80, 120, 160):
    ax.plot([xv], [N - 0.35], marker="^", ms=3, color=MUTED, clip_on=False)
ax.text(187, -1.05, "Dice", fontsize=6.0, color=INK2, ha="left", va="bottom")
ax.text(201, -1.05, "ckpt", fontsize=6.0, color=INK2, ha="center", va="bottom")
ax.set_ylim(N - 0.35, -1.2)
ax.set_xlim(0, 182)
ax.set_yticks(range(N)); ax.set_yticklabels([PR[i]["id"] for i in ordr], fontsize=5.6)
ax.tick_params(axis="y", length=0)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Epoch (triangles: learning-rate restarts)")
ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 140, 160, 180])
hd = [Line2D([], [], ls="none", marker="|", ms=5, mew=0.9, color=BLUE, label="SEG record (new best val. Dice)"),
      Line2D([], [], ls="none", marker="|", ms=5, mew=0.9, color=ORANGE, label="CLS record (new best val. AUC)"),
      Line2D([], [], ls="none", marker="D", ms=3.5, mfc=AQUA, mec=INK, mew=0.5, label="evaluated segmentation checkpoint"),
      Line2D([], [], ls="none", marker="o", ms=3.5, mfc="white", mec=INK2, mew=0.6, label="evaluated classification checkpoint"),
      Line2D([], [], ls="none", marker="|", ms=6.5, mew=1.3, color=INK, label="stop"),
      Line2D([], [], color="#d9d8d0", lw=3.2, label="30-epoch patience window")]
ax.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, -0.115), ncol=3, handletextpad=0.4, columnspacing=1.4)
ax.text(0.5, -0.235, "Right columns: test Dice (%) and the candidate evaluated for segmentation\n"
        "(S = best_seg, last SEG record; C = best_cls, last CLS record; M = best_combined, last CMB save).",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.0, color=INK2)
save(fig, "records_timeline")

# ---- Dice vs checkpoint epoch
fig, axs = plt.subplots(1, 3, figsize=(PAGE, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.36))
MK = {"best_seg": "o", "best_cls": "s", "best_combined": "^"}
for ax, xv, ttl, sp in [(axs[0], last_seg, "Last SEG record", mech["spearman_dice_vs_last_seg_record_epoch"]),
                        (axs[1], seg_ep, "Evaluated seg. checkpoint", mech["spearman_dice_vs_seg_ckpt_epoch_evaluated"])]:
    ax.axvline(CKPT_WIN + 0.5, color=AXIS, lw=0.7, ls=(0, (3, 2)), zorder=0)
    for k_, mk in MK.items():
        for e_, c_ in [(True, ORANGE), (False, BLUE)]:
            m = np.array([p["seg_ckpt_selected"] == k_ for p in PR]) & (early == e_)
            ax.scatter(xv[m], dice[m], s=15, marker=mk, color=c_, edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_xlabel(ttl + " (epoch)")
    ax.set_title(f"ρ = {sp['rho']:.2f} [{sp['ci95'][0]:.2f}, {sp['ci95'][1]:.2f}]", fontsize=6.5, color=INK2, loc="right", pad=3)
    ax.set_xlim(40, 160); ax.set_ylim(77.9, 82.2)
axs[0].set_ylabel("Test Dice, per image (%)")
axs[1].text(CKPT_WIN + 2, 82.05, "epoch 68", fontsize=5.8, color=INK2, va="top")
axs[0].text(CKPT_WIN + 2, 82.05, "epoch 68", fontsize=5.8, color=INK2, va="top")
panel(axs[0], "(a)"); panel(axs[1], "(b)")
hd = [Line2D([], [], ls="none", marker="o", ms=4, color=ORANGE, label="stopped by ep. 98"),
      Line2D([], [], ls="none", marker="o", ms=4, color=BLUE, label="stopped later"),
      Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=INK2, label="best_seg selected"),
      Line2D([], [], ls="none", marker="s", ms=4, mfc="white", mec=INK2, label="best_cls selected"),
      Line2D([], [], ls="none", marker="^", ms=4, mfc="white", mec=INK2, label="best_combined selected")]
fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=5, handletextpad=0.2, columnspacing=1.3)
ax = axs[2]
GN = [("early", "early", ORANGE), ("late_ckpt_le68", "late,\nckpt ≤ 68", BLUE), ("late_ckpt_gt68", "late,\nckpt > 68", BLUE)]
jit = np.linspace(-0.16, 0.16, 7)
for gi_, (k_, lab, c_) in enumerate(GN):
    v = dice[labA == k_]
    xj = gi_ + np.resize(jit, len(v))
    ax.scatter(xj, v, s=12, color=c_, edgecolor="white", linewidth=0.4, zorder=3, alpha=1.0 if k_ != "late_ckpt_le68" else 0.95,
               marker="o")
    if len(v):
        ax.plot([gi_ - 0.28, gi_ + 0.28], [v.mean()] * 2, color=INK, lw=0.9, zorder=4)
    ax.text(gi_, 77.95, f"n = {len(v)}", ha="center", va="bottom", fontsize=6.0, color=INK2)
ax.set_xticks(range(3)); ax.set_xticklabels([g[1] for g in GN], fontsize=6.5)
ax.set_xlim(-0.55, 2.55); ax.set_ylim(77.9, 82.2)
ax.grid(axis="x", visible=False)
panel(ax, "(c)")
save(fig, "dice_vs_checkpoint")
res["figures"] = ["figures/analysis/records_timeline.pdf", "figures/analysis/dice_vs_checkpoint.pdf"]
res["meta"]["runtime_s"] = time.time() - T0


def tojson(o):
    if isinstance(o, dict):
        return {str(k): tojson(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, np.ndarray):
        return [tojson(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if np.isnan(v) else v
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


json.dump(tojson(res), open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("written", OUT, "in %.1f s" % (time.time() - T0))
