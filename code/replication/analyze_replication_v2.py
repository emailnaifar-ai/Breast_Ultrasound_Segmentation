"""Compact replication: analysis, version 2 (predictions P1-P6 and further analyses of PROTOCOL.md; additions of ADDENDUM.md).

analyze_replication.py is the version frozen before the runs. Version 2 was written after a second check of the code and before the
results were examined. Corrections: the binarization threshold is selected on post-processed validation masks and the band fraction is
divided by the area before post-processing, as in the code of the article; integer counts in the permutation test. Additions are marked "added".

Usage: python analyze_replication_v2.py --published pawlowska2023_tableB1_pairs.csv --splits <dir> [--runs2 <dir> --maps2 <dir>] [--partial] --runs <dir with *.json> --maps <dir with probmaps_*.npz> --twins test_contamination_tau10.csv --out <results.json>
Definitions follow the training code of the article (ten-bin ECE of the largest class probability, temperature by validation NLL,
binarization threshold by validation Dice, CRC on the grid 0.02 to 0.98, deferral by the band fraction, four test-time views).
"""
import argparse, csv, glob, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy import stats
from scipy.ndimage import binary_closing, distance_transform_edt, label

ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.30]; GRID = np.round(np.arange(0.02, 0.99, 0.02), 2); FINE = np.linspace(0, 1, 2001)[1:-1]
T_GRID = np.concatenate([np.arange(0.05, 2.0, 0.01), np.arange(2.0, 6.0, 0.05)]); SEG_GRID = np.round(np.arange(0.10, 0.91, 0.02), 2); CLS_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
NB = 10000


def softmax(z, T=1.0):
    z = np.asarray(z, float) / T; e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


def ece(p, y):
    c, a = p.max(1), (p.argmax(1) == y).astype(float); b = np.linspace(0, 1, 11); k = np.clip(np.searchsorted(b, c, "left") - 1, 0, 9)
    return float(sum(abs(c[k == j].sum() - a[k == j].sum()) for j in range(10)) / len(y))


def nll(p, y): return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1)).mean())
def dice_img(a, g): return (2 * (a & g).sum((1, 2)) + 1e-6) / (a.sum((1, 2)) + g.sum((1, 2)) + 1e-6)


def post(m):
    m = binary_closing(np.pad(m, 1, mode="edge"), np.ones((3, 3)))[1:-1, 1:-1]; l, n = label(m)
    if n <= 1: return m
    s = np.bincount(l.ravel())[1:]; return np.isin(l, np.where(s >= 0.1 * s.max())[0] + 1)


def hd95(p, g):
    if not p.any(): return np.nan
    return max(np.percentile(distance_transform_edt(~p)[g], 95), np.percentile(distance_transform_edt(~g)[p], 95))


def curves(prob, gt, t):
    """FNR and area of {p > t} per image, for all thresholds t."""
    n = len(prob); F, A = np.empty((len(t), n)), np.empty((len(t), n))
    for i in range(n):
        q = np.sort(prob[i].ravel()); s = np.sort(prob[i][gt[i]]); F[:, i] = np.searchsorted(s, t, "right") / len(s); A[:, i] = 1 - np.searchsorted(q, t, "right") / len(q)
    return F, A


def crc(F, alpha, grid=GRID):
    n = F.shape[1]; ok = np.where((n * F.mean(1) + 1) / (n + 1) <= alpha)[0]
    return (int(ok[-1]), True) if len(ok) else (0, False)


def eaurc(r, u):
    f = lambda o: (np.cumsum(r[o]) / np.arange(1, len(r) + 1)).mean(); return float(f(np.argsort(u, kind="stable")) - f(np.argsort(r)))


def analyse_run(js, maps):
    J = json.load(open(js)); z = np.load(os.path.join(maps, f"probmaps_{J['job']['tag']}.npz")); H, W = z["map_shape"]
    un = lambda a: np.unpackbits(a, axis=-1)[..., :W].astype(bool); pv, pt = z["prob_val"].astype(np.float32), z["prob_test"].astype(np.float32); gv, gt = un(z["gt_val"]), un(z["gt_test"])
    yv, yt = np.array(J["label_val"]), np.array(J["label_test"]); lv, lt = np.array(J["logit_val"]), np.array(J["logit_test"])
    thr = float(SEG_GRID[int(np.argmax([dice_img(np.array([post(m) for m in pv > t]), gv).mean() for t in SEG_GRID]))])
    M = np.array([post(m) for m in pt > thr]); d = dice_img(M, gt); inter = (M & gt).sum((1, 2)); iou = inter / np.maximum((M | gt).sum((1, 2)), 1)
    T = float(T_GRID[int(np.argmin([nll(softmax(lv, t), yv) for t in T_GRID]))]); raw, cal, cv = softmax(lt), softmax(lt, T), softmax(lv, T)[:, 1]
    bal = [0.5 * ((cv[yv == 1] >= t).mean() + (cv[yv == 0] < t).mean()) for t in CLS_GRID]; ts = float(CLS_GRID[int(np.argmax(bal))]); tr = 0.5 if abs(ts - 0.5) > 0.15 else ts
    pr = cal[:, 1] >= tr; tp = (pr & (yt == 1)).sum(); r = stats.rankdata(raw[:, 1]); n1, n0 = (yt == 1).sum(), (yt == 0).sum()
    A0 = (pt > thr).sum((1, 2)); band = ((pt > 0.3) & (pt < 0.7)).sum((1, 2)) / (A0 + 1.0); e = A0 == 0; band[e] = 1.0 if e.all() else 1.05 * band[~e].max()
    o = np.argsort(band, kind="stable"); cov = lambda c: float(d[o[:int(np.ceil(c * len(d)))]].mean() * 100)
    Fv, _ = curves(pv, gv, GRID); Ft, At = curves(pt, gt, GRID); ff, fa = curves(pt, gt, FINE); hd = np.array([hd95(a, b) for a, b in zip(M, gt)])
    q = dict(dice=d.mean() * 100, dice_agg=200 * inter.sum() / (M.sum() + gt.sum()), iou=iou.mean() * 100, hd95=float(np.nanmean(hd)), auc=float((r[yt == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), acc=float((pr == (yt == 1)).mean() * 100),
             f1=float(200 * tp / (pr.sum() + n1)), ece_raw=ece(raw, yt), ece_cal=ece(cal, yt), nll=nll(cal, yt), brier=float(((cal[:, 1] - yt) ** 2).mean()), rho_band=float(stats.spearmanr(band, d)[0]), eaurc=eaurc(1 - d, band),
             dice90=cov(0.9), dice75=cov(0.75), n_fail=int((d < 0.2).sum()), seg_threshold=thr, temperature=T, cls_threshold_selected=ts, cls_threshold=tr, ckpt_epoch=J["ckpt_epoch"], ece_raw_val=ece(softmax(lv), yv), val_dice=J["val_dice"] * 100, n_empty=int(e.sum()), conf_gap=float(raw.max(1).mean() - (raw.argmax(1) == yt).mean()), dice_val=float(dice_img(np.array([post(m) for m in pv > thr]), gv).mean() * 100))
    for a in ALPHAS:
        k, ok = crc(Fv, a); s = "" if a == 0.10 else f"_{int(a * 100):02d}"; q.update({f"crc_lambda{s}": float(GRID[k]), f"crc_fnr{s}": float(Ft[k].mean()), f"crc_area{s}": float(At[k].mean() * 100), f"crc_feasible{s}": ok})
    return dict(tag=J["job"]["tag"], job=J["job"], q=q, d=d, raw=raw, cal=cal, y=yt, names=J["name_test"], Ft=Ft, At=At, Fv=Fv, ffnr=ff.mean(1), farea=fa.mean(1) * 100, M=M, gt=gt, hd=hd, pr=pr, band=band, epochs=J["epochs"], seconds=J["seconds"], env=J["environment"], params=J["params"], pt=pt)


def sd_ci(x):
    x = np.asarray(x, float); n = len(x); s = x.std(ddof=1); q = stats.chi2.ppf([0.975, 0.025], n - 1); return [float(s), float(s * np.sqrt((n - 1) / q[0])), float(s * np.sqrt((n - 1) / q[1]))]


SCALE = {**{k: "log" for k in "dice dice_agg iou hd95 ece_raw ece_cal nll brier eaurc dice90 dice75 crc_fnr crc_area temperature ckpt_epoch".split()}, **{k: "logit" for k in "auc acc f1 crc_lambda seg_threshold cls_threshold_selected cls_threshold".split()}, "rho_band": "z", "n_fail": "count"}


def scaled(k, x):
    x = np.asarray(x, float); s = SCALE[k]
    if s == "log": return np.log(x)
    if s == "logit": p = np.clip(x / (100 if k in ("acc", "f1") else 1), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
    return np.arctanh(x) if s == "z" else x


def pitman_morgan(x, y):
    """95% interval of SD(x)/SD(y) for paired values (added; assumes joint normality)."""
    n = len(x); w = x.var(ddof=1) / y.var(ddof=1); c = np.corrcoef(x, y)[0, 1]; K = 1 + 2 * (1 - c * c) * stats.t.ppf(0.975, n - 2) ** 2 / (n - 2); s = np.sqrt(K * K - 1)
    return [float(np.sqrt(w * (K - s))), float(np.sqrt(w * (K + s)))]


def pct(v): return [float(a) for a in np.nanpercentile(v, [2.5, 97.5])]
def boot(R, f, rng, n=NB): return np.array([f(i) for i in rng.integers(0, R, (n, R))])


def rank_boot(x, y, rng):
    x, y = np.asarray(x, float), np.asarray(y, float); r, p = stats.spearmanr(x, y)
    def one(i): return stats.spearmanr(x[i], y[i])[0] if len(set(x[i])) > 1 and len(set(y[i])) > 1 else np.nan
    with np.errstate(all="ignore"): b = boot(len(x), one, rng, 2000)
    return dict(rho=float(r), p=float(p), ci=pct(b))


def p3_ratio(ffnr, farea, idx, lev=np.arange(0.075, 0.156, 0.01)):
    """RMS over matched FNR levels of SD(FNR at fixed area) / RMS of SD(FNR at fixed threshold)."""
    F, A = ffnr[idx], farea[idx]; m = F.mean(0); g = np.linspace(max(a.min() for a in A) + 1e-6, min(a.max() for a in A) - 1e-6, 600); Fa = np.array([np.interp(g, a[::-1], f[::-1]) for a, f in zip(A, F)]); ma = Fa.mean(0)
    s1 = [F[:, np.argmin(abs(m - l))].std(ddof=1) for l in lev]; s2 = [Fa[:, np.argmin(abs(ma - l))].std(ddof=1) for l in lev]
    return float(np.sqrt(np.mean(np.square(s2)) / np.mean(np.square(s1))))


def p5_added(X, rng, B=20000):
    """Added: variance of the number of failures relative to independent failures with equal probability (binomial), and bootstrap intervals over runs."""
    n, N = X.shape; K = X.sum(1); p = K.sum() / (n * N); f = lambda k: k.var(ddof=1) / max(k.mean() * (1 - k.mean() / N), 1e-9); sim = rng.binomial(N, p, (B, n)); s = np.array([f(k) for k in sim])
    J = np.array([[(X[a] & X[b]).sum() / max(1, (X[a] | X[b]).sum()) for b in range(n)] for a in range(n)]); jb, vb = [], []
    for i in rng.integers(0, n, (2000, n)):
        m = i[:, None] != i[None]; jb.append(J[np.ix_(i, i)][m].mean() if m.any() else np.nan); vb.append(f(K[i]))
    return dict(var_ratio=float(f(K)), var_ratio_null=pct(s), var_ratio_p=float((1 + (s <= f(K) + 1e-12).sum()) / (B + 1)), var_ratio_ci=pct(vb), jaccard_ci=pct(jb))


def subset(R, idx):
    """Added: test quantities on a subset of the test images, mean and SD between runs (selected parameters unchanged)."""
    V = []
    for r in R:
        y, d, M, g = r["y"][idx], r["d"][idx], r["M"][idx], r["gt"][idx]; inter = (M & g).sum((1, 2)); k = int(np.argmin(abs(GRID - r["q"]["crc_lambda"]))); a = stats.rankdata(r["raw"][idx][:, 1]); n1, n0 = (y == 1).sum(), (y == 0).sum(); pr = r["pr"][idx]
        o = np.argsort(r["band"][idx], kind="stable"); c = lambda q: float(d[o[:int(np.ceil(q * len(d)))]].mean() * 100)
        V.append(dict(dice=d.mean() * 100, dice_agg=200 * inter.sum() / (M.sum() + g.sum()), iou=(inter / np.maximum((M | g).sum((1, 2)), 1)).mean() * 100, hd95=float(np.nanmean(r["hd"][idx])), auc=float((a[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan,
                      acc=float((pr == (y == 1)).mean() * 100), f1=float(200 * (pr & (y == 1)).sum() / max(1, pr.sum() + n1)), ece_raw=ece(r["raw"][idx], y), ece_cal=ece(r["cal"][idx], y), nll=nll(r["cal"][idx], y), brier=float(((r["cal"][idx][:, 1] - y) ** 2).mean()), rho_band=float(stats.spearmanr(r["band"][idx], d)[0]),
                      eaurc=eaurc(1 - d, r["band"][idx]), dice90=c(0.9), dice75=c(0.75), crc_fnr=float(r["Ft"][k][idx].mean()), crc_area=float(r["At"][k][idx].mean() * 100), n_fail=int((d < 0.2).sum())))
    return dict(n=int(len(idx)), n_malignant=int((R[0]["y"][idx] == 1).sum()), **{k: [float(np.mean([v[k] for v in V])), float(np.std([v[k] for v in V], ddof=1))] for k in V[0]})


def block(R, twins, rng, extra=()):
    keys = list(SCALE); Q = {k: [r["q"][k] for r in R] for k in [*R[0]["q"]]}; n = len(R); out = dict(n=n, tags=[r["tag"] for r in R], values=Q, minutes=float(np.mean([r["seconds"] for r in R]) / 60), params=R[0]["params"])
    out["summary"] = {k: dict(mean=float(np.mean(Q[k])), sd=sd_ci(Q[k]), min=float(np.min(Q[k])), max=float(np.max(Q[k])), scale=SCALE[k], disp=(sd_ci(scaled(k, Q[k])) if SCALE[k] != "count" else [float(np.var(Q[k], ddof=1) / max(np.mean(Q[k]), 1e-9))])) for k in keys}
    L = {k: np.log(np.maximum(Q[k], 1e-9)) for k in ("ece_raw", "hd95", "dice", "crc_lambda", "crc_area", "crc_fnr")}; ratio = lambda a, b: (float(L[a].std(ddof=1) / L[b].std(ddof=1)), pct(boot(n, lambda i: L[a][i].std(ddof=1) / max(L[b][i].std(ddof=1), 1e-9), rng)))
    P = {"P1_ece_over_hd95": ratio("ece_raw", "hd95"), "P1_hd95_over_dice": ratio("hd95", "dice"), "P2_lambda_over_area": ratio("crc_lambda", "crc_area"), "P2_lambda_over_fnr": ratio("crc_lambda", "crc_fnr")}
    out["pitman_morgan"] = {"P1_ece_over_hd95": pitman_morgan(L["ece_raw"], L["hd95"]), "P1_hd95_over_dice": pitman_morgan(L["hd95"], L["dice"]), "P2_lambda_over_area": pitman_morgan(L["crc_lambda"], L["crc_area"])}
    ff, fa = np.array([r["ffnr"] for r in R]), np.array([r["farea"] for r in R]); P["P3_ratio"] = (p3_ratio(ff, fa, np.arange(n)), pct(boot(n, lambda i: p3_ratio(ff, fa, i), rng, 1000)))
    P["P4_dice_ckpt"] = rank_boot(Q["dice"], Q["ckpt_epoch"], rng); P["P6_ece_val_test"] = rank_boot(Q["ece_raw"], Q["ece_raw_val"], rng); out["added_auc_ece_raw"] = rank_boot(Q["auc"], Q["ece_raw"], rng); out["added_dice_auc"] = rank_boot(Q["dice"], Q["auc"], rng)
    D = np.array([r["d"] for r in R]); X = D < 0.2; f = X.mean(0); cnt = X.sum(1); obs = int((X.sum(0) ** 2).sum()); perm = []
    for _ in range(5000): perm.append(int((np.array([rng.permutation(x) for x in X]).sum(0) ** 2).sum()))
    ov = [len(set(np.where(X[a])[0]) & set(np.where(X[b])[0])) / max(1, (X[a] | X[b]).sum()) for a in range(n) for b in range(a)]
    P["P5"] = dict(per_run=cnt.tolist(), images_ever=int((f > 0).sum()), images_all_runs=int((f == 1).sum()), images_half=int((f >= 0.5).sum()), share_from_half=float(X[:, f >= 0.5].sum() / max(1, X.sum())), var_over_mean=float(cnt.var(ddof=1) / max(cnt.mean(), 1e-9)), jaccard=float(np.mean(ov)), **p5_added(X, rng), p_overlap=float((1 + sum(p >= obs for p in perm)) / 5001),
                   failing={R[0]["names"][i]: float(f[i]) for i in np.argsort(-f) if f[i] > 0})
    out["predictions"] = P
    if twins is not None:
        t = np.array([twins.get(m, 0) for m in R[0]["names"]]); a, b = D[:, t > 0].mean(1) * 100, D[:, t == 0].mean(1) * 100
        out["twins"] = dict(n_twin=int((t > 0).sum()), twin=[float(a.mean()), float(a.std(ddof=1))], none=[float(b.mean()), float(b.std(ddof=1))], fail_twin=float(X[:, t > 0].sum(1).mean()), fail_none=float(X[:, t == 0].sum(1).mean()))
        out["added_twin_table"] = dict(twin=subset(R, np.where(t > 0)[0]), none=subset(R, np.where(t == 0)[0])); u = (t > 0) | np.isin(R[0]["names"], list(extra))
        out["added_twin_table_published"] = dict(twin=subset(R, np.where(u)[0]), none=subset(R, np.where(~u)[0]))
    out["crc"] = {str(a): {k: [float(np.mean(v)), float((np.log(v / (1 - v)) if k == "lambda" else np.log(v)).std(ddof=1)), float(v.min()), float(v.max())] for k, v in (("lambda", np.array(Q["crc_lambda" + s])), ("fnr", np.array(Q["crc_fnr" + s])), ("area", np.array(Q["crc_area" + s])))} | dict(exceed=int((np.array(Q["crc_fnr" + s]) > a).sum()), infeasible=int(sum(not v for v in Q["crc_feasible" + s])), top_of_grid=int((np.array(Q["crc_lambda" + s]) >= GRID[-1]).sum()))
                  for a in ALPHAS for s in ["" if a == 0.10 else f"_{int(a * 100):02d}"]}
    out["n_empty"] = Q["n_empty"]; out["conf_gap"] = [float(np.mean(Q["conf_gap"])), float(np.min(Q["conf_gap"])), float(np.max(Q["conf_gap"])), int(sum(v < 0 for v in Q["conf_gap"]))]; out["distinct_ckpt_epochs"] = len(set(Q["ckpt_epoch"]))
    out["test_only"] = test_only(R, rng); out["stopping"] = stopping(R); out["ece_pairs"] = ece_pairs(R, rng); return out


def test_only(R, rng, P=1000, alpha=0.10):
    """CRC calibrated on a random half of the test images (never used for training or selection) and evaluated on the other half; same partitions for all runs."""
    N = len(R[0]["d"]); nc = N // 2; lam, fnr, area = (np.empty((len(R), P)) for _ in range(3)); bad = 0
    for p in range(P):
        o = rng.permutation(N); c, e = o[:nc], o[nc:]
        for j, r in enumerate(R):
            k, ok = crc(r["Ft"][:, c], alpha); bad += not ok; lam[j, p] = GRID[k]; fnr[j, p] = r["Ft"][k, e].mean(); area[j, p] = r["At"][k, e].mean() * 100
    m = fnr.mean(1); lm = lam.mean(1); s2p = fnr.var(1, ddof=1).mean()
    comp = {}
    for nm, V in (("fnr", fnr), ("lambda", lam), ("area", area)):   # added: crossed random effects, method of moments
        a, b = V.shape; g = V.mean(); rm, cm = V.mean(1), V.mean(0); ms = ((V - rm[:, None] - cm[None] + g) ** 2).sum() / ((a - 1) * (b - 1)); mr, mc = b * rm.var(ddof=1), a * cm.var(ddof=1)
        comp[nm] = dict(sd_model=float(np.sqrt(max(0, (mr - ms) / b))), sd_partition=float(np.sqrt(max(0, (mc - ms) / a))), sd_residual=float(np.sqrt(ms)))
    return dict(infeasible_share=float(bad / (P * len(R))), components=comp, n_cal=nc, n_eval=N - nc, partitions=P, mean_fnr=float(fnr.mean()), run_means=[float(m.min()), float(m.max())], sd_between_runs=float(m.std(ddof=1)), sd_between_partitions=float(np.sqrt(s2p)), share_partitions_above=float((fnr > alpha).mean()),
                lambda_run_means=[float(lm.min()), float(lm.max())], area_run_means=[float(area.mean(1).min()), float(area.mean(1).max())], area_logsd=float(np.log(area.mean(1)).std(ddof=1)), lambda_logitsd=float(np.log(lm / (1 - lm)).std(ddof=1)))


def stopping(R):
    out = {}
    for rule in (3, 5, None):
        T, S, C = [], [], []
        for r in R:
            v = [e["val_dice"] for e in r["epochs"]]; best, at = -1, 0; stop = len(v)
            for i, x in enumerate(v):
                if x > best: best, at = x, i
                elif rule and i - at >= rule: stop = i + 1; break
            T.append(r["epochs"][at]["test_dice"] * 100); S.append(stop); C.append(at + 1)
        out[str(rule or "full")] = dict(test=T, stop=S, ckpt=C)
    F = np.array(out["full"]["test"])
    for k in ("3", "5"):
        d = F - np.array(out[k]["test"]); n = len(d); h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        out[k].update(gain=[float(d.mean()), float(d.mean() - h), float(d.mean() + h)], p=float(stats.ttest_1samp(d, 0).pvalue) if d.std() > 0 else 1.0, stopped_early=int(sum(s < len(R[0]["epochs"]) for s in out[k]["stop"])), rho_test_stop=float(stats.spearmanr(out[k]["test"], out[k]["stop"])[0]) if len(set(out[k]["stop"])) > 1 else None, sd=float(np.std(out[k]["test"], ddof=1)))
    out["full"]["sd"] = float(F.std(ddof=1)); return out


def ece_pairs(R, rng, B=2000):
    N = len(R[0]["y"]); I = rng.integers(0, N, (B, N)); y = R[0]["y"]; out = {}
    for k in ("raw", "cal"):
        E = np.array([[ece(r[k][i], y[i]) for i in I] for r in R]); obs = np.array([ece(r[k], y) for r in R]); sig = tot = 0
        for a in range(len(R)):
            for b in range(a):
                lo, hi = np.percentile(E[a] - E[b], [2.5, 97.5]); sig += lo > 0 or hi < 0; tot += 1
        out[k] = dict(between_run_sd=float(obs.std(ddof=1)), bootstrap_sd=float(np.sqrt(E.var(1, ddof=1).mean())), pairs=tot, pairs_excluding_zero=int(sig))
    return out


def splits(C):
    """One-way random-effects variance components (split, seed) for block C."""
    out = {}
    for k in ("dice", "hd95", "ece_raw", "crc_lambda", "crc_fnr", "crc_area", "n_fail", "auc"):
        G = [np.array([(scaled(k, [r["q"][k]])[0] if k != "dice" else r["q"][k]) for r in g]) for g in C]; n = len(G[0]); msw = np.mean([g.var(ddof=1) for g in G]); msb = n * np.var([g.mean() for g in G], ddof=1); s2 = (msb - msw) / n; a, b = len(G) - 1, len(G) * (n - 1); F = msb / msw
        lo, hi = (F / stats.f.ppf(0.975, a, b) - 1) / n, (F / stats.f.ppf(0.025, a, b) - 1) / n
        out[k] = dict(split_means=[float(np.mean([r["q"][k] for r in g])) for g in C], split_sds=[float(np.std([r["q"][k] for r in g], ddof=1)) for g in C], sd_seed=float(np.sqrt(msw)), sd_split=float(np.sqrt(max(s2, 0))), ratio=float(np.sqrt(max(s2, 0) / msw)), ratio_ci=[float(np.sqrt(max(v, 0))) for v in (lo, hi)], p=float(stats.f.sf(F, a, b)))
    return out


def published_residual(path, split):
    """Added: test images linked to a training or validation image by the transitive closure of the published duplicate list."""
    par = {}
    def root(x):
        par.setdefault(x, x)
        while par[x] != x: x = par[x]
        return x
    for row in csv.DictReader(open(path, encoding="utf-8")): par[root(row["image_a"])] = root(row["image_b"])
    other = {root(n) for n in split["train"] + split["val"] if n in par}; return [n for n in split["test"] if n in par and root(n) in other]


def seed_vs_numerics(A, B, rng):
    """Added (ADDENDUM.md): ten seeds, each trained on both core types; one-way random effects with the seed as factor."""
    out = dict(seeds=[a["job"]["seed"] for a in A], identical=[bool(np.array_equal(a["pt"], b["pt"])) for a, b in zip(A, B)], quantities={})
    for k in ("dice", "hd95", "auc", "ece_raw", "ece_cal", "crc_lambda", "crc_fnr", "crc_area", "n_fail", "ckpt_epoch"):
        raw = np.array([[a["q"][k], b["q"][k]] for a, b in zip(A, B)], float); res = {}
        for nm, V in (("raw", raw), ("scaled", scaled(k, raw))):
            n = len(V); msw = ((V[:, 0] - V[:, 1]) ** 2 / 2).mean(); msb = 2 * V.mean(1).var(ddof=1); q = stats.chi2.ppf([0.975, 0.025], n); F = msb / msw if msw > 0 else np.inf; lo, hi = [(F / stats.f.ppf(z, n - 1, n) - 1) / 2 for z in (0.975, 0.025)]
            res[nm] = dict(sd_same_seed=[float(np.sqrt(msw)), float(np.sqrt(msw * n / q[0])), float(np.sqrt(msw * n / q[1]))], sd_seed=float(np.sqrt(max(0, (msb - msw) / 2))), sd_total=float(np.sqrt(max(0, (msb - msw) / 2) + msw)), var_ratio_seed_over_same=[float(max(0, (F - 1) / 2)), float(max(0, lo)), float(max(0, hi))], F=float(F), p=float(stats.f.sf(F, n - 1, n)))
        out["quantities"][k] = dict(values=raw.tolist(), mean=float(raw.mean()), max_abs_diff=float(abs(raw[:, 0] - raw[:, 1]).max()), **res)
    D = np.array([[a["d"], b["d"]] for a, b in zip(A, B)]) < 0.2; J = lambda x, y: (x & y).sum() / max(1, (x | y).sum())
    out["jaccard_same_seed"] = float(np.mean([J(x, y) for x, y in D])); out["jaccard_other_seed"] = float(np.mean([J(D[i, u], D[j, v]) for i in range(len(D)) for j in range(i) for u in (0, 1) for v in (0, 1)]))
    return out


def between_networks(A, B):
    """Added: paired image-sampling term of the difference between two networks (per-image Dice averaged over the runs of each network)."""
    a, b = np.mean([r["d"] for r in A], 0) * 100, np.mean([r["d"] for r in B], 0) * 100; d = a - b; return dict(difference=float(d.mean()), paired_se=float(d.std(ddof=1) / np.sqrt(len(d))), unpaired_se=float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / len(d))), corr=float(np.corrcoef(a, b)[0, 1]))


def nonan(o):
    if isinstance(o, dict): return {str(k): nonan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [nonan(v) for v in o]
    if isinstance(o, (bool, np.bool_)): return bool(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (float, np.floating)): return float(o) if np.isfinite(o) else None
    return o


if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument("--" + k) for k in ("runs", "maps", "twins", "out", "runs2", "maps2", "published", "splits")]; a.add_argument("--partial", action="store_true"); a = a.parse_args(); rng = np.random.default_rng(20261228)
    jobs = lambda p, m: [(x, m) for x in sorted(glob.glob(os.path.join(p, "*.json")))]; todo = jobs(a.runs, a.maps); R = {}
    if not a.partial: assert len(todo) == 31 and all(os.path.exists(os.path.join(a.maps, "probmaps_" + os.path.basename(p)[:-5] + ".npz")) for p, _ in todo), "31 runs and 31 map files expected"
    ex = ProcessPoolExecutor(int(os.environ.get("REP_JOBS", 4))); done = list(ex.map(analyse_run, *zip(*todo)))
    for r in done: R[r["tag"]] = r
    twins = {row["image"]: 1 for row in csv.DictReader(open(a.twins, encoding="utf-8")) if ("(train)" in row["jumelles"] or "(val)" in row["jumelles"]) and row["image"] != "benign (411)"} if a.twins else None   # 32 test images with a near-twin in training or validation (the near-twin of benign (411) is not used)
    sp = {s: json.load(open(os.path.join(a.splits, s + ".json"), encoding="utf-8")) for s in ("article", "group0", "group1", "group2")}; resid = {s: published_residual(a.published, v) for s, v in sp.items()}
    sel = lambda arch, split, rep=False: [r for t, r in R.items() if r["job"]["arch"] == arch and r["job"]["split"] == split and t.endswith("_rep") == rep]
    out = dict(environment=next(iter(R.values()))["env"], blocks={}, repeat={}, published_residual={k: len(v) for k, v in resid.items()})
    fut = {}
    for name, arch in (("resnet18_unet", "resnet18_unet"), ("unet", "unet")):
        g = sel(arch, "article")
        if len(g) > 2: fut[name] = ex.submit(block, g, twins, np.random.default_rng([20261228, len(fut)]), resid["article"])
        for r in sel(arch, "article", True):
            o = R[r["tag"][:-4]]; out["repeat"][name] = dict(identical_maps=bool(np.array_equal(o["pt"], r["pt"])), identical_dice=bool(np.array_equal(o["d"], r["d"])), identical_quantities=o["q"] == r["q"], identical_logs=[e["train_loss"] for e in o["epochs"]] == [e["train_loss"] for e in r["epochs"]])
    C = [sel("resnet18_unet", s) for s in ("group0", "group1", "group2")]
    if all(len(c) > 2 for c in C):
        out["added_split_residual"] = {f"group{i}": dict(n=len(resid[f"group{i}"]), all=[float(np.mean([r["q"]["dice"] for r in c])), float(np.mean([r["q"]["n_fail"] for r in c]))], without={k: v for k, v in subset(c, np.where(~np.isin(c[0]["names"], resid[f"group{i}"]))[0]).items() if k in ("n", "dice", "hd95", "ece_raw", "crc_fnr", "crc_area", "n_fail")}) for i, c in enumerate(C)}
        out["splits"] = splits(C); sb = {f"group{i}": ex.submit(block, c, None, np.random.default_rng([20261228, 10 + i])) for i, c in enumerate(C)}; out["split_blocks"] = {s: {k: v for k, v in f.result().items() if k in ("n", "summary", "test_only", "crc", "n_empty")} for s, f in sb.items()}
    A, B = sel("resnet18_unet", "article"), sel("unet", "article")
    if len(A) > 2 and len(B) > 2: out["added_between_networks"] = between_networks(A, B)
    if a.runs2:
        E = {}
        for r in ex.map(analyse_run, *zip(*jobs(a.runs2, a.maps2))): E[r["job"]["seed"]] = r
        if not a.partial: assert len(E) == 10, "ten runs of the addendum expected"
        A2 = [r for r in A if r["job"]["seed"] in E]; out["added_seed_vs_numerics"] = seed_vs_numerics(A2, [E[r["job"]["seed"]] for r in A2], rng)
    out["blocks"] = {k: f.result() for k, f in fut.items()}; ex.shutdown()
    json.dump(nonan(out), open(a.out, "w"), indent=1); print("written", a.out, {k: v["n"] for k, v in out["blocks"].items()})
