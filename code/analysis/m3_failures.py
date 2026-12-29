"""Module m3: robustness of the failure-persistence analysis (gross failures, Dice < 20 %).

Points addressed:
  (i)   the Poisson-binomial dispersion check estimates p_i on the same 29 runs, so the bootstrap must
        re-estimate p_i in every replicate;
  (ii)  a non-significant dispersion test does not prove independence (pairwise dependence, power);
  (iii) the Dice < 20 % threshold may drive the "nine images" result;
  (iv)  BUSI near-duplicates may shape which images fail and the run-to-run variability itself.

Inputs  : ../data/runs_extracted.json            (worst15 lists of the 29 same-seed retrainings)
          ../data/external/run{1,2,5,6}/dice_par_image_test.csv  (per-image Dice, all 101 test images,
                                                    with the near-duplicate contamination category)
          ../data/test_contamination_tau10.csv     (cross-check of the category, twin names and splits)
          ../results/results.json                  (read only: values of analyze.py, for reference)
Outputs : ../results/m3_failures.json
          ../../figures/analysis/m3_failures.pdf / .png
Run     : python -I -X utf8 m3_failures.py        (numpy, scipy, matplotlib only)
Every number is computed from the inputs; random seeds are fixed.
"""
import csv, itertools, json, os, time
from collections import Counter

import numpy as np
from scipy import stats, optimize
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
DATA = os.path.join(CODE, "data")
OUT_JSON = os.path.join(CODE, "results", "m3_failures.json")
FIG = os.path.join(CODE, "..", "figures", "analysis")
os.makedirs(FIG, exist_ok=True)

SEED = 20260412
B_PARAM = 20000      # parametric bootstrap (re-estimating p) replicates
B_NONPAR = 20000     # nonparametric bootstrap over runs
B_PERM = 20000       # column-permutation null (margins fixed)
S_POWER = 5000       # simulated data sets per tau (nested-bootstrap power)
B_INNER = 999        # inner re-estimating bootstrap per simulated data set
S_FINE = 4000        # simulated data sets per tau on the fine grid (fixed critical value)
MC_JAC = 4000        # Monte Carlo replicates for the random-set Jaccard null
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
TAU_FINE = np.round(np.arange(0.0, 3.0001, 0.05), 3)
THRESHOLDS = [10, 20, 30, 40, 50]
ALPHA = 0.05

D = json.load(open(os.path.join(DATA, "runs_extracted.json"), encoding="utf-8"))
RUN_NAMES = list(D["runs29"].keys())
R = list(D["runs29"].values())
EXTRA = D["extra"]
N = len(R)
N_TEST = 101
STOP = np.array([r["stop_epoch"] for r in R], float)
EARLY = STOP <= 98
OLD = json.load(open(os.path.join(CODE, "results", "results.json"), encoding="utf-8"))

out = {"meta": dict(script="code/analysis/m3_failures.py", seed=SEED, B_param=B_PARAM, B_nonpar=B_NONPAR, B_perm=B_PERM,
                    S_power=S_POWER, B_inner=B_INNER, S_fine=S_FINE, MC_jaccard=MC_JAC, n_runs=N, n_test=N_TEST,
                    alpha=ALPHA, run_names=RUN_NAMES)}


# ----------------------------------------------------------------- helpers
def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run_max = 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, (m - rank) * p[i]); adj[i] = min(1.0, run_max)
    return adj


def disp_index(F):
    """D = s_K^2 (ddof=1) / sum_i p_i(1-p_i), p_i re-estimated from F. F: (..., runs, images) bool. NaN if denominator 0."""
    F = np.asarray(F)
    K = F.sum(-1).astype(float)
    vk = K.var(-1, ddof=1)
    p = F.mean(-2)
    den = (p * (1 - p)).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, vk / np.where(den > 0, den, 1.0), np.nan)


def phi_matrix(F):
    """Pearson correlation of binary columns (= phi coefficient); 0 where a column is constant. F: (..., runs, m)."""
    X = np.asarray(F, float)
    Xc = X - X.mean(-2, keepdims=True)
    C = np.matmul(np.swapaxes(Xc, -1, -2), Xc)
    sd = np.sqrt(np.clip(np.diagonal(C, axis1=-2, axis2=-1), 0, None))
    den = sd[..., :, None] * sd[..., None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, C / np.where(den > 0, den, 1.0), 0.0)


def sum_phi(F):
    P = phi_matrix(F)
    m = P.shape[-1]
    iu = np.triu_indices(m, 1)
    return P[..., iu[0], iu[1]].sum(-1)


def param_boot(F, B, rng, also_phi=False):
    """Parametric bootstrap under independence: F* ~ Bernoulli(p_hat) (runs x images), p re-estimated in each replicate."""
    p = F.mean(0)
    Dst = np.empty(B); Pst = np.empty(B) if also_phi else None
    chunk = 2000
    for s in range(0, B, chunk):
        b = min(chunk, B - s)
        Fs = rng.random((b, F.shape[0], F.shape[1])) < p
        Dst[s:s + b] = disp_index(Fs)
        if also_phi:
            Pst[s:s + b] = sum_phi(Fs)
    return Dst, Pst


def nonpar_boot(F, B, rng):
    idx = rng.integers(0, F.shape[0], (B, F.shape[0]))
    return disp_index(F[idx])


def perm_null(F, B, rng):
    """Permute each image column independently across runs: margins (failure counts per image) fixed."""
    keys = rng.random((B, F.shape[0], F.shape[1]))
    order = np.argsort(keys, axis=1)
    Fp = np.take_along_axis(np.broadcast_to(F, (B,) + F.shape), order, axis=1)
    return disp_index(Fp), sum_phi(Fp)


def pval_upper(null, obs):
    null = null[~np.isnan(null)]
    k = int((null >= obs - 1e-12).sum())
    return dict(p=k / len(null), p_plus1=(k + 1) / (len(null) + 1), n_valid=int(len(null)))


def qd(x):
    x = x[~np.isnan(x)]
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), median=float(np.median(x)),
                q025=float(np.quantile(x, 0.025)), q05=float(np.quantile(x, 0.05)),
                q95=float(np.quantile(x, 0.95)), q975=float(np.quantile(x, 0.975)))


def jaccard_pairs(sets):
    v = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if len(a | b) > 0]
    return np.array(v)


def jaccard_null_mc(sizes, universe, reps, rng):
    """Mean pairwise Jaccard of random sets with the observed per-run sizes, drawn from `universe` images."""
    sizes = np.asarray(sizes)
    keys = rng.random((reps, len(sizes), universe))
    ranks = np.argsort(np.argsort(keys, axis=2), axis=2)
    M = (ranks < sizes[None, :, None]).astype(float)
    inter = np.matmul(M, np.swapaxes(M, 1, 2))
    uni = sizes[:, None] + sizes[None, :] - inter
    iu = np.triu_indices(len(sizes), 1)
    I, U = inter[:, iu[0], iu[1]], uni[:, iu[0], iu[1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        J = np.where(U > 0, I / np.where(U > 0, U, 1), np.nan)
    m = np.nanmean(J, 1)
    return dict(mean=float(m.mean()), q95=float(np.quantile(m, 0.95)), q99=float(np.quantile(m, 0.99)))


def jaccard_null_analytic(k_mean, universe):  # approximation used in analyze.py
    e = k_mean ** 2 / universe
    return e / (2 * k_mean - e) if k_mean > 0 else float("nan")


def pairwise_table(F, names):
    rows = []
    for a, b in itertools.combinations(range(F.shape[1]), 2):
        x, y = F[:, a].astype(bool), F[:, b].astype(bool)
        n11, n10, n01, n00 = int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()), int((~x & ~y).sum())
        den = np.sqrt(float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)))
        phi = (n11 * n00 - n10 * n01) / den if den > 0 else 0.0
        p = stats.fisher_exact([[n11, n10], [n01, n00]], alternative="two-sided").pvalue
        rows.append(dict(a=names[a], b=names[b], n11=n11, n10=n10, n01=n01, n00=n00, phi=float(phi), p_fisher=float(p)))
    if rows:
        adj = holm([r["p_fisher"] for r in rows])
        for r, a in zip(rows, adj):
            r["p_holm"] = float(a)
    return rows


def failure_matrix(threshold, universe_names=None):
    """F (runs x images) of images with Dice < threshold in a run's worst15 list (complete if threshold <= 15th-worst)."""
    sets = []
    for r in R:
        s = {w["name"] for w in r["worst15"] if w["dice"] < threshold}
        if universe_names is not None:
            s &= universe_names
        sets.append(s)
    cnt = Counter(itertools.chain.from_iterable(sets))
    imgs = [k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))]
    F = np.array([[k in s for k in imgs] for s in sets], bool).reshape(N, len(imgs))
    return F, imgs, sets


def persistence_stats(F, imgs, sets, universe, rng, B=B_PARAM, label=""):
    p = F.mean(0) if F.shape[1] else np.array([])
    K = F.sum(1)
    res = dict(n_distinct=len(imgs), n_always=int((p == 1).sum()), n_flipping=int(((p > 0) & (p < 1)).sum()),
               images=imgs, counts=[int(c) for c in F.sum(0)], K_mean=float(K.mean()), K_var_ddof1=float(K.var(ddof=1)),
               K_min=int(K.min()), K_max=int(K.max()), sum_pq=float((p * (1 - p)).sum()), universe=universe)
    jac = jaccard_pairs(sets)
    res["jaccard_mean"] = float(jac.mean()) if len(jac) else None
    res["jaccard_n_pairs"] = int(len(jac))
    res["jaccard_null_analytic"] = jaccard_null_analytic(K.mean(), universe)
    res["jaccard_null_mc"] = jaccard_null_mc(K, universe, MC_JAC, rng) if K.sum() > 0 else None
    if res["sum_pq"] > 0:
        Dobs = float(disp_index(F))
        Dst, _ = param_boot(F, B, rng)
        Dnp = nonpar_boot(F, B_NONPAR, rng)
        res["D"] = Dobs
        res["D_param_boot"] = dict(**pval_upper(Dst, Dobs), p_lower=float((Dst[~np.isnan(Dst)] <= Dobs + 1e-12).mean()), null=qd(Dst))
        res["D_nonpar_ci95"] = [float(np.nanquantile(Dnp, 0.025)), float(np.nanquantile(Dnp, 0.975))]
        flip = (p > 0) & (p < 1)
        pw = pairwise_table(F[:, flip], [i for i, f in zip(imgs, flip) if f])
        if pw:
            res["n_pairs"] = len(pw)
            res["sum_phi"] = float(sum(r["phi"] for r in pw))
            j = int(np.argmax([abs(r["phi"]) for r in pw]))
            res["max_abs_phi"] = dict(value=abs(pw[j]["phi"]), phi=pw[j]["phi"], pair=[pw[j]["a"], pw[j]["b"]],
                                      p_fisher=pw[j]["p_fisher"], p_holm=pw[j]["p_holm"])
            res["min_p_fisher"] = float(min(r["p_fisher"] for r in pw))
            res["min_p_holm"] = float(min(r["p_holm"] for r in pw))
            res["n_holm_sig"] = int(sum(r["p_holm"] < ALPHA for r in pw))
    else:
        res["D"] = None
    return res


rng = np.random.default_rng(SEED)

# ================================================================= 1. failure matrix and dispersion index
F, IMGS, SETS = failure_matrix(20)
P_HAT = F.mean(0)
K = F.sum(1)
nfail_field = np.array([r["n_fail20"] for r in R])
D_OBS = float(disp_index(F))
var_k0 = K.var(ddof=0)
D_ddof0 = float(var_k0 / (P_HAT * (1 - P_HAT)).sum())
# decomposition: var(K) = sum var_i + 2 sum cov_ij  (ddof 0)
cov0 = np.cov(F.T.astype(float), ddof=0)
sum_cov = float(np.triu(cov0, 1).sum())

Dst, PHIst = param_boot(F, B_PARAM, rng, also_phi=True)
Dst_big, _ = param_boot(F, 10 * B_PARAM, rng)          # precision check of the Monte Carlo p-value
Dnp = nonpar_boot(F, B_NONPAR, rng)
Dperm, PHIperm = perm_null(F, B_PERM, rng)
# the non-re-estimating bootstrap of analyze.py, recomputed here with this seed for comparison
sims = rng.random((B_PARAM, N, len(P_HAT))) < P_HAT
sv = sims.sum(2).var(1, ddof=1)
var_obs = float(K.var(ddof=1))

flip_mask = (P_HAT > 0) & (P_HAT < 1)
FLIP = [i for i, f in zip(IMGS, flip_mask) if f]
F_flip = F[:, flip_mask]
SUMPHI_OBS = float(sum_phi(F_flip))
SUMPHI_OBS_full = float(sum_phi(F))  # constant columns contribute 0

hist_edges = np.linspace(0, 3.0, 61)
hist_counts, _ = np.histogram(np.clip(Dst[~np.isnan(Dst)], 0, 2.999), bins=hist_edges)
out["dispersion"] = dict(
    images=IMGS, counts=[int(c) for c in F.sum(0)], p_hat=P_HAT.tolist(), K_per_run=K.tolist(),
    K_matches_n_fail20_field=bool(np.array_equal(K, nfail_field)),
    var_K_ddof1=var_obs, sum_pq=float((P_HAT * (1 - P_HAT)).sum()), D=D_OBS,
    D_ddof0=D_ddof0, sum_pairwise_cov_ddof0=sum_cov,
    note_D="D uses s_K^2 with ddof=1 and p(1-p) with p = frequency (ddof 0); under independence E[D*] is close to N/(N-1)",
    N_over_N_minus_1=N / (N - 1),
    param_boot_reestimating=dict(B=B_PARAM, **pval_upper(Dst, D_OBS), p_lower=float((Dst[~np.isnan(Dst)] <= D_OBS + 1e-12).mean()),
                                 mc_se=float(np.sqrt(pval_upper(Dst, D_OBS)["p"] * (1 - pval_upper(Dst, D_OBS)["p"]) / B_PARAM)),
                                 precision_check=dict(B=10 * B_PARAM, p=pval_upper(Dst_big, D_OBS)["p"]),
                                 null=qd(Dst), hist_edges=hist_edges.tolist(), hist_counts=hist_counts.tolist()),
    nonpar_boot_runs=dict(B=B_NONPAR, ci95_percentile=[float(np.nanquantile(Dnp, 0.025)), float(np.nanquantile(Dnp, 0.975))],
                          ci90_percentile=[float(np.nanquantile(Dnp, 0.05)), float(np.nanquantile(Dnp, 0.95))],
                          **{k: v for k, v in qd(Dnp).items() if k in ("mean", "median", "sd")}),
    perm_margins_fixed=dict(B=B_PERM, D=pval_upper(Dperm, D_OBS), D_null=qd(Dperm),
                            sum_phi=pval_upper(PHIperm, SUMPHI_OBS_full), sum_phi_null=qd(PHIperm)),
    old_method_same_seed=dict(description="sample variance of K under Bernoulli(p_hat) WITHOUT re-estimating p (simpler alternative, for comparison)",
                              p=float((sv >= var_obs).mean()), null_var_mean=float(sv.mean())),
    paper_results_json=dict(dispersion=OLD["failures"]["dispersion"], p_overdispersion=OLD["failures"]["p_overdispersion"],
                            var_obs=OLD["failures"]["var_obs"], var_pred=OLD["failures"]["var_pred"]),
)
print(f"[1] D={D_OBS:.4f}  p_reest={out['dispersion']['param_boot_reestimating']['p']:.4f}  "
      f"CI={out['dispersion']['nonpar_boot_runs']['ci95_percentile']}  null mean={qd(Dst)['mean']:.4f}")

# ================================================================= 2. pairwise dependence among flipping images
PW = pairwise_table(F_flip, FLIP)
jmax = int(np.argmax([abs(r["phi"]) for r in PW]))
out["pairwise"] = dict(
    images=FLIP, p_hat=[float(P_HAT[IMGS.index(i)]) for i in FLIP], n_pairs=len(PW), pairs=PW,
    max_abs_phi=dict(value=abs(PW[jmax]["phi"]), phi=PW[jmax]["phi"], pair=[PW[jmax]["a"], PW[jmax]["b"]],
                     p_fisher=PW[jmax]["p_fisher"], p_holm=PW[jmax]["p_holm"]),
    min_p_fisher=float(min(r["p_fisher"] for r in PW)), min_p_holm=float(min(r["p_holm"] for r in PW)),
    n_holm_sig=int(sum(r["p_holm"] < ALPHA for r in PW)), n_raw_sig=int(sum(r["p_fisher"] < ALPHA for r in PW)),
    sum_phi=SUMPHI_OBS, mean_phi=SUMPHI_OBS / len(PW), n_positive_phi=int(sum(r["phi"] > 0 for r in PW)),
    sum_phi_param_boot_reestimating=dict(**pval_upper(PHIst, SUMPHI_OBS_full), null=qd(PHIst)),
)
print(f"[2] max|phi|={abs(PW[jmax]['phi']):.3f} {PW[jmax]['a']}-{PW[jmax]['b']}  min p={out['pairwise']['min_p_fisher']:.3f} "
      f"min Holm={out['pairwise']['min_p_holm']:.3f}  sum phi={SUMPHI_OBS:.3f}")

# ================================================================= 2b. structured dependence through the stopping regime
# A shared run-level factor whose effect has opposite signs across images (more failures of some images in early-stopped
# runs, of others in late runs) cancels in K and is invisible to D. We check this with the observed regime (stop <= 98).
m_f = F_flip.shape[1]
reg_rows = []
for i, k in enumerate(FLIP):
    x = F_flip[:, i]
    tb = [[int(x[EARLY].sum()), int((~x[EARLY]).sum())], [int(x[~EARLY].sum()), int((~x[~EARLY]).sum())]]
    reg_rows.append(dict(image=k, fail_early=tb[0][0], n_early=int(EARLY.sum()), fail_late=tb[1][0], n_late=int((~EARLY).sum()),
                         p_early=tb[0][0] / EARLY.sum(), p_late=tb[1][0] / (~EARLY).sum(),
                         p_fisher=float(stats.fisher_exact(tb, alternative="two-sided").pvalue)))
for r_, a_ in zip(reg_rows, holm([r["p_fisher"] for r in reg_rows])):
    r_["p_holm"] = float(a_)

ne_ = int(EARLY.sum())
F_ord = np.concatenate([F_flip[EARLY], F_flip[~EARLY]], 0)          # early runs first, then late runs
STRATA = [slice(0, ne_), slice(ne_, N)]


def within_cross(Fb):
    X = np.asarray(Fb, float).copy()
    for s in STRATA:
        X[..., s, :] -= X[..., s, :].mean(-2, keepdims=True)
    return np.matmul(np.swapaxes(X, -1, -2), X)


iu_f = np.triu_indices(m_f, 1)
Cw_obs = within_cross(F_ord)
cw_obs = Cw_obs[iu_f]
Tw_obs = float(cw_obs.sum())
# stratified permutation (each image column permuted within the early and within the late runs): margins per regime fixed
parts = []
for s in STRATA:
    blk = F_ord[s]
    order = np.argsort(rng.random((B_PERM, blk.shape[0], m_f)), axis=1)
    parts.append(np.take_along_axis(np.broadcast_to(blk, (B_PERM,) + blk.shape), order, axis=1))
Fsp = np.concatenate(parts, 1)
Dsp = disp_index(Fsp); PHIsp = sum_phi(Fsp)
Cw_sp = within_cross(Fsp)[:, iu_f[0], iu_f[1]]
Tw_sp = Cw_sp.sum(1)
pair_p = [(1 + int((np.abs(Cw_sp[:, q]) >= abs(cw_obs[q]) - 1e-12).sum())) / (B_PERM + 1) for q in range(len(cw_obs))]
pair_adj = holm(pair_p)
strat_pairs = []
for q, (a_, b_) in enumerate(zip(*iu_f)):
    xe, ye = F_flip[EARLY][:, a_], F_flip[EARLY][:, b_]
    xl, yl = F_flip[~EARLY][:, a_], F_flip[~EARLY][:, b_]
    strat_pairs.append(dict(a=FLIP[a_], b=FLIP[b_], within_cross=float(cw_obs[q]), p_perm_strat=float(pair_p[q]),
                            p_holm=float(pair_adj[q]),
                            phi_early=float(phi_matrix(np.column_stack([xe, ye]))[0, 1]),
                            phi_late=float(phi_matrix(np.column_stack([xl, yl]))[0, 1])))
# expected Var K under "independent given regime" with regime-specific p (law of total variance, population form)
pe, pl = F_flip[EARLY].mean(0), F_flip[~EARLY].mean(0)
w_e = ne_ / N
within_v = w_e * (pe * (1 - pe)).sum() + (1 - w_e) * (pl * (1 - pl)).sum()
between_v = w_e * (1 - w_e) * (pe.sum() - pl.sum()) ** 2
same_img_between = float((w_e * (1 - w_e) * (pe - pl) ** 2).sum())
# mixture simulation: 13 early / 16 late runs, independent failures with the regime-specific frequencies
S_MIX = 20000
regime_vec = np.r_[np.ones(ne_, bool), np.zeros(N - ne_, bool)]
pmat = np.where(regime_vec[:, None], pe[None, :], pl[None, :])
Fmix = rng.random((S_MIX, N, m_f)) < pmat
Dmix, PHImix = disp_index(Fmix), sum_phi(Fmix)
out["regime_structure"] = dict(
    definition="early regime = stop_epoch <= 98", n_early=ne_, n_late=N - ne_, per_image=reg_rows,
    n_images_more_early=int(sum(r["p_early"] > r["p_late"] for r in reg_rows)),
    n_images_more_late=int(sum(r["p_early"] < r["p_late"] for r in reg_rows)),
    stratified_perm=dict(B=B_PERM, description="each image column permuted within regime; tests co-occurrence beyond the regime",
                         D=dict(**pval_upper(Dsp, D_OBS), p_lower=float((Dsp <= D_OBS + 1e-12).mean()), null=qd(Dsp)),
                         sum_within_cross_obs=Tw_obs,
                         sum_within_cross=dict(**pval_upper(Tw_sp, Tw_obs), p_two_sided=float((np.abs(Tw_sp) >= abs(Tw_obs) - 1e-12).mean())),
                         sum_phi=pval_upper(PHIsp, SUMPHI_OBS), pairs=strat_pairs,
                         min_pair_p=float(min(pair_p)), min_pair_p_holm=float(min(pair_adj))),
    var_K_regime_model=dict(within=float(within_v), between_K=float(between_v), total=float(within_v + between_v),
                            between_same_image_part=same_img_between, between_cross_image_part=float(between_v - same_img_between),
                            pooled_sum_pq=float((P_HAT * (1 - P_HAT)).sum()),
                            D_expected_if_regime_only=float((within_v + between_v) / (P_HAT * (1 - P_HAT)).sum())),
    mixture_sim=dict(S=S_MIX, mean_D=float(np.nanmean(Dmix)), median_D=float(np.nanmedian(Dmix)),
                     power_D_at_crit=float((Dmix > np.nanquantile(Dst, 0.95)).mean()),
                     power_sumphi_at_crit=float((PHImix > np.nanquantile(PHIst, 0.95)).mean()),
                     mean_pairwise_phi=float(PHImix.mean() / len(PW)),
                     description="runs fixed at 13 early / 16 late, failures independent given regime with the observed "
                                 "regime-specific frequencies; power of the step-1 tests (95th percentile of the re-estimating null)"),
)
print(f"[2b] strat D p={out['regime_structure']['stratified_perm']['D']['p']:.3f}  Tw={Tw_obs:.3f} "
      f"p={out['regime_structure']['stratified_perm']['sum_within_cross']['p']:.3f}  min pair Holm={min(pair_adj):.3f}  "
      f"mixture mean D={np.nanmean(Dmix):.3f} power={out['regime_structure']['mixture_sim']['power_D_at_crit']:.3f}")

# ================================================================= 3. power against a shared run-level random intercept
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(101)
GH_W = GH_W / np.sqrt(2 * np.pi)


def marg_p(a, tau):
    return float((GH_W * expit(a + tau * GH_X)).sum())


def intercepts(p_target, tau):
    return np.array([optimize.brentq(lambda a: marg_p(a, tau) - p, -40, 40, xtol=1e-12) for p in p_target])


p_flip = P_HAT[flip_mask]
crit_D = float(np.nanquantile(Dst, 0.95))          # fixed critical value from the null at p_hat (step 1)
crit_PHI = float(np.nanquantile(PHIst, 0.95))


def simulate(tau, S, rng, a):
    u = rng.normal(0.0, tau, (S, N)) if tau > 0 else np.zeros((S, N))
    prob = expit(a[None, None, :] + u[:, :, None])
    return rng.random(prob.shape) < prob


power = []
for tau in TAUS:
    a = intercepts(p_flip, tau)
    rej_D = rej_P = 0; rej_Dfix = rej_Pfix = 0
    Dsim_all, Psim_all, phat_all = [], [], []
    bs = 50
    for s in range(0, S_POWER, bs):
        b = min(bs, S_POWER - s)
        Fs = simulate(tau, b, rng, a)                         # (b, N, m)
        Ds, Ps = disp_index(Fs), sum_phi(Fs)
        ps = Fs.mean(1)                                       # re-estimated p for each simulated data set
        Fin = rng.random((b, B_INNER, N, Fs.shape[2])) < ps[:, None, None, :]
        Din, Pin = disp_index(Fin), sum_phi(Fin)
        pD = (1 + (Din >= Ds[:, None] - 1e-12).sum(1)) / (B_INNER + 1)
        pP = (1 + (Pin >= Ps[:, None] - 1e-12).sum(1)) / (B_INNER + 1)
        pD = np.where(np.isnan(Ds), 1.0, pD)
        rej_D += int((pD <= ALPHA).sum()); rej_P += int((pP <= ALPHA).sum())
        rej_Dfix += int((Ds > crit_D).sum()); rej_Pfix += int((Ps > crit_PHI).sum())
        Dsim_all.append(Ds); Psim_all.append(Ps); phat_all.append(ps)
    Dsim_all = np.concatenate(Dsim_all); Psim_all = np.concatenate(Psim_all); phat_all = np.concatenate(phat_all)
    row = dict(tau=tau, latent_icc=tau ** 2 / (tau ** 2 + np.pi ** 2 / 3),
               power_D_nested=rej_D / S_POWER, power_sumphi_nested=rej_P / S_POWER,
               power_D_fixedcrit=rej_Dfix / S_POWER, power_sumphi_fixedcrit=rej_Pfix / S_POWER,
               mean_D=float(np.nanmean(Dsim_all)), mean_pairwise_phi=float(Psim_all.mean() / len(PW)),
               P_D_le_obs=float((Dsim_all <= D_OBS + 1e-12).mean()),
               max_abs_dev_marginal_p=float(np.abs(phat_all.mean(0) - p_flip).max()))
    row["mc_se_power"] = float(np.sqrt(max(row["power_D_nested"] * (1 - row["power_D_nested"]), 1e-12) / S_POWER))
    power.append(row)
    print(f"[3] tau={tau:.2f} power D={row['power_D_nested']:.3f} sumphi={row['power_sumphi_nested']:.3f} "
          f"meanD={row['mean_D']:.3f}  ({time.time() - T0:.0f}s)")


def smallest_tau(key):
    taus = [r["tau"] for r in power]; pw = [r[key] for r in power]
    first = next((t for t, v in zip(taus, pw) if v >= 0.8 and t > 0), None)
    interp = None
    for (t0, v0), (t1, v1) in zip(zip(taus, pw), zip(taus[1:], pw[1:])):
        if v0 < 0.8 <= v1:
            interp = t0 + (0.8 - v0) * (t1 - t0) / (v1 - v0)
            break
    return dict(first_grid_tau=first, interpolated_tau=interp)


fine = []
for tau in TAU_FINE:
    a = intercepts(p_flip, float(tau))
    Fs = simulate(float(tau), S_FINE, rng, a)
    Ds, Ps = disp_index(Fs), sum_phi(Fs)
    fine.append(dict(tau=float(tau), power_D_fixedcrit=float((Ds > crit_D).mean()), power_sumphi_fixedcrit=float((Ps > crit_PHI).mean()),
                     P_D_le_obs=float((Ds <= D_OBS + 1e-12).mean()), P_sumphi_le_obs=float((Ps <= SUMPHI_OBS + 1e-12).mean()),
                     mean_D=float(np.nanmean(Ds))))
tau_ub_D = next((f["tau"] for f in fine if f["P_D_le_obs"] < 0.05), None)
tau_ub_P = next((f["tau"] for f in fine if f["P_sumphi_le_obs"] < 0.05), None)
tau80_fine_D = next((f["tau"] for f in fine if f["power_D_fixedcrit"] >= 0.8), None)
out["power"] = dict(
    model="logit P(F_ij=1|u_j) = a_i + u_j, u_j ~ N(0, tau^2), N=29 runs; a_i solved (Gauss-Hermite, 101 nodes) so that "
          "E[expit(a_i+u)] = p_hat_i for the flipping images; always-failing images are constant and do not enter",
    test_D="one-sided, re-estimating parametric bootstrap null computed for each simulated data set (B_inner), reject if p<=0.05",
    test_sumphi="one-sided test on the sum of pairwise phi over the flipping images, same nested null",
    crit_D_fixed=crit_D, crit_sumphi_fixed=crit_PHI, grid=power,
    smallest_tau_80_D=smallest_tau("power_D_nested"), smallest_tau_80_sumphi=smallest_tau("power_sumphi_nested"),
    fine_grid_fixedcrit=fine, smallest_tau_80_D_fine_fixedcrit=tau80_fine_D,
    tau_upper_95_from_D=tau_ub_D, tau_upper_95_from_sumphi=tau_ub_P,
    note_upper="smallest tau on the fine grid with P_tau(D <= D_obs) < 0.05: larger shared run effects are hard to reconcile "
               "with the observed D (test inversion, treating p_hat as the true marginals)",
)
print(f"[3] tau80 D={out['power']['smallest_tau_80_D']}  sumphi={out['power']['smallest_tau_80_sumphi']}  "
      f"tau_ub D={tau_ub_D} phi={tau_ub_P}")

# ================================================================= 4. threshold sensitivity
fifteenth = np.array([max(w["dice"] for w in r["worst15"]) for r in R])
min15 = float(fifteenth.min())
usable = [t for t in THRESHOLDS if t < min15]
thr = dict(fifteenth_worst_min=min15, fifteenth_worst_min_run=RUN_NAMES[int(fifteenth.argmin())],
           fifteenth_worst_median=float(np.median(fifteenth)), fifteenth_worst_max=float(fifteenth.max()),
           thresholds_requested=THRESHOLDS, thresholds_usable=usable, by_threshold={})
for t in usable:
    Ft, It, St = failure_matrix(t)
    st = persistence_stats(Ft, It, St, N_TEST, rng)
    thr["by_threshold"][str(t)] = st
    print(f"[4] t={t}: distinct={st['n_distinct']} always={st['n_always']} flip={st['n_flipping']} "
          f"J={st['jaccard_mean']:.3f} (null {st['jaccard_null_mc']['mean']:.3f}) D={st['D']} "
          f"p={st['D_param_boot']['p'] if st['D'] is not None else None}")
out["threshold_sensitivity"] = thr

# ================================================================= 5. near-duplicate contamination
def read_csv(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


EXT = {}
for run in ["run1", "run2", "run5", "run6"]:
    rows = read_csv(os.path.join(DATA, "external", run, "dice_par_image_test.csv"))
    EXT[run] = {r["image"]: dict(dice=float(r["dice"]), cat=r["categorie"], grp=r["groupe"]) for r in rows}
# benign (395), the only near-duplicate of test image benign (411), was removed before training: (411) has no twin left
for _r in EXT:
    EXT[_r]["benign (411)"].update(cat="propre", grp="propre")
CAT = {k: v["cat"] for k, v in EXT["run1"].items()}
TC = {r["image"]: r for r in read_csv(os.path.join(DATA, "test_contamination_tau10.csv"))}
TC["benign (411)"]["categorie"] = "propre"
cross = dict(n_csv_run1=len(CAT), n_tau10=len(TC), same_image_set=set(CAT) == set(TC),
             n_category_mismatch=int(sum(CAT[k] != TC[k]["categorie"] for k in CAT if k in TC)),
             categories_identical_across_4_csv=all({k: v["cat"] for k, v in EXT[r_].items()} == CAT for r_ in EXT),
             groupe_consistent=all((v["grp"] == "propre") == (v["cat"] == "propre") for v in EXT["run1"].values()),
             category_counts=dict(Counter(CAT.values())))
PROPRE = {k for k, c in CAT.items() if c == "propre"}
CONTAM = set(CAT) - PROPRE

fail_imgs = []
for i, k in enumerate(IMGS):
    tc = TC.get(k, {})
    fail_imgs.append(dict(image=k, failures=int(F[:, i].sum()), p=float(P_HAT[i]), categorie=CAT.get(k),
                          twins=tc.get("jumelles", ""), dice_min_twin_masks=tc.get("dice_min_jumelle", ""),
                          p_early=float(F[EARLY, i].mean()), p_late=float(F[~EARLY, i].mean())))

# association contamination x failure status over the 101 images
ever = set(IMGS); always = {k for k, p in zip(IMGS, P_HAT) if p == 1}; flipping = set(FLIP)
tab_ever = [[len(ever & CONTAM), len(CONTAM - ever)], [len(ever & PROPRE), len(PROPRE - ever)]]
tab_always = [[len(always & CONTAM), len(CONTAM - always)], [len(always & PROPRE), len(PROPRE - always)]]
tab_flip = [[len(flipping & CONTAM), len(CONTAM - flipping)], [len(flipping & PROPRE), len(PROPRE - flipping)]]
assoc = {}
for nm, tb in [("ever_fail", tab_ever), ("always_fail", tab_always), ("flipping", tab_flip)]:
    o, p = stats.fisher_exact(tb, alternative="two-sided")
    assoc[nm] = dict(table_rows_contam_propre_cols_yes_no=tb, rate_contam=tb[0][0] / len(CONTAM), rate_propre=tb[1][0] / len(PROPRE),
                     odds_ratio=float(o) if np.isfinite(o) else None, p_fisher=float(p))
by_cat = {}
for c_ in sorted(set(CAT.values())):
    members = {k for k, v in CAT.items() if v == c_}
    by_cat[c_] = dict(n=len(members), ever_fail=len(members & ever), always=len(members & always), flipping=len(members & flipping),
                      rate_ever=len(members & ever) / len(members))
    tb = [[len(members & ever), len(members - ever)], [len(ever - members), len(set(CAT) - members - ever)]]
    by_cat[c_]["fisher_vs_rest_p"] = float(stats.fisher_exact(tb, alternative="two-sided").pvalue)
assoc["by_category"] = by_cat

# persistence restricted to propre images, and to contaminated images
Fp, Ip, Sp = failure_matrix(20, PROPRE)
Fc, Ic, Sc = failure_matrix(20, CONTAM)
st_p = persistence_stats(Fp, Ip, Sp, len(PROPRE), rng)
st_c = persistence_stats(Fc, Ic, Sc, len(CONTAM), rng)
Kp, Kc = Fp.sum(1), Fc.sum(1)
vK = float(K.var(ddof=1)); vKp = float(Kp.var(ddof=1)); vKc = float(Kc.var(ddof=1))
cKpc = float(np.cov(Kp, Kc, ddof=1)[0, 1])
decomp = dict(var_K=vK, var_K_propre=vKp, var_K_contam=vKc, two_cov=2 * cKpc,
              share_propre=vKp / vK, share_contam=vKc / vK, share_cov=2 * cKpc / vK,
              K_propre_mean=float(Kp.mean()), K_contam_mean=float(Kc.mean()),
              sum_pq_propre=st_p["sum_pq"], sum_pq_contam=st_c["sum_pq"])

# flip contribution to the variance of the mean Dice, split by category (lower-bound method of analyze.py)
delta = []
for k in IMGS:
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
contrib = P_HAT * (1 - P_HAT) * delta ** 2 / N_TEST ** 2
is_c = np.array([k in CONTAM for k in IMGS])
var_dice = float(np.var([r["dice_img"] for r in R], ddof=1))
flipvar = dict(total=float(np.nansum(contrib)), propre=float(np.nansum(contrib[~is_c])), contam=float(np.nansum(contrib[is_c])),
               var_mean_dice=var_dice, per_image={k: float(c) for k, c in zip(IMGS, contrib)},
               delta=dict(zip(IMGS, [float(x) if np.isfinite(x) else None for x in delta])))

# four per-image CSV runs
match = {}
allruns = dict(list(D["runs29"].items()) + list(EXTRA.items()))
for run, dd in EXT.items():
    errs = sorted((float(np.mean([abs(dd[w["name"]]["dice"] - w["dice"]) for w in r["worst15"]])), k) for k, r in allruns.items())
    match[run] = dict(matched_notebook=errs[0][1], mean_abs_diff_worst15=errs[0][0], next_best_diff=errs[1][0],
                      in_29=errs[0][1] in D["runs29"], tag=allruns[errs[0][1]].get("tag", "runs29"))
names = sorted(CAT)
Mx = np.array([[EXT[run][k]["dice"] for k in names] for run in EXT])   # (4, 101)
ip = np.array([k in PROPRE for k in names])
means = dict(all=Mx.mean(1), propre=Mx[:, ip].mean(1), contam=Mx[:, ~ip].mean(1))
w_p = ip.mean()
fr = {}
for run, row in zip(EXT, Mx):
    fails = [k for k, v in zip(names, row) if v < 20]
    fr[run] = dict(mean_all=float(row.mean()), mean_propre=float(row[ip].mean()), mean_contam=float(row[~ip].mean()),
                   n_fail20=len(fails), fail20=[dict(image=k, dice=float(EXT[run][k]["dice"]), categorie=CAT[k]) for k in fails])
per_img_sd = Mx.std(0, ddof=1)
mw = stats.mannwhitneyu(per_img_sd[ip], per_img_sd[~ip], alternative="two-sided")
vp, vc = float(np.var(means["propre"], ddof=1)), float(np.var(means["contam"], ddof=1))
cpc = float(np.cov(means["propre"], means["contam"], ddof=1)[0, 1])
va = float(np.var(means["all"], ddof=1))
four = dict(
    runs=fr, matching=match,
    sd_across_runs=dict(all=float(np.std(means["all"], ddof=1)), propre=float(np.std(means["propre"], ddof=1)),
                        contam=float(np.std(means["contam"], ddof=1))),
    sd_across_runs_times_sqrt_nimg=dict(all=float(np.std(means["all"], ddof=1) * np.sqrt(len(names))),
                                        propre=float(np.std(means["propre"], ddof=1) * np.sqrt(ip.sum())),
                                        contam=float(np.std(means["contam"], ddof=1) * np.sqrt((~ip).sum())),
                                        note="SD of a subset mean scales as 1/sqrt(n_images) if per-image fluctuations are "
                                             "independent; multiplying by sqrt(n) makes subsets of different size comparable"),
    sd_contam_leave_one_out=sorted([dict(dropped=names[i], sd=float(np.std(np.delete(Mx[:, ~ip], q, axis=1).mean(1), ddof=1)))
                                    for q, i in enumerate(np.where(~ip)[0])], key=lambda z: z["sd"])[:3],
    sd_propre_leave_one_out=sorted([dict(dropped=names[i], sd=float(np.std(np.delete(Mx[:, ip], q, axis=1).mean(1), ddof=1)))
                                    for q, i in enumerate(np.where(ip)[0])], key=lambda z: z["sd"])[:3],
    sd_across_runs_29run_pair_only=dict(all=float(np.std(means["all"][:2], ddof=1)), propre=float(np.std(means["propre"][:2], ddof=1)),
                                        contam=float(np.std(means["contam"][:2], ddof=1))),
    var_decomposition_of_mean_all=dict(var_all=va, w_propre=float(w_p), propre_term=float(w_p ** 2 * vp),
                                       contam_term=float((1 - w_p) ** 2 * vc), cov_term=float(2 * w_p * (1 - w_p) * cpc)),
    per_image_sd=dict(propre_mean=float(per_img_sd[ip].mean()), propre_median=float(np.median(per_img_sd[ip])),
                      contam_mean=float(per_img_sd[~ip].mean()), contam_median=float(np.median(per_img_sd[~ip])),
                      mannwhitney_p=float(mw.pvalue), n_propre=int(ip.sum()), n_contam=int((~ip).sum()),
                      top10=[dict(image=names[i], sd=float(per_img_sd[i]), categorie=CAT[names[i]],
                                  dice=[float(x) for x in Mx[:, i]]) for i in np.argsort(-per_img_sd)[:10]]),
    images_failing_in_any_of_4=sorted({f["image"] for v in fr.values() for f in v["fail20"]}),
    caveat="n=4 runs (2 from the 29 same-seed runs, 2 newer-stack runs): SDs are very imprecise and mix stack differences",
)
four["images_failing_in_any_of_4_categories"] = {k: CAT[k] for k in four["images_failing_in_any_of_4"]}
out["contamination"] = dict(cross_check=cross, failing_images=fail_imgs, association_101=assoc,
                            persistence_propre=st_p, persistence_contam=st_c, K_variance_decomposition_29runs=decomp,
                            flip_variance_by_category=flipvar, four_csv_runs=four)
print(f"[5] propre: distinct={st_p['n_distinct']} always={st_p['n_always']} D={st_p['D']} "
      f"J={st_p['jaccard_mean']}; contam: distinct={st_c['n_distinct']} always={st_c['n_always']} D={st_c['D']}")
print("[5] 4-run SD", four["sd_across_runs"])


# ================================================================= figure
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
PAGE = 7.16


def panel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom")


def short(name):
    return name.replace("benign ", "B").replace("malignant ", "M").replace("(", "").replace(")", "")


fig, axs = plt.subplots(2, 3, figsize=(PAGE, 4.6), gridspec_kw=dict(wspace=0.55, hspace=0.62))

# (a) null of D (re-estimating) + observed + nonparametric CI
ax = axs[0, 0]
dd = out["dispersion"]
ax.hist(Dst[~np.isnan(Dst)], bins=np.linspace(0, 3, 61), color=AXIS, edgecolor="white", linewidth=0.3,
        label="null, p re-estimated")
hmax = ax.get_ylim()[1]
ytop = hmax * 1.42
ax.plot([D_OBS, D_OBS], [0, hmax * 1.12], color=ORANGE, lw=1.2)
lo, hi = dd["nonpar_boot_runs"]["ci95_percentile"]
yci = hmax * 1.2
ax.plot([lo, hi], [yci] * 2, color=BLUE, lw=1.6, solid_capstyle="butt")
ax.plot([D_OBS], [yci], "o", color=BLUE, ms=3, mec="white", mew=0.4)
ax.text(hi + 0.08, yci, "95% CI over runs", color=BLUE, fontsize=6.2, va="center")
pr = dd["param_boot_reestimating"]["p_plus1"]
ax.text(1.62, hmax * 0.80, f"observed D = {D_OBS:.2f}\nbootstrap p = {pr:.2f}", color=ORANGE, fontsize=6.3, va="center",
        linespacing=1.15)
ax.text(1.62, hmax * 0.42, "grey: null under\nindependence,\np re-estimated", color=MUTED, fontsize=6.0, va="center", linespacing=1.05)
ax.set_xlim(0, 3); ax.set_ylim(0, ytop)
ax.set_xlabel("Dispersion index D"); ax.set_ylabel("Bootstrap replicates")
ax.grid(axis="x", visible=False)
panel(ax, "(a)")

# (b) phi matrix of flipping images
ax = axs[0, 1]
m = len(FLIP)
Pm = np.full((m, m), np.nan)
for r_ in PW:
    i, j = FLIP.index(r_["a"]), FLIP.index(r_["b"])
    Pm[max(i, j), min(i, j)] = r_["phi"]
div = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a8f", "#c23a3a"])
im = ax.imshow(np.ma.masked_invalid(Pm), cmap=div, vmin=-1, vmax=1)
for r_ in PW:
    i, j = FLIP.index(r_["a"]), FLIP.index(r_["b"])
    ax.text(min(i, j), max(i, j), f"{r_['phi']:.2f}".replace("0.", ".").replace("-.", "−."), ha="center", va="center",
            fontsize=5.8, color=INK)
lab = [f"{short(k)} ({P_HAT[IMGS.index(k)]:.2f})" for k in FLIP]
ax.set_xticks(range(m)); ax.set_yticks(range(m))
ax.set_xticklabels([short(k) for k in FLIP], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.3)
ax.set_yticklabels(lab, fontsize=6.3)
ax.grid(False); ax.tick_params(length=0)
for sp_ in ax.spines.values():
    sp_.set_visible(False)
ax.set_xlim(-0.5, m - 1.5); ax.set_ylim(m - 0.5, 0.5)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1])
cb.ax.tick_params(labelsize=6, length=2); cb.outline.set_visible(False)
cb.ax.set_title("φ", fontsize=7, pad=3)
mp = out["pairwise"]
ax.set_title(f"max |φ| = {mp['max_abs_phi']['value']:.2f} (Fisher p = {mp['max_abs_phi']['p_fisher']:.3f})\n"
             f"min Holm p over {mp['n_pairs']} pairs = {mp['min_p_holm']:.2f}", loc="right", fontsize=6.0, color=INK2, pad=3,
             linespacing=1.15)
panel(ax, "(b)")

# (c) power
ax = axs[0, 2]
tf = [f["tau"] for f in fine]
ax.plot(tf, [f["power_D_fixedcrit"] for f in fine], color=BLUE, lw=0.8, alpha=0.5)
ax.plot(tf, [f["P_D_le_obs"] for f in fine], color=MUTED, lw=0.8, ls="--")
ax.plot(TAUS, [r["power_D_nested"] for r in power], "o-", color=BLUE, ms=3, lw=1.0, mec="white", mew=0.4, label="dispersion D")
ax.plot(TAUS, [r["power_sumphi_nested"] for r in power], "s-", color=ORANGE, ms=3, lw=1.0, mec="white", mew=0.4,
        label="sum of φ")
ax.axhline(0.8, color=INK2, lw=0.6); ax.axhline(0.05, color=AXIS, lw=0.6)
ax.text(2.95, 0.815, "80%", fontsize=6.2, color=INK2, ha="right", va="bottom")
ax.text(0.06, 0.57, "P(D ≤ observed)", fontsize=6.0, color=MUTED, ha="left", va="bottom")
ax.set_xlim(0, 3); ax.set_ylim(0, 1.02)
ax.set_xlabel("Shared run effect τ (logit SD)"); ax.set_ylabel("Power (α = 0.05, N = 29)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), handlelength=1.2)
panel(ax, "(c)")

# (d) threshold sensitivity
ax = axs[1, 0]
bt = thr["by_threshold"]
xs = np.arange(len(usable))
alw = [bt[str(t)]["n_always"] for t in usable]
flp = [bt[str(t)]["n_flipping"] for t in usable]
ax.bar(xs, alw, width=0.62, color=BLUE, label="fail in all runs")
ax.bar(xs, flp, width=0.62, bottom=alw, color="#9ec5f4", label="flip")
for x_, t in zip(xs, usable):
    s_ = bt[str(t)]
    ax.text(x_, s_["n_distinct"] + 0.4, f"D {s_['D']:.2f}\nJ {s_['jaccard_mean']:.2f}", ha="center", va="bottom", fontsize=5.6,
            color=INK2, linespacing=1.05)
ax.set_xticks(xs); ax.set_xticklabels([f"<{t}" for t in usable])
ax.set_xlabel("Failure threshold (Dice, %)"); ax.set_ylabel("Images failing at least once")
ax.set_ylim(0, max(s_["n_distinct"] for s_ in bt.values()) * 1.45)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", handlelength=1.0)
panel(ax, "(d)")

# (e) failure frequency by image, colored by contamination category
ax = axs[1, 1]
CATCOL = {"propre": BLUE, "jumelle_concordante": AQUA, "masque_partiel": "#7fd3b2", "masque_contradictoire": ORANGE,
          "conflit_etiquette": "#c23a3a"}
CATLAB = {"propre": "no twin", "jumelle_concordante": "twin, concordant mask", "masque_partiel": "twin, partial mask",
          "masque_contradictoire": "twin, contradictory mask", "conflit_etiquette": "twin, label conflict"}
y = np.arange(len(IMGS))
ax.barh(y, P_HAT * 100, color=[CATCOL[CAT[k]] for k in IMGS], height=0.66)
ax.set_yticks(y); ax.set_yticklabels([short(k) for k in IMGS], fontsize=6.3)
ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Failure frequency over 29 runs (%)")
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
from matplotlib.patches import Patch
present = [c for c in CATLAB if c in {CAT[k] for k in IMGS}]
ax.legend(handles=[Patch(color=CATCOL[c], label=CATLAB[c]) for c in present], loc="upper center",
          bbox_to_anchor=(0.5, -0.24), ncol=1, handlelength=1.0, fontsize=6.0)
panel(ax, "(e)")

# (f) 4 per-image runs: mean Dice on all / propre / contaminated
ax = axs[1, 2]
runs4 = list(EXT)
xs = np.arange(len(runs4))
sd4 = {k: float(np.std(v, ddof=1)) for k, v in means.items()}
for key, c_, mk, lab_ in [("all", INK2, "o", f"all 101 ({sd4['all']:.2f})"),
                          ("propre", BLUE, "s", f"no twin, {int(ip.sum())} ({sd4['propre']:.2f})"),
                          ("contam", ORANGE, "^", f"twin in train/val, {int((~ip).sum())} ({sd4['contam']:.2f})")]:
    ax.plot(xs, means[key], marker=mk, color=c_, lw=0.8, ms=3.5, mec="white", mew=0.4, label=lab_)
ax.set_xticks(xs); ax.set_xticklabels([r_.replace("run", "model ") + "\n" + ("(29 runs)" if match[r_]["in_29"] else "(newer)") for r_ in runs4], fontsize=6.0)
ax.set_ylabel("Mean test Dice (%)")
lo_ = min(means[k].min() for k in means); hi_ = max(means[k].max() for k in means)
ax.set_ylim(lo_ - 7.0, hi_ + 1.0)
ax.legend(loc="lower right", handlelength=1.4, fontsize=6.0, title="subset (SD over 4 runs)", title_fontsize=6.0)
ax.grid(axis="x", visible=False)
panel(ax, "(f)")

fig.savefig(os.path.join(FIG, "m3_failures.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(FIG, "m3_failures.png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
plt.close(fig)
out["figure"] = dict(pdf="figures/analysis/m3_failures.pdf", png="figures/analysis/m3_failures.png")


def tojson(o):
    if isinstance(o, dict):
        return {str(k): tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, np.ndarray):
        return [tojson(v) for v in o.tolist()]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


out["meta"]["runtime_s"] = round(time.time() - T0, 1)
json.dump(tojson(out), open(OUT_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("written", OUT_JSON, f"({time.time() - T0:.0f}s)")
