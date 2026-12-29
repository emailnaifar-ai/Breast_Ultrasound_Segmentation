"""Module m6: uncertainty-score concordance, validation-to-test transfer,
risk-coverage bands across runs, empty-prediction check, best-of-k with bootstrap CIs.

Inputs  : ../data/runs_extracted.json (29 same-seed retrainings, key "runs29")
          ../results/results.json      (read only, to check that the article's numbers are reproduced)
          optional: notebook sources of the 29 runs (read as text, never executed), to confirm the
          empty-prediction rule of the band-fraction score is present in every run's code.
Outputs : ../results/m6_uncertainty_bestk.json
          ../../figures/analysis/riskcoverage_bands.pdf (+ .png preview)

Run:  python -I -X utf8 m6_uncertainty_bestk.py
Dependencies: numpy, scipy, matplotlib only. All random draws use numpy default_rng with fixed seeds.
No number is typed by hand: every reported value is computed from the inputs.
"""
import json, os, itertools
from collections import Counter
from math import comb

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
DATA = os.path.join(CODE, "data")
OUT_JSON = os.path.join(CODE, "results", "m6_uncertainty_bestk.json")
FIG = os.path.join(ROOT, "figures", "analysis")
os.makedirs(FIG, exist_ok=True)
NB_REPO = os.environ.get("BUSI_REPO", "")  # folder with the original notebooks (optional check)

D = json.load(open(os.path.join(DATA, "runs_extracted.json"), encoding="utf-8"))
NAMES = list(D["runs29"].keys())
R = list(D["runs29"].values())
N = len(R)
N_TEST = 101
NBOOT = 10000
SEED = 606                      # module seed; each analysis uses default_rng([SEED, k])
SC = ["epistemic", "entropy", "band_frac", "tta_disag", "inv_area", "edl_cls"]
COVS = ["100", "95", "90", "85", "80", "75", "70", "60"]
STOP = np.array([r["stop_epoch"] for r in R], float)
EARLY = STOP <= 98

res = {"meta": dict(n_runs=N, n_test=N_TEST, n_boot=NBOOT, seed=SEED, scores=SC,
                    bootstrap="nonparametric, resampling the 29 runs with replacement; percentile CIs unless stated",
                    runs=NAMES)}

# ----------------------------------------------------------------- style (as analyze.py)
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
COL = 3.5


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def panel(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom")


# ----------------------------------------------------------------- helpers
def pct_ci(b, alpha=0.05):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    return [float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))]


def bca_ci(theta, boot, jack, alpha=0.05):
    boot = np.asarray(boot, float)
    p0 = (np.sum(boot < theta) + 0.5 * np.sum(boot == theta)) / len(boot)
    z0 = stats.norm.ppf(np.clip(p0, 1e-6, 1 - 1e-6))
    jm = jack.mean()
    den = 6.0 * (((jm - jack) ** 2).sum()) ** 1.5
    a = float(((jm - jack) ** 3).sum() / den) if den > 0 else 0.0
    zs = stats.norm.ppf([alpha / 2, 1 - alpha / 2])
    q = stats.norm.cdf(z0 + (z0 + zs) / (1 - a * (z0 + zs)))
    return [float(np.quantile(boot, q[0])), float(np.quantile(boot, q[1]))], float(z0), a


def sd_chi2_ci(s, n):
    return [s * np.sqrt((n - 1) / stats.chi2.ppf(0.975, n - 1)), s * np.sqrt((n - 1) / stats.chi2.ppf(0.025, n - 1))]


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def rowwise_spearman(xb, yb):
    """Spearman per row of (B, n) arrays (average ranks for ties)."""
    rx = stats.rankdata(xb, axis=1); ry = stats.rankdata(yb, axis=1)
    rx = rx - rx.mean(1, keepdims=True); ry = ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(1) / den


def partial_spearman(x, y, z):
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    Z = np.column_stack([np.ones(len(rz)), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1]); n = len(x)
    t = r * np.sqrt((n - 3) / max(1e-12, 1 - r ** 2))
    return r, float(2 * stats.t.sf(abs(t), n - 3))


def descr(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)), median=float(np.median(x)),
                q25=float(np.quantile(x, 0.25)), q75=float(np.quantile(x, 0.75)), min=float(x.min()), max=float(x.max()))


old = json.load(open(os.path.join(CODE, "results", "results.json"), encoding="utf-8"))

# ================================================================= 1. Kendall's W with bootstrap CI
E = np.array([[r["eaurc_test"][s + "_seg"]["eaurc"] for s in SC] for r in R])        # test E-AURC (29 x 6)
Ev = np.array([[r["val_score_selection"][s]["eaurc_val"] for s in SC] for r in R])   # validation E-AURC


def kendall_w(rk, T=None):
    """rk (..., m, n) ranks; T (...,) = sum over raters of sum(t^3 - t) for tie correction."""
    m, n = rk.shape[-2], rk.shape[-1]
    Rj = rk.sum(-2)
    S = ((Rj - Rj.mean(-1, keepdims=True)) ** 2).sum(-1)
    W = 12 * S / (m ** 2 * (n ** 3 - n))
    if T is None:
        return W
    return W, 12 * S / (m ** 2 * (n ** 3 - n) - m * T)


def ties_T(rk):
    out = []
    for row in rk:
        _, c = np.unique(row, return_counts=True)
        out.append(float((c ** 3 - c).sum()))
    return np.array(out)


def w_block(Emat, key):
    rk = np.array([stats.rankdata(row) for row in Emat]); m, n = rk.shape
    T = ties_T(rk)
    W, Wc = kendall_w(rk, T.sum())
    chi2 = m * (n - 1) * W
    rng = np.random.default_rng([SEED, key])
    idx = rng.integers(0, m, (NBOOT, m))
    Wb, Wcb = kendall_w(rk[idx], T[idx].sum(1))
    jack = np.array([kendall_w(np.delete(rk, i, 0)) for i in range(m)])
    bca, z0, a = bca_ci(W, Wb, jack)
    pair = [stats.spearmanr(rk[i], rk[j])[0] for i, j in itertools.combinations(range(m), 2)]
    return dict(W=float(W), W_tie_corrected=float(Wc), n_runs_with_ties=int((T > 0).sum()),
                chi2=float(chi2), df=n - 1, p=float(stats.chi2.sf(chi2, n - 1)),
                ci95_percentile=pct_ci(Wb), ci95_bca=bca, bca_z0=z0, bca_accel=a,
                ci95_percentile_tie_corrected=pct_ci(Wcb),
                boot_mean=float(Wb.mean()), boot_sd=float(Wb.std(ddof=1)),
                jackknife_range=[float(jack.min()), float(jack.max())],
                mean_pairwise_spearman=float(np.mean(pair)),
                mean_pairwise_spearman_from_W=float((m * W - 1) / (m - 1)),
                mean_rank=dict(zip(SC, rk.mean(0).tolist())),
                n_best=dict(zip(SC, [int((Emat.argmin(1) == j).sum()) for j in range(n)])),
                eaurc_mean=dict(zip(SC, Emat.mean(0).tolist())), eaurc_sd=dict(zip(SC, Emat.std(0, ddof=1).tolist())))


res["kendall_w"] = dict(test=w_block(E, 1), validation=w_block(Ev, 2),
                        note="Rows = runs (raters), columns = six deferral scores ranked by E-AURC (lower is better). "
                             "Average ranks for ties; W without tie correction as in analyze.py, tie-corrected value also given. "
                             "Bootstrap resamples whole runs (duplicates included), so the percentile CI is slightly optimistic "
                             "near the upper bound; BCa uses jackknife acceleration.")
res["kendall_w"]["check_vs_results_json"] = dict(W_paper=old["ranking"]["W"], W_here=res["kendall_w"]["test"]["W"],
                                                 chi2_paper=old["ranking"]["chi2"], p_paper=old["ranking"]["p"])

# ================================================================= 2. validation -> test transfer
# exact null of Spearman for n = 6 items
perm_rho = np.array([stats.spearmanr(np.arange(6), p)[0] for p in itertools.permutations(range(6))])
rho_run = np.array([stats.spearmanr(Ev[i], E[i])[0] for i in range(N)])
crit = float(np.min(perm_rho[[np.mean(perm_rho >= v) <= 0.05 for v in perm_rho]]))
per_run = dict(descr(rho_run), values=dict(zip(NAMES, rho_run.tolist())),
               value_counts={f"{k:.3f}": v for k, v in sorted(Counter(np.round(rho_run, 3)).items())},
               n_identical_ranking=int(np.sum(np.isclose(rho_run, 1.0))),
               n_ge_critical=int(np.sum(rho_run >= crit - 1e-12)), critical_rho_one_sided_005=crit,
               null_p_of_median=float(np.mean(perm_rho >= np.median(rho_run) - 1e-12)),
               note="Spearman between the validation and test E-AURC vectors of the six scores within each run (n = 6 items); "
                    "null distribution exact over the 720 permutations.")
rng = np.random.default_rng([SEED, 3]); idx = rng.integers(0, N, (NBOOT, N))
per_score = {}
pv = []
for j, s in enumerate(SC):
    rr, pp = stats.spearmanr(Ev[:, j], E[:, j]); pv.append(pp)
    bb = rowwise_spearman(Ev[idx, j], E[idx, j])
    per_score[s] = dict(rho=float(rr), p=float(pp), ci95=pct_ci(bb), val_mean=float(Ev[:, j].mean()), test_mean=float(E[:, j].mean()),
                        val_sd=float(Ev[:, j].std(ddof=1)), test_sd=float(E[:, j].std(ddof=1)))
for s, a in zip(SC, holm(pv)):
    per_score[s]["p_holm"] = float(a)
vb, tb = Ev.argmin(1), E.argmin(1)
disc = []
for i in np.where(vb != tb)[0]:
    disc.append(dict(run=NAMES[i], val_best=SC[vb[i]], test_best=SC[tb[i]], test_eaurc_val_best=float(E[i, vb[i]]),
                     test_eaurc_test_best=float(E[i, tb[i]]), regret=float(E[i, vb[i]] - E[i, tb[i]]),
                     regret_rel=float((E[i, vb[i]] - E[i, tb[i]]) / E[i, tb[i]]), stop_epoch=float(STOP[i])))
regret = E[np.arange(N), vb] - E.min(1)
mr_v = np.array([stats.rankdata(r_) for r_ in Ev]).mean(0); mr_t = np.array([stats.rankdata(r_) for r_ in E]).mean(0)
selected = Counter(r.get("selected_score") for r in R)
res["transfer"] = dict(per_run_spearman=per_run, per_score_across_runs=per_score,
                       val_best_is_test_best=int((vb == tb).sum()), n_runs=N,
                       val_best_counts=dict(Counter(SC[i] for i in vb)), test_best_counts=dict(Counter(SC[i] for i in tb)),
                       discordant_runs=disc, regret_all_runs=descr(regret),
                       mean_rank_val=dict(zip(SC, mr_v.tolist())), mean_rank_test=dict(zip(SC, mr_t.tolist())),
                       spearman_of_mean_ranks=float(stats.spearmanr(mr_v, mr_t)[0]),
                       selected_score_counts=dict(selected),
                       note="Regret = test E-AURC of the validation-best score minus the best test E-AURC in the same run.")

# ================================================================= 3. risk-coverage across runs
X = np.array([[r["rc_test"][c]["dice"] for c in COVS] for r in R])
XA = np.array([[r["rc_test"][c]["dice_agg"] for c in COVS] for r in R])
F = np.array([[r["rc_test"][c]["fail20"] for c in COVS] for r in R])
NC = np.array([[r["rc_test"][c]["n"] for c in COVS] for r in R])
assert (NC == NC[0]).all()
rng = np.random.default_rng([SEED, 4]); idx = rng.integers(0, N, (NBOOT, N))
Xb = X[idx]                                   # (B, N, 8)
sdb = Xb.std(1, ddof=1); mb = Xb.mean(1)
ratio_b = sdb / sdb[:, [0]]
rc = {}
for j, c in enumerate(COVS):
    x = X[:, j]; s = x.std(ddof=1)
    f = F[:, j]
    rc[c] = dict(n_images=int(NC[0, j]), mean=float(x.mean()), mean_ci95=pct_ci(mb[:, j]), sd=float(s),
                 sd_ci95_boot=pct_ci(sdb[:, j]), sd_ci95_chi2=[float(v) for v in sd_chi2_ci(s, N)],
                 sd_ratio_to_full=float(s / X[:, 0].std(ddof=1)), sd_ratio_ci95_boot=pct_ci(ratio_b[:, j]),
                 min=float(x.min()), max=float(x.max()), range=float(x.max() - x.min()), cv_pct=float(100 * s / x.mean()),
                 dice_agg_mean=float(XA[:, j].mean()), dice_agg_sd=float(XA[:, j].std(ddof=1)),
                 fail20=dict(mean=float(f.mean()), sd=float(f.std(ddof=1)), min=int(f.min()), max=int(f.max()),
                             total=int(f.sum()), runs_with_zero=int((f == 0).sum()), counts=dict(Counter(int(v) for v in f))))
res["risk_coverage"] = dict(per_coverage=rc, coverages=COVS,
                            check_vs_results_json=dict(dice75_sd_paper=next(s for s in old["spectrum"] if s["key"] == "dice75")["sd"],
                                                       dice75_sd_here=rc["75"]["sd"]),
                            note="Selective Dice = per-image mean Dice of the round(c*101) images with the lowest band-fraction score "
                                 "(rc_test). SD is across the 29 runs. sd_ratio_to_full = SD(c)/SD(100%) with a paired bootstrap CI. "
                                 "fail20 = number of retained images with Dice < 20%.")

# ================================================================= 4. empty predictions
n = N_TEST
e = np.array([int(round(r["empty_pct"] * n / 100)) for r in R])
w15_e = np.array([sum(w["empty"] for w in r["worst15"]) for r in R])
assert np.allclose(np.array([r["empty_pct"] for r in R]), 100 * e / n, atol=0.006)
EB = E[:, SC.index("band_frac")]; EI = E[:, SC.index("inv_area")]
rho_bf = np.array([r["rho_test"]["band_frac"] for r in R])
dice = np.array([r["dice_img"] for r in R]); nfail = np.array([r["n_fail20"] for r in R], float)

# (a) does the logged band-fraction score of every empty prediction exceed all non-empty scores? (from worst15)
rule = []
for nm, r in zip(NAMES, R):
    w = r["worst15"]; emp = [x["u"] for x in w if x["empty"]]; ne = [x["u"] for x in w if not x["empty"]]
    best_u = min(r["rho_test"], key=r["rho_test"].get)
    if not emp:
        st = "no_empty_prediction"
    elif best_u != "band_frac":
        st = "not_checkable_logged_score_is_" + best_u
    elif min(emp) > max(ne) and abs(min(emp) / max(ne) - 1.05) < 2e-3:
        st = "verified_u_equals_1.05_x_max_nonempty"
    elif min(emp) > max(ne) and len(emp) > 1 and max(emp) == min(emp):
        st = "consistent_identical_scores_above_all_logged_nonempty"
    elif min(emp) > max(ne):
        st = "consistent_above_all_logged_nonempty"
    else:
        st = "VIOLATED"
    rule.append(dict(run=nm, n_empty=int(len(emp)), status=st,
                     u_empty_over_max_logged_nonempty=(float(min(emp) / max(ne)) if emp and best_u == "band_frac" else None)))
code_check = None
if os.path.isdir(NB_REPO):
    hits = {}
    for dp, _, fs in os.walk(NB_REPO):
        for f_ in fs:
            if f_ in D["runs29"]:
                txt = open(os.path.join(dp, f_), encoding="utf-8", errors="ignore").read()
                hits[f_] = "_bf[_empty] = _bf[~_empty].max() * 1.05" in txt
    code_check = dict(n_notebooks_found=len(hits), n_with_rule=int(sum(hits.values())),
                      missing=[k for k in NAMES if k not in hits])

# (b) exact identity: empties are last both in the band-fraction order and in the oracle order (risk = 1),
#     so they add no excess area: E-AURC on the non-empty predictions = n/(n-e) * E-AURC.  Same for inv_area
#     (1/(0+1e-3) = 1000 exceeds every non-empty value).
EB_ne = EB * n / (n - e); EI_ne = EI * n / (n - e)


def f_random(m, k):
    """E[sum_{q=j}^{j+B_j-1} 1/q] for the j-th non-empty item when k empties are inserted at uniformly random positions."""
    nn = m + k; out = np.zeros(m)
    for j in range(1, m + 1):
        tot = 0.0; ps = 0.0
        for b in range(k + 1):
            p = comb(j - 1 + b, b) * comb(nn - j - b, k - b) / comb(nn, k)
            ps += p; tot += p * sum(1.0 / q for q in range(j, j + b))
        assert abs(ps - 1) < 1e-9
        out[j - 1] = tot
    return out


def f_first(m, k):
    return np.array([sum(1.0 / q for q in range(j, j + k)) for j in range(1, m + 1)])


def alloc_bounds(f, dsum):
    """min / max of sum_j d_j f_j subject to sum_j d_j = dsum, 0 <= d_j <= 1 (order of the d_j unknown)."""
    fs = np.sort(f); k = int(np.floor(dsum)); fr = dsum - k
    lo = fs[:k].sum() + (fr * fs[k] if k < len(fs) else 0.0)
    fd = fs[::-1]
    hi = fd[:k].sum() + (fr * fd[k] if k < len(fd) else 0.0)
    return float(lo), float(hi)


def aurc_seq(r):
    return float((np.cumsum(r) / np.arange(1, len(r) + 1)).mean())


# self-tests of the two identities on synthetic data (fixed seed)
rng_t = np.random.default_rng([SEED, 99])
for k_emp in (1, 2, 3):
    m_ = 14; d_ = rng_t.uniform(0.2, 1.0, m_); risk_ne = 1 - d_; nn = m_ + k_emp
    orc_ne = aurc_seq(np.sort(risk_ne)); full_end = np.concatenate([risk_ne, np.ones(k_emp)])
    E_full = aurc_seq(full_end) - aurc_seq(np.sort(full_end)); E_ne_ = aurc_seq(risk_ne) - orc_ne
    assert abs(E_ne_ - E_full * nn / m_) < 1e-12
    deltas = []
    for pos in itertools.combinations(range(nn), k_emp):
        seq = np.empty(nn); mask = np.zeros(nn, bool); mask[list(pos)] = True
        seq[mask] = 1.0; seq[~mask] = risk_ne
        deltas.append(aurc_seq(seq) - aurc_seq(full_end))
    assert abs(np.mean(deltas) - (d_ * f_random(m_, k_emp)).sum() / nn) < 1e-12
    # f_random does not depend on j: it equals H_n - H_m, so the random-insertion change is exact, (sum d / n)(H_n - H_m)
    assert np.allclose(f_random(m_, k_emp), sum(1.0 / q for q in range(m_ + 1, nn + 1)), atol=1e-12)
    first = np.concatenate([np.ones(k_emp), risk_ne])
    assert abs((aurc_seq(first) - aurc_seq(full_end)) - (d_ * f_first(m_, k_emp)).sum() / nn) < 1e-12

rows = []
second = np.array([np.min(np.delete(E[i], SC.index("band_frac"))) for i in range(N)])
second_name = [SC[[j for j in range(6) if j != SC.index("band_frac")][int(np.argmin(np.delete(E[i], SC.index("band_frac"))))]] for i in range(N)]
for i in range(N):
    m_ = n - e[i]; dsum = n * dice[i] / 100.0          # sum of non-empty Dice (fraction units); empties have Dice 0
    if e[i] == 0:
        rlo = rhi = flo = fhi = 0.0
    else:
        rlo, rhi = [v / n for v in alloc_bounds(f_random(m_, e[i]), dsum)]
        assert abs(rlo - rhi) < 1e-12 and abs(rhi - dsum / n * sum(1.0 / q for q in range(m_ + 1, n + 1))) < 1e-12
        flo, fhi = [v / n for v in alloc_bounds(f_first(m_, e[i]), dsum)]
    rows.append(dict(run=NAMES[i], n_empty=int(e[i]), eaurc=float(EB[i]), eaurc_nonempty=float(EB_ne[i]),
                     delta_random_insert=[rlo, rhi], eaurc_random_insert_upper=float(EB[i] + rhi),
                     delta_ranked_most_confident=[flo, fhi], second_best_test_eaurc=float(second[i]), second_best_score=second_name[i],
                     still_first_if_random_insert=bool(EB[i] + rhi < second[i]), first_now=bool(EB[i] < second[i])))
dr_lo = np.array([r_["delta_random_insert"][0] for r_ in rows]); dr_hi = np.array([r_["delta_random_insert"][1] for r_ in rows])
df_lo = np.array([r_["delta_ranked_most_confident"][0] for r_ in rows]); df_hi = np.array([r_["delta_ranked_most_confident"][1] for r_ in rows])
pos = e > 0

# (c) gross failures among non-empty predictions caught by deferral (exact from rc_test, empties are deferred first)
cap = {}
for j, c in enumerate(COVS[1:], start=1):
    ndef = n - NC[0, j]
    assert (ndef >= e).all()
    Fne = F[:, 0] - e; Rc = F[:, j]
    assert (Rc <= Fne).all()
    caught = Fne - Rc; exp_rand = Fne * (ndef - e) / (n - e); orc = np.minimum(Fne, ndef - e)
    cap[c] = dict(n_deferred=int(ndef), nonempty_failures_total=int(Fne.sum()), caught_total=int(caught.sum()),
                  random_expected_total=float(exp_rand.sum()), oracle_total=int(orc.sum()),
                  capture_rate=float(caught.sum() / Fne.sum()), random_rate=float(exp_rand.sum() / Fne.sum()),
                  oracle_rate=float(orc.sum() / Fne.sum()),
                  runs_caught_gt_random=int((caught > exp_rand + 1e-12).sum()), runs_caught_lt_random=int((caught < exp_rand - 1e-12).sum()))

sp = {}
for lab, y in [("eaurc_band_frac", EB), ("rho_test_band_frac", rho_bf), ("eaurc_band_frac_nonempty", EB_ne),
               ("dice_img", dice), ("n_fail20", nfail), ("stop_epoch", STOP)] + [("eaurc_" + s, E[:, j]) for j, s in enumerate(SC) if s != "band_frac"]:
    rr, pp = stats.spearmanr(e, y); sp[lab] = dict(rho=float(rr), p=float(pp))
pr_e, pp_e = partial_spearman(e, EB, dice); pr_r, pp_r = partial_spearman(e, rho_bf, dice)
res["empty_predictions"] = dict(
    n_empty_counts=dict(Counter(int(v) for v in e)), empty_pct=descr(100 * e / n), n_empty_per_run=dict(zip(NAMES, e.tolist())),
    worst15_empty_count_matches=bool((w15_e == e).all()),
    n_empty_early_mean=float(e[EARLY].mean()), n_empty_late_mean=float(e[~EARLY].mean()),
    n_empty_regime_mwu_p=float(stats.mannwhitneyu(e[EARLY], e[~EARLY]).pvalue),
    spearman_with_n_empty=sp,
    partial_spearman_given_dice=dict(eaurc_band_frac=dict(rho=pr_e, p=pp_e), rho_test_band_frac=dict(rho=pr_r, p=pp_r)),
    rule_check_worst15=dict(status_counts=dict(Counter(x["status"] for x in rule)), per_run=rule),
    rule_check_notebook_code=code_check,
    nonempty_identity=dict(
        statement="With empties ranked last by the score and by the oracle (risk 1), E-AURC restricted to non-empty predictions "
                  "equals n/(n-e) x E-AURC; the empties contribute zero excess area. Exact for band_frac and inv_area.",
        band_frac_eaurc=descr(EB), band_frac_eaurc_nonempty=descr(EB_ne),
        band_frac_rel_change_mean_pct=float(100 * np.mean(EB_ne / EB - 1)),
        inv_area_eaurc=descr(EI), inv_area_eaurc_nonempty=descr(EI_ne)),
    counterfactual_band_frac=dict(
        statement="Change of band_frac test E-AURC if its e empty predictions were inserted at uniformly random positions "
                  "(expected value) instead of last: exact, Delta = (sum of non-empty Dice / n) * (H_n - H_(n-e)), which does not "
                  "depend on the unknown order (= Dice/100/n per run for e = 1; verified by enumeration on synthetic data). "
                  "If ranked as most confident instead: only bounds, using the sum of non-empty Dice. "
                  "Other scores are kept at their observed E-AURC.",
        runs_with_empty=int(pos.sum()),
        delta_random_insert_lower=descr(dr_lo[pos]), delta_random_insert_upper=descr(dr_hi[pos]),
        delta_random_insert_upper_all_runs_mean=float(dr_hi.mean()),
        eaurc_random_insert_upper_all_runs=descr(EB + dr_hi),
        delta_ranked_most_confident_lower=descr(df_lo[pos]), delta_ranked_most_confident_upper=descr(df_hi[pos]),
        band_frac_first_now=int(sum(r_["first_now"] for r_ in rows)),
        band_frac_still_first_if_random_insert=int(sum(r_["still_first_if_random_insert"] for r_ in rows)),
        second_best_eaurc=descr(second), per_run=rows),
    nonempty_failure_capture=dict(per_coverage=cap,
        statement="From rc_test fail20: empties (Dice 0, maximal score) are deferred first; the remaining deferrals are compared "
                  "with random deferral among non-empty predictions (hypergeometric expectation) and with an oracle."),
    not_checkable_without_per_image_scores=[
        "where the other five scores (epistemic, entropy, tta_disag, edl_cls) place empty predictions, hence a like-for-like comparison "
        "in which every score receives the same empty rule or all empties are removed",
        "the test Spearman rho of band_frac restricted to non-empty predictions",
        "the validation-side effect (number of empty validation predictions is not logged), so the share of the validation "
        "E-AURC advantage due to the rule is unknown",
        "for run aaaaa5 (1) the logged per-image score is epistemic, so the rule cannot be verified from its output"])

# ================================================================= 5. best-of-k
def arr(fn):
    out = []
    for r in R:
        try:
            v = fn(r)
        except (KeyError, TypeError):
            v = None
        out.append(np.nan if v is None else float(v))
    return np.array(out)


M = {"dice": arr(lambda r: r["dice_img"]), "dice_agg": arr(lambda r: r["dice_agg"]), "hd95": arr(lambda r: r["hd95_px"]),
     "auc": arr(lambda r: r["auc"]), "acc": arr(lambda r: r["acc"]), "ece_raw": arr(lambda r: r["ece_raw"]),
     "ece_cal": arr(lambda r: r["ece_cal"]), "eaurc": arr(lambda r: r["eaurc_test"]["band_frac_seg"]["eaurc"]),
     "dice75": arr(lambda r: r["rc_test"]["75"]["dice"]), "fnr": arr(lambda r: r["crc_fnr_test"])}
BK = [("dice", "Dice (%)", True), ("dice_agg", "Aggregate Dice (%)", True), ("hd95", "HD95 (px)", False), ("auc", "AUC", True),
      ("acc", "Accuracy (%)", True), ("ece_raw", "ECE raw", False), ("ece_cal", "ECE after temperature", False),
      ("eaurc", "E-AURC", False), ("dice75", "Selective Dice@75% (%)", True), ("fnr", "CRC FNR", False)]
KS = [3, 5, 10]


def w_max(Nn, k):   # weights on ascending order statistics, estimator of E[max of k]
    return np.array([comb(i - 1, k - 1) for i in range(1, Nn + 1)], float) / comb(Nn, k)


def w_min(Nn, k):   # estimator of E[min of k]
    return np.array([comb(Nn - i, k - 1) for i in range(1, Nn + 1)], float) / comb(Nn, k)


def e_k(k):
    xs = np.linspace(-8, 8, 20001)
    return float(np.trapezoid(xs * k * stats.norm.pdf(xs) * stats.norm.cdf(xs) ** (k - 1), xs))


EK = {k: e_k(k) for k in KS}
bk = []
for kb, (key, lab, larger) in enumerate(BK):
    x = M[key][~np.isnan(M[key])]; Nn = len(x); xs = np.sort(x); mu = x.mean(); sd = x.std(ddof=1)
    rng = np.random.default_rng([SEED, 10 + kb]); idx = rng.integers(0, Nn, (NBOOT, Nn))
    xb = np.sort(x[idx], 1); mub = xb.mean(1)
    entry = dict(key=key, label=lab, direction="higher_is_better" if larger else "lower_is_better",
                 estimand="E[max(M_1..M_k)]" if larger else "E[min(M_1..M_k)]", n_runs=Nn, mean=float(mu), sd=float(sd), per_k={})
    paper_infl = next(b for b in old["best_of_k"] if b["key"] == key)["infl"]
    for k in KS:
        w = w_max(Nn, k) if larger else w_min(Nn, k)
        Bk = float(w @ xs); Ik = Bk - mu
        Ib = xb @ w - mub
        lo, hi = pct_ci(Ib)
        jack = np.array([(w_max(Nn - 1, k) if larger else w_min(Nn - 1, k)) @ np.sort(np.delete(x, i)) - np.delete(x, i).mean()
                         for i in range(Nn)])
        ext = int(np.argmax(x) if larger else np.argmin(x))
        chi = sd_chi2_ci(sd, Nn)
        sgn = 1.0 if larger else -1.0
        entry["per_k"][str(k)] = dict(
            B_k=Bk, I_k=Ik, I_k_ci95=[lo, hi], I_k_rel_mean_pct=float(100 * Ik / abs(mu)),
            I_k_ci95_rel_mean_pct=[float(100 * lo / abs(mu)), float(100 * hi / abs(mu))],
            I_k_over_sd=float(Ik / sd * sgn), I_k_over_sd_ci95=pct_ci(sgn * Ib / xb.std(1, ddof=1)),
            gaussian_e_k=EK[k], gaussian_I_k=float(sgn * sd * EK[k]),
            gaussian_I_k_ci95_from_sd_chi2=sorted([float(sgn * chi[0] * EK[k]), float(sgn * chi[1] * EK[k])]),
            rel_ci_width=float((hi - lo) / abs(Ik)), boot_sd=float(Ib.std(ddof=1)), boot_mean=float(Ib.mean()),
            boot_bias_magnitude_rel_pct=float(100 * (abs(Ib.mean()) - abs(Ik)) / abs(Ik)),
            weight_on_most_extreme_run=float(k / Nn), weight_on_3_most_extreme_runs=float(np.sort(w)[-3:].sum()),
            n_runs_with_nonzero_weight=int((w > 0).sum()),
            jackknife_I_k_range=[float(jack.min()), float(jack.max())],
            I_k_without_most_extreme_run=float(jack[ext]),
            I_k_magnitude_change_without_most_extreme_run_pct=float(100 * (abs(jack[ext]) - abs(Ik)) / abs(Ik)),
            matches_results_json=bool(abs(abs(Ik) - paper_infl[k - 1]) < 1e-9))
    bk.append(entry)
res["best_of_k"] = dict(
    metrics=bk, ks=KS,
    formulas=dict(max="B_k^max = C(N,k)^-1 sum_{i=k}^{N} C(i-1,k-1) M_(i), unbiased for E[max(M_1..M_k)]",
                  min="B_k^min = C(N,k)^-1 sum_{i=1}^{N-k+1} C(N-i,k-1) M_(i), unbiased for E[min(M_1..M_k)]",
                  inflation="I_k = B_k - mean (signed: positive for higher-is-better, negative for lower-is-better)",
                  order="M_(1) <= ... <= M_(N) ascending order statistics"),
    note="Bootstrap resamples the runs and recomputes the U-statistic and the mean on each resample. For k close to N the estimator "
         "puts weight k/N on the single most extreme run, and the bootstrap of extreme order statistics is unreliable; the CI at k=10 "
         "is indicative only. Gaussian reference: I_k = sigma * e_k with the chi-square CI of sigma.")

# ================================================================= 6. figure
cov = np.array([int(c) for c in COVS], float)
mean_c = X.mean(0); sd_c = X.std(0, ddof=1); mn_c = X.min(0); mx_c = X.max(0)
sd_lo = np.array([rc[c]["sd_ci95_boot"][0] for c in COVS]); sd_hi = np.array([rc[c]["sd_ci95_boot"][1] for c in COVS])
fig, axs = plt.subplots(2, 1, figsize=(COL, 3.25), sharex=True, gridspec_kw=dict(height_ratios=[2.05, 1], hspace=0.16))
ax = axs[0]
ax.fill_between(cov, mn_c, mx_c, color=BLUE, alpha=0.12, lw=0, label=f"min–max over {N} runs")
ax.plot(cov, mn_c, color=BLUE, lw=0.5, alpha=0.55); ax.plot(cov, mx_c, color=BLUE, lw=0.5, alpha=0.55)
ax.fill_between(cov, mean_c - sd_c, mean_c + sd_c, color=BLUE, alpha=0.32, lw=0, label="mean ± 1 SD across runs")
ax.plot(cov, mean_c, color=BLUE, lw=1.2, marker="o", ms=3.0, mec="white", mew=0.4, label="mean selective Dice")
ax.set_ylabel("Selective Dice, per image (%)")
ax.legend(loc="lower left", handlelength=1.4)
panel(ax, "(a)")
ax = axs[1]
ax.plot(cov, sd_c, color=ORANGE, lw=0.8)
ax.errorbar(cov, sd_c, yerr=[sd_c - sd_lo, sd_hi - sd_c], fmt="o", color=ORANGE, ms=3.0, mec="white", mew=0.4,
            elinewidth=0.8, capsize=1.6, capthick=0.6, label="SD across runs, 95% bootstrap CI")
ax.set_ylabel("SD across runs\n(Dice points)")
ax.set_xlabel("Coverage (% of test images retained)")
ax.set_xticks(cov); ax.set_xlim(57.5, 102.5)
ax.set_ylim(0, max(sd_hi) * 1.5); ax.set_yticks([0, 1, 2])
ax.legend(loc="upper right", handlelength=1.0)
panel(ax, "(b)")
save(fig, "riskcoverage_bands")
res["figure"] = dict(pdf="figures/analysis/riskcoverage_bands.pdf", png="figures/analysis/riskcoverage_bands.png",
                     caption_data="(a) mean selective Dice vs coverage, band = mean +/- 1 SD across 29 runs, light band = min-max envelope; "
                                  "(b) SD across runs per coverage with 95% bootstrap CI (10,000 run resamples).")


# ================================================================= write
def tojson(o):
    if isinstance(o, dict):
        return {str(k): tojson(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tojson(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return o


json.dump(tojson(res), open(OUT_JSON, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ----------------------------------------------------------------- console summary
kt, kv = res["kendall_w"]["test"], res["kendall_w"]["validation"]
print(f"W test {kt['W']:.4f} perc {kt['ci95_percentile']} bca {kt['ci95_bca']} tiecorr {kt['W_tie_corrected']:.4f} ties {kt['n_runs_with_ties']}")
print(f"W val  {kv['W']:.4f} perc {kv['ci95_percentile']} bca {kv['ci95_bca']}")
print("paper W", old["ranking"]["W"], "mean ranks test", kt["mean_rank"])
pr = res["transfer"]["per_run_spearman"]
print("per-run val-test rho:", {k: pr[k] for k in ["mean", "median", "min", "max", "q25", "q75", "n_identical_ranking", "n_ge_critical", "critical_rho_one_sided_005"]}, pr["value_counts"])
for s in SC:
    ps = res["transfer"]["per_score_across_runs"][s]
    print(f"  {s:10s} rho {ps['rho']:+.3f} p {ps['p']:.2g} holm {ps['p_holm']:.2g} ci {np.round(ps['ci95'], 3)}")
print("val-best==test-best", res["transfer"]["val_best_is_test_best"], res["transfer"]["discordant_runs"])
print("regret", res["transfer"]["regret_all_runs"])
for c in COVS:
    q = rc[c]
    print(f"cov {c}: mean {q['mean']:.2f} sd {q['sd']:.3f} boot {np.round(q['sd_ci95_boot'], 3)} chi2 {np.round(q['sd_ci95_chi2'], 3)} "
          f"ratio {q['sd_ratio_to_full']:.2f} {np.round(q['sd_ratio_ci95_boot'], 2)} range {q['min']:.2f}-{q['max']:.2f} "
          f"fail20 mean {q['fail20']['mean']:.2f} sd {q['fail20']['sd']:.2f} [{q['fail20']['min']},{q['fail20']['max']}] zero {q['fail20']['runs_with_zero']}")
ep = res["empty_predictions"]
print("empties", ep["n_empty_counts"], "early/late mean", ep["n_empty_early_mean"], ep["n_empty_late_mean"], ep["n_empty_regime_mwu_p"])
print("spearman", json.dumps(ep["spearman_with_n_empty"]))
print("partial", ep["partial_spearman_given_dice"])
print("rule", ep["rule_check_worst15"]["status_counts"], ep["rule_check_notebook_code"])
print("nonempty", {k: ep["nonempty_identity"][k] for k in ["band_frac_eaurc", "band_frac_eaurc_nonempty", "band_frac_rel_change_mean_pct"]})
cf = ep["counterfactual_band_frac"]
print("cf", {k: cf[k] for k in cf if k not in ("per_run", "statement")})
for c in COVS[1:]:
    print("capture", c, ep["nonempty_failure_capture"]["per_coverage"][c])
for b in bk:
    for k in KS:
        q = b["per_k"][str(k)]
        print(f"{b['key']:9s} k={k:2d} I={q['I_k']:+.4f} ci [{q['I_k_ci95'][0]:+.4f},{q['I_k_ci95'][1]:+.4f}] rel% {q['I_k_rel_mean_pct']:+.2f} "
              f"sdU {q['I_k_over_sd']:.3f} {np.round(q['I_k_over_sd_ci95'], 2)} gauss {q['gaussian_I_k']:+.4f} relW {q['rel_ci_width']:.2f} "
              f"jk {np.round(q['jackknife_I_k_range'], 4)} woext {q['I_k_without_most_extreme_run']:+.4f} "
              f"({q['I_k_magnitude_change_without_most_extreme_run_pct']:+.1f}%) bootbias {q['boot_bias_magnitude_rel_pct']:+.1f}% "
              f"match {q['matches_results_json']}")
print("written", OUT_JSON)
