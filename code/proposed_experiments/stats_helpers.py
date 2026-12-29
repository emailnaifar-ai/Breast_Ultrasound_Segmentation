"""Small statistics helpers shared by the E1, E2 and E4 analysis scripts (numpy + scipy only)."""
import itertools

import numpy as np
from scipy import stats


def holm(pvals):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_summary(d, rng, n_boot=10000, conf=0.95):
    """Mean of paired differences with t and bootstrap-percentile CIs, paired t, Wilcoxon and an
    exact (n <= 16) or Monte-Carlo sign-flip permutation p-value."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    out = {"n": n, "mean": float(d.mean()) if n else np.nan, "sd": float(d.std(ddof=1)) if n > 1 else np.nan}
    if n < 2:
        return out
    se = d.std(ddof=1) / np.sqrt(n)
    tq = stats.t.ppf(0.5 + conf / 2, n - 1)
    out["ci_t"] = [float(d.mean() - tq * se), float(d.mean() + tq * se)]
    out["p_t"] = float(stats.ttest_1samp(d, 0.0).pvalue) if se > 0 else (1.0 if d.mean() == 0 else 0.0)
    bm = rng.choice(d, (n_boot, n), replace=True).mean(1)
    out["ci_boot"] = [float(np.percentile(bm, 50 - conf * 50)), float(np.percentile(bm, 50 + conf * 50))]
    nz = d[d != 0]
    out["p_wilcoxon"] = float(stats.wilcoxon(d, zero_method="zsplit").pvalue) if len(nz) >= 1 else 1.0
    out["p_signflip"] = sign_flip_p(d, rng)
    return out


def sign_flip_p(d, rng, n_mc=20000):
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    if n <= 16:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    else:
        signs = rng.choice([-1.0, 1.0], (n_mc, n))
    null = np.abs((signs * d).mean(1))
    return float((null >= obs - 1e-12).mean())


def pitman_morgan(x, y):
    """Pitman-Morgan test of equal variances for PAIRED samples: correlation between X+Y and X-Y.
    Returns variance ratio s_x^2/s_y^2, r(S,D), t statistic, df, two-sided p."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return {"n": n, "p": np.nan}
    s, d = x + y, x - y
    if s.std() == 0 or d.std() == 0:
        return {"n": n, "var_ratio": float(x.var(ddof=1) / y.var(ddof=1)) if y.var(ddof=1) > 0 else np.nan,
                "r_sd": 0.0, "t": 0.0, "df": n - 2, "p": 1.0}
    r = np.corrcoef(s, d)[0, 1]
    t = r * np.sqrt((n - 2) / max(1e-300, 1 - r ** 2))
    return {"n": n, "var_ratio": float(x.var(ddof=1) / y.var(ddof=1)), "sd_x": float(x.std(ddof=1)),
            "sd_y": float(y.std(ddof=1)), "r_xy": float(np.corrcoef(x, y)[0, 1]), "r_sd": float(r),
            "t": float(t), "df": n - 2, "p": float(2 * stats.t.sf(abs(t), n - 2))}


def boot_sd_ratio_paired(x, y, rng, n_boot=10000):
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x)
    idx = rng.integers(0, n, (n_boot, n))
    sx = x[idx].std(1, ddof=1); sy = y[idx].std(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = sx / sy
    r = r[np.isfinite(r)]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [np.nan, np.nan]


def boot_sd_ratio_indep(x, y, rng, n_boot=10000):
    x = np.asarray(x, float); y = np.asarray(y, float)
    sx = x[rng.integers(0, len(x), (n_boot, len(x)))].std(1, ddof=1)
    sy = y[rng.integers(0, len(y), (n_boot, len(y)))].std(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = sx / sy
    r = r[np.isfinite(r)]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))] if len(r) else [np.nan, np.nan]


def welch(x, y, conf=0.95):
    """Difference of means x - y with Welch CI and p."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se > 0 else np.inf
    diff = x.mean() - y.mean()
    tq = stats.t.ppf(0.5 + conf / 2, df)
    p = float(stats.ttest_ind(x, y, equal_var=False).pvalue) if se > 0 else np.nan
    return {"diff": float(diff), "ci": [float(diff - tq * se), float(diff + tq * se)], "df": float(df), "p": p}


def brown_forsythe(*groups):
    return float(stats.levene(*groups, center="median").pvalue)
