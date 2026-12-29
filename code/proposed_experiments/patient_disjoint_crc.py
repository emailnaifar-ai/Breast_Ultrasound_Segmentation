"""Recalibration of the conformal threshold on external data with patient-disjoint draws.

recalibrate(...) draws whole patients in random order until k images are reached, calibrates lambda on the first k images,
and evaluates the FNR only on patients that contribute no image to the draw. Patient identifiers:
  BUS-BRA   column of the metadata file distributed with the dataset;
  BUS-UCLM  four-letter prefix of the file name (check against the dataset documentation before use).

Inputs of an evaluation session: fnr[t, i], the false-negative rate of image i at threshold grid[t], and patient[i].
Running this file executes a self-test on synthetic curves:  python patient_disjoint_crc.py
"""
import re

import numpy as np

GRID = np.round(np.arange(0.02, 0.981, 0.02), 2)


def patient_id(dataset, name, table=None):
    """Patient identifier of an image. `table` maps image names to patients (BUS-BRA)."""
    if dataset == "BUS-UCLM":
        m = re.match(r"([A-Za-z]{4})(?=[_\-\d])", name)
        if m is None:
            raise ValueError(f"unexpected BUS-UCLM file name: {name}")
        return m.group(1).upper()
    if table is None:
        raise ValueError("a table image -> patient is required")
    return table[name]


def crc_threshold(fnr_cal, grid=GRID, alpha=0.10):
    """Largest grid value whose corrected mean loss is at most alpha (Eq. 1 of the article, B = 1)."""
    n = fnr_cal.shape[1]
    ok = np.where((n * fnr_cal.mean(1) + 1.0) / (n + 1) <= alpha)[0]
    return int(ok[-1]) if len(ok) else 0


def draw(patient, k, rng):
    """Calibration images (k images from whole patients drawn at random) and evaluation images (other patients only)."""
    patient = np.asarray(patient)
    cal = []
    for p in rng.permutation(np.unique(patient)):
        cal.extend(np.where(patient == p)[0].tolist())
        if len(cal) >= k:
            break
    cal = np.array(cal[:k])
    ev = np.where(~np.isin(patient, np.unique(patient[cal])))[0]
    assert not set(patient[cal]) & set(patient[ev])
    return cal, ev


def recalibrate(fnr, patient, sizes=(10, 20, 40, 80), alpha=0.10, n_draws=20, seed=42, grid=GRID):
    """Realized FNR, lambda, and number of evaluation images over n_draws patient-disjoint draws for each k."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in sizes:
        f, lam, n_ev = [], [], []
        for _ in range(n_draws):
            cal, ev = draw(patient, k, rng)
            t = crc_threshold(fnr[:, cal], grid, alpha)
            f.append(fnr[t, ev].mean()); lam.append(grid[t]); n_ev.append(len(ev))
        rows.append(dict(k=k, fnr=float(np.mean(f)), fnr_sd=float(np.std(f, ddof=1)), lam=float(np.mean(lam)),
                         n_eval_min=int(min(n_ev))))
    return rows


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n_pat = 38
    patient = np.repeat([f"P{i:03d}" for i in range(n_pat)], rng.integers(1, 15, n_pat))
    level = np.repeat(rng.normal(0, 1.0, n_pat), np.unique(patient, return_counts=True)[1]) + rng.normal(0, 0.5, len(patient))
    fnr = 1 / (1 + np.exp(-(6 * (GRID[:, None] - 0.9) + level[None, :])))
    assert np.all(np.diff(fnr, axis=0) >= 0)
    for r in recalibrate(fnr, patient):
        print(r)
    assert patient_id("BUS-UCLM", "ABCD_012.png") == "ABCD"
    print("self-test passed: calibration and evaluation patients are disjoint in every draw")
