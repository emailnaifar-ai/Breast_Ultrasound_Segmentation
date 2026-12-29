"""Mock harness: executes the E1 and E3 notebook cells outside Kaggle, without torch or data.

The notebook functions that the cells call and that only need numpy/scipy (compute_ece,
dice_per_image, aggregate_dice, np_prob_from, materialize, seg_counts, compute_hd95,
keep_components, _risk_curve, crc_threshold, _empirical, _probs_at_T) are taken VERBATIM from
the exported notebook source (--src, parsed with ast, nothing else of it is executed).
Torch-dependent pieces are replaced by stand-ins: collect_predictions returns deterministic
synthetic caches (same images and labels for every checkpoint, checkpoint-specific maps),
fit_temperature is a numpy port, morpho_postproc skips the cv2 closing.

Checks:
  1. the patched training loop logic (e1_es_rules.ShadowStopping + copy_snapshot_files) writes
     es_<rule>/ snapshots and an es_log JSON in the format the evaluation cell reads;
  2. e3_notebook_cell.py + e1_notebook_cells.py run and write one row per rule and 4 probmaps;
  3. e3_nested_crc_analysis.py reads the exported maps and recomputes, on the original partition,
     exactly the CRC lambda that the notebook cell computed with the notebook's own functions.
Usage: python -I -X utf8 tests/mock_notebook_harness.py --src <train_and_evaluate.py>
"""
import argparse
import ast
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from scipy.ndimage import distance_transform_edt, label as cc_label

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
sys.path.insert(0, KIT)
import e1_es_rules as E1  # noqa: E402
import e3_nested_crc_analysis as E3  # noqa: E402

NB_FUNCS = ["compute_ece", "dice_per_image", "aggregate_dice", "np_prob_from", "materialize", "seg_counts",
            "compute_hd95", "keep_components", "_risk_curve", "crc_threshold", "_empirical", "_probs_at_T"]


def extract(src_path, names):
    tree = ast.parse(open(src_path, encoding="utf-8").read())
    found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}
    missing = [n for n in names if n not in found]
    assert not missing, missing
    mod = ast.Module(body=[found[n] for n in names], type_ignores=[])
    return compile(mod, src_path, "exec")


def roc_auc_score(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    from scipy.stats import rankdata
    r = rankdata(s); n1 = (y == 1).sum(); n0 = (y == 0).sum()
    if n1 == 0 or n0 == 0:
        raise ValueError("one class")
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fit_temperature(ev, labels, t_grid=None):
    if t_grid is None:
        t_grid = np.concatenate([np.arange(0.05, 2.0, 0.01), np.arange(2.0, 6.0, 0.05)])
    best_T, best = 1.0, np.inf
    for T in t_grid:
        a = ev / float(T) + 1; p = a / a.sum(1, keepdims=True)
        nll = -np.log(np.clip(p[np.arange(len(labels)), labels], 1e-6, 1)).mean()
        if nll < best:
            best, best_T = nll, float(T)
    return best_T, best


def make_collect(n=24, size=48):
    def _base(loader):
        rng = np.random.default_rng(sum(ord(c) for c in loader))       # stable across processes
        yy, xx = np.mgrid[0:size, 0:size].astype(float)
        gts, z0s = [], []
        for i in range(n):
            cy, cx = rng.uniform(0.35, 0.65, 2) * size; ry, rx = rng.uniform(0.12, 0.25, 2) * size
            r = np.sqrt(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2)
            gts.append(r <= 1); z0s.append(4.0 * (1 - r) + rng.normal(0, 0.8, (size, size)))
        lab = np.array([i % 2 for i in range(n)])
        return np.stack(gts), np.stack(z0s), lab, [f"{loader}_img{i:02d}" for i in range(n)]
    cache = {}

    def collect_predictions(ckpt_path, loader, ds, phase=3, sizes=None):
        if loader not in cache:
            cache[loader] = _base(loader)
        gt, z0, lab, names = cache[loader]
        h = sum(ord(c) for c in os.path.relpath(ckpt_path, os.path.dirname(os.path.dirname(ckpt_path))))
        a, b = 0.6 + (h % 7) * 0.2, -0.5 + (h % 5) * 0.25
        logit = (a * z0 + b).astype(np.float16)
        rng = np.random.default_rng(h)
        ev = np.stack([np.where(lab == 0, 6, 1), np.where(lab == 1, 6, 1)], 1) * rng.uniform(0.5, 1.5, (n, 2))
        return {"logit": logit, "bnd": np.zeros_like(logit), "gt": gt.copy(), "label": lab.copy(), "ev": ev,
                "u_tta": np.zeros(n), "name": list(names),
                "prob_evid": (1 / (1 + np.exp(-0.8 * logit.astype(np.float32)))).astype(np.float16)}
    return collect_predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="e1e3_mock_")
    try:
        g = {"__name__": "__mock__", "np": np, "json": json, "os": os, "distance_transform_edt": distance_transform_edt,
             "cc_label": cc_label, "CC_KEEP_RATIO": 0.10}
        exec(extract(a.src, NB_FUNCS), g)
        g["morpho_postproc"] = lambda p, ratio=0.10: g["keep_components"](p.astype(bool), ratio)
        run_tag = "v63_es_s42_r1_resnet34_384_s42"
        g.update({"CKPT_DIR": tmp, "RUN_TAG": run_tag, "RUN_NAME": run_tag, "SEED": 42, "RESULTS_DIR": os.path.join(tmp, "res"),
                  "USE_EVID_SEG": True, "BND_LAMBDA_GRID": [0.0], "T_CRITERION": "nll", "CLS_SELECT_METRIC": "balanced_acc",
                  "THR_GRID": np.round(np.arange(0.02, 0.99, 0.02), 2), "CRC_ALPHA_FNR": 0.10,
                  "val_loader": "val", "test_loader": "test", "val_ds": None, "test_ds": None,
                  "roc_auc_score": roc_auc_score, "fit_temperature": fit_temperature,
                  "collect_predictions": make_collect(), "ES_SHADOW": True, "ES_MODE": "fixed180", "E3_EXPORT": True})
        os.makedirs(g["RESULTS_DIR"])
        # ---- 1. patched training loop logic on a synthetic record sequence ----
        counter = {"k": 0}

        def save(kind):           # stand-in for torch.save of the notebook: content changes at every record
            counter["k"] += 1
            with open(os.path.join(tmp, f"{kind}_{run_tag}.pth"), "w") as f:
                f.write(f"{kind} record {counter['k']}")
        ES = E1.ShadowStopping(active="fixed180", modes=E1.ES_MODES,
                               snapshot=lambda m: E1.copy_snapshot_files(tmp, run_tag, m), max_epochs=180)
        rng = np.random.default_rng(1)
        log = []
        for epoch in range(180):
            ph = E1.phase_of(epoch)
            seg = epoch < 68 and rng.random() < 0.5
            cls = ph >= 2 and epoch < 64 and rng.random() < 0.3
            if seg:
                save("best_seg")
            if cls:
                save("best_cls")
            if seg or cls:
                save("best_combined")
            stop = ES.update(epoch, ph, seg, cls)
            log.append({"epoch": epoch + 1, "phase": ph, "val_dice": 0.8, "val_auc": 0.9, "seg_record": bool(seg),
                        "cls_record": bool(cls), "reset_by": ES.rules["fixed180"].log[-1]["reset_by"],
                        "counters": {m: r.counter for m, r in ES.rules.items()}, "lr": 1e-5})
            if stop:
                break
        summ = ES.finalize(epoch + 1)
        json.dump({"es_mode": "fixed180", "shadow": True, "stopped_at": epoch + 1, "rules": summ, "epochs": log},
                  open(os.path.join(tmp, f"es_log_{run_tag}.json"), "w"))
        snaps = sorted(d for d in os.listdir(tmp) if d.startswith("es_") and os.path.isdir(os.path.join(tmp, d)))
        assert snaps == sorted(f"es_{m}" for m in E1.ES_MODES), snaps
        # snapshot contents differ between rules that fired at different epochs
        cont = {m: open(os.path.join(tmp, f"es_{m}", f"best_seg_{run_tag}.pth")).read() for m in E1.ES_MODES}
        # ---- 2. the notebook cells ----
        for cell in ("e3_notebook_cell.py", "e1_notebook_cells.py"):
            code = open(os.path.join(KIT, cell), encoding="utf-8").read()
            exec(compile(code, cell, "exec"), g)
        rows = json.load(open(os.path.join(g["RESULTS_DIR"], f"e1_rows_{run_tag}.json")))
        assert [r["rule"] for r in rows] == list(E1.ES_MODES), [r["rule"] for r in rows]
        need = ["stop_epoch", "seg_ckpt_epoch", "dice", "ece_cal", "crc_lambda", "crc_fnr", "crc_area_pct", "crc_alpha_table"]
        assert all(all(k in r for k in need) for r in rows)
        maps = os.path.join(tmp, "e3_probmaps")
        assert len([f for f in os.listdir(maps) if f.startswith("probmaps_")]) == 4
        # ---- 3. the E3 analysis reads the export and recomputes the same lambda ----
        res, T = E3.run_analysis(maps, os.path.join(tmp, "e3_out"), n_part=10, n_boot=50, quiet=True, figure=False)
        chk = res["notebook_lambda_check"]
        same = all(abs(c["nb_lambda"] - c["recomputed"]) < 1e-12 for c in chk)
        out = {"stop_epochs": {m: v["stopped_at"] for m, v in summ.items()},
               "snapshot_best_seg_content": cont,
               "rows": [{k: r[k] for k in ("rule", "stop_epoch", "seg_ckpt_epoch", "seg_ckpt_key", "seg_head", "seg_threshold",
                                           "temperature", "dice", "ece_cal", "crc_lambda", "crc_fnr", "crc_area_pct")} for r in rows],
               "lambda_check_notebook_vs_e3": chk, "lambda_identical": same}
        print(json.dumps(E3._j(out), indent=1))
        assert same, "E3 analysis does not reproduce the notebook-cell lambda"
        print("MOCK HARNESS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
