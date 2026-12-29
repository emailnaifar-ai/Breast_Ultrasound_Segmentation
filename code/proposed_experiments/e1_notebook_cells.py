# =====================================================================================
# [E1] EVALUATION CELL -- paste as the LAST cell of the retraining notebook
# (after the final summary cell: every function used below is defined by then).
#
# For every stopping rule whose checkpoints were snapshotted in CKPT_DIR/es_<rule>/ by the
# patched train_model (ES_SHADOW=True), this cell re-runs the validation-side selection of
# the article (checkpoint, segmentation head, binarisation threshold, temperature, CRC lambda)
# and the test-side outcomes of E1 (Dice, ECE, CRC FNR / area / lambda), with the notebook's
# own functions, and writes one JSON row per rule:
#     {RESULTS_DIR}/e1_rows_{RUN_NAME}.json
# Cost: 3 validation passes + 1-2 test passes per rule (4 TTA views), no MC dropout.
# If E3_EXPORT is True and e3_export_maps() is defined (e3_notebook_cell.py), the probability
# maps of each rule's segmentation checkpoint are also exported for E3.
# =====================================================================================
import json, os
import numpy as np

E1_RULES = ["patience", "fixed180", "reset_at_phase_boundary", "min_one_phase3_cycle"]
E1_ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.30]
E3_EXPORT = globals().get("E3_EXPORT", False)


def _e1_dice_at(prob, gt, thr):
    a, b, c_, _, _ = seg_counts(prob, gt, float(thr))
    return float(np.mean(dice_per_image(a, b, c_))) * 100


def _e1_es_info(rule):
    """Stop epoch, censoring, checkpoint epoch and best validation Dice of `rule`, read from the
    per-epoch log written by the patched train_model (es_log_<run>.json)."""
    p = os.path.join(CKPT_DIR, f"es_log_{RUN_TAG}.json")
    if not os.path.exists(p):
        return {}
    L = json.load(open(p))
    r = L["rules"].get(rule, {})
    stop = r.get("stopped_at")
    ep = [e for e in L["epochs"] if stop is None or e["epoch"] <= stop]
    seg_ep = [e["epoch"] for e in ep if e["seg_record"]]
    return {"stop_epoch": stop, "censored": r.get("censored"), "last_reset_by": r.get("last_reset_by"),
            "last_reset_epoch": r.get("last_reset_epoch"), "n_resets": r.get("n_resets"),
            "seg_ckpt_epoch": seg_ep[-1] if seg_ep else None,
            "best_val_dice_1view": max((e["val_dice"] for e in ep), default=None),
            "es_mode_active": L.get("es_mode"), "shadow": L.get("shadow")}


def e1_evaluate_rule(rule, ckpt_dir=None):
    ckpt_dir = ckpt_dir or (os.path.join(CKPT_DIR, f"es_{rule}")
                            if os.path.isdir(os.path.join(CKPT_DIR, f"es_{rule}")) else CKPT_DIR)
    cands = {k: os.path.join(ckpt_dir, f"{k}_{RUN_TAG}.pth") for k in ("best_seg", "best_cls", "best_combined")}
    cands = {k: v for k, v in cands.items() if os.path.exists(v)}
    if not cands:
        print(f"  [E1] {rule}: no checkpoint in {ckpt_dir}")
        return None
    # ---- 1. checkpoint selection on VAL, as cell 10 [C1] (sigmoid head, threshold 0.50) ----
    vc, vs = {}, {}
    for k, p in cands.items():
        c = collect_predictions(p, val_loader, val_ds)
        d50 = _e1_dice_at(np_prob_from(c["logit"], c["bnd"], 0.0).astype(np.float16), c["gt"], 0.50)
        al = c["ev"] + 1; p2 = al / al.sum(1, keepdims=True); yv = c["label"]; pr = p2.argmax(1)
        try:
            auc_v = roc_auc_score(yv, p2[:, 1])
        except Exception:
            auc_v = 0.0
        sens = float((pr[yv == 1] == 1).mean()) * 100 if (yv == 1).any() else 0.0
        spec = float((pr[yv == 0] == 0).mean()) * 100 if (yv == 0).any() else 0.0
        vc[k] = c
        vs[k] = {"dice": d50, "auc": auc_v, "accuracy": float((pr == yv).mean()) * 100,
                 "balanced_acc": 0.5 * (sens + spec)}
    seg_key = max(vs, key=lambda k: vs[k]["dice"])
    cls_key = max(vs, key=lambda k: vs[k][CLS_SELECT_METRIC])
    V, VC = vc[seg_key], vc[cls_key]
    # ---- 2. segmentation head [R2] ----
    tg = np.round(np.arange(0.10, 0.91, 0.02), 2)
    head = "sigmoid"
    if USE_EVID_SEG and "prob_evid" in V:
        res_h = {}
        for h in ("sigmoid", "evidential"):
            pv = (V["prob_evid"].astype(np.float16) if h == "evidential"
                  else np_prob_from(V["logit"], V["bnd"], 0.0).astype(np.float16))
            bd = -1.0
            for t in tg:
                d_ = _e1_dice_at(pv, V["gt"], t)
                if d_ > bd:
                    bd = d_
            res_h[h] = bd
        head = max(res_h, key=res_h.get)
    # ---- 3. boundary fusion + binarisation threshold [D1] ----
    best_cell = (-1.0, 0.0, 0.50)
    for lam_b in (BND_LAMBDA_GRID if head == "sigmoid" else [0.0]):
        pv = (V["prob_evid"].astype(np.float16) if head == "evidential"
              else np_prob_from(V["logit"], V["bnd"], lam_b).astype(np.float16))
        rb = (-1.0, 0.50)
        for t in tg:
            d_ = _e1_dice_at(pv, V["gt"], t)
            if d_ > rb[0]:
                rb = (d_, float(t))
        if rb[0] > best_cell[0]:
            best_cell = (rb[0], lam_b, rb[1])
    val_dice_thr, lam_bnd, thr = best_cell
    for c in vc.values():
        materialize(c, lam_bnd, head=head)
    # ---- 4. temperature (classification checkpoint) ----
    T_nll, _ = fit_temperature(VC["ev"], VC["label"])
    if T_CRITERION == "nll":
        T = T_nll
    else:
        _tg = np.concatenate([np.arange(0.05, 2.0, 0.01), np.arange(2.0, 6.0, 0.05)])
        _e = [compute_ece(_probs_at_T(VC["ev"], t).max(1),
                          (_probs_at_T(VC["ev"], t).argmax(1) == VC["label"]).astype(float)) for t in _tg]
        T = float(_tg[int(np.argmin(_e))])
    # ---- 5. CRC lambda on the whole validation set (CRC_CAL_FRAC = 1.0) ----
    R = _risk_curve(V["prob"], V["gt"], THR_GRID, "fnr")
    lam, rhat, feas = crc_threshold(R, THR_GRID, CRC_ALPHA_FNR, direction="desc")
    # ---- 6. test ----
    TS = materialize(collect_predictions(cands[seg_key], test_loader, test_ds), lam_bnd, head=head)
    TC = TS if cls_key == seg_key else materialize(
        collect_predictions(cands[cls_key], test_loader, test_ds), lam_bnd, head=head)
    tp, fp, fn, empty, hd = seg_counts(TS["prob"], TS["gt"], thr)
    dice = dice_per_image(tp, fp, fn) * 100
    y = TC["label"]
    p_raw = (TC["ev"] + 1) / (TC["ev"] + 1).sum(1, keepdims=True)
    p_cal = _probs_at_T(TC["ev"], T)
    try:
        auc_t = float(roc_auc_score(y, p_cal[:, 1]))
    except Exception:
        auc_t = float("nan")
    P = TS["prob"]; G = TS["gt"]
    area = float(np.mean([(P[j].astype(np.float32) > lam).mean() for j in range(len(G))])) * 100
    cov = float(np.mean([np.logical_and(P[j].astype(np.float32) > lam, G[j]).sum() / max(G[j].sum(), 1)
                         for j in range(len(G))])) * 100
    table = {}
    for a in E1_ALPHAS:
        la, _, fa = crc_threshold(R, THR_GRID, a, direction="desc")
        table[f"{a:.2f}"] = {"lambda": float(la), "feasible": bool(fa),
                             "fnr_test": float(_empirical(P, G, la, "fnr")),
                             "area_pct": float(np.mean([(P[j].astype(np.float32) > la).mean()
                                                        for j in range(len(G))])) * 100}
    row = {"run": RUN_NAME, "run_tag": RUN_TAG, "seed": int(SEED), "rule": rule,
           "block": "seed42" if SEED == 42 else "multiseed",
           **_e1_es_info(rule),
           "seg_ckpt_key": seg_key, "cls_ckpt_key": cls_key, "seg_head": head, "lambda_bnd": float(lam_bnd),
           "val_dice_at_thr": float(val_dice_thr), "seg_threshold": float(thr), "temperature": float(T),
           "dice": float(dice.mean()), "dice_sd_img": float(dice.std()),
           "dice_agg": float(aggregate_dice(tp, fp, fn) * 100),
           "hd95_px": float(np.nanmean(hd)), "empty_pct": float(empty.mean() * 100),
           "n_fail20": int((dice < 20).sum()),
           "auc": auc_t,
           "ece_raw": float(compute_ece(p_raw.max(1), (p_raw.argmax(1) == y).astype(float))),
           "ece_cal": float(compute_ece(p_cal.max(1), (p_cal.argmax(1) == y).astype(float))),
           "crc_alpha": float(CRC_ALPHA_FNR), "crc_lambda": float(lam), "crc_feasible": bool(feas),
           "crc_cal_risk": float(rhat), "crc_fnr": float(_empirical(P, G, lam, "fnr")),
           "crc_area_pct": area, "crc_coverage_pct": cov, "crc_alpha_table": table,
           "dice_per_image": [float(v) for v in dice], "names": list(TS["name"])}
    if E3_EXPORT and "e3_export_maps" in globals():
        e3_export_maps(V, TS, tag=f"{RUN_TAG}__{rule}",
                       extra={"nb_crc_lambda": float(lam), "nb_seg_threshold": float(thr)})
    del vc, V, VC, TS, TC
    return row


_e1_rules = E1_RULES if globals().get("ES_SHADOW", False) else [globals().get("ES_MODE", "patience")]
E1_ROWS = []
for _r in _e1_rules:
    _row = e1_evaluate_rule(_r)
    if _row is not None:
        E1_ROWS.append(_row)
        print(f"  [E1] {_r:<24} stop={_row.get('stop_epoch')} ckpt={_row.get('seg_ckpt_epoch')} "
              f"Dice={_row['dice']:.2f}  ECE_cal={_row['ece_cal']:.4f}  "
              f"lambda={_row['crc_lambda']:.2f}  FNR={_row['crc_fnr']:.4f}  area={_row['crc_area_pct']:.2f}%")
with open(f"{RESULTS_DIR}/e1_rows_{RUN_NAME}.json", "w") as _f:
    json.dump(E1_ROWS, _f, indent=1)
print(f"  [E1] -> {RESULTS_DIR}/e1_rows_{RUN_NAME}.json ({len(E1_ROWS)} rules)")
