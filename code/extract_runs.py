"""Extract per-run metrics from the text outputs of the training notebooks.

Usage: python -I extract_runs.py data/nbtext data/runs_extracted.json
Every value is read from a printed notebook output; nothing is typed by hand
except the list of notebooks and their expected test Dice (used only as a check).
"""
import json, os, re, sys

NBTEXT, OUT = sys.argv[1], sys.argv[2]

# 29 identical retrainings with their expected per-image test Dice
RUNS29 = {
    "run-ablation-session2__1_.ipynb": 81.79,
    "run-external-v3__1_.ipynb": 81.35,
    "run-validation-externe-finale__2_.ipynb": 81.17,
    "run-ablation-session5-4 (1).ipynb": 80.95,
    "run-ablation-a5__1_.ipynb": 80.57,
    "run-external-v4__1_.ipynb": 80.51,
    "run-baseline-unet__1_.ipynb": 80.49,
    "run-ablation__1_.ipynb": 80.48,
    "aaaaa6 (1).ipynb": 80.46,
    "run-test-strate__2_.ipynb": 80.45,
    "run-baseline-unetpp-2 (1).ipynb": 80.35,
    "run-ablation-a1bis1 (1).ipynb": 80.31,
    "run-baseline-deeplabv3p-2 (1).ipynb": 80.02,
    "run-ablation-session5__1_.ipynb": 79.95,
    "run-validation-externe-finale__3_.ipynb": 79.85,
    "run-ablation-a5-final-1 (2).ipynb": 79.72,
    "run-baseline-deeplabv3p__1_.ipynb": 79.50,
    "run-ablation-a0bis__1_.ipynb": 79.29,
    "evimamba-seg-v55-complet__1_.ipynb": 79.28,
    "run-ablation-session4-4 (1).ipynb": 79.23,
    "run-ablation-session1__1_.ipynb": 79.12,
    "run-ablation-a6__1_.ipynb": 79.10,
    "run-ablation-session3__2_.ipynb": 79.06,
    "aaaaa5 (1).ipynb": 79.03,
    "run-ablation-session4__1_.ipynb": 78.83,
    "run-external-selectif__1_.ipynb": 78.54,
    "run-external__3_.ipynb": 78.40,
    "run-external-v32-with-validation (1).ipynb": 78.37,
    "run-external-v5-q1-final (1).ipynb": 78.23,
}
EXTRA = {
    "audit-entrainement-run3.ipynb": "recent_env",
    "audit-entrainement-run4.ipynb": "recent_env",
    "audit-entrainement-run5.ipynb": "recent_env",
    "audit-uclm-fix-run6-reentrainement.ipynb": "recent_env",
    "run-seed43__2_.ipynb": "seed43",
    "run-seed44-1 (1).ipynb": "seed44",
}

F = r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)"
NAME = r"((?:benign|malignant) \(\d+\))"


def fnum(x):
    try:
        return float(x)
    except Exception:
        return None


def section(txt, start_pat, end_pats=(r"\n={20,}\n\s*\n", )):
    m = re.search(start_pat, txt)
    if not m:
        return ""
    return txt[m.start(): m.start() + 20000]


def parse(txt):
    r = {}
    m = re.search(r"RUN_NAME = (\S+)", txt)
    r["run_name"] = m.group(1) if m else None
    # epoch log
    ep = []
    for m in re.finditer(r"^\s*(\d+) P(\d)\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+" + F + r"%\s+" + F + r"\s+" + F, txt, re.M):
        ep.append([int(m.group(1)), int(m.group(2))] + [float(m.group(i)) for i in range(3, 9)])
    r["epoch_log_cols"] = ["ep", "phase", "trainD", "valD", "valAUC", "valAcc", "valF1", "valECE"]
    r["epoch_log"] = ep
    saves = {}
    for m in re.finditer(r"^\s*(\d+) P\d\s+.*?(\d\.\de-\d\d)\s*(\S*)\s*$", txt, re.M):
        saves[int(m.group(1))] = {"lr": float(m.group(2)), "save": m.group(3)}
    r["epoch_saves"] = saves
    seg_eps = [e for e, s in saves.items() if "SEG" in s["save"]]
    r["best_seg_epoch"] = max(seg_eps) if seg_eps else None
    cls_eps = [e for e, s in saves.items() if "CLS" in s["save"]]
    r["best_cls_epoch"] = max(cls_eps) if cls_eps else None
    m = re.search(r"Early stop ep (\d+)", txt)
    r["stop_epoch"] = int(m.group(1)) if m else (ep[-1][0] if ep else None)
    r["early_stopped"] = bool(m)
    m = re.search(r"Termine \[[^\]]+\] best_val_dice=" + F + r" best_val_auc=" + F + r" best_val_acc=" + F, txt)
    if m:
        r["best_val_dice"], r["best_val_auc"], r["best_val_acc"] = (float(m.group(i)) for i in (1, 2, 3))
    m = re.search(r"Retenu : lambda_b = " + F + r" \| seuil = " + F + r" -> Val Dice = " + F, txt)
    if m:
        r["seg_threshold"], r["val_dice_at_thr"] = float(m.group(2)), float(m.group(3))
    m = re.search(r"Retenu : T = " + F, txt)
    r["temperature"] = fnum(m.group(1)) if m else None
    m = re.search(r"Retenu : seuil = " + F + r" \(critere", txt)
    r["cls_threshold"] = fnum(m.group(1)) if m else None

    # TEST block
    t = section(txt, r"TEST SET  \[")
    pats = {
        "dice_img": r"Dice \(moyen par image\) :\s+" + F + r"% \+/- " + F,
        "dice_agg": r"Dice \(agrege\)\s+:\s+" + F,
        "iou_img": r"IoU  \(moyen par image\) :\s+" + F,
        "iou_agg": r"IoU  \(agrege\)\s+:\s+" + F,
        "hd95": r"HD95\s+:\s+" + F + r" px = " + F + r"%",
        "empty_pct": r"Predictions vides\s+:\s+" + F,
        "seg_sens_spec": r"Sensibilite / Specif\.\s+:\s+" + F + r"% / " + F,
        "acc": r"Accuracy    :\s+" + F,
        "auc": r"AUC-ROC     :\s+" + F,
        "f1": r"F1-Score    :\s+" + F,
        "cls_sens": r"Sensibilite :\s+" + F,
        "cls_spec": r"Specificite :\s+" + F,
        "ece_raw": r"ECE brute   :\s+" + F,
        "ece_cal": r"ECE calibree:\s+" + F,
    }
    for k, p in pats.items():
        m = re.search(p, t)
        if not m:
            continue
        if k == "dice_img":
            r["dice_img"], r["dice_img_sd"] = float(m.group(1)), float(m.group(2))
        elif k == "hd95":
            r["hd95_px"], r["hd95_pct"] = float(m.group(1)), float(m.group(2))
        elif k == "seg_sens_spec":
            r["seg_sens"], r["seg_spec"] = float(m.group(1)), float(m.group(2))
        else:
            r[k] = float(m.group(1))

    # (a) correlation uncertainty <-> Dice on test
    a = section(txt, r"\(a\) CORRELATION INCERTITUDE")
    rho = {}
    for m in re.finditer(r"^\s+(epistemic|entropy|band_frac|tta_disag|inv_area|edl_cls)\s+" + F + r"\s+" + F, a[:3000], re.M):
        rho.setdefault(m.group(1), float(m.group(2)))
    r["rho_test"] = rho

    # (b) tail
    b = section(txt, r"\(b\) D'OU VIENT LE DEFICIT")
    trim = {}
    for m in re.finditer(r"En retirant les\s+(\d+) pires images : Dice = " + F, b[:2000]):
        trim[int(m.group(1))] = float(m.group(2))
    r["trimmed_dice"] = trim
    m = re.search(r"Images a Dice<20% : (\d+)", b[:2000])
    r["n_fail20"] = int(m.group(1)) if m else None
    m = re.search(r"Elles coutent " + F + r" pts", b[:2000])
    r["fail_cost"] = float(m.group(1)) if m else None

    # (c) failure table
    c = section(txt, r"\(c\) CAS D'ECHEC")
    fails = []
    for m in re.finditer(r"^\s*" + NAME + r"\s+(benin|malin)\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+(\d+)\s+(True|False)\s+(True|False)\s+" + F, c[:5000], re.M):
        fails.append({"name": m.group(1), "dice": float(m.group(3)), "area": float(m.group(5)),
                      "empty": m.group(7) == "True", "u": float(m.group(9))})
    r["worst15"] = fails

    # [N1] val selection
    n1 = section(txt, r"\[N1\] CHOIX DU SCORE D'INCERTITUDE")
    sel = {}
    for m in re.finditer(r"^\s+(epistemic|entropy|band_frac|tta_disag|inv_area|edl_cls)\s+" + F + r"\s+" + F + r"\s+" + F, n1[:3000], re.M):
        sel[m.group(1)] = {"rho_val": float(m.group(2)), "eaurc_val": float(m.group(4))}
    r["val_score_selection"] = sel
    m = re.search(r"score retenu : '(\w+)'", n1[:3000])
    r["selected_score"] = m.group(1) if m else None

    # risk-coverage on test
    rc = section(txt, r"COURBE RISQUE-COUVERTURE — TEST")
    curve = {}
    for m in re.finditer(r"^\s+(\d+)%\s+(\d+)\s+" + F + r"%\s+" + F + r"\s+(\d+)\s+" + F + r"%", rc[:2500], re.M):
        curve[int(m.group(1))] = {"n": int(m.group(2)), "dice": float(m.group(3)), "sd": float(m.group(4)),
                                  "fail20": int(m.group(5)), "dice_agg": float(m.group(6))}
    r["rc_test"] = curve

    # J1 E-AURC on test
    j1 = section(txt, r"\[J1\] AURC / E-AURC")
    m = re.search(r"Oracle segmentation\s+: AURC = " + F, j1)
    r["aurc_oracle_seg"] = float(m.group(1)) if m else None
    eaurc = {}
    for m in re.finditer(r"^\s+(epistemic|entropy|band_frac|tta_disag|inv_area|edl_cls)\s+(seg|cls)\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+" + F, j1[:4000], re.M):
        eaurc[m.group(1) + "_" + m.group(2)] = {"rho": float(m.group(3)), "aurc": float(m.group(4)),
                                                "eaurc": float(m.group(5)), "aurc_random": float(m.group(6))}
    r["eaurc_test"] = eaurc
    m = re.search(r"Correlation de Spearman u_seg / u_cls : " + F, txt)
    r["rho_useg_ucls"] = float(m.group(1)) if m else None
    m = re.search(r"Part aleatoire de l'incertitude totale : " + F, txt)
    r["aleatoric_share"] = float(m.group(1)) if m else None

    # CRC
    crc = section(txt, r"\[N2\] CONFORMAL RISK CONTROL")
    m = re.search(r"alpha_FDR choisi automatiquement : " + F, crc)
    r["alpha_fdr"] = float(m.group(1)) if m else None
    m = re.search(r"alpha minimal atteignable : FNR " + F + r" \| FDR " + F, crc)
    if m:
        r["min_alpha_fnr"], r["min_alpha_fdr"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"Contour EXTERNE \(FNR <= " + F + r"\) : lambda = " + F + r" \(risque calib\. " + F, crc)
    if m:
        r["crc_lambda"], r["crc_cal_risk"] = float(m.group(2)), float(m.group(3))
    m = re.search(r"Contour INTERNE \(FDR <= " + F + r"\) : lambda = " + F + r" \(risque calib\. " + F, crc)
    if m:
        r["crc_lambda_in"], r["crc_cal_risk_in"] = float(m.group(2)), float(m.group(3))
    m = re.search(r"FNR \(contour externe\)\s+" + F + r"\s+(\S+)\s+" + F, crc)
    r["crc_fnr_test"] = float(m.group(3)) if m else None
    m = re.search(r"FDR \(contour interne\)\s+" + F + r"\s+(\S+)\s+" + F, crc)
    r["crc_fdr_test"] = float(m.group(3)) if m else None
    m = re.search(r"Aire moyenne : interne " + F + r"% \| GT " + F + r"% \| externe " + F, crc)
    if m:
        r["area_inner"], r["area_gt"], r["area_outer"] = (float(m.group(i)) for i in (1, 2, 3))
    m = re.search(r"Largeur relative de la bande : " + F, crc)
    r["band_width"] = float(m.group(1)) if m else None
    m = re.search(r"Couverture moyenne du GT par le contour externe : " + F, crc)
    r["gt_coverage_outer"] = float(m.group(1)) if m else None
    alph = {}
    for m in re.finditer(r"^\s+(0\.\d\d)\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+" + F + r"%", crc[:6000], re.M):
        alph[m.group(1)] = {"lambda": float(m.group(2)), "fnr_test": float(m.group(3)),
                            "area_out": float(m.group(4)), "dice_at_lambda": float(m.group(5))}
    r["crc_alpha_table"] = alph

    # E1 group-conditional
    e1 = section(txt, r"\[E1\] CRC CONDITIONNEL PAR GROUPE")
    grp = []
    for m in re.finditer(r"^\s+(\d)\s+(\d+)\s+" + F + r"\s+" + F + r"\s+(\S+)\s+(\d+)\s+" + F, e1[:3000], re.M):
        grp.append({"g": int(m.group(1)), "n_cal": int(m.group(2)), "lambda": float(m.group(4)),
                    "n_test": int(m.group(6)), "fnr_test_cond": float(m.group(7))})
    r["crc_groups"] = grp
    marg = {}
    for m in re.finditer(r"groupe (\d) \(n=\s*(\d+)\) : FNR = " + F, e1[:3000]):
        marg[int(m.group(1))] = float(m.group(3))
    r["crc_groups_marginal_fnr"] = marg
    m = re.search(r"Bornes des terciles \(aire predite\) : " + F + r"%, " + F, e1)
    if m:
        r["tercile_bounds"] = [float(m.group(1)), float(m.group(2))]

    # K2 quintiles
    k2 = section(txt, r"\[K2\] DICE ATTENDU A TAILLE EGALE")
    q = {}
    for m in re.finditer(r"^\s+(Q\d)\s+" + F + r"%\s+" + F + r"%", k2[:2000], re.M):
        q[m.group(1)] = {"area": float(m.group(2)), "dice_median": float(m.group(3))}
    r["area_quintiles"] = q

    # U1 MC dropout vs EDL
    u1 = section(txt, r"\[U1\] ESTIMATEURS D'INCERTITUDE")
    m = re.search(r"EDL \+ T-scaling\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+" + F, u1)
    if m:
        r["edlT"] = dict(zip(["ece", "nll", "brier", "auc", "acc"], [float(m.group(i)) for i in range(1, 6)]))
    m = re.search(r"\n\s+MC-Dropout\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+" + F + r"\s+" + F + r"%", u1)
    if m:
        r["mcd"] = dict(zip(["ece", "nll", "brier", "auc", "acc"], [float(m.group(i)) for i in range(1, 6)]))
    m = re.search(r"sigmoide \(propose\)\s+" + F + r"\s+" + F + r"%\s+" + F + r"\s+" + F, u1)
    if m:
        r["crc_sigmoid"] = {"lambda": float(m.group(1)), "area": float(m.group(2)), "fnr": float(m.group(3)), "dice": float(m.group(4))}
    m = re.search(r"\n\s+MC-Dropout\s+" + F + r"\s+" + F + r"%\s+" + F + r"\s+" + F + r"%", u1)
    if m:
        r["crc_mcd"] = {"lambda": float(m.group(1)), "area": float(m.group(2)), "fnr": float(m.group(3)), "dice": float(m.group(4))}
    m = re.search(r"mc_dropout\s+" + F + r"\s+" + F, u1)
    r["rho_mcd"] = float(m.group(1)) if m else None

    # P4 external (pipeline WITHOUT the BUSI equalisation: preprocessing mismatch)
    p4 = section(txt, r"\[P4\] VALIDATION EXTERNE")
    m = re.search(r"\[BUS-BRA\] n=(\d+) \| Dice " + F + r"% \+/- " + F + r" \| agrege " + F + r"% \| vides " + F, p4)
    if m:
        r["busbra_noclahe"] = {"n": int(m.group(1)), "dice": float(m.group(2)), "sd": float(m.group(3)),
                               "dice_agg": float(m.group(4)), "empty_pct": float(m.group(5))}
        mm = re.search(r"\[BUS-BRA\].*?\n.*?images de recalib.*?\n.*?\n\s+0\s+" + F + r"\s+" + F, p4, re.S)
        if mm:
            r["busbra_noclahe"]["fnr0"] = float(mm.group(2))
        mm = re.search(r"\[BUS-BRA\].*?rho\(band_frac, Dice\) = " + F, p4, re.S)
        if mm:
            r["busbra_noclahe"]["rho"] = float(mm.group(1))
    return r


def main():
    out = {"runs29": {}, "extra": {}}
    for fn, exp in RUNS29.items():
        p = os.path.join(NBTEXT, fn + ".txt")
        txt = open(p, encoding="utf-8").read()
        r = parse(txt)
        r["expected_dice"] = exp
        r["check_ok"] = (r.get("dice_img") is not None and abs(r["dice_img"] - exp) < 0.006)
        out["runs29"][fn] = r
    for fn, tag in EXTRA.items():
        p = os.path.join(NBTEXT, fn + ".txt")
        txt = open(p, encoding="utf-8").read()
        r = parse(txt)
        r["tag"] = tag
        out["extra"][fn] = r
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    # report completeness
    keys = ["dice_img", "dice_agg", "iou_img", "hd95_px", "acc", "auc", "f1", "ece_raw", "ece_cal",
            "best_val_dice", "stop_epoch", "n_fail20", "fail_cost", "crc_lambda", "crc_fnr_test", "area_outer",
            "temperature", "seg_threshold"]
    print("n29 parsed:", len(out["runs29"]))
    bad = [k for k, v in out["runs29"].items() if not v["check_ok"]]
    print("Dice check failures:", bad)
    for k in keys:
        miss = [fn for fn, v in out["runs29"].items() if v.get(k) is None]
        print(f"{k:16s} missing in {len(miss)}", miss[:3])
    for nm in ["rho_test", "trimmed_dice", "worst15", "rc_test", "eaurc_test", "crc_alpha_table", "crc_groups", "area_quintiles", "edlT", "mcd", "busbra_noclahe", "epoch_log", "val_score_selection"]:
        lens = [len(v.get(nm) or {}) for v in out["runs29"].values()]
        print(f"{nm:20s} lens min {min(lens)} max {max(lens)}")
    for fn, v in out["extra"].items():
        print("extra", fn, v.get("dice_img"), v.get("crc_lambda"), v.get("crc_fnr_test"), len(v.get("epoch_log", [])))


main()
