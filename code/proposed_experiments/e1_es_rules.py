"""E1 -- early-stopping rules for the retraining notebook, as a small pure-Python module.

The module has no dependency on torch: the notebook calls `update()` once per epoch with
the two record flags it already computes (new best validation Dice -> "SEG" checkpoint,
new best validation AUC in phase >= 2 -> "CLS" checkpoint).  It can therefore be
unit-tested here, and replayed on the per-epoch logs of the 35 existing runs.

Rules (epochs are 0-indexed inside the loop, printed as epoch+1, as in the notebook):

  patience                 the current rule of the article: the counter is held at 0 while
                           phase == 1 and epoch < PHASE1_END-1, then it is reset by any SEG
                           record or by a CLS record in phase >= 2, otherwise +1; stop when
                           counter >= ES_PATIENCE (30).
  fixed180                 never stop early; train EPOCHS (180) epochs; checkpoint selection
                           unchanged (best validation Dice over the whole run).
  reset_at_phase_boundary  as `patience`, and the counter is also set to 0 at the first
                           epoch of every curriculum phase (printed epochs 51 and 91).
  min_one_phase3_cycle     as `patience`, but stopping is disabled before printed epoch
                           PHASE2_END + LR_CYCLE = 90 + 40 = 130 (phase 3 starts at printed
                           epoch 91; one 40-epoch cosine cycle). The counter keeps running,
                           so a run whose patience expired earlier stops at epoch 130 unless
                           a record occurs in between.

None of the three alternatives can stop earlier than `patience` on the same trajectory
(each one only delays the stop).  Hence, if training is run with ES_MODE="fixed180", the
stop epoch and the checkpoint each other rule WOULD have produced can be read off the same
trajectory ("shadow" rules): `ShadowStopping` snapshots the checkpoint files at the epoch
where each shadow rule fires.  One 180-epoch run thus yields all four conditions, paired
on the same trajectory and with no extra GPU cost.

Command line:
  python -I -X utf8 e1_es_rules.py            # self-test + replay on ../data/runs_extracted.json
Output: results/e1_replay_existing_logs.json
"""
import json
import os
import shutil

ES_MODES = ("patience", "fixed180", "reset_at_phase_boundary", "min_one_phase3_cycle")


def phase_of(epoch, phase1_end=50, phase2_end=90):
    """Phase only. Named phase_of (not get_phase) so that importing this module can never
    shadow the notebook's get_phase, which also returns the KL weight."""
    if epoch < phase1_end:
        return 1
    if epoch < phase2_end:
        return 2
    return 3


class EarlyStopRule:
    """One stopping rule. Call update() once per epoch, after the checkpoint saves."""

    def __init__(self, mode, patience=30, phase1_end=50, phase2_end=90, lr_cycle=40, max_epochs=180):
        if mode not in ES_MODES:
            raise ValueError(f"unknown ES mode {mode!r}; expected one of {ES_MODES}")
        self.mode, self.patience = mode, patience
        self.phase1_end, self.phase2_end, self.max_epochs = phase1_end, phase2_end, max_epochs
        self.min_stop_epoch = phase2_end + lr_cycle          # printed epoch 130
        self.counter = 0
        self.prev_phase = None
        self.stopped_at = None                               # printed epoch at which the rule fired
        self.last_reset_epoch, self.last_reset_by = None, ""
        self.n_resets = {"SEG": 0, "CLS": 0, "SEG+CLS": 0, "BOUNDARY": 0}
        self.log = []

    def update(self, epoch, phase, seg_record, cls_record):
        """epoch: 0-indexed. seg_record / cls_record: booleans ('SEG' / 'CLS' in the saved list).
        Returns True if this rule says: stop after this epoch."""
        cls_ok = bool(cls_record) and phase >= 2             # the notebook saves CLS only in phase >= 2
        improved = bool(seg_record) or cls_ok
        reset_by = "+".join(t for t, f in (("SEG", bool(seg_record)), ("CLS", cls_ok)) if f)
        # --- current rule ([F4] filet of the notebook) ---
        if phase == 1 and epoch < self.phase1_end - 1:
            self.counter = 0
        else:
            self.counter = 0 if improved else self.counter + 1
        boundary = False
        if self.mode == "reset_at_phase_boundary" and self.prev_phase is not None and phase != self.prev_phase:
            self.counter = 0
            boundary = True
            self.n_resets["BOUNDARY"] += 1
        self.prev_phase = phase
        if improved:
            self.last_reset_epoch, self.last_reset_by = epoch + 1, reset_by
            self.n_resets[reset_by] += 1
        stop = False
        if self.mode != "fixed180" and self.counter >= self.patience:
            stop = not (self.mode == "min_one_phase3_cycle" and (epoch + 1) < self.min_stop_epoch)
        if epoch + 1 >= self.max_epochs:
            stop = True
        if stop and self.stopped_at is None:
            self.stopped_at = epoch + 1
        self.log.append({"epoch": epoch + 1, "phase": phase, "counter": self.counter,
                         "reset_by": reset_by + ("|BOUNDARY" if boundary else ""), "stop": stop})
        return stop

    def summary(self):
        return {"mode": self.mode, "stopped_at": self.stopped_at, "last_reset_epoch": self.last_reset_epoch,
                "last_reset_by": self.last_reset_by, "n_resets": dict(self.n_resets)}


class ShadowStopping:
    """Runs all four rules on one trajectory. The ACTIVE rule decides when training breaks;
    the others are shadows. When a shadow fires, `snapshot(mode)` is called once (the notebook
    passes a function that copies best_seg/best_cls/best_combined into es_<mode>/)."""

    def __init__(self, active="patience", modes=ES_MODES, snapshot=None, **kw):
        self.active = active
        self.rules = {m: EarlyStopRule(m, **kw) for m in modes}
        if active not in self.rules:
            self.rules[active] = EarlyStopRule(active, **kw)
        self.snapshot = snapshot
        self.snapshotted = set()

    def update(self, epoch, phase, seg_record, cls_record):
        stop_active = False
        for m, r in self.rules.items():
            s = r.update(epoch, phase, seg_record, cls_record)
            if s and m not in self.snapshotted:
                self.snapshotted.add(m)
                if self.snapshot is not None:
                    self.snapshot(m)
            if m == self.active:
                stop_active = s
        return stop_active

    def finalize(self, last_epoch):
        """Call after the loop: rules that never fired are closed at the last trained epoch
        (they are CENSORED if training broke before max_epochs: their outcome is unknown)."""
        out = {}
        for m, r in self.rules.items():
            censored = r.stopped_at is None and last_epoch < r.max_epochs
            if r.stopped_at is None:
                r.stopped_at = last_epoch
                if self.snapshot is not None and m not in self.snapshotted:
                    self.snapshotted.add(m); self.snapshot(m)
            out[m] = dict(r.summary(), censored=bool(censored))
        return out


def copy_snapshot_files(ckpt_dir, run_name, mode, kinds=("best_seg", "best_cls", "best_combined")):
    """Copies the current best_* checkpoint files of the run into <ckpt_dir>/es_<mode>/."""
    dst = os.path.join(ckpt_dir, f"es_{mode}")
    os.makedirs(dst, exist_ok=True)
    for k in kinds:
        src = os.path.join(ckpt_dir, f"{k}_{run_name}.pth")
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst, f"{k}_{run_name}.pth"))
    return dst


# ---------------------------------------------------------------- replay on existing logs
def _replay_flags(flags, mode, max_epochs=180):
    r = EarlyStopRule(mode, max_epochs=max_epochs)
    fired = None
    for e, (s, c) in enumerate(flags):
        if r.update(e, phase_of(e), s, c):
            fired = e + 1
            break
    return r, fired


def replay_run(epoch_saves, stop_epoch, max_epochs=180):
    """Replays every rule on the logged per-epoch save flags of one run (epochs 1..stop_epoch).
    A few epoch lines are absent from some saved notebook outputs (lost stdout lines); their
    record flags are unknown. All 2^k assignments (record / no record) of the k missing epochs
    are tried, and the assignments under which `patience` reproduces the observed stop epoch are
    kept (the one with the fewest imputed records is used for the other rules).
    status: 'same' (rule fires at the observed stop epoch), 'censored' (rule would still be
    training when the observed run stopped), or 'differs(e)'."""
    missing = [e for e in range(1, stop_epoch + 1) if str(e) not in epoch_saves]
    base = []
    for e in range(1, stop_epoch + 1):
        sv = epoch_saves.get(str(e), {}).get("save", "")
        base.append(("SEG" in sv, "CLS" in sv))
    candidates = []
    for mask in range(2 ** len(missing)):
        fl = list(base)
        for j, e in enumerate(missing):
            fl[e - 1] = (bool(mask >> j & 1), False)          # an imputed record is coded as SEG
        _, fired = _replay_flags(fl, "patience", max_epochs)
        if fired == stop_epoch:
            candidates.append((bin(mask).count("1"), mask, fl))
    consistent = bool(candidates)
    flags = min(candidates)[2] if candidates else base
    out = {"_missing_epochs": missing, "_consistent": consistent,
           "_n_consistent_assignments": len(candidates), "_n_assignments": 2 ** len(missing)}
    for m in ES_MODES:
        r, fired = _replay_flags(flags, m, max_epochs)
        if fired is None:
            status = "censored"
        elif fired == stop_epoch:
            status = "same"
        else:
            status = f"differs({fired})"
        # is the status of this rule the same under every consistent assignment?
        robust = all(((_replay_flags(fl, m, max_epochs)[1] or 0) == (fired or 0)) for _, _, fl in candidates) if candidates else False
        out[m] = dict(r.summary(), status=status, fired=fired, robust_to_imputation=robust)
    return out


def _selftest():
    """Synthetic sequences with known answers."""
    # no record at all after epoch 1 -> patience counts from printed epoch 50 -> stops at 50+29 = 79
    seq = [(True, False)] + [(False, False)] * 179
    res = {}
    for m in ES_MODES:
        r = EarlyStopRule(m)
        st = None
        for e, (s, c) in enumerate(seq):
            if r.update(e, phase_of(e), s, c):
                st = e + 1; break
        res[m] = st
    assert res["patience"] == 79, res
    assert res["fixed180"] == 180, res
    # reset at printed 51 -> counter 0 at 51, 30 at printed 81 -> stop 81
    assert res["reset_at_phase_boundary"] == 81, res
    assert res["min_one_phase3_cycle"] == 130, res
    # CLS records in phase 1 must not reset the counter (the notebook never saves CLS in phase 1)
    r = EarlyStopRule("patience")
    for e in range(60):
        r.update(e, phase_of(e), False, True)
    assert r.counter == 0  # CLS records in phase 2 (epochs 51-60) reset it
    # last record at printed epoch 68 -> patience stops at 98, reset_at_boundary at 121
    seq = [(e + 1 <= 68, False) for e in range(180)]
    st = {}
    for m in ES_MODES:
        r = EarlyStopRule(m)
        for e, (s, c) in enumerate(seq):
            if r.update(e, phase_of(e), s, c):
                st[m] = e + 1; break
    assert st == {"patience": 98, "fixed180": 180, "reset_at_phase_boundary": 121, "min_one_phase3_cycle": 130}, st
    # shadow manager: active fixed180 never breaks early, shadows fire and snapshot once each
    snaps = []
    sh = ShadowStopping(active="fixed180", snapshot=snaps.append)
    broke = None
    for e, (s, c) in enumerate(seq):
        if sh.update(e, phase_of(e), s, c):
            broke = e + 1; break
    fin = sh.finalize(broke or 180)
    assert broke == 180 and snaps == ["patience", "reset_at_phase_boundary", "min_one_phase3_cycle", "fixed180"], (broke, snaps)
    assert all(not v["censored"] for v in fin.values())
    return st


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    st = _selftest()
    print("self-test passed:", st)
    D = json.load(open(os.path.join(here, "..", "data", "runs_extracted.json"), encoding="utf-8"))
    rows = []
    for grp, runs in (("runs29", D["runs29"]), ("extra", D["extra"])):
        for name, r in runs.items():
            es = r["epoch_saves"]
            stop = int(r["stop_epoch"])
            rep = replay_run(es, stop)
            last_seg = max((int(k) for k, v in es.items() if "SEG" in v.get("save", "")), default=None)
            last_cls = max((int(k) for k, v in es.items() if "CLS" in v.get("save", "")), default=None)
            rows.append(dict(run=name, group=grp if grp == "runs29" else r.get("tag", "extra"), stop_epoch=stop,
                             early=stop <= 98, missing_epoch_lines=rep["_missing_epochs"],
                             patience_consistent=rep["_consistent"],
                             n_consistent_assignments=rep["_n_consistent_assignments"],
                             last_seg_record=last_seg, last_cls_record=last_cls, best_seg_epoch=r.get("best_seg_epoch"),
                             replay={m: {k: v[k] for k in ("status", "fired", "robust_to_imputation", "last_reset_epoch",
                                                           "last_reset_by", "n_resets")}
                                     for m, v in rep.items() if not m.startswith("_")}))
    r29 = [x for x in rows if x["group"] == "runs29"]
    summary = {"n_runs": len(rows),
               "patience_replay_reproduces_stop": sum(x["patience_consistent"] for x in rows),
               "runs_with_missing_epoch_lines": sum(bool(x["missing_epoch_lines"]) for x in rows),
               "missing_epoch_lines_total": sum(len(x["missing_epoch_lines"]) for x in rows),
               "alt_rule_status_not_robust_to_imputation": sum(
                   not x["replay"][m]["robust_to_imputation"] for x in rows for m in ES_MODES)}
    for lab, sel in (("early_runs29", [x for x in r29 if x["early"]]), ("late_runs29", [x for x in r29 if not x["early"]]),
                     ("extra6", [x for x in rows if x["group"] != "runs29"])):
        by = {}
        for x in sel:
            k = x["replay"]["patience"]["last_reset_by"] or "none"
            by[k] = by.get(k, 0) + 1
        aff = {m: sum(x["replay"][m]["status"] != "same" for x in sel) for m in ES_MODES}
        summary[lab] = dict(
            n=len(sel), last_reset_by_task=by,
            stop_epoch_minus_last_reset=sorted(x["stop_epoch"] - x["replay"]["patience"]["last_reset_epoch"] for x in sel),
            last_reset_epoch=sorted(x["replay"]["patience"]["last_reset_epoch"] for x in sel),
            last_seg_record=sorted(x["last_seg_record"] for x in sel),
            last_cls_record=sorted(x["last_cls_record"] for x in sel if x["last_cls_record"] is not None),
            runs_whose_stop_would_change=aff,
            cls_resets_phase23_total=sum(x["replay"]["patience"]["n_resets"]["CLS"] for x in sel),
            seg_resets_total=sum(x["replay"]["patience"]["n_resets"]["SEG"] for x in sel),
            both_resets_total=sum(x["replay"]["patience"]["n_resets"]["SEG+CLS"] for x in sel))
    out = dict(summary=summary, runs=rows)
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(here, "results", "e1_replay_existing_logs.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
