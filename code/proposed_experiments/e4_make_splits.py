"""E4 -- deterministic group-aware splits of BUSI (lesion images) for the multi-split design.

Input : ../data/groups_tau10.json (near-duplicate groups, perceptual-hash Hamming threshold 10;
        647 lesion images, 508 groups; 61 groups cross the article's split).
Rules :
  - benign (395) is excluded, as in every notebook (near-duplicate of test image benign (411),
    purged from the training set by cross_split_audit); 646 images remain, as in the article.
  - every near-duplicate group is assigned to ONE subset (train, val or test);
  - sizes match the article: test 101, val 101, train 444; the malignant count of test and val is
    round(101 x 210/646) = 33 (label stratification counted on the images, so groups whose members
    have conflicting labels are handled exactly);
  - split k uses numpy default_rng([20261204, k]): groups are shuffled, then each group goes to
    test if it fits the per-label targets, else to val if it fits, else to train.
Output: splits/split_{0..4}.json and splits/splits_summary.json (checks, overlaps, sha256 of the
        sorted name lists). Re-running the script reproduces the files byte for byte.
Usage : python -I -X utf8 e4_make_splits.py
"""
import collections
import hashlib
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "splits")
SPLIT_SEED = 20261204
N_SPLITS = 5
N_TEST = N_VAL = 101
EXCLUDE = ["benign (395)"]


def build_split(groups, labels, k, targets):
    rng = np.random.default_rng([SPLIT_SEED, k])
    gids = sorted(groups)
    order = [gids[i] for i in rng.permutation(len(gids))]
    cnt = {"test": collections.Counter(), "val": collections.Counter()}
    assign = {}
    for g in order:
        c = collections.Counter(labels[n] for n in groups[g])
        for s in ("test", "val"):
            if all(cnt[s][lab] + c[lab] <= targets[s][lab] for lab in c):
                cnt[s].update(c); assign[g] = s
                break
        else:
            assign[g] = "train"
    out = {s: sorted(n for g in gids if assign[g] == s for n in groups[g]) for s in ("train", "val", "test")}
    return out, assign


def main():
    os.makedirs(OUT, exist_ok=True)
    G = json.load(open(os.path.join(HERE, "..", "data", "groups_tau10.json"), encoding="utf-8"))
    rec = [r for r in G["records"] if r["name"] not in EXCLUDE]
    labels = {r["name"]: r["label"] for r in rec}
    groups = collections.defaultdict(list)
    for r in rec:
        groups[r["group"]].append(r["name"])
    groups = {g: sorted(v) for g, v in groups.items()}
    n = len(rec)
    lab_tot = collections.Counter(labels.values())
    mal = round(N_TEST * lab_tot["malignant"] / n)
    targets = {"test": {"malignant": mal, "benign": N_TEST - mal}, "val": {"malignant": mal, "benign": N_VAL - mal}}
    paper = {r["name"]: r["split"] for r in rec}
    cross_paper = sum(len({paper[m] for m in v}) > 1 for v in groups.values())
    sizes = collections.Counter(len(v) for v in groups.values())
    multi = {nm for v in groups.values() if len(v) > 1 for nm in v}
    summary = {"n_images": n, "excluded": EXCLUDE, "n_groups": len(groups), "group_size_hist": dict(sorted(sizes.items())),
               "labels": dict(lab_tot), "targets": targets, "split_seed": SPLIT_SEED, "tau": G.get("tau"),
               "paper_split_groups_crossing_subsets": cross_paper, "splits": []}
    tests = []
    for k in range(N_SPLITS):
        sp, assign = build_split(groups, labels, k, targets)
        # ---- checks ----
        sub_of = {nm: s for s in sp for nm in sp[s]}
        crossing = sum(len({sub_of[m] for m in v}) > 1 for v in groups.values())
        assert crossing == 0
        assert sorted(sub_of) == sorted(labels) and len(sub_of) == n
        nl = {s: dict(collections.Counter(labels[x] for x in sp[s])) for s in sp}
        assert len(sp["test"]) == N_TEST and len(sp["val"]) == N_VAL and len(sp["train"]) == n - N_TEST - N_VAL, \
            {s: len(v) for s, v in sp.items()}
        digest = hashlib.sha256("\n".join(f"{s}:{x}" for s in ("train", "val", "test") for x in sp[s]).encode()).hexdigest()
        doc = {"split_id": k, "seed": [SPLIT_SEED, k], "tau": G.get("tau"), "excluded": EXCLUDE,
               "rule": "near-duplicate groups kept on one side; per-label targets for test and val; greedy fill in random group order",
               "n": {s: len(v) for s, v in sp.items()}, "labels": nl, "sha256": digest,
               "train": sp["train"], "val": sp["val"], "test": sp["test"]}
        with open(os.path.join(OUT, f"split_{k}.json"), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        tests.append(set(sp["test"]))
        summary["splits"].append({
            "split_id": k, "n": doc["n"], "labels": nl, "sha256": digest, "groups_crossing_subsets": crossing,
            "share_multi_member_group_images": {s: float(np.mean([x in multi for x in sp[s]])) for s in sp},
            "test_images_from_paper_test": sum(paper[x] == "test" for x in sp["test"]),
            "test_images_from_paper_train": sum(paper[x] == "train" for x in sp["test"]),
            "test_images_from_paper_val": sum(paper[x] == "val" for x in sp["test"])})
    jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(tests, 2)]
    summary["test_overlap_jaccard_pairs"] = {"mean": float(np.mean(jac)), "min": float(np.min(jac)), "max": float(np.max(jac))}
    summary["images_in_at_least_one_test_set"] = len(set.union(*tests))
    summary["share_multi_member_group_images_overall"] = float(len(multi) / n)
    with open(os.path.join(OUT, "splits_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "splits"}, indent=1))
    for s in summary["splits"]:
        print(f"split {s['split_id']}: n {s['n']} labels {s['labels']} crossing {s['groups_crossing_subsets']} "
              f"multi-member share {({k: round(v, 3) for k, v in s['share_multi_member_group_images'].items()})} "
              f"test from paper test/val/train {s['test_images_from_paper_test']}/{s['test_images_from_paper_val']}/"
              f"{s['test_images_from_paper_train']} sha256 {s['sha256'][:12]}")


if __name__ == "__main__":
    main()
