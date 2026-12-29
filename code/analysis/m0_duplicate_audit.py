"""Summary of the released near-duplicate audit and its agreement with Pawlowska et al. (2023), Table B1.

Inputs: data/groups_tau10.json (released audit, Hamming <= 10), data/pawlowska2023_tableB1_pairs.csv,
        data/external/run1/dice_par_image_test.csv (contamination category of each test image).
Output: results/m0_duplicates.json
"""
import csv, json, os, itertools, collections
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
g = json.load(open(os.path.join(DATA, "groups_tau10.json"), encoding="utf-8"))
rec = g["records"]
names = {r["name"] for r in rec}
grp = collections.defaultdict(list)
for r in rec:
    grp[r["group"]].append(r["name"])
ours = set()
for v in grp.values():
    for a, b in itertools.combinations(sorted(v), 2):
        ours.add((a, b))

# reference pairs restricted to lesion images present in the audit, then transitive closure
ref_raw = [(r["image_a"], r["image_b"]) for r in csv.DictReader(open(os.path.join(DATA, "pawlowska2023_tableB1_pairs.csv"), encoding="utf-8"))]
ref_les = [(a, b) for a, b in ref_raw if a in names and b in names]
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
for a, b in ref_les:
    parent[find(a)] = find(b)
comp = collections.defaultdict(list)
for x in list(parent):
    comp[find(x)].append(x)
ref = set()
for v in comp.values():
    for a, b in itertools.combinations(sorted(v), 2):
        ref.add((a, b))

tp = len(ours & ref)
def wilson(k, n):
    if n == 0:
        return [None, None]
    lo = stats.binomtest(k, n).proportion_ci(method="wilson")
    return [lo.low, lo.high]
res = {
    "n_images": len(rec), "n_groups": len(grp),
    "groups_ge2": sum(1 for v in grp.values() if len(v) >= 2),
    "images_in_groups_ge2": sum(len(v) for v in grp.values() if len(v) >= 2),
    "redundant_images": sum(len(v) - 1 for v in grp.values() if len(v) >= 2),
    "ref_pairs_listed_lesion": len(set(tuple(sorted(p)) for p in ref_les)), "ref_pairs_closure": len(ref),
    "our_pairs": len(ours), "true_positive_pairs": tp,
    "precision": tp / len(ours) if ours else None, "precision_ci": wilson(tp, len(ours)),
    "recall": tp / len(ref) if ref else None, "recall_ci": wilson(tp, len(ref)),
}
cat = collections.Counter(r["categorie"] for r in csv.DictReader(open(os.path.join(DATA, "external", "run1", "dice_par_image_test.csv"), encoding="utf-8")))
res["test_categories"] = dict(cat)
json.dump(res, open(os.path.join(HERE, "..", "results", "m0_duplicates.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
