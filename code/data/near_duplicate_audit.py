"""Near-duplicate audit of the prepared BUSI copy (647 lesion images).

Usage: python near_duplicate_audit.py <breast_bus_q1> [Hamming distance, default 10]
Needs: imagehash, opencv-python, pandas, scipy, Pillow, and the output of prepare_busi.py.
Writes the image pairs (paires_quasi_doublons_tau10.csv) and the status of the test images (test_contamination_tau10.csv).
"""
import sys, hashlib, numpy as np, pandas as pd, cv2, imagehash
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = sys.argv[1]
TAU = int(sys.argv[2]) if len(sys.argv) > 2 else 10   # largest Hamming distance (64-bit DCT hash)

meta = pd.read_csv(f"{ROOT}/metadata.csv")
meta["img"] = [f"{ROOT}/{s}/images/{f}" for s, f in zip(meta.split, meta.image)]
meta["msk"] = [f"{ROOT}/{s}/masks/{f}" for s, f in zip(meta.split, meta.image)]
meta["name"] = meta.image.str.replace(".png", "", regex=False)
n = len(meta)

# 1. Hashes
ph = np.array([imagehash.phash(Image.open(p).convert("L")).hash.flatten() for p in meta.img])
md5 = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in meta.img]
D = (ph[:, None, :] != ph[None, :, :]).sum(-1)

# 2. Groups (connected components below the threshold)
A = csr_matrix((D <= TAU) & ~np.eye(n, dtype=bool))
n_groups, lab = connected_components(A, directed=False)
meta["groupe"] = lab
size = np.bincount(lab)
print(f"tau={TAU} | {n} images | {n_groups} groupes | {int((size[lab] > 1).sum())} images en groupe | "
      f"{n - n_groups} redondantes ({(n - n_groups) / n * 100:.1f} %)")
dup = pd.Series(md5).duplicated(keep=False)
print("Doublons exacts (MD5) :", meta.loc[dup, ["name", "split", "class"]].values.tolist())

# 3. Pairs: Dice between masks after registration by phase correlation
def dice(a, b):
    a, b = a > 127, b > 127
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0

rows = []
for i in range(n):
    for j in range(i + 1, n):
        if D[i, j] > TAU:
            continue
        I1 = cv2.imread(meta.img[i], 0).astype(np.float32)
        I2 = cv2.imread(meta.img[j], 0).astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(I1, I2)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        m1 = cv2.warpAffine(cv2.imread(meta.msk[i], 0), M, (I2.shape[1], I2.shape[0]), flags=cv2.INTER_NEAREST)
        m2 = cv2.imread(meta.msk[j], 0)
        rows.append(dict(image_a=meta.name[i], split_a=meta.split[i], classe_a=meta["class"][i],
                         image_b=meta.name[j], split_b=meta.split[j], classe_b=meta["class"][j],
                         hamming=int(D[i, j]), decalage_px=f"{dx:.1f},{dy:.1f}",
                         dice_masques=round(dice(m1, m2), 3),
                         conflit_etiquette=meta["class"][i] != meta["class"][j],
                         inter_decoupage=meta.split[i] != meta.split[j]))
P = pd.DataFrame(rows)
P.to_csv(f"paires_quasi_doublons_tau{TAU}.csv", index=False)
print(f"{len(P)} paires | inter-decoupages : {int(P.inter_decoupage.sum())} | "
      f"conflits d'etiquette : {int(P.conflit_etiquette.sum())}")

# 4. Status of each test image
cat = []
for i in meta.index[meta.split == "test"]:
    tw = P[((P.image_a == meta.name[i]) & (P.split_b != "test")) | ((P.image_b == meta.name[i]) & (P.split_a != "test"))]
    if tw.empty:
        c, dmin, twins = "propre", None, ""
    else:
        dmin = tw.dice_masques.min()
        twins = "; ".join(sorted({f"{r.image_a if r.image_b == meta.name[i] else r.image_b}"
                                  f" ({r.split_a if r.image_b == meta.name[i] else r.split_b})" for r in tw.itertuples()}))
        c = ("conflit_etiquette" if tw.conflit_etiquette.any() else
             "masque_contradictoire" if dmin < 0.5 else
             "masque_partiel" if dmin < 0.8 else "jumelle_concordante")
    cat.append(dict(image=meta.name[i], classe=meta["class"][i], categorie=c, dice_min_jumelle=dmin, jumelles=twins))
C = pd.DataFrame(cat).sort_values(["categorie", "image"])
C.to_csv(f"test_contamination_tau{TAU}.csv", index=False)
print(C.categorie.value_counts().to_string())
