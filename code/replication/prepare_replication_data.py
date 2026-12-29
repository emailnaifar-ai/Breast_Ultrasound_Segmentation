"""Builds the 128 x 128 grayscale copy of the BUSI lesion images and masks, and the fixed split file.
Usage: python prepare_replication_data.py <Dataset_BUSI_with_GT> <split.csv> <output npz>"""
import csv, glob, json, os, sys
import numpy as np
from PIL import Image
src, split, out = sys.argv[1:4]; here = os.path.dirname(os.path.abspath(__file__)); N, I, M, L = [], [], [], []
for lab, cls in enumerate(("benign", "malignant")):
    for p in sorted(glob.glob(os.path.join(src, cls, "*.png"))):
        if "_mask" in p: continue
        m = np.max([np.array(Image.open(q).convert("L").resize(Image.open(p).size, Image.NEAREST)) for q in glob.glob(glob.escape(p[:-4]) + "_mask*.png")], 0)
        I.append(np.array(Image.open(p).convert("L").resize((128, 128), Image.BILINEAR))); M.append(np.array(Image.fromarray(m).resize((128, 128), Image.NEAREST)) > 127); L.append(lab); N.append(os.path.basename(p)[:-4])
np.savez_compressed(out, name=np.array(N), image=np.array(I, np.uint8), mask=np.array(M), label=np.array(L, np.int8))
rows = list(csv.DictReader(open(split, encoding="utf-8"))); os.makedirs(os.path.join(here, "splits"), exist_ok=True)
json.dump({k: [r["image"] for r in rows if r["subset"] == k] for k in ("train", "val", "test")}, open(os.path.join(here, "splits", "article.json"), "w"))
print(len(N), "images", sum(L), "malignant; empty masks", int((np.array(M).sum((1, 2)) == 0).sum()), {k: sum(r["subset"] == k for r in rows) for k in ("train", "val", "test")}, set(r["subset"] for r in rows))
