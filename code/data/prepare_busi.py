"""Preparation of the BUSI copy used for training, and fixed split.

Usage: python prepare_busi.py <Dataset_BUSI_with_GT> <output folder breast_bus_q1>
Needs: numpy, pandas, scikit-learn, opencv-python, and the original BUSI images (not distributed here).

Images: contrast-limited adaptive histogram equalisation (clip limit 2.0, 8 x 8 tiles), then 512 x 512 pixels.
Masks: union of all masks of an image, 512 x 512 pixels, nearest neighbour; masks below 50 pixels would be dropped (none).
Split: random, seed 42, by the image number of the file name, so benign (n) and malignant (n) are in the same subset. This
number is not a patient identifier; BUSI provides none. The script gives 445 training, 101 validation, and 101 test images;
the training code then removes benign (395), a near-duplicate of the test image benign (411). The result is stored in split.csv.
"""
import os
import sys
from glob import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

IMG_SIZE = 512
SEED = 42
BUSI_PATH, OUTPUT = sys.argv[1], sys.argv[2]

for split in ["train", "val", "test"]:
    Path(f"{OUTPUT}/{split}/images").mkdir(parents=True, exist_ok=True)
    Path(f"{OUTPUT}/{split}/masks").mkdir(parents=True, exist_ok=True)


def enhance_ultrasound(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2RGB)


def merge_busi_masks(img_path):
    merged = None
    base = img_path[:-len(".png")]
    for m in [p for p in glob(os.path.join(os.path.dirname(img_path), "*_mask*.png")) if p.startswith(base + "_mask")]:
        mask = cv2.imread(m, 0)
        merged = mask if merged is None else np.maximum(merged, mask)
    return merged


def preprocess(img, mask):
    img = cv2.resize(enhance_ultrasound(img), (IMG_SIZE, IMG_SIZE))
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.uint8) * 255
    return (None, None) if np.sum(mask > 0) < 50 else (img, mask)


records = []
for cls in ["benign", "malignant"]:
    for img_p in sorted(glob(os.path.join(BUSI_PATH, cls, "*.png"))):
        if "_mask" in img_p or merge_busi_masks(img_p) is None:
            continue
        number = os.path.basename(img_p).split("(")[-1].split(")")[0]
        records.append({"image_path": img_p, "class": cls, "image_number": "BUSI_" + number})
df = pd.DataFrame(records)

gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
train_val_idx, test_idx = next(gss_test.split(df, groups=df["image_number"]))
train_val_df, test_df = df.iloc[train_val_idx], df.iloc[test_idx]
gss_val = GroupShuffleSplit(n_splits=1, test_size=0.176, random_state=SEED)
train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["image_number"]))
train_df, val_df = train_val_df.iloc[train_idx], train_val_df.iloc[val_idx]

meta = []
for split, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
    for _, row in part.iterrows():
        img, mask = preprocess(cv2.imread(row.image_path), merge_busi_masks(row.image_path))
        if img is None:
            continue
        name = os.path.basename(row.image_path)
        cv2.imwrite(f"{OUTPUT}/{split}/images/{name}", img)
        cv2.imwrite(f"{OUTPUT}/{split}/masks/{name}", mask)
        meta.append({"image": name, "class": row["class"], "patient_id": row.image_number, "split": split})   # column name read by the training code
pd.DataFrame(meta).to_csv(f"{OUTPUT}/metadata.csv", index=False)
print("train", len(train_df), "val", len(val_df), "test", len(test_df))
