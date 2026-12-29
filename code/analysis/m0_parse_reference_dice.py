"""Parse the per-image Dice of the reference model for 14 test images from the logged output
of the notebook audit-postprocessing.ipynb.

Usage: python m0_parse_reference_dice.py <audit-postprocessing.ipynb.txt>  -> data/dice_reference_model_14cases.csv
"""
import csv, os, re, sys

txt = open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "nbtext", "audit-postprocessing.ipynb.txt"), encoding="utf-8").read()
block = txt.split("les 14 cas")[1]
rows = re.findall(r"^\s*((?:benign|malignant) \(\d+\))\s+([\d.]+)\s+([\d.]+)\s*$", block, re.M)[:14]
assert len(rows) == 14, rows
thr = re.search(r"'seuil': ([\d.]+)", block).group(1)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dice_reference_model_14cases.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image", "dice_with_postprocessing", "dice_without_postprocessing", "threshold", "source"])
    for name, a, b in rows:
        w.writerow([name, a, b, thr, "audit-postprocessing.ipynb output"])
print(f"{len(rows)} rows ->", out)
