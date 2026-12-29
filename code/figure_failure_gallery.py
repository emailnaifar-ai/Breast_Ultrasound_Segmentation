"""Image-level figure: persistent and borderline failures, with successes for contrast.

Columns: BUSI image | BUSI reference contour (red) | model probability map and prediction (yellow).
Under each row: how often the image is a gross failure (Dice < 20%) across the 29 retrainings
(overall, early-stopping regime, late regime) and its near-duplicate status in the fixed split.

Inputs (searched in --data-dir, the current folder and /kaggle/input):
  breast_bus_q1/test/images/<name>.png, breast_bus_q1/test/masks/<name>.png   (BUSI images and masks, not distributed here)
  predictions_14cas.npz        probability maps of model 2 for 14 test images (not distributed here)
  postproc_par_image.csv       per-image Dice written by the same evaluation session (not distributed here)
From this repository (read automatically):
  results/results.json            failure counts per image (written by analyze.py)
  data/test_contamination_tau10.csv  near-duplicate category and twins of each contaminated test image

Usage:  python figure_failure_gallery.py --data-dir <folder with these files> [--out ../figures]
Dependencies: numpy, matplotlib, Pillow. No number is typed into this script.
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=".")
ap.add_argument("--out", default=os.path.join(HERE, "..", "figures"))
ap.add_argument("--name", default="failure_gallery")
ap.add_argument("--controls", nargs="*", default=["benign (126)", "malignant (164)"],
                help="successfully segmented images shown for contrast (must be in predictions_14cas.npz)")
a = ap.parse_args()


def find(pattern):
    for root in [a.data_dir, os.getcwd(), "/kaggle/input"]:
        if root and os.path.isdir(root):
            hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
            if hits:
                return hits[0]
    raise FileNotFoundError(pattern)


missing = []
for f, src in [("predictions_14cas.npz", "evaluation session of model 2"),
               ("postproc_par_image.csv", "evaluation session of model 2"),
               ("breast_bus_q1/test/images/benign (212).png", "BUSI images prepared by data/prepare_busi.py")]:
    try:
        find(f)
    except FileNotFoundError:
        missing.append(f"  {f}  <-  {src}")
if missing:
    sys.exit("Missing inputs:\n" + "\n".join(missing))

res = json.load(open(os.path.join(HERE, "results", "results.json"), encoding="utf-8"))
fl = res["failures"]
N_RUNS = int(round(fl["counts"][0] / fl["p"][0])) if fl["p"][0] else 29
FREQ = {n: c for n, c in zip(fl["images"], fl["counts"])}
BYREG = fl["by_regime"]                      # image -> [fraction failing in early runs, in late runs]
N_EARLY, N_LATE = res["regime"]["n_early"], res["regime"]["n_late"]
CONTAM = {}
for r in csv.DictReader(open(os.path.join(HERE, "data", "test_contamination_tau10.csv"), encoding="utf-8")):
    CONTAM[r["image"]] = r
CAT = {"propre": "no near-twin", "jumelle_concordante": "concordant twin", "masque_partiel": "partly concordant twin",
       "masque_contradictoire": "contradictory twin", "conflit_etiquette": "opposite-class twin"}

pr = np.load(find("predictions_14cas.npz"))
PROB = {str(n): p.astype(np.float32) for n, p in zip(pr["names"], pr["prob"])}
THR = float(pr["seuil"])
DICE = {r["image"]: float(r["dice_avec_pp"]) for r in csv.DictReader(open(find("postproc_par_image.csv"), encoding="utf-8"))}

failing = [n for n in fl["images"] if n in PROB]            # ordered by failure frequency
cases = failing + [c for c in a.controls if c in PROB and c not in failing]
if not cases:
    sys.exit("None of the failing images is in predictions_14cas.npz")


def load(name):
    im = np.asarray(Image.open(find(f"breast_bus_q1/test/images/{name}.png")).convert("L"))
    m = np.asarray(Image.open(find(f"breast_bus_q1/test/masks/{name}.png")).convert("L")) > 127
    return im, m


def resize(p, shape):
    return np.asarray(Image.fromarray(p, mode="F").resize((shape[1], shape[0]), Image.BILINEAR))


def outline(ax, mask, color, lw=1.4):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def caption(name):
    lines = [f"Dice {DICE[name]:.1f}%" if name in DICE else ""]
    if name in FREQ:
        fe, fla = BYREG[name]
        lines.append(f"fails {FREQ[name]}/{N_RUNS} runs")
        lines.append(f"(early {round(fe * N_EARLY)}/{N_EARLY}, late {round(fla * N_LATE)}/{N_LATE})")
    else:
        lines += [f"fails 0/{N_RUNS} runs", ""]
    c = CONTAM.get(name)
    lines.append(CAT.get(c["categorie"], c["categorie"]) if c else CAT["propre"])
    return "\n".join(lines)


# Layout: one column per case, rows = image / BUSI reference / model; fits the IEEE page width.
plt.rcParams.update({"font.family": "Arial", "font.size": 7.0, "axes.linewidth": 0.6})
rows = ["Image", "BUSI reference"] + [f"Model, t = {THR:.2f}"]
NR, NCOL = len(rows), len(cases)
cell = 7.0 / NCOL
fig, axs = plt.subplots(NR, NCOL, figsize=(7.16, cell * NR + 0.95), squeeze=False,
                        gridspec_kw=dict(wspace=0.04, hspace=0.04))
for j, name in enumerate(cases):
    im, m = load(name)
    for i in range(NR):
        ax = axs[i, j]
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        if j == 0:
            ax.set_ylabel(rows[i], fontsize=7.0, fontweight="bold")
    axs[0, j].set_title(name, fontsize=7.0, fontweight="bold")
    outline(axs[1, j], m, "#e00000")
    p = resize(PROB[name], im.shape)
    ax = axs[NR - 1, j]
    ax.imshow(np.ma.masked_less(p, 0.05), cmap="magma", alpha=0.45, vmin=0, vmax=1)
    outline(ax, p > THR, "#ffd400")
    ax.set_xlabel(caption(name), fontsize=6.0, linespacing=1.15)
# colour bar of the probability overlay, with the binarisation threshold
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
bb = axs[NR - 1, NCOL - 1].get_position()
cax = fig.add_axes([bb.x1 + 0.008, bb.y0, 0.010, bb.height])
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="magma"), cax=cax, ticks=[0, 0.25, 0.5, 0.75, 1.0])
cb.ax.tick_params(labelsize=5.6, length=1.8, pad=1.2, width=0.5)
cb.set_label("Lesion probability", fontsize=6.0, labelpad=1.5)
cb.ax.axhline(THR, color="#ffd400", lw=1.3)
os.makedirs(a.out, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(a.out, f"{a.name}.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("written:", os.path.join(a.out, a.name + ".pdf"), "| rows:", cases)
