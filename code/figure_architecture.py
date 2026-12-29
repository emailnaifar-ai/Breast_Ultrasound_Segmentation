"""Architecture diagram of the multi-task network, drawn from the class definition EviMambaCRC (notebook code)."""
import sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = sys.argv[1]
INK, INK2, AXIS = "#0b0b0b", "#3d3c3a", "#8f8d86"
C = dict(enc=("#e9eef7", "#7f9cc9"), ssm=("#fdeee4", "#dd8a57"), dec=("#e8f4ee", "#5fa886"), cls=("#f3ecf8", "#a07cc0"),
         head=("#ffffff", "#5b5a56"), unc=("#fff7dc", "#c9a227"))
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
W, H = 7.16, 3.35
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W * 100); ax.set_ylim(0, H * 100); ax.axis("off")

def box(x, y, w, h, txt, kind, fs=6.2, bold=False):
    f, e = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", fc=f, ec=e, lw=0.8, zorder=3))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK, zorder=4, linespacing=1.12, fontweight="bold" if bold else "normal")

def arr(x0, y0, x1, y1, col=AXIS, ls="-", lw=0.8, cs="arc3,rad=0"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, mutation_scale=6.5, shrinkA=0, shrinkB=0, connectionstyle=cs))

def line(pts, col=AXIS, ls="-", lw=0.8):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=lw, zorder=2, solid_capstyle="round")

def head(x, y, t, ha="center"):
    ax.text(x, y, t, ha=ha, va="center", fontsize=6.8, fontweight="bold", color=INK2)

# column titles
head(97, 323, "Encoder (ResNet-34)"); head(280, 323, "Segmentation decoder"); head(442, 323, "Output heads"); head(616, 323, "Uncertainty and operating points")

# encoder column; decoder column aligned stage by stage
ys = [285, 241, 197, 153, 109]
box(8, 285, 44, 24, "Input\n384 × 384", "head", 5.9)
enc = [("c$_1$   64 ch, 1/2", 285), ("c$_2$   64 ch, 1/4", 241), ("c$_3$   128 ch, 1/8", 197), ("c$_4$   256 ch, 1/16", 153), ("c$_5$   512 ch, 1/32", 109)]
for t, y in enc:
    box(66, y, 78, 24, t, "enc")
arr(52, 297, 66, 297)
for a, b in zip(ys[:-1], ys[1:]):
    arr(105, a, 105, b + 24)
box(156, 153, 50, 24, "2-D SSM", "ssm"); box(156, 109, 50, 24, "2-D SSM", "ssm")
arr(144, 165, 156, 165); arr(144, 121, 156, 121)
dec = [("d$_1$   256 ch, 1/16", 153), ("d$_2$   128 ch, 1/8", 197), ("d$_3$   64 ch, 1/4", 241), ("d$_4$   64 ch, 1/2", 285)]
for t, y in dec:
    box(236, y, 88, 24, t, "dec")
arr(206, 165, 236, 165)                                  # skip c4
line([(206, 121), (280, 121)]); arr(280, 121, 280, 153)   # c5 up to d1
for a, b in ((177, 197), (221, 241), (265, 285)):
    arr(280, a, 280, b)
arr(144, 209, 236, 209); arr(144, 253, 236, 253); arr(144, 297, 236, 297)
box(338, 285, 40, 24, "d$_5$   32 ch\nfull size", "dec", 5.7); arr(324, 297, 338, 297)
ax.text(233, 186, "deep supervision\nat d$_2$–d$_4$", fontsize=5.0, color=INK2, ha="right", va="center", linespacing=1.0)

# heads
hx, hw = 396, 98
box(hx, 285, hw, 24, "Segmentation\nsigmoid, p", "head"); box(hx, 247, hw, 24, "Evidential segmentation\nBeta evidence", "head", 5.6); box(hx, 209, hw, 24, "Boundary\nsigmoid", "head")
arr(378, 297, hx, 297)
line([(388, 297), (388, 221)]); arr(388, 259, hx, 259); arr(388, 221, hx, 221)

# classification branch
box(66, 50, 100, 28, "ASPP (c$_5$) + low-level c$_2$\nDeepLabV3+-type decoder", "cls", 5.7)
box(186, 50, 78, 28, "Attention pooling\nof c$_5$", "cls", 5.9)
box(290, 50, 74, 28, "Concatenate\nMLP 512–128", "cls", 5.9)
box(hx, 50, hw, 28, "Classification\nDirichlet evidence e$_1$, e$_2$", "head", 5.6)
line([(181, 109), (181, 92), (116, 92)]); arr(116, 92, 116, 78); line([(181, 92), (225, 92)]); arr(225, 92, 225, 78)
line([(66, 253), (58, 253), (58, 64)]); arr(58, 64, 66, 64)                        # c2 to low-level input
arr(264, 64, 290, 64)
line([(116, 50), (116, 38), (327, 38)]); arr(327, 38, 327, 50)
line([(358, 285), (358, 92), (345, 92)]); arr(345, 92, 345, 78)                     # d5 pooled features
ax.text(361, 150, "pooled\nd$_5$", fontsize=5.3, color=INK2, ha="left", va="center", linespacing=1.0)
arr(364, 64, hx, 64)
# evidential feedback
line([(443, 50), (443, 16), (22, 16), (22, 243)], col=C["ssm"][1], ls=(0, (3, 2)))
arr(22, 243, 66, 243, col=C["ssm"][1], ls=(0, (3, 2)))
ax.text(232, 9, "malignancy evidence re-weights c$_2$–c$_5$ and the decoder is run a second time", fontsize=5.6, color="#a85a2b", ha="center", va="center")

# uncertainty and operating points
ux, uw = 516, 192
box(ux, 278, uw, 34, "Four test-time views, averaged map p\nbinarization threshold; CRC region p > λ", "unc", 5.8)
box(ux, 234, uw, 34, "Scores from p: band fraction (retained), pixel entropy,\nview disagreement, inverse predicted area", "unc", 5.7)
box(ux, 196, uw, 28, "Epistemic segmentation uncertainty (Beta)", "unc", 5.8)
box(ux, 72, uw, 34, "Temperature T, class probabilities\nECE, NLL, Brier score; decision threshold", "unc", 5.8)
box(ux, 32, uw, 28, "Evidential classification vacuity", "unc", 5.8)
arr(494, 297, ux, 297); line([(502, 297), (502, 251)]); arr(502, 251, ux, 251)
line([(494, 259), (496, 259), (496, 210)]); arr(496, 210, ux, 210)
line([(494, 64), (502, 64), (502, 89)]); arr(502, 89, ux, 89); line([(502, 64), (502, 46)]); arr(502, 46, ux, 46)
ax.text(ux + uw / 2, 151, "pixel-level probabilities (above): not assessed for calibration\nimage-level class probabilities (below): calibration metrics", fontsize=5.5,
        color=INK2, ha="center", va="center", style="italic", linespacing=1.35)
ax.plot([ux + 4, ux + uw - 4], [180, 180], color=AXIS, lw=0.5, ls=(0, (2, 1.5))); ax.plot([ux + 4, ux + uw - 4], [122, 122], color=AXIS, lw=0.5, ls=(0, (2, 1.5)))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "architecture." + ext), dpi=220)
