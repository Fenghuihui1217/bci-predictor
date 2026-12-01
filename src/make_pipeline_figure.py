"""Draws figures/pipeline.png: the three stages of the project on one page."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from plotstyle import INK, GREY, NAVY, TEAL, PINK, set_style, tint

set_style()
FIG = Path(__file__).resolve().parents[1] / "figures"

fig, ax = plt.subplots(figsize=(10, 7.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")


def box(x, y, w, h, text, color, fill=0.88, size=8.3, weight="normal", lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=tint(color, fill), ec=color, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=INK, weight=weight, linespacing=1.35)


def arrow(x0, y0, x1, y1, color=GREY):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=9,
                                shrinkA=0, shrinkB=0))


def column(x, w, top, steps, color, gap=2.2):
    """Vertical chain of boxes; the last one is the result. Returns bottom y."""
    y = top
    for i, (text, h) in enumerate(steps):
        last = i == len(steps) - 1
        box(x, y - h, w, h, text, color, fill=0.62 if last else 0.9)
        if not last:
            arrow(x + w / 2, y - h, x + w / 2, y - h - gap, color)
        y -= h + gap
    return y + gap


# data
box(3, 89, 94, 8.5,
    "Dreyer et al. (2023): 87 people, 27 EEG channels, left vs right hand motor imagery, one session\n"
    "resting baselines (eyes open / closed)  ·  R1-R2 calibration, no feedback  ·  R3-R6 online feedback (40 trials each)",
    INK, fill=0.94, size=8.5)

# stage titles
ax.text(3, 84, "Stage 1  Does the SMR predictor replicate?", fontsize=10, weight="bold", color=NAVY)
ax.text(52, 84, "Stage 2  Connectivity, or only SNR?", fontsize=10, weight="bold", color=TEAL)

s1 = column(3, 45, 81.5, [
    ("eyes-open rest, 3 min", 4.6),
    ("cleaning rules fixed before looking at r\n(bad channels, bad 2 s epochs, 1-40 Hz amplitude check)", 6.6),
    ("small Laplacian at C3, Cz, C4  →  Welch spectrum", 4.6),
    ("mu peak above the 1/f background (dB)", 4.6),
    ("r = 0.53 with online accuracy (N = 87)\n72 analysis versions: r = 0.48 to 0.54", 7.0),
], NAVY)

s2 = column(52, 45, 81.5, [
    ("rest, and fixation (2 to 1 s before the arrow)", 4.6),
    ("interpolate bad channels  →  CSD", 4.6),
    ("|ImCoh| 9-14 Hz, FC-CP pairs in each hemisphere\nsurrogate floor removed", 6.6),
    ("partial correlation, controlling SNR of the same electrodes\nBayes factors, SNR-only simulations", 6.6),
    ("fixation, within hemisphere: partial rho = 0.29 (N = 80)\nBF10 = 3.8 to 19.7 depending on prior; rest: unclear", 7.0),
], TEAL)

# stage 3: the two markers come down a shared lane into the model box
lane = 38
mx = 69, 28          # model box x, width
ax.plot([25.5, 25.5, 71], [s1, lane, lane], color=NAVY, lw=1.0)
arrow(71, lane, 71, 30, NAVY)
arrow(76, s2, 76, 30, TEAL)
ax.text(27, lane + 0.8, "marker per person", fontsize=7.8, color=GREY)

ax.text(3, 33.2, "Stage 3  Does a marker's value depend on the decoder?", fontsize=10,
        weight="bold", color=PINK)
box(3, 21, 28, 9, "check first: replay the saved\nonline decoder (80 people),\nthen retrain it from R1-R2", PINK, fill=0.9)
box(35, 21, 30, 9, "4 decoders, local → global\nLaplacian · CSP · Riemann · FUCONE\ntrain R1-R2, test R3-R6", PINK, fill=0.9)
box(69, 21, 28, 9, "logit(acc) ~ marker x decoder\n+ random intercept per person\nplan committed before running", PINK, fill=0.9)
arrow(31, 25.5, 35, 25.5, PINK)
arrow(65, 25.5, 69, 25.5, PINK)
arrow(83, 21, 83, 17.5, PINK)

box(27, 3.5, 70, 14,
    "SMR predicts all four decoders about equally (r = 0.50 to 0.58)\n"
    "ImCoh: partial r = 0.11 (Laplacian) to 0.29 (CSP), the drop is at the Laplacian only\n"
    "no trend from local to global for either marker (H1 p = 0.53, H2 p = 0.34, Holm)\n"
    "same with each person's online band; with 10-fold CV over all runs\n"
    "the ImCoh trend reaches p = 0.04, so that part is not fully stable",
    PINK, fill=0.62)

ax.text(3, 10.5, "exploratory, not tested:\nImCoh-only decoder\nmatched R3-R6 trends", fontsize=7.8,
        color=GREY, va="center", linespacing=1.35)

fig.savefig(FIG / "pipeline.png", dpi=200, bbox_inches="tight", facecolor="white")
print("saved", FIG / "pipeline.png")
