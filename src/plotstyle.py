"""Figure style for the project. Colours / fonts live here; all figures follow."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy import stats

INK = "#1E1E24"
GREY = "#A3A8B4"

# main pair (scatter + fit)
BLUE = "#8D9FCD"
TEAL = "#62BE9F"
# accents
NAVY = "#4F587D"
PINK = "#C68DC0"
PURPLE = "#776B97"
SKY = "#70ACDE"
GOLD = "#F5CC7D"
ORANGE = "#FFA660"
RED = "#D85B59"
CYCLE = [BLUE, TEAL, PINK, NAVY, ORANGE, PURPLE, SKY]

# diverging / continuous map: blue -> white -> yellow -> red
DIVERGE = LinearSegmentedColormap.from_list(
    "bwr_soft", ["#5271AE", "#70ACDE", "#F4F4EF", "#F5CC7D", "#FFA660", "#D85B59"])
SEQ = DIVERGE


def tint(color, amount=0.75):
    """Blend a colour with white (amount = share of white)."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def set_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlepad": 8,
        "axes.titlelocation": "left",
        "axes.labelsize": 9.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=CYCLE),
        "axes.unicode_minus": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "text.color": INK,
        "legend.fontsize": 8.5,
        "legend.title_fontsize": 9.5,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "mathtext.default": "regular",
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def dots(ax, x, y, color=BLUE, s=30, label=None, **kw):
    """Filled circles with a thin dark outline."""
    return ax.scatter(x, y, s=s, color=color, edgecolor=INK, linewidth=0.5,
                      alpha=kw.pop("alpha", 0.9), zorder=kw.pop("zorder", 3), label=label, **kw)


def fit_line(ax, x, y, color=BLUE, label=None):
    """OLS line + 95% CI band of the fitted mean."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    slope, icpt = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    yhat = icpt + slope * xs
    resid = y - (icpt + slope * x)
    se = np.sqrt(resid @ resid / (n - 2))
    band = stats.t.ppf(0.975, n - 2) * se * np.sqrt(1 / n + (xs - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    ax.fill_between(xs, yhat - band, yhat + band, color=tint(color, 0.6), alpha=0.6, lw=0, zorder=1)
    ax.plot(xs, yhat, color=color, lw=1.6, zorder=2, label=label)


def r_text(x, y):
    r, p = stats.pearsonr(x, y)
    if p < 0.001:
        e = int(np.floor(np.log10(p)))
        ptxt = f"$P$ = {p / 10 ** e:.1f} × 10$^{{{e}}}$"
    else:
        ptxt = f"$P$ = {p:.3f}"
    return f"$r$ = {r:.2f}, {ptxt}\n$n$ = {len(x)}"


def scatter_fit(ax, x, y, color=BLUE, s=30, label=None, show_r=True):
    fit_line(ax, x, y, color=color)
    dots(ax, x, y, color=color, s=s, label=label)
    if show_r:
        ax.text(1.0, 1.02, r_text(x, y), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.5, linespacing=1.4)
    return ax


def hline(ax, y, text=None, color=GREY):
    ax.axhline(y, ls=(0, (4, 3)), color=color, lw=0.9, zorder=0)
    if text:
        ax.text(1.0, y, f" {text}", transform=ax.get_yaxis_transform(), va="center",
                ha="left", fontsize=7.5, color=color)


def legend_right(ax, title=None, **kw):
    return ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title=title, **kw)


def clean_log(ax):
    """Only label decades on a log y axis."""
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def panel(ax, letter):
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="bottom", ha="left")
