"""Shared matplotlib style so all three decks look like one system."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Validated categorical palette (fixed order, never cycled)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def apply():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT, "axes.edgecolor": "#bbbbbb", "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=SERIES),
        "lines.linewidth": 2, "legend.frameon": False,
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)
