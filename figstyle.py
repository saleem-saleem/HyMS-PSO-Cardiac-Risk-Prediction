import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#1f1f1d"
MUTED = "#6b6a63"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#9a998f"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
# method colours: proposed = blue (slot 1); baselines take the remaining slots + neutral gray
MCOL = {"MT1": CAT[1], "MT2": CAT[2], "MT3": CAT[3], "MT4": CAT[4],
        "MT5": CAT[5], "MT6": CAT[6], "MT7": CAT[7], "MT8": GRAY}
DCOL = {"UHD": CAT[0], "HF": CAT[1], "MI": CAT[2], "SPT": CAT[3], "SPTF": CAT[4], "STL": CAT[5]}


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
        "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 100, "savefig.dpi": 300, "lines.linewidth": 2,
    })


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
