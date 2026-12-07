"""Shared matplotlib styling for the model plots."""

import matplotlib.pyplot as plt

SERIES_1 = "#257de0"  # blue
SERIES_2 = "#f47230"  # orange
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False,
        "legend.labelcolor": TEXT_PRIMARY,
        "lines.linewidth": 2,
    })


def plot_points(ax, v, y, color, label="Measured"):
    """Measured points: filled markers with a white ring so they sit above the curve."""
    ax.scatter(v, y, s=64, color=color, edgecolor="white", linewidth=2, zorder=3, label=label)
