"""One chart style for the whole project."""
import matplotlib.pyplot as plt

# Colour-blind-friendly. Each method keeps the same colour in every chart.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY = "#191919", "#666666"


def set_style():
    plt.rcParams.update({
        "figure.figsize": (9, 4.5), "figure.dpi": 110, "savefig.dpi": 160,
        "savefig.bbox": "tight", "font.size": 10,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY, "text.color": INK,
        "xtick.color": GREY, "ytick.color": GREY,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": True, "legend.framealpha": 1, "legend.edgecolor": "white",
    })
