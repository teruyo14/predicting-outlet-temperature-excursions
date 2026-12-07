"""Matplotlib formatting for signed outlet signals and cross-sectional fields."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE = "#194E80"
RED = "#A54236"
TEAL = "#177268"
GRAY = "#666D73"
INK = "#272727"


def style():
    mpl.rcParams.update({
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.3,
        "axes.labelsize": 9,
        "axes.titlesize": 9.2,
        "axes.titleweight": "normal",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.96,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.usetex": False,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def panel(axis, letter, title=""):
    axis.set_title(f"({letter})  {title}", loc="left", fontsize=9.2, pad=5)


def save(figure, book, name):
    options = {"bbox_inches": "tight", "pad_inches": 0.09}
    # Study notebooks with a plate-output directory also expect a PNG.
    directory = Path(__file__).with_name("release")
    if directory.is_dir():
        filename = f"Thermal_Field_Fig{name}.png" if isinstance(name, int) else str(name)
        figure.savefig(directory / filename, dpi=300, **options)
    book.savefig(figure, **options)
    plt.close(figure)
