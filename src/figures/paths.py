"""Publication palette, print typography, and figure output paths."""
import os
from pathlib import Path

from matplotlib.text import Text

ROOT = Path(os.environ.get("DUCT_STUDY_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
OUTPUT = Path(os.environ.get("DUCT_FIGURE_DIR", ROOT / "article" / "figures"))

BLUE = "#194E80"
VERMILION = "#A44221"
TEAL = "#177268"
PLUM = "#684789"
INK = "#27323B"


def format_for_print(figure):
    """Keep numerical panels legible while preserving field scales and map geometry."""
    for label in figure.findobj(Text):
        label.set_fontfamily("DejaVu Sans")
    for axis in figure.axes:
        if not axis.axison or getattr(axis, "_colorbar", None) is not None:
            continue
        # Map and cutaway axes have their own orientation, borders and physical ticks.
        if axis.name != "rectilinear":
            continue
        for title in (axis.title, axis._left_title, axis._right_title):
            if title.get_text().lstrip().startswith("("):
                title.set_fontweight("semibold")
        if not axis.images and not axis.collections and not axis.lines:
            continue
        for spine in (axis.spines["left"], axis.spines["bottom"]):
            spine.set_linewidth(0.75)
            spine.set_edgecolor(INK)
        axis.tick_params(which="major", direction="out", width=0.7, color=INK)
        for label in axis.get_xticklabels() + axis.get_yticklabels():
            label.set_fontsize(max(7.2, label.get_fontsize()))
        for label in (axis.xaxis.label, axis.yaxis.label):
            label.set_color(INK)
            label.set_fontsize(max(8.2, label.get_fontsize()))
    legends = list(figure.legends) + [a.get_legend() for a in figure.axes if a.get_legend()]
    for legend in legends:
        legend.set_frame_on(False)
        for text in legend.get_texts():
            text.set_fontsize(max(7.2, text.get_fontsize()))
            text.set_color(INK)


def save(fig, filename, *, pad_inches=0.11):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    format_for_print(fig)
    fig.savefig(OUTPUT / filename, bbox_inches="tight", pad_inches=pad_inches, dpi=400)
