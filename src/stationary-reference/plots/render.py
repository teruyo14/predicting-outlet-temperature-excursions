"""Export each manuscript figure from data in this archive."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
from paper_style import style
from field import long_field
from momentum import mac_figure
from correction import focus
import protocol
out = Path(__file__).resolve().parents[1]/'figures'
style()
for name, render in [('field',long_field),('momentum',mac_figure),('correction',focus)]:
    with PdfPages(out/(name+'.pdf')) as book:
        render(book)
