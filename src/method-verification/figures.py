"""Render the temperature normalization and solver/rotation labels in Figs. 4, 7 and 12."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'extended/transport41'))
from figures_delay import ports
from mac54.figure import mac_figure
from gpu52.figures import gpu_figure
from paper_style import style
out=Path(sys.argv[1])
out.mkdir(exist_ok=True,parents=True)
style()
for name,draw in [('port-arrival',ports),('momentum',mac_figure),('policy',gpu_figure)]:
    with PdfPages(out/(name+'.pdf')) as pdf:draw(pdf)
