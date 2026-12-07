"""Use the archived finite-volume fields and traces with consistent temperature units."""
import sys
from paths import ROOT, save
sys.path.insert(0, str(ROOT / 'revision68/build/original/extended/transport41'))
import paper_fields
import paper_style

def colorbar(fig, cax, cmap, norm, label, ticks):
    original(fig, cax, cmap, norm, r'Local temperature change  $\Delta T/\Delta T_0$', ticks)

original = paper_fields.cb
paper_fields.cb = colorbar
paper_fields.save = lambda figure, book, num: save(figure, 'Supplement_Figure_S2.pdf')
paper_style.style()
paper_fields.f45(None, 5)
