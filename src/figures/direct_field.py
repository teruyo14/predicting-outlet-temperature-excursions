from paths import ROOT, save
import sys
import matplotlib.pyplot as plt
plots=ROOT/'revision68/build/original/base/plots'
sys.path.insert(0,str(plots))
from paper_style import style
import field
style()
class FigureOutput:
    def savefig(self, figure, **kwargs):
        save(figure, 'Supplement_Figure_S5.pdf', pad_inches=0.22)
field.long_field(FigureOutput())
