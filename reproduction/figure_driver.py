"""Rebuild article and supplementary figures from archived numerical inputs."""
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from unittest.mock import patch

from src.figures.paths import format_for_print

ROOT = Path(os.environ.get("DUCT_STUDY_ROOT", Path.cwd()))
LAYOUT = json.loads((Path(__file__).resolve().parents[1] / "provenance/production-layout.json").read_bytes())
ORIGINAL = ROOT / LAYOUT["stationary_directory"]
ARTICLE_PLOTS = ("heater_protocol", "flow_wall", "axial", "contact", "geometry", "pulsatile",
          "harmonic", "material_phase", "ideal", "diagnostic_fields", "direct_field",
          "outlet_face", "heater_shape", "policy_comparison")
FIELD_PLOTS = LAYOUT["field_figures"]

def filename(tag):
    return ("Supplement_Figure_" if tag.startswith("S") else "Figure_") + tag + ".pdf"

def render_pdf_script(script, dest, *arguments):
    """Use the original plotting program and apply the publication style at PDF export."""
    from matplotlib.figure import Figure

    save_pdf = Figure.savefig

    def write_pdf(figure, path, **kwargs):
        if Path(path).suffix.lower() == ".pdf":
            format_for_print(figure)
            save_pdf(figure, dest, **kwargs)

    with patch.object(Figure, "savefig", write_pdf), patch.object(sys, "argv", [str(script), *map(str, arguments)]):
        runpy.run_path(str(script), run_name="__main__")


def render_field_figure(tag, out):
    import matplotlib.pyplot as plt
    dest = out / filename(tag)
    if tag == "S7":
        render_pdf_script(ROOT / LAYOUT["mesh_plot"], dest)
    elif tag == "S8":
        base = ORIGINAL / "transport-gpu"
        with TemporaryDirectory() as temp:
            with ZipFile(base / LAYOUT["stationary_gpu_return"]) as archive:
                archive.extractall(temp)
            render_pdf_script(base / "figure.py", dest, temp, base / "analysis",
                              ORIGINAL / "material-transfer", dest)
    else:
        directory, module, func = FIELD_PLOTS[tag]
        sys.path.insert(0, str(ORIGINAL / directory))
        os.environ["THERMAL_FIGURES"] = str(out)
        mod = importlib.import_module(module)
        def export_article(fig, *unused):
            for axis in fig.axes:
                if tag == "S3" and "T_0" in axis.get_title() and "Delta" in axis.get_title():
                    axis.set_title("")
                    fig.text(.305, .6875, r"Temperature change / $\Delta T_0$",
                             fontsize=7.8, ha="right", va="center")
                if tag == "S6":
                    if "Peak excess" in axis.get_ylabel():
                        axis.set_ylabel(axis.get_ylabel().replace("Peak excess", "Signed margin"))
                    if "p_{LBM}" in axis.get_ylabel():
                        axis.set_ylabel(r"$(p_{\mathrm{LBM}}-p_{\mathrm{MAC}})\times 10^4$")
                    if "Squared maximum Mach number" in axis.get_xlabel():
                        axis.set_xlabel("Maximum lattice Mach number squared")
            format_for_print(fig)
            options = {} if directory == "plot" else {"bbox_inches": "tight", "pad_inches": .09}
            if tag in {"2", "S4", "S12"}:
                options["pad_inches"] = .22
            fig.savefig(dest, dpi=400 if directory == "plot" else 300, **options)
        if directory == "plot":
            mod.export = export_article
            getattr(mod, func)()
            if tag == "3":
                from pypdf import PdfReader, PdfWriter, Transformation
                with TemporaryDirectory() as temp:
                    bottom_path = Path(temp) / "Peak_time_predictions.pdf"
                    render_pdf_script(ROOT / "aspect_ratio_experiment/figures/plot.py", bottom_path)
                    bottom = PdfReader(bottom_path).pages[0]
                    top = PdfReader(dest).pages[0]
                    writer = PdfWriter()
                    page = writer.add_blank_page(width=top.mediabox.width,
                                                 height=top.mediabox.height + bottom.mediabox.height)
                    page.merge_transformed_page(top, Transformation().translate(ty=float(bottom.mediabox.height)))
                    page.merge_page(bottom)
                    writer.write(dest)
        else:
            importlib.import_module("paper_style").style()
            mod.save = export_article
            getattr(mod, func)(None)
    plt.close("all")


FIGURE_PROGRAMS = {
    "1": ["heater_protocol"], "4": ["flow_wall"], "5": ["axial"], "6": ["contact"], "7": ["geometry"],
    "8": ["pulsatile"], "9": ["harmonic"], "10": ["harmonic"], "11": ["material_phase"],
    "S1": ["heater_protocol", "ideal"], "S2": ["diagnostic_fields"], "S5": ["direct_field"],
    "S9": ["outlet_face"], "S10": ["heater_shape"], "S13": ["policy_comparison"],
}


def render(working, output, programs, tags):
    env = dict(os.environ, DUCT_STUDY_ROOT=str(working), DUCT_FIGURE_DIR=str(output), MPLBACKEND="Agg")
    repository = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [repository, env.get("PYTHONPATH")]))
    for program in programs:
        print("Rendering", program, flush=True)
        script = working / "article/plot_sources" / (program + ".py")
        subprocess.run([sys.executable, str(script)], cwd=working, env=env, check=True)
    for tag in tags:
        print("Rendering", filename(tag), flush=True)
        subprocess.run([sys.executable, __file__, tag, str(output)], cwd=working, env=env, check=True)


if __name__ == "__main__":
    render_field_figure(sys.argv[1], Path(sys.argv[2]))
