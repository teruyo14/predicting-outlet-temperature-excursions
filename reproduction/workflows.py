"""Adapter for the locked production runs. Public commands use the physical study names."""
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile
from shutil import copy2, copytree
import subprocess
import sys
from tempfile import TemporaryDirectory
from .records import ROOT, INDEX, pack_members, read_record, stage

LAYOUT = json.loads((ROOT / "provenance/production-layout.json").read_bytes())
LEGACY_STUDIES = LAYOUT["studies"]
STUDIES = (*LEGACY_STUDIES, "short-period")


def invoke(args, directory, log_path):
    with log_path.open("ab") as log:
        completed = subprocess.run([sys.executable, *map(str, args)], cwd=directory, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"The calculation failed. See {log_path}.\n" + log_path.read_text(errors="replace")[-2000:])


def rescore(study, dest):
    if study == "short-period":
        from .frequency.diagnostics import diagnostics, phase_modulation
        from .frequency.package import build
        data = ROOT / "data/short-period-pulsation/direct"
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as tmp:
            working = Path(tmp)
            build(working)
            invoke([working / "score.py", data, dest], working, dest / "scoring.log")
        diagnostics(dest)
        phase_modulation(data, dest, ROOT / "data/short-period-forecasts")
        return
    record = LEGACY_STUDIES[study]
    script = record["scoring_program"]
    forecast = record["locked_forecast"]
    direct = record["direct_histories"]
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        working = Path(tmp)
        names = [script, forecast, direct]
        if study == "pressure-harmonics":
            names.append(LAYOUT["independent_cpu_reference"])
        stage(working, names)
        output = working / Path(script).parent / "derived"
        args = [working / script]
        if study == "sinusoidal-flow":
            args.append(working / forecast)
        elif study == "pulsating-contact":
            args.extend([working / direct, working / forecast, output])
        log = dest / "scoring.log"
        log.write_text("")
        invoke(args, working, log)
        copytree(output, dest, dirs_exist_ok=True)
    print(f"{study}: scored saved direct histories against fixed predictions. Tables: {dest}", flush=True)


def prepare(study, dest):
    if study == "short-period":
        from .frequency import package
        dest.mkdir(parents=True, exist_ok=True)
        script = Path(package.__file__)
        copy2(script.with_name("Short_Period_Pulsation_Colab.ipynb"), dest)
        subprocess.run([sys.executable, str(script), str(dest / "Short_Period_Pulsation_Inputs.zip")], check=True)
        return
    forecast = LEGACY_STUDIES[study]["locked_forecast"]
    notebook = LEGACY_STUDIES[study]["notebook"]
    dest.mkdir(parents=True, exist_ok=True)
    aliases = json.loads(INDEX.read_bytes())
    book = json.loads(read_record(aliases[notebook]))
    bundle = read_record(aliases[forecast])
    if study in ("pressure-harmonics", "pulsating-contact"):
        # A new run uses English study notes. Refresh only their entries in its copy of the lock.
        # The archived lock and run identifiers for the original direct histories remain available.
        with ZipFile(BytesIO(bundle)) as original:
            lock = json.loads(original.read("LOCK.json"))
            checks = lock["sha256" if study == "pressure-harmonics" else "files"]
            for name in ("PROTOCOL.md", "ANALYSIS_NOTE.md"):
                if name in checks:
                    checks[name] = sha256(original.read(name)).hexdigest()
            entries = ((name, json.dumps(lock, indent=2).encode() if name == "LOCK.json" else original.read(name))
                       for name in original.namelist())
            bundle = pack_members(entries)
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                source = re.sub(r"(?m)^SHA = '[0-9a-f]{64}'$", f"SHA = '{sha256(bundle).hexdigest()}'", source)
                cell["source"] = source.splitlines(keepends=True)
    (dest / (study + ".ipynb")).write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")
    (dest / Path(forecast).name).write_bytes(bundle)
    print(f"Open {study}.ipynb in a Colab GPU runtime. Supply the accompanying input ZIP at its upload prompt.")


def figures(selection, destination):
    from .figure_driver import FIELD_PLOTS, ARTICLE_PLOTS, FIGURE_PROGRAMS, filename
    figure_numbers = [*FIGURE_PROGRAMS, *FIELD_PLOTS, "S7", "S8"]
    if selection != "all" and selection not in figure_numbers:
        raise ValueError("Choose a figure from 1–11, S1–S13, or all.")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        working = Path(tmp)
        print("Preparing inputs for the plotting programs…", flush=True)
        # Only the plotting dependency tree is staged. GPU production notebooks and velocity caches are unnecessary.
        paths = json.loads(INDEX.read_bytes())
        needed = [name for name in paths if not name.endswith(".ipynb")
                  and "/cache/" not in name and "/orbits/" not in name and "/pilot_cache/" not in name
                  and (not name.endswith(".zip") or name in LAYOUT["plot_archives"])]
        if selection == "11":
            needed = [name for name in paths if name.startswith("article/plot_sources/material_phase") or name == "article/plot_sources/paths.py"]
        stage(working, needed)
        out = working / "rendered"
        out.mkdir()
        programs = ARTICLE_PLOTS if selection == "all" else FIGURE_PROGRAMS.get(selection, [])
        tags = [*FIELD_PLOTS, "S7", "S8"] if selection == "all" else ([selection] if not programs else [])
        from .figure_driver import render
        render(working, out, programs, tags)
        selected = figure_numbers if selection == "all" else [selection]
        expected = [filename(number) for number in selected]
        if "S1" in selected:
            expected.append("Diagnostic_switches.pdf")
        for name in expected:
            if not (out / name).is_file() or (out / name).stat().st_size < 800:
                raise ValueError("Missing rendered figure: " + name)
            copy2(out / name, destination / name)
    print(f"Regenerated {len(expected)} PDF(s) in {destination}", flush=True)
