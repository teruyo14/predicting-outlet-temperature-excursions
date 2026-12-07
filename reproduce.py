"""Reproduce the paper's numerical comparisons and figures from the repository root."""
import argparse
from pathlib import Path
import sys

from reproduction.records import ROOT
from reproduction.workflows import STUDIES, figures, prepare, rescore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Recompute selected numerical results from saved tables and outlet histories.")
    complete = commands.add_parser("all", help="Check the numerical results, rebuild every figure and table, and rescore all four GPU studies on the CPU.")
    plot = commands.add_parser("figure", help="Regenerate a main or supplementary figure, or all figures.")
    plot.add_argument("number", help="1–11, S1–S13, or all")
    table = commands.add_parser("table", help="Export the case matrix or a numerical article table to CSV.")
    table.add_argument("number", help="1, 2, S1–S6, or all")
    score = commands.add_parser("rescore", help="Score the original GPU output on a CPU.")
    score.add_argument("study", choices=[*STUDIES, "all"])
    colab = commands.add_parser("prepare-colab", help="Export a GPU production notebook with its original locked inputs.")
    colab.add_argument("study", choices=STUDIES)
    restore = commands.add_parser("restore-production", help="Export a disposable working copy of the archived production layout.")
    for command in (complete, plot, table, score, colab, restore):
        command.add_argument("--output", type=Path, help="Parent directory for generated outputs (default: results).")
    args = parser.parse_args()
    if args.command == "check":
        from reproduction.checks import run
        run()
        return
    dest = (args.output or ROOT / "results").resolve()
    if dest == ROOT or any((ROOT / item).resolve() in (dest, *dest.parents)
                          for item in ("data", "src", "reference", "docs", "provenance", "reproduction", "paper", "LICENSES")):
        parser.error("Choose an output location separate from deposited inputs.")
    if args.command == "all":
        from reproduction.checks import run
        run()
    if args.command in ("figure", "table", "all"):
        label = getattr(args, "number", "all").upper()
        selection = "all" if label == "ALL" else label
    if args.command in ("all", "table"):
        from reproduction.tables import export
        export(selection, dest / "tables")
    if args.command in ("all", "rescore"):
        studies = STUDIES if args.command == "all" or args.study == "all" else [args.study]
        for study in studies:
            print("Scoring", study, flush=True)
            rescore(study, dest / study)
    if args.command in ("all", "figure"):
        figures(selection, dest / "figures")
    elif args.command == "restore-production":
        from reproduction.records import stage
        target = dest / "production"
        if target.exists():
            parser.error("Choose a new output directory for the restored production tree.")
        print("Restoring the original programs and their input paths…", flush=True)
        stage(target)
        print(target)
    elif args.command == "prepare-colab":
        prepare(args.study, dest / "colab" / args.study)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
