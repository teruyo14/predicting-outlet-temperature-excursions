"""Collect shared solver sources from the deposit and generalize cycle indexing for sub-transit periods."""
import ast
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import sys

ROOT=Path(__file__).resolve().parents[2]
def build(target):
    code=target/"code";code.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/"LICENSE.md",target/"LICENSE.md")
    shutil.copytree(ROOT/"LICENSES",target/"LICENSES",dirs_exist_ok=True)
    paths=json.loads((ROOT/"provenance/paths.json").read_text())
    for f in ("reference.py","gpu.py","kernels.cu","direct.cpp","predict.py","mac.py","orbit.py"):
        old=(ROOT/paths["revision74/bundle/code/"+f]).read_text()
        if f=="orbit.py": old=old.replace("range(30)","range(max(30, round(30/p)))")
        if f=="reference.py":
            old=old.replace("p*bfreq","round(p*bfreq)")
        if f=="gpu.py":
            old=old.replace("p*bf//PHASES","round(p*bf)//PHASES").replace("ny,p*bf)","ny,round(p*bf))")
        if f.endswith(".py"): ast.parse(old)
        (code/f).write_text(old)
    source=(ROOT/"src/refinement-and-control/periodic.py").read_text()
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="integrate")
    fn=ast.get_source_segment(source,function).replace("np.arange(PHASES)*p*CLOCK","np.arange(PHASES)*round(p*CLOCK)")
    (code/"modal_advance.py").write_text("import numpy as np\n\n"+fn+"\n")
    for f in ("study.py","score.py","verify_momentum.py","PROTOCOL.md"):
        shutil.copyfile(Path(__file__).with_name(f),target/f)

    shutil.copytree(ROOT/"data/short-period-verification",target/"validation",dirs_exist_ok=True)
    forecasts=ROOT/"data/short-period-forecasts"
    if (forecasts/"predictions.json").is_file():
        shutil.copytree(forecasts,target/"forecasts",dirs_exist_ok=True)

if __name__=="__main__":
    target=Path(sys.argv[1]).resolve()
    if target.suffix==".zip":
        with TemporaryDirectory() as tmp:
            source=Path(tmp);build(source)
            with ZipFile(target,"w",compression=ZIP_DEFLATED) as archive:
                for file in sorted(source.rglob("*")):
                    if file.is_file():archive.write(file,file.relative_to(source))
    else:
        build(target)
