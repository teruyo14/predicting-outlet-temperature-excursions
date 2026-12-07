"""Recreate and checksum the original MAC comparison directory from this package."""
from pathlib import Path
from hashlib import sha256
import shutil
import json

here = Path(__file__).resolve().parent
for name,relative in json.loads((here/'shared_files.json').read_text()).items():
    target = here/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        shutil.copyfile(here.parent/relative,target)
for line in (here/'SHA256SUMS.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    if sha256((here/name).read_bytes()).hexdigest()!=digest:
        raise ValueError('File differs from the recorded solver package: '+name)
print('Solver files verified. Instructions: solver/transport41/mac54/README.md')
