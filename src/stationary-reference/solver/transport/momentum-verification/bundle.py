"""Build the self-contained solver comparison and verify its content digests."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED
here=Path(__file__).resolve().parent
base=here.parent
root=base.parent
files={p for p in here.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
for mask in ['lbm/flow.py','lbm/flow.cpp','lbm/flow_core.h','lbm/thermal.py','lbm/delay_response.py',
             'lbm/spacing.py','lbm/spacing_bands.py','lbm/excursion_shape.py','lbm/l4_probability.py',
             'lbm/axial_ports.py','rl50/*.cpp','rl50/experiment.py','rl50/score.py',
             'govern51/sequential.py','govern51/pulse.py','govern51/two_gain.cpp','govern51/results/risk/*.json',
             'results/delay/ports_*.npz','results/l4/PRFluids_A100_PRODUCTION_results.zip',
             'gpu52/PRFluids_Delay_GPU_results.zip','gpu52/results/frozen_risk.csv',
             'long53/PRFluids_LongInterval_GPU_results.zip','paper_style.py','release/Core_Figure_09.png']:
    files.update(base.glob(mask))
target=base/'release/PRFluids_MAC_D3Q27_Comparison.zip'
with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=5) as z:
    manifest=[]
    for p in sorted(files):
        name=p.relative_to(root).as_posix();data=p.read_bytes()
        z.writestr(name,data);manifest.append(sha256(data).hexdigest()+'  '+name)
    z.writestr('SHA256SUMS.txt','\n'.join(manifest)+'\n')
with ZipFile(target) as z:
    assert all(sha256(z.read(v[66:])).hexdigest()==v[:64] for v in manifest)
print(target.name,target.stat().st_size,len(files))
