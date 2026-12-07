import os
from pathlib import Path
def configure(case, cache):
    cache=Path(cache)/case['id']
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.update(R74_CACHE=str(cache), R74_RE=str(case['re']),
                      R74_EPS=str(case['eps']), R74_HARM=str(case['harmonic']))
    return case['width'],case['period'],case['rotation']
