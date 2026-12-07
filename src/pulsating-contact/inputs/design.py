"""Paired material and flow contrasts, fixed without the new reference responses."""
from itertools import product
from pathlib import Path
import os

LAGS = (.25, .375, .5, .625, .75, .875, 1., 1.25, 1.5)
HORIZON = 6
COMMANDS = (HORIZON + 1.,) + LAGS
MATERIALS = tuple(product((.4, 1.2), (0., .25, .50)))

def make_case(width, period, rotation, capacity, resistance, steady=False, anchor=False):
    name = f'A{width}_P{period}_' + ('steady' if steady else 'pulse') + f'_R{rotation:+d}'
    return dict(id=f'{name}_C{round(capacity*100):03d}_RC{round(resistance*100):03d}',
                flow_id=name, width=width, period=period, rotation=rotation, capacity=capacity,
                resistance=resistance, steady=steady, anchor=anchor,
                fine=steady or anchor or ((width==4) ^ (period==2)) == (rotation>0))

CASES = [make_case(w,p,r,c,k) for w,p,r in product((2,4),(1,2),(-4,4)) for c,k in MATERIALS]
CASES += [make_case(w,1,r,c,k,steady=True) for w,r in product((2,4),(-4,4)) for c,k in MATERIALS]
CASES.append(make_case(4,1,4,.8,.1,anchor=True))
BY_ID = {c['id']: c for c in CASES}
def phases(c):
    return range(1 if c['steady'] else 16)
def pairs():
    return [(g,c) for g in ('gpu32','gpu48') for c in CASES if g=='gpu32' or c['fine']]
TOTAL=sum(len(phases(c))*len(COMMANDS) for _,c in pairs())
assert len(CASES)==73 and TOTAL==12320
def configure(c,cache):
    p=Path(cache)/c['flow_id']
    p.mkdir(parents=True,exist_ok=True)
    os.environ.update(R74_CACHE=str(p), R74_RE='15', R74_EPS='0' if c['steady'] else '.45',
                      R74_HARM='.35', R80_CAP=str(c['capacity']), R80_RC=str(c['resistance']))
    return c['width'],c['period'],c['rotation']
