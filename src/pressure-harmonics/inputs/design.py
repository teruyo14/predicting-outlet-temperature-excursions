"""Exhaustive factorial design. The paired, finer subset is fixed without outlet data."""
from itertools import product
from math import pi

PHASES = 16
LAGS = (.25, .375, .5, .625, .75, .875, 1., 1.25, 1.5)
COMMANDS = (4.,) + LAGS  # heater stays on through the 3 t0 observation window for command zero
STAGES = ['gpu32', 'gpu48']

def conditions():
    cases = []
    for w, t, re, amp, harm, sign in product(range(2), repeat=6):
        case = dict(width=(2, 4)[w], period=(1, 2)[t], re=(9, 15)[re],
                    eps=(.20, .45)[amp], harmonic=(0., .35)[harm], rotation=(-4, 4)[sign],
                    fine=(amp == (w ^ t) and harm == (t ^ re)))
        case['id'] = f'A{case["width"]}_P{case["period"]}_Re{case["re"]}_E{int(100*case["eps"])}_H{int(100*case["harmonic"])}_R{case["rotation"]:+d}'
        cases.append(case)
    return cases

CASES = conditions()
BY_ID = {item['id']: item for item in CASES}
assert len(BY_ID) == 64 and sum(c['fine'] for c in CASES) == 16
TOTAL = (len(CASES) + sum(c['fine'] for c in CASES))*PHASES*len(COMMANDS)
assert TOTAL == 12800
