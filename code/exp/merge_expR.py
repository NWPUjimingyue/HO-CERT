"""Merge the certified bounds of expR_<grid>_bounds into expR_<grid> (PEGASE runs the two parts in parallel)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import load, save

name = sys.argv[1] if len(sys.argv) > 1 else 'pegase89'
d = dict(load(f'expR_{name}')); b = load(f'expR_{name}_bounds')
assert np.array_equal(d['buses'], b['buses'])
d['A_lo'] = b['A_lo']; d['A_up'] = b['A_up']; d['bound_buses'] = b['sub']
save(f'expR_{name}', **d)
print('merged', name, 'bounds for', len(b['sub']), 'buses')
