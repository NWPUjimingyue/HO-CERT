"""Critical amplitudes of all 38 single-bus attacks on IEEE 39 (CSV; the manuscript reports their statistics in Section 5.1).

Columns: bus label, sign (-1 demand increase, +1 decrease), simulated onset A_c of the higher-order model at kappa = 0, 5, 40 (p.u.),
gain A_c(40)/A_c(0), certified bound ratios at kappa = 5, critical lines at kappa = 0 and 40 with class
(internal / boundary / outside the control groups).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import csv
import numpy as np
from exputil import load, setup, RES

d = load('expA_sweep39'); c = setup('case39'); lab = c['labels']
k = list(d['kappas']); AH = d['A_sim_H']; Alo = d['A_lo']; Aup = d['A_up']; crit = d['crit_line']
cl = [list(x) for x in d['clusters']]; comp = -np.ones(c['N'], int)
for n, x in enumerate(cl):
    comp[x] = n


def lname(l):
    a, b = c['src'][l], c['dst'][l]
    cls = 'internal' if (comp[a] >= 0 and comp[a] == comp[b]) else ('boundary' if (comp[a] >= 0 or comp[b] >= 0) else 'outside')
    return f'{lab[a]}-{lab[b]}', cls


j0, j5, j40 = k.index(0), k.index(5), k.index(40)
os.makedirs(f'{RES}/tables', exist_ok=True)
with open(f'{RES}/tables/thresholds_ieee39.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['bus', 'sign', 'Ac_k0', 'Ac_k5', 'Ac_k40', 'gain_k40', 'Alo_over_Ac_k5', 'Aup_over_Ac_k5',
                'critical_line_k0', 'class_k0', 'critical_line_k40', 'class_k40'])
    for ci, (b, s) in enumerate(d['cases']):
        b = int(b); l0, c0 = lname(crit[ci, j0]); l40, c40 = lname(crit[ci, j40])
        w.writerow([lab[b], int(np.sign(s)), f'{AH[ci, j0]:.4f}', f'{AH[ci, j5]:.4f}', f'{AH[ci, j40]:.4f}',
                    f'{AH[ci, j40] / AH[ci, j0]:.3f}', f'{Alo[ci, j5] / AH[ci, j5]:.4f}',
                    f'{Aup[ci, j5] / AH[ci, j5]:.4f}' if np.isfinite(Aup[ci, j5]) else '', l0, c0, l40, c40])
print('wrote', len(d['cases']), 'rows')
