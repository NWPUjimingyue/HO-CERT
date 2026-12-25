"""Sensitivity of the main indicators to relay tolerance alpha and loading (IEEE 39, 38 attacks; CSV behind Fig. 13(f)-(h)).

Columns: alpha, load scaling, median A_lin(0) (p.u.), median gain A_lin(40)/A_lin(0), share of attacks with a lowered threshold (%),
share of non-monotone responses (%), share of cascades with different H and S trip counts (%), share changed by supervision (%),
mean number of secondary trips. Cascades at kappa in {10, 20} and A in {1.5, 2.5} A_lin.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import csv
import numpy as np
from exputil import load, RES

os.makedirs(f'{RES}/tables', exist_ok=True)
with open(f'{RES}/tables/sensitivity_ieee39.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['alpha', 'load', 'median_Alin0', 'median_gain_k40', 'lowered_pct', 'nonmonotone_pct', 'H_neq_S_pct',
                'supervision_changed_pct', 'mean_ntrip'])
    for al in [0.15, 0.2, 0.3]:
        for ls in [1.0, 1.1, 1.2, 1.3]:
            d = load(f'explore_{ls}_{al}')
            Al = d['Al']; G = Al[:, -1] / Al[:, 0]
            nm = np.mean([(np.any(np.diff(r) < -1e-3 * r[0]) and np.any(np.diff(r) > 1e-3 * r[0])) for r in Al])
            h0, s0, h1 = d['nt_H_0'], d['nt_S_0'], d['nt_H_1']
            w.writerow([al, ls, f'{np.median(Al[:, 0]):.3f}', f'{np.median(G):.3f}', f'{100 * np.mean(G < 1):.1f}', f'{100 * nm:.1f}',
                        f'{100 * np.mean(h0 != s0):.1f}', f'{100 * np.mean(h1 != h0):.1f}', f'{h0.mean():.2f}'])
print('ok')
