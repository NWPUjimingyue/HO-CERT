import os
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from exputil import *
ks = np.concatenate([[0], np.geomspace(0.5, 1000, 22)])
out = {'ks': ks}
for name in ['case39', 'case118']:
    for ls in [1.0, 1.3, 1.6]:
        c = setup(name, load_scale=ls); cl, H = pasch_setup(c); w = np.ones(len(H))
        LH = L_H_matrix(c['N'], H, w, c['theta0'])
        out[f'{name}_{ls}_skew'] = np.linalg.norm(0.5 * (LH - LH.T), 2) / np.linalg.norm(0.5 * (LH + LH.T), 2)
        sa, zm, fmax = [], [], []
        for k in ks:
            L, _ = stiffness(c, H, w, k, 'H'); J = state_matrix(c, L); ev = np.linalg.eigvals(J)
            ev = ev[np.abs(ev) > 1e-8]; osc = ev[np.abs(ev.imag) > 1e-6]
            sa.append(ev.real.max()); zm.append(np.min(-osc.real / np.abs(osc))); fmax.append(np.abs(osc.imag).max() / 2 / np.pi)
        out[f'{name}_{ls}_sa'] = np.array(sa); out[f'{name}_{ls}_zmin'] = np.array(zm); out[f'{name}_{ls}_fmax'] = np.array(fmax)
        print(name, ls, 'done', flush=True)
save('expS_stability', **out)
