"""Convert the public real-grid datasets shipped with pandapower to the simulator's CSV format.

gb29     : pandapower.networks.GBreducednetwork() -- reduced 29-bus model of the Great Britain
           transmission system (Bell and Tleis, 2010; Power Systems Test Case Archive, Univ. Edinburgh).
pegase89 : pandapower.networks.case89pegase()      -- 89-bus part of the European high-voltage grid
           from the PEGASE project (Fliscounakis et al., 2013; Josz et al., 2016; MATPOWER).
Writes data/<name>_bus.csv (id, type, Pd MW), _branch.csv (from, to, r, x, b), _gen.csv (bus, Pg MW).
The slack generator of pegase89, which carries no scheduled output in the case file, is set to close
the lossless balance; the simulator then rescales all generation uniformly to the total load.
"""
import os
import numpy as np
import pandapower.networks as pn
from pandapower.converter import to_ppc

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

for name, fn in [('gb29', pn.GBreducednetwork), ('pegase89', pn.case89pegase)]:
    net = fn()
    ppc = to_ppc(net, init='flat', calculate_voltage_angles=True)
    bus, br, gen = (np.real(np.array(ppc[k])) for k in ('bus', 'branch', 'gen'))
    n = bus.shape[0]; ids = np.arange(1, n + 1); Pd = bus[:, 2]
    on = br[:, 10] > 0
    f, t, r, x, b = br[on, 0].astype(int), br[on, 1].astype(int), br[on, 2], br[on, 3], br[on, 4]
    gbus = gen[:, 0].astype(int); gP = gen[:, 1].copy()
    slack = np.where(bus[gbus, 1] == 3)[0]
    others = np.setdiff1d(np.arange(len(gP)), slack)
    if gP[slack].sum() == 0:
        gP[slack] = max(0.0, Pd.sum() - gP[others].sum()) / len(slack)
    np.savetxt(f'{DATA}/{name}_bus.csv', np.c_[ids, np.ones(n), Pd], delimiter=',', fmt=['%d', '%d', '%.6g'])
    np.savetxt(f'{DATA}/{name}_branch.csv', np.c_[f + 1, t + 1, r, x, b], delimiter=',',
               fmt=['%d', '%d', '%.6g', '%.6g', '%.6g'])
    np.savetxt(f'{DATA}/{name}_gen.csv', np.c_[gbus + 1, gP], delimiter=',', fmt=['%d', '%.6g'])
    print(name, n, 'buses', on.sum(), 'branches', len(gen), 'generators')
