# HO-CERT reproducibility package

Code, network data and computed results behind every figure of the manuscript
"Onset certification of cyber-induced cascades in power grids with higher-order coordination" (IEEE TCAS-I version; title of the
Elsevier version: "Higher-order coordination and cyber-induced cascading failures in power networks").

Requirements: Python 3.10 or later with NumPy, SciPy, NetworkX and Matplotlib; pandapower only for
`code/convert_realgrids.py`. All paths are relative to this folder. The environment variables
`HOCERT_RESULTS`, `HOCERT_DATA` and `HOCERT_FIG` override the results, data and figure folders.

## Layout

| Path | Content |
|---|---|
| `code/hogrid.py` | hybrid simulator: swing dynamics, triadic coordination, overload relays, island-aware supervision |
| `code/theory.py` | linear analysis, fixed-point certificate, `A_lin`, `A_lo`, `A_up`, HO-PTDF and strong-coordination limit |
| `code/exputil.py` | experiment helpers (case set-up, control groups, vectorised bisection on the attack amplitude) |
| `code/figstyle.py`, `code/hgdraw.py`, `code/sld39.py` | figure style, network drawings, IEEE 39 single-line diagram |
| `code/convert_realgrids.py` | converts the public GB 29 and PEGASE 89 cases into the CSV format of `data/` |
| `code/exp/*.py` | experiments; each writes `results/<name>.npz` |
| `code/plots/fig*.py` | one script per manuscript figure; reads `results/`, writes `figures/` (PDF) |
| `code/plots/table_*.py` | CSV tables in `results/tables/` (all 38 IEEE 39 thresholds; relay-tolerance and loading sweep) |
| `data/` | IEEE 39, IEEE 118, GB 29 and PEGASE 89 bus, branch and generator data (CSV) |
| `results/` | computed results (`*.npz`) and tables (`tables/*.csv`) |

## Data sources

* IEEE 39 and IEEE 118: MATPOWER cases `case39` and `case118` (Zimmerman et al., IEEE Trans. Power Syst. 26 (2011) 12–19).
* GB 29: reduced Great Britain transmission model of Bell and Tleis (IEEE PES General Meeting 2010), as distributed with pandapower (`GBreducednetwork`).
* PEGASE 89: `case89pegase` of the PEGASE project (Fliscounakis et al., IEEE Trans. Power Syst. 28 (2013) 4909–4917), as distributed with MATPOWER and pandapower.

## Figures and the experiments behind them

| Figure (IEEE TCAS-I) | Script | Results |
|---|---|---|
| 1 Framework | `plots/fig1_framework.py` | none (schematic) |
| 2 Validation | `plots/fig3_validation.py` | `expA_sweep39` |
| 3 Surrogate comparison | `plots/fig4_mechanism.py` | `expB_mechanism39` |
| 4 Structural sensitivity | `plots/fig6_structure.py` | `expA_sweep39`, `expH_case118`, `expT_struct` |
| 5 Overlap of control groups | `plots/fig7_overlap.py` | `expC_phase39` |
| 6 Attack signal, stress indices, gain design | `plots/fig8_attacks.py` | `expE_durdelay39`, `expT_wave39`, `expF_predict39`, `expT_index39`, `expJ_design_case39`, `expJ3_refine`, `expJ_validate_case39` |
| 7 Larger and real grids | `plots/fig9_grids.py` | `expH_case118`, `expR_gb29`, `expR_pegase89`, `expT_bounds_*`, `expT_sim118` |
| Text: test systems and control groups | `plots/fig2_systems.py` | none (network data) |
| Text: Pasch trades and supervision | `plots/fig5_pasch.py` | `expD_pasch39`, `expD2_pasch_strong` |
| Text: strength-duration and early warning | `plots/fig8_duration.py` | `expE_durdelay39`, `expF_predict39` |
| Text: gain design and two-bus attacks | `plots/fig10_design.py` | `expJ_design_case39`, `expJ_design_case118`, `expJ3_refine`, `expJ_validate_case39`, `expK_multibus39`, `expK2_tp0` |
| Text: robustness and stability | `plots/fig11_robust.py` | `expI_robust39_*`, `expS_stability`, `explore_<load>_<alpha>` |

The six figures of the Elsevier version are drawn by the scripts of the same names in `plots/elsevier/` and stored in `figures/elsevier/`.

`exp/expT_review.py` holds the experiments added for the TCAS-I version (certified bounds for every load bus, step-size check,
worst-case waveforms, comparison with a scalar certificate and static criteria, delay-aware index, monotonicity test, remaining IEEE 118 onsets, settled flows of the non-reciprocal
layer). It needs Numba. Run it as `python code/exp/expT_review.py PART`; the parts are listed in its header.

Colors: `figstyle.py` defines the palette (deep blue, crimson, ochre, black). Single-hue red and blue maps encode counts and gains, and a blue-grey-red map encodes signed changes. Markers and dash patterns keep all series distinguishable in greyscale.

To redraw all figures from the stored results:

```
cd code/plots
for f in fig*.py table_*.py; do python "$f"; done
```

To recompute a result, run the corresponding script in `code/exp/`, for example
`python code/exp/expR_realgrids.py gb29`. PEGASE 89 is run as two parallel parts and then merged:

```
python code/exp/expR_realgrids.py pegase89 linsim
python code/exp/expR_realgrids.py pegase89 bounds 12
python code/exp/merge_expR.py pegase89
```

The HO-PTDF fields (`dF_qs`/`dFqs`, `ddF_qs`/`ddFqs`, `chi`) of `expA_sweep39`, `expH_case118` and `expR_*` are pure linear algebra at the dispatch point. After a change to `theory.ho_ptdf_sensitivity` they are refreshed without re-running the time integrations:

```
python code/exp/recompute_sensitivity.py
```

`theory.ho_ptdf_sensitivity` evaluates Eq. (29) of the TCAS-I version (Theorem 5(i)): the group injections are balanced by the primary response, which matters only for non-reciprocal layers and changes the stored derivatives by at most 2.1% (PEGASE 89) and no reported statistic.

All random elements use fixed seeds; only the noise study uses random numbers (common random numbers across bisection steps).

## Numerical experiments

| Experiment | Script | Content |
|---|---|---|
| Validation sweep | `expA_sweep39.py` | 38 attacks × 7 gains; 266 onsets for each of H, S, Π; 266 thresholds and certificates; repeated without the Rayleigh term |
| Attribution | `expB_mechanism39.py` | one attack along the surrogate ladder; amplitude scaling at two loadings; 38 runs at 1.5 and 2 A_lin |
| Overlap landscapes | `expC_phase39.py` | 6 triad sets × 6 gains × 13 amplitudes × 10 buses |
| Pasch trades | `expD_pasch39.py`, `expD2_pasch_strong.py` | 16 trade configurations × 19 attacks at two loadings; 608 strong-stress runs with and without supervision |
| Strength–duration | `expE_durdelay39.py` | 12 durations × 7 relay delays × 2 gains (onsets, thresholds, certificates) |
| Early warning | `expF_predict39.py` | 600 random scenarios, four indices, 600 certificates |
| IEEE 118 | `expH_case118.py` | 54 buses × 4 gains; 120 onsets for H and S; certificates for 18 buses; cascades at fixed amplitude |
| Robustness | `expI_robust39.py`, `explore_params.py` | noise, inertia, loading, waveform, reset and Rayleigh variants; 12 relay-tolerance and loading settings |
| Worst-case design | `expJ_design.py`, `expJ3_refine.py`, `expJ2_validate.py` | 532 certificates (IEEE 39), 756 thresholds (IEEE 118), 26 refinement gains, 14 validation onsets |
| Two-bus attacks | `expK_multibus.py`, `expK2_tp0.py` | 513 patterns × 3 gains; 51 certificates and onsets; 60 patterns with instantaneous protection |
| Real grids | `expR_realgrids.py`, `merge_expR.py` | GB 29 and PEGASE 89: all load buses × 4 gains; thresholds, HO-PTDF, onsets of H and S, certificates, cascades |
| Stability | `expS_stability.py` | eigenvalues of J(κ) for 23 gains, 3 loadings, 2 systems |
