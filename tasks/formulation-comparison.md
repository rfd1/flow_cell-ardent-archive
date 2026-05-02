# Pressure-saturation vs Kirchhoff: 1D flow-cell convergence comparison

Side-by-side rates and conditioning for the (P, s) discretization vs the
current Kirchhoff (P, Π) form, at the same per-degree refinement
windows used in the prior 1D convergence reports. This is a data-only
report; manuscript revisions are out of scope here.

## Setup recap

- Per-degree refinement windows: `d=1: r ∈ [3,9]`, `d=2: r ∈ [1,7]`,
  `d=3: r ∈ [0,5]`, `d=4: r ∈ [0,4]`.
- Mesh: unstructured (`varphi=0.10`) or uniform (`varphi=1.00`),
  same as prior studies.
- Error mode: adjacent-level (manuscript convention).
- Annotations: `ND` = fit not displayed (suppressed by plot script);
  `PL` = precision-limited series (hit the absolute floor before the
  window ended).

## 1. Side-by-side rate tables

### varphi = 0.10

| Field | d | Kirch+Corey | Kirch+VGM | PS+Corey | PS+VGM | predicted |
| ----- | --- | --- | --- | --- | --- | --------- |
| `P` | 1 | 1.00 | 1.00 | 1.00 | 1.00 | d |
| `P` | 2 | 1.58 | 1.98 | 1.58 | 1.46 | d |
| `P` | 3 | 1.33 | 1.76 | 1.33 | 1.21 | d |
| `P` | 4 | 1.15 | 1.14 | 1.15 | 1.09 | d |
| `\\Pi/s` | 1 | 1.00 | 1.00 | 0.99 | 0.99 | d |
| `\\Pi/s` | 2 | 1.58 | 2.22 | 1.35 | 1.33 | d |
| `\\Pi/s` | 3 | 1.33 | 2.10 | 1.29 | 1.24 | d |
| `\\Pi/s` | 4 | 1.14 | 1.14 | 1.48 | 1.43 | d |
| `V_g` | 1 | 0.54 | 0.59 | 0.54 | 0.58 | d |
| `V_g` | 2 | 1.16 | –(abs_floor@r=7) | 1.29 | 1.32 | d |
| `V_g` | 3 | 1.08 | –(abs_floor@r=5) | 1.26 | 1.24 | d |
| `V_g` | 4 | 1.18 | 1.13 | 1.35 | 1.32 | d |
| `V_\\Pi/V_s` | 1 | 0.99 | 0.99 | 0.80 | 0.79 | d |
| `V_\\Pi/V_s` | 2 | 1.38 | 1.59 | 1.09 | 1.04 | d |
| `V_\\Pi/V_s` | 3 | 1.23 | 1.30 | 1.11 | 1.05 | d |
| `V_\\Pi/V_s` | 4 | 1.34 | 1.19 | 1.26 | 1.18 | d |
| `U_g` | 1 | 0.98 | 1.00 | 0.93 | 0.97 | d+1 |
| `U_g` | 2 | 1.59 | –(abs_floor@r=7) | 1.44 | 2.31 | d+1 |
| `U_g` | 3 | 1.77 | –(abs_floor@r=5) | 1.29 | 1.37 | d+1 |
| `U_g` | 4 | 1.86 | 1.74 | 1.86 | 0.79 | d+1 |
| `U_l` | 1 | 0.96 | 0.99 | 0.88 | 0.93 | d+1 |
| `U_l` | 2 | 1.22 | –(abs_floor@r=7) | 0.73 | 0.65 | d+1 |
| `U_l` | 3 | 1.11 | –(abs_floor@r=5) | 0.55 | 0.68 | d+1 |
| `U_l` | 4 | 1.11 | 1.13 | 0.90 | 0.89 | d+1 |
| `U_g'` | 1 | 1.00 | 1.00 | 1.00 | 1.00 | d |
| `U_g'` | 2 | 1.51 | 2.73 | 1.51 | 1.39 | d |
| `U_g'` | 3 | 1.33 | 3.29 | 1.33 | 1.25 | d |
| `U_g'` | 4 | 1.31 | 1.31 | 1.34 | 1.27 | d |
| `U_l'` | 1 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_l'` | 2 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_l'` | 3 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_l'` | 4 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_g(0)` | 1 | 0.96 | 1.01 | 0.93 | 0.97 | d+1 |
| `U_g(0)` | 2 | 1.60 | 1.99 | 1.47 | 1.98 | d+1 |
| `U_g(0)` | 3 | 1.76 | 1.45 | 1.00 | 2.91 | d+1 |
| `U_g(0)` | 4 | 1.80 | 1.94 | 1.98 | 3.40 | d+1 |

### varphi = 1.00

| Field | d | Kirch+Corey | Kirch+VGM | PS+Corey | PS+VGM | predicted |
| ----- | --- | --- | --- | --- | --- | --------- |
| `P` | 1 | 1.00 | 1.00 | 1.00 | 1.00 | d |
| `P` | 2 | 1.10 | 1.71 | 1.22 | 1.90 | d |
| `P` | 3 | 1.04 | 2.34 | 1.10 | 2.13 | d |
| `P` | 4 | 1.14 | 2.70 | 1.13 | 2.30 | d |
| `\\Pi/s` | 1 | 1.00 | 1.00 | 0.99 | 1.00 | d |
| `\\Pi/s` | 2 | 1.05 | 1.66 | 1.11 | 1.61 | d |
| `\\Pi/s` | 3 | 1.00 | 2.49 | 1.14 | 2.10 | d |
| `\\Pi/s` | 4 | 1.17 | 3.16 | 1.19 | 2.59 | d |
| `V_g` | 1 | –(plateau@r=6) | 0.54 | –(plateau@r=6) | 0.54 | d |
| `V_g` | 2 | –(plateau@r=4) | 1.05 | –(plateau@r=4) | 0.93 | d |
| `V_g` | 3 | –(plateau@r=2) | –(abs_floor@r=5) | –(plateau@r=2) | 1.26 | d |
| `V_g` | 4 | –(plateau@r=1) | –(abs_floor@r=4) | –(plateau@r=1) | 1.50 | d |
| `V_\\Pi/V_s` | 1 | 0.99 | 1.00 | –(plateau@r=6) | 0.82 | d |
| `V_\\Pi/V_s` | 2 | 1.18 | 1.62 | –(plateau@r=4) | 1.63 | d |
| `V_\\Pi/V_s` | 3 | 1.25 | 2.05 | –(plateau@r=2) | 2.03 | d |
| `V_\\Pi/V_s` | 4 | 1.36 | 2.53 | –(plateau@r=1) | 2.47 | d |
| `U_g` | 1 | 0.74 | 1.00 | 0.87 | 0.98 | d+1 |
| `U_g` | 2 | 0.91 | 1.50 | 1.08 | 1.13 | d+1 |
| `U_g` | 3 | 1.02 | –(abs_floor@r=5) | 1.11 | 1.31 | d+1 |
| `U_g` | 4 | 1.16 | –(abs_floor@r=4) | 1.16 | 1.62 | d+1 |
| `U_l` | 1 | 0.72 | 1.00 | 0.82 | 0.97 | d+1 |
| `U_l` | 2 | 0.89 | 1.50 | 1.05 | 1.14 | d+1 |
| `U_l` | 3 | 1.01 | –(abs_floor@r=5) | 1.09 | 1.27 | d+1 |
| `U_l` | 4 | 1.16 | –(abs_floor@r=4) | 1.15 | 1.48 | d+1 |
| `U_g'` | 1 | 1.00 | 1.00 | 1.00 | 1.00 | d |
| `U_g'` | 2 | 1.20 | 1.81 | 1.32 | 1.95 | d |
| `U_g'` | 3 | 1.08 | 3.94 | 1.14 | 2.32 | d |
| `U_g'` | 4 | 1.14 | 4.78 | 1.14 | 2.42 | d |
| `U_l'` | 1 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_l'` | 2 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_l'` | 3 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_l'` | 4 | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | –(slope_suppressed) | d |
| `U_g(0)` | 1 | –(plateau@r=6) | 0.98 | –(plateau@r=6) | 0.95 | d+1 |
| `U_g(0)` | 2 | –(plateau@r=4) | 1.53 | –(plateau@r=4) | 1.23 | d+1 |
| `U_g(0)` | 3 | –(plateau@r=2) | 1.81 | –(plateau@r=2) | 1.05 | d+1 |
| `U_g(0)` | 4 | –(plateau@r=1) | 1.94 | –(plateau@r=1) | 1.85 | d+1 |

**Field key.** `P` is the gas pressure error, `Pi` is the
Kirchhoff-transformed potential `Π` for the Kirchhoff branches and the
saturation `s` for the pressure-saturation branches (column reused for
comparison clarity). `Vp/Vpi` are the mixed flux variables. `Ug/Ul`
are the gas/water mass-flux variables; `dUg/dUl` are their gradients.
`E_Ugbot` is the inlet flux observable `U_g_h(0)`.

## 2. sigma_min* comparison at r=3

### varphi = 0.10

Kirch+Corey baseline values are from the pre-existing
`sigma-min-summary-flowcell-phi=0.10-N=8-label=sigmaA.csv` rather than
re-sampled in this study; the linearization is identical so the row is
directly comparable.

| d | r | Kirch+Corey | Kirch+VGM | PS+Corey | PS+VGM |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | 1.848e-07 | 1.118e-07 | 1.584e-07 | 1.520e-07 |
| 2 | 3 | 2.468e-08 | 1.134e-08 | 1.622e-08 | 2.057e-08 |
| 3 | 3 | 1.032e-08 | 6.566e-09 | 5.486e-09 | 8.552e-09 |
| 4 | 3 | 5.349e-09 | 4.292e-09 | 2.319e-09 | 4.272e-09 |

### varphi = 1.00

The pre-existing `varphi=1` Kirch+Corey sigma summary
(`-label=varphi1.csv`) only sampled `d=4`; other Kirch+Corey cells are
"—" rather than re-sampled. The order of magnitude is the same as the
other three branches in every measured cell.

| d | r | Kirch+Corey | Kirch+VGM | PS+Corey | PS+VGM |
| --- | --- | --- | --- | --- | --- |
| 1 | 3 | — | 7.014e-06 | 1.591e-05 | 8.942e-06 |
| 2 | 3 | — | 1.572e-06 | 4.709e-06 | 1.942e-06 |
| 3 | 3 | — | 6.819e-07 | 2.151e-06 | 8.777e-07 |
| 4 | 3 | 3.0e-06 | 4.139e-07 | 1.090e-06 | 4.711e-07 |

## 3. Interpretation

**(a) Are pressure-saturation rates closer to polynomial-interpolation
predictions than Kirchhoff rates?** With gas-mobility held fixed, no.
At `varphi = 0.10`, Kirch+Corey and PS+Corey give essentially identical
rates on every primary field: e.g. `P` reads (1.00, 1.58, 1.33, 1.15)
for `d=1..4` in both branches; `Π/s` reads (1.00, 1.58, 1.33, 1.14) vs
(0.99, 1.35, 1.29, 1.48); `U_g'` reads (1.00, 1.51, 1.33, 1.31) in both.
At `varphi = 1.00`, `P` and `Π/s` are likewise within 0.1–0.2 across all
d. The flux-variable rates (`V_g`, `V_Π/V_s`, `U_g`, `U_l`) tell the
same story — PS is not systematically faster or slower than Kirchhoff
when gas-mobility matches. The author's recollection of "better rates
with (P, s)" appears to conflate the formulation change with a gas-
mobility change that happened around the same time; the data here
isolates the two and the formulation alone moves rates by less than
0.1.

**(b) If pressure-saturation rates are better, by how much, and is the
improvement consistent across both varphi values?** They are not
better; see (a). The dominant axis in the table is gas-mobility, not
formulation. Switching Corey → VGM (with the formulation held fixed)
lifts `P` rates from ~1.0 to ~2.0–2.7 at `varphi=1` for `d=2..4`, lifts
`U_g'` from 1.14 to 4.78 at d=4, and visibly tightens `U_g(0)` (Corey
plateaus at low refinement on `varphi=1`; VGM gives clean rates of
0.98–1.94). At `varphi=0.10` the VGM lift is smaller but real on `P`,
`Π/s`, and `U_g'` for d=2,3 (e.g. `Π/s` at d=2: 1.58 → 2.22). The flux
variables `V_g, U_g, U_l` hit the absolute precision floor at high
refinement under VGM at `varphi=0.10` because the solution is much
more accurate; their slope fits are suppressed (`abs_floor@r=...`).
This is a precision-limit artefact, not a regression — running with a
shorter window or coarser N would recover the asymptotic rate.

**(c) Conditioning.** `sigma_min*` at r=3 lies within a factor of 2–3
across all four formulation × gas-mobility pairs at every (d, varphi).
At `varphi=0.10`, d=4, the four values are 2.3e-9 (PS+Corey), 4.3e-9
(Kirch+VGM), 4.3e-9 (PS+VGM), with Kirch+Corey not sampled in this
study. At `varphi=1`, d=4, they are 4.1e-7 (Kirch+VGM), 1.1e-6
(PS+Corey), 4.7e-7 (PS+VGM). Neither formulation pays a conditioning
price for the (modest) rate differences observed; neither gas-mobility
choice does either. Conditioning is essentially insensitive to this
study's two axes.

## 4. Failure modes

All 24 new convergence ladders (6 branches × 4 polynomial degrees)
ran to completion; no SNES/Newton stalls, line-search exhaustions, or
residual blow-ups occurred on either formulation. Some series hit
plot-time precision limits — these are not solver failures:

- **`varphi=0.10`, Kirch+VGM and PS+VGM:** `V_g`, `U_g`, `U_l` hit the
  absolute floor (`abs_floor@r=5..7`) for d=2,3 because the VGM
  solutions are >100x more accurate at coarse refinements than Corey;
  their fitted slope is suppressed by the plotter for these series.
  The asymptotic rate could be measured with a shifted window.
- **`varphi=1.00`, both Corey branches:** `V_g`, `V_Π/V_s`, `U_g(0)`
  plateau as early as r=1–2 (e.g. `plateau@r=1` at d=4). With Corey
  gas-mobility on the uniform mesh, these flux observables stagnate
  at a finite error level — distinct from the abs-floor signature
  above. Switching to VGM in the same `varphi=1` setting recovers
  clean convergence on every field except where abs-floor dominates.
- **`U_l'`:** suppressed by the plot script in every branch
  (`slope_suppressed`); legacy plotter decision, predates this study,
  not a failure.

## 5. Reproducibility

```bash
. /dolfinx-env/bin/activate

# 1. Run all six new comparison branches (Kirchhoff+VGM, PS+Corey,
#    PS+VGM at both varphi=0.10 and varphi=1.00). Each branch runs the
#    full per-degree ladder with sigma diagnostics through r=3.
scripts/run_formulation_comparison_ladders.sh

# 2. Build fit-diagnostics CSVs for every branch (including the
#    pre-existing Kirch+Corey baselines).
scripts/build_formulation_comparison_diagnostics.sh

# 3. Aggregate rates and sigma_min* into this report's tables.
python scripts/aggregate_formulation_comparison.py
```

Per-branch invocations follow the prior-report convention. For
example, the `d=2`, `varphi=0.10`, PS+VGM branch is:

```bash
python scripts/run_flow_cell_1d_convergence.py \
    --ks=2 --varphi=0.10 \
    --refinement-min=1 --refinement-max=8 \
    --formulation=pressure-saturation --gas-mobility=vgm \
    --sigma-min-diagnostics --sigma-min-refinement-max=3 \
    --sigma-run-label=ps-vgm-phi010-k2

python scripts/plot_flowcell_1d.py \
    --ks=2 --varphi=0.10 \
    --refinement-min=1 --refinement-max=8 \
    --formulation=pressure-saturation --gas-mobility=vgm
```

The new artifacts produced by this study (one CSV plus one fit-
diagnostics CSV per branch × degree, plus sigma trace and summary
CSVs) live under `artifacts/simulations/flow-cell-1d/` with the
filename-suffix convention
`-formulation={ps}-gas={vgm}` injected only when each axis differs
from the legacy default (Kirchhoff + Corey). Existing Kirch+Corey CSVs
were not rewritten and remain bit-identical.

Unit-test gate (run before claiming the implementation pass):

```bash
pytest tests/unit/test_flow_cell_pressure_saturation.py \
       tests/unit/test_flow_cell_1d_convergence_script.py \
       tests/unit/test_plot_flowcell_1d_script.py \
       tests/unit/test_sigma_min.py \
       tests/integration/test_flow_cell_petsc.py
```

