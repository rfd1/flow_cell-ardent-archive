# Flow-cell 1D convergence at $\varphi = 1$ (uniform-mesh control)

A control study to test whether the regularity-limited convergence rates
seen at $\varphi = 0.10$ are caused by the source-switch discontinuity
$\mathbf{1}_{Y \le \varphi}$ at $y = \varphi$. With $\varphi = 1$ the
membrane covers the entire domain and there is no internal discontinuity
in the source term.

## Setup

- Mesh: uniform on $[0, 1]$ with $2N = 16$ equal-length segments at
  $r = 0$ (the geometric ratio
  $r = \left(\frac{1 - \varphi}{\varphi}\right)^{1/N}$ from
  manuscript eq. (49) is degenerate at $\varphi = 1$, so the
  constructor falls back to a uniform mesh — see the
  `_make_gmsh_uniform` branch in `src/flowcell/flow_cell_mesh.py`).
- Base resolution $N = 8$, polynomial degrees $d \in \{1, 2, 3, 4\}$,
  same per-degree refinement windows as the $\varphi = 0.10$ study
  (after the fit-window correction in
  [tasks/flow-cell-1d-convergence-rates-update.md](flow-cell-1d-convergence-rates-update.md)):
  $d = 1$: $r \in [3, 9]$, $d = 2$: $r \in [1, 7]$,
  $d = 3$: $r \in [0, 5]$, $d = 4$: $r \in [0, 4]$.
- Sigma sampling enabled with `--sigma-run-label varphi1`. Per-Newton
  trace files (one per `(d, r)`) are saved to
  `artifacts/simulations/flow-cell-1d/sigma-min-trace-flowcell-phi=1.00-*.csv`.
- Adjacent-level $L^2$ differences for primary fields and $H^1$
  semi-norm differences for the gradient quantities.

CSV outputs follow the
`output-flowcell-phi=1.00-k=*-uniform[suffix].csv` pattern alongside
the existing $\varphi = 0.10$ artifacts.

## Adjacent-level rate table

Slopes from the fit-diagnostics sidecars
(`output-flowcell-phi=1.00-k=*-uniform[-rmin=*-rmax=*]-fit-diagnostics.csv`).
Entries marked **plateau** flag fields whose adjacent-level differences
do not contract with refinement (the floor detector rejected the slope
fit because the last four refinements span less than one bit on the
$\log_2$ scale). Entries marked **omitted** are slopes intentionally
suppressed from reporting. The rightmost column gives the
polynomial-interpolation prediction for that field.

| Field          | $d=1$ | $d=2$ | $d=3$ | $d=4$ | predicted (poly) |
| -------------- | ----- | ----- | ----- | ----- | ---------------- |
| $P$            | 1.00  | 1.10  | 1.04  | 1.14  | $d$              |
| $\Pi$          | 1.00  | 1.05  | 1.00  | 1.17  | $d$              |
| $V_P$          | plateau | plateau | plateau | plateau | $d+1$ |
| $V_\Pi$        | 0.99  | 1.18  | 1.25  | 1.36  | $d+1$            |
| $N^\mathrm{N}$ | 0.74  | 0.91  | 1.02  | 1.16  | $d+1$            |
| $N^\mathrm{W}$ | 0.72  | 0.89  | 1.01  | 1.16  | $d+1$            |
| $(N^\mathrm{N})^\prime$ | 1.00  | 1.20  | 1.08  | 1.14  | $d$ |
| $N_h^\mathrm{N}(0)$ | plateau | plateau | plateau | plateau | $d$        |

For comparison, the corresponding table at $\varphi = 0.10$
(re-generated with the same plotting pipeline; $(N^\mathrm{W})^\prime$
slope is now suppressed across both studies):

| Field          | $d=1$ | $d=2$ | $d=3$ | $d=4$ | predicted (poly) |
| -------------- | ----- | ----- | ----- | ----- | ---------------- |
| $P$            | 1.00  | 1.58  | 1.33  | 1.15  | $d$              |
| $\Pi$          | 1.00  | 1.58  | 1.33  | 1.14  | $d$              |
| $V_P$          | 0.54  | 1.16  | 1.08  | 1.18  | $d+1$            |
| $V_\Pi$        | 0.99  | 1.38  | 1.23  | 1.34  | $d+1$            |
| $N^\mathrm{N}$ | 0.98  | 1.59  | 1.77  | 1.86  | $d+1$            |
| $N^\mathrm{W}$ | 0.96  | 1.22  | 1.11  | 1.11  | $d+1$            |
| $(N^\mathrm{N})^\prime$ | 1.00  | 1.51  | 1.33  | 1.31  | $d$ |
| $N_h^\mathrm{N}(0)$ | 0.96 | 1.60  | 1.76  | 1.80  | $d$              |

## Plateau notes ($V_P$ and $N_h^\mathrm{N}(0)$ at $\varphi = 1$)

These two fields fail the floor detector at every $d$ in the
$\varphi = 1$ study. Inspection of the raw values shows the failure
mode is structural rather than precision-limited: the values plateau
well above the $10^{-14}$ floating-point floor. For example,
$V_P$ at $d = 4$ takes values $\{1.25\!\times\!10^{-3}, 1.16, 1.14,
1.14, 1.12\}\!\times\!10^{-3}$ across $r = 0..4$. The adjacent-level
differences between consecutive refinements simply do not contract.
$N_h^\mathrm{N}(0) = (U_g \cdot \mathrm{d}\Gamma_\text{bot})$ at
$d = 4$ takes values $\{-1.81, -1.40, -1.22, -1.13, -1.11,
-1.11\}\!\times\!10^{-3}$ across $r = 0..5$. The bottom-boundary gas
flux therefore appears to be converging to a non-zero limit on this
mesh, and the adjacent-level diagnostic flattens once $r$ is large
enough that consecutive refinements both sit close to that limit.

Tightening the per-degree window does not recover a meaningful slope
for either field — there is no sub-window in which the values
contract. They are reported as "plateau" rather than as a slope.

## $\sigma_\mathrm{min}$ comparison

The full-Jacobian $\sigma_\mathrm{min}$ values from the converged
Newton iterate (read from the per-trace CSVs above; the summary CSV
only retains the last $k$ run because the run-label is shared, but the
per-`(k, r)` traces are complete) at $\varphi = 1$ are
**larger** than at $\varphi = 0.10$ at every comparable
$(d, r)$ pair, typically by two to three orders of magnitude. For
example:

| $(d, r)$ | $\sigma_\mathrm{min}$ at $\varphi = 0.10$ | $\sigma_\mathrm{min}$ at $\varphi = 1$ |
| -------- | ----------------------------------------- | --------------------------------------- |
| $(1, 3)$ | $1.6\!\times\!10^{-7}$                    | $1.3\!\times\!10^{-5}$                  |
| $(2, 3)$ | $2.2\!\times\!10^{-8}$                    | $6.7\!\times\!10^{-6}$                  |
| $(3, 3)$ | $1.0\!\times\!10^{-8}$                    | $3.9\!\times\!10^{-6}$                  |
| $(4, 3)$ | $5.3\!\times\!10^{-9}$                    | $2.6\!\times\!10^{-6}$                  |

This is the expected direction: the geometric mesh at $\varphi = 0.10$
has $h_\mathrm{min} \approx h \cdot ((1-\varphi)/\varphi)^{1/N}$, an
order of magnitude smaller than the uniform mesh at the same $N$ and
$r$, and the saddle-point block scales with $h_\mathrm{min}$. So the
uniform mesh is **better** conditioned, which rules out a worse-
conditioning explanation for any rate degradation.

## Interpretation

Comparing the two tables:

- **For pressures $P, \Pi$:** $\varphi = 1$ rates are flat near $1.0$
  for every $d$. They do **not** climb to $h^d$
  (i.e. $\{1, 2, 3, 4\}$). They are in fact slightly slower than at
  $\varphi = 0.10$ for $d = 2, 3, 4$.
- **For fluxes $V_P, V_\Pi$:** $V_\Pi$ rates are similar in both
  studies ($\sim 1.0$–$1.4$). $V_P$ at $\varphi = 1$ no longer admits
  a slope at all (plateau).
- **For traces $N^\mathrm{N}, N^\mathrm{W}$:** rates at $\varphi = 1$
  are **lower** than at $\varphi = 0.10$ for $d = 1, 2$ and
  comparable thereafter. The interpolation prediction
  $h^{d+1} \in \{2, 3, 4, 5\}$ is not approached in either study.
- **For the gradient $(N^\mathrm{N})^\prime$:** rates at $\varphi = 1$
  are flat near $1.0$–$1.2$, comparable to $\varphi = 0.10$.
- **For the outlet endpoint $N_h^\mathrm{N}(0)$:** plateau at
  $\varphi = 1$, slope $\sim 1.0$–$1.8$ at $\varphi = 0.10$.
- $(N^\mathrm{W})^\prime$ is omitted from both tables because the
  continuous solution satisfies $(N^\mathrm{W})^\prime \equiv 0$ by
  manuscript eq. (27a), so adjacent-level differences sit on the
  cancellation floor.

The control therefore lands in case **(b)** of the dichotomy posed in
the task description: removing the membrane-edge discontinuity does
**not** restore the polynomial-interpolation rates. Rates at
$\varphi = 1$ remain flat near $1.0$–$1.4$ across all four polynomial
degrees, with no sign of the predicted growth $\{1, 2, 3, 4\}$ for
pressures or $\{2, 3, 4, 5\}$ for fluxes and traces. The bottleneck
at $\varphi = 0.10$ is therefore not the source-switch discontinuity
alone.

What the data does **not** establish is what the bottleneck *is*. The
$\sigma_\mathrm{min}$ comparison rules out a conditioning explanation
on the uniform mesh. Beyond that, the present diagnostic does not
distinguish among the remaining candidates (weak-form treatment of
the inlet/outlet conditions, the nonlinear closure terms, or the
adjacent-level diagnostic itself sitting in a pre-asymptotic regime
where $h$ is too coarse for $d \ge 3$).

## Reproducibility

```bash
. /dolfinx-env/bin/activate

python -u scripts/run_flow_cell_1d_convergence.py --varphi 1.0 --ks 1 \
  --refinement-min 3 --refinement-max 10 \
  --error-mode adjacent-level \
  --sigma-min-diagnostics --sigma-run-label varphi1
python -u scripts/run_flow_cell_1d_convergence.py --varphi 1.0 --ks 2 \
  --refinement-min 1 --refinement-max 8 \
  --error-mode adjacent-level \
  --sigma-min-diagnostics --sigma-run-label varphi1
python -u scripts/run_flow_cell_1d_convergence.py --varphi 1.0 --ks 3 \
  --refinement-min 0 --refinement-max 6 \
  --error-mode adjacent-level \
  --sigma-min-diagnostics --sigma-run-label varphi1
python -u scripts/run_flow_cell_1d_convergence.py --varphi 1.0 --ks 4 \
  --refinement-min 0 --refinement-max 5 \
  --error-mode adjacent-level \
  --sigma-min-diagnostics --sigma-run-label varphi1

python -u scripts/plot_flowcell_1d.py --varphi 1.0 --ks 1 \
  --refinement-min 3 --refinement-max 10
python -u scripts/plot_flowcell_1d.py --varphi 1.0 --ks 2 \
  --refinement-min 1 --refinement-max 8
python -u scripts/plot_flowcell_1d.py --varphi 1.0 --ks 3 \
  --refinement-min 0 --refinement-max 6
python -u scripts/plot_flowcell_1d.py --varphi 1.0 --ks 4 \
  --refinement-min 0 --refinement-max 5
```

Generated artifacts:

- `artifacts/simulations/flow-cell-1d/output-flowcell-phi=1.00-k=*-uniform[-rmin=*-rmax=*].csv`
- `artifacts/simulations/flow-cell-1d/output-flowcell-phi=1.00-k=*-uniform[-rmin=*-rmax=*]-fit-diagnostics.csv`
- `artifacts/simulations/flow-cell-1d/sigma-min-trace-flowcell-phi=1.00-k=*-N=8-ref=*-label=varphi1.csv`
- `artifacts/figures/flow-cell-1d/convergence-flow-cell-varphi1.00-k=*-all-uniform[-rmin=*-rmax=*].png`
- `artifacts/figures/flow-cell-1d/output-flowcell-phi=1.00-k=*-uniform[-rmin=*-rmax=*]-velocity-bottom.png`

## Recommended follow-up

The original task framing asked whether case (a) — rates climb to
$h^d$ at $\varphi = 1$ — would justify a mesh-aligned $\varphi = 0.10$
experiment as the next step. The data lands in case (b) instead, so
that experiment is **not** the recommended next step. The bottleneck
is not the source-switch alone; aligning the mesh with $y = \varphi$
on top of removing the discontinuity is unlikely to reach the
polynomial-interpolation rates either.

A more informative follow-up would target the parts of the
formulation that are common to both studies: the inlet/outlet weak-
form treatment (boundary stabilization), the saturation-floor
regularization, or the nonlinear closure linearization.

The author should make the framing call before running anything else.
