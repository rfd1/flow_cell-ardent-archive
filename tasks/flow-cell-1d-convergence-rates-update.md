# Flow-cell 1D convergence: empirical rates vs polynomial-interpolation orders

Self-contained note correcting an earlier conclusion that the 1D
flow-cell finite-element scheme converges at "rates close to those of
polynomial interpolation". With a properly chosen refinement window,
the fitted adjacent-level slopes are roughly 1.0–1.8 across polynomial
degrees `d=1..4`. They are *not* the asymptotic rates for `d ≥ 3`:
the pre-asymptotic regime extends past the largest `r` we can resolve
above the floating-point floor, so the slope fit at `d=3, 4`
mixes pre-asymptotic and (possibly) asymptotic points. The right
manuscript framing is therefore narrow: rates are measured cleanly
for `d=1, 2`, and reported as not yet measurable for `d=3, 4`.

## TL;DR

- The prior abstract / introduction stated that convergence rates are
  "close to those of polynomial interpolation". That conclusion was
  drawn from a slope fit that silently included refinement levels at
  which the adjacent-level differences had already collapsed to the
  floating-point floor (`~1e-14` to `~1e-17`).
- The least-squares fit in
  [src/flowcell/plot_convergence.py](../src/flowcell/plot_convergence.py)
  is performed on `log_2(error)` vs refinement count `r`. Once a
  field saturates, additional refinements drop by 4–10 orders of
  magnitude in a single step, which biases the fitted slope to look
  much steeper than the true asymptotic rate. The fit-diagnostics
  produced today confirm that for `d=3, 4` every primary-field
  series was `precision_limited=True` on the old `r=3..9` window.
- After tightening the refinement window per degree so that no
  primary field hits the floor, the fitted slopes are essentially
  flat across `d`, and for `d=4` the table actually shows rates
  *below* `d=2`. That cannot be the asymptotic rate — best-
  approximation orders are monotone non-decreasing in `d`, and so
  is the discrete-solution rate by Céa's lemma. The flat / inverted
  pattern is a windowing artifact: see "Why the rate cannot
  actually decrease with `d`" below.

## Setup recap

The 1D solver runs the flow-cell mixed FE discretization at
polynomial degree `d ∈ {1, 2, 3, 4}` on the unstructured ladder
described in
[scripts/run_flow_cell_1d_convergence.py](../scripts/run_flow_cell_1d_convergence.py).
The base mesh has `N=8` line segments and is bisected `r` times, so
the number of vertices is `N_v = N · 2^(r+1) + 1` and the average
mesh spacing is `h = 1/(N_v - 1)`.

Adjacent-level differences are reported per field:

```
  E_X(r) := || X_r - X_{r+1} ||_{L^2(0,1)}
```

for `X ∈ {P, Π, V_P, V_Π, N^N, N^W, (N^N)', (N^W)'}`, plus the
outlet-flux endpoint diagnostic `E_Ugbot = N_h^N(0)`.

The plotter
[scripts/plot_flowcell_1d.py](../scripts/plot_flowcell_1d.py)
fits `log_2(E_X)` vs `r` and reports the slope. A floor detector
suppresses the slope overlay when a series goes below
`1e-14` or plateaus over the last four refinements.

## Best-approximation orders predicted by the manuscript

The manuscript (around eq. 75–80 in
[research/papers/manuscripts/flow-cell-1D.tex](../research/papers/manuscripts/flow-cell-1D.tex))
predicts these orders if the continuous solution has enough
regularity:

| Field            | Discrete space          | Predicted L² rate |
| ---------------- | ----------------------- | ----------------- |
| `P`, `Π`         | `X_{d-1}` (pressures)   | `h^d`             |
| `V_P`, `V_Π`     | `X_d` (fluxes)          | `h^{d+1}`         |
| `N^N`, `N^W`     | `H_d` (continuous trace)| `h^{d+1}`         |
| `(N^N)'`, `(N^W)'` | `H^1` semi-norm of `H_d` | `h^d`           |
| `N_h^N(0)` (outlet trace) | endpoint of `H_d` | `h^d`            |

So if convergence were "close to polynomial interpolation", the
fitted adjacent-level slopes should grow with `d`: roughly
`(1, 2, 3, 4)` for the H¹-trace and pressure quantities, and
`(2, 3, 4, 5)` for the L² flux and trace quantities.

## What the old window reported

The previous study used the same window `r = 3, ..., 9` for every
`d` (the script defaults `--refinement-min=3`, `--refinement-max=10`).
The CSVs from that run are still in
`artifacts/simulations/flow-cell-1d/output-flowcell-phi=0.10-k=*-unstructured.csv`.

Inspection of the per-field saturation refinement (the first `r` at
which `E_X(r) < 1e-14` or the last-four-refinement plateau triggers):

| Field      | `d=1` | `d=2`  | `d=3`  | `d=4`  |
| ---------- | ----- | ------ | ------ | ------ |
| `P`        | none  | `r=8`  | `r=7`  | `r=6`  |
| `Π`        | none  | `r=8`  | `r=7`  | `r=6`  |
| `V_P`      | none  | `r=8`  | `r=6`  | `r=5`  |
| `V_Π`      | none  | `r=8`  | `r=7`  | `r=6`  |
| `N^N`      | none  | `r=8`  | `r=6`  | `r=5`  |
| `N^W`      | none  | `r=8`  | `r=6`  | `r=5`  |
| `N_h^N(0)` | none  | `r=8`  | `r=6`  | `r=6`  |

For `d=3` and `d=4`, every primary field saturated within the
nominal window. The old fit-diagnostics CSVs (timestamp 2026-04-17)
show `fit_displayed=False, precision_limited=True` for every primary
field at `d=3, 4`, so the OLD plots actually displayed slope overlays
only for `(N^N)'` and `(N^W)'` (the gradient quantities, which still
had headroom). For those quantities the fit reported:

| `d` | old fitted slope on `(N^N)'` |
| --- | ---------------------------- |
| 1   | ~1.00                        |
| 2   | ~2.95                        |
| 3   | ~2.79                        |
| 4   | ~2.02                        |

These four numbers are what the abstract paraphrased as
"convergence rates close to those of polynomial interpolation".

The trouble is that the asymptotic regime for those gradient
quantities was already only 2–3 refinements wide before saturation
hit, and the least-squares fit on the remaining points was being
biased upward by the steep saturation step at the right edge of the
fit window.

## What the new windows show

Per-degree refinement windows, chosen so that no primary field is
within an order of magnitude of the `1e-14` floor at the largest
plotted `r`:

| `d` | `--refinement-min` | `--refinement-max` | plotted `r` | fit points |
| --- | ------------------ | ------------------ | ----------- | ---------- |
| 1   | 3                  | 10                 | 3..9        | 7          |
| 2   | 1                  | 8                  | 1..7        | 7          |
| 3   | 0                  | 6                  | 0..5        | 6          |
| 4   | 0                  | 5                  | 0..4        | 5          |

Resulting fitted slopes (from the new
`output-flowcell-phi=0.10-k=*-unstructured-rmin=*-rmax=*-fit-diagnostics.csv`
sidecars; every entry has `fit_displayed=True, precision_limited=False`):

| Field            | `d=1` | `d=2` | `d=3` | `d=4` | predicted (poly) |
| ---------------- | ----- | ----- | ----- | ----- | ---------------- |
| `P`              | 1.00  | 1.58  | 1.33  | 1.15  | `d`              |
| `Π`              | 1.00  | 1.58  | 1.33  | 1.14  | `d`              |
| `V_P`            | 0.54  | 1.16  | 1.08  | 1.18  | `d+1`            |
| `V_Π`            | 0.99  | 1.38  | 1.23  | 1.34  | `d+1`            |
| `N^N`            | 0.98  | 1.59  | 1.77  | 1.86  | `d+1`            |
| `N^W`            | 0.96  | 1.22  | 1.11  | 1.11  | `d+1`            |
| `(N^N)'`         | 1.00  | 1.51  | 1.33  | 1.31  | `d`              |
| `(N^W)'`         | -1.16 | -0.98 | -1.00 | -1.00 | (n/a, see below) |
| `N_h^N(0)` (outlet) | 0.96 | 1.60  | 1.76  | 1.80  | `d`              |

The polynomial-interpolation prediction is in the rightmost column.

Observations:

1. The empirical rates do not grow with `d`. For pressures `P, Π`
   the slope is essentially flat at 1.0–1.6 from `d=1` to `d=4`,
   instead of going `1, 2, 3, 4`. For the fluxes `V_P, V_Π` the slope
   stays around 1.0–1.4 instead of going `2, 3, 4, 5`. For the
   nitrogen flux `N^N` and outlet endpoint there is a small upward
   trend from `d=1` to `d=2..4` but still nothing close to `d+1` or
   `d`.

2. The `(N^W)'` adjacent-level diagnostic carries a structurally
   negative slope around `-1` for every `d`. This is not a
   regularity story but a property of the diagnostic itself for
   that quantity — its adjacent-level difference does not contract
   with refinement.

3. The earlier "close to polynomial interpolation" claim was an
   artifact of fitting `(N^N)'` slopes through a window in which the
   asymptotic regime was 2–3 points wide and the rest of the points
   were saturated.

4. The new pattern in the table — rates flat across `d=1..4` and
   even slightly *decreasing* from `d=2` to `d=4` — also cannot be
   read off as the true asymptotic rate. See the next section.

## Why the rate cannot actually decrease with `d`

In a well-posed mixed FE setup the discrete-solution rate is bounded
by the best-approximation rate via Céa's lemma, and the
best-approximation rate is monotone non-decreasing in `d` (richer
polynomial spaces never approximate worse). So the *asymptotic*
rate as `h → 0` cannot decrease with `d`. If the solution has
limited regularity `s`, the rate plateaus at `min(d, s-1)` (or
`min(d+1, s)` depending on the norm), but it does not fall.

Therefore the inverted slopes in the table — `1.58` at `d=2` falling
to `1.15` at `d=4` for `P` — must be a measurement artifact, not a
property of the discretization. The mechanism is straightforward
once the per-doubling rate inside each series is examined.

Per-doubling slope (per refinement step, `log_2(E(r)/E(r+1))`) for
`P` at `d=4`:

| step    | `E(r)`   | `E(r+1)` | per-step slope |
| ------- | -------- | -------- | -------------- |
| `0 → 1` | 2.52e-6  | 1.92e-6  | 0.39           |
| `1 → 2` | 1.92e-6  | 9.02e-7  | 1.09           |
| `2 → 3` | 9.02e-7  | 4.13e-7  | 1.13           |
| `3 → 4` | 4.13e-7  | 1.01e-7  | 2.03           |

The per-doubling slope climbs steadily from 0.4 to 2.0 across the
window: the leftmost steps are heavily *pre-asymptotic* (the mesh
is too coarse for `d=4` to resolve the membrane edge / boundary
layers), and only the rightmost step is approaching an asymptotic
regime. A least-squares line through all five points returns 1.15,
which is the average of pre-asymptotic and almost-asymptotic
behaviour — not the asymptotic rate.

The same shape, less pronounced, is visible at `d=3`. At `d=1, 2`
the per-step slopes are roughly constant within the window, so the
average really is the asymptotic rate.

The asymptotic regime for `d=3, 4` therefore lives at finer `h` than
the largest `r` we can plot above the `1e-14` floor — there is no
window in double precision in which adjacent-level differences
simultaneously (a) sit above the floor and (b) sit below the
pre-asymptotic regime for `d=4`. So the rate is *not measured* at
`d=3, 4` with this diagnostic; what we measure is a transition
slope.

What the manuscript should say:

- For `d=1, 2`, the per-step slope is stable inside the chosen
  window, so the fitted rate is the asymptotic rate to good
  approximation: ~1.0 for `d=1` and ~1.5–1.6 for `d=2`.
- For `d=3, 4`, the per-step slope is still growing across the
  window (0.4 → 2.0 at `d=4`). The fitted rate is therefore an
  underestimate of the asymptotic rate; the true asymptotic rate
  is not measured by this diagnostic in double precision and would
  require either (i) a regularity-improving change to the setup, or
  (ii) a higher-precision arithmetic, or (iii) a reference solution
  computed at a much finer mesh than the runs being measured.

This is also what should replace the line in the abstract about
"convergence rates close to those of polynomial interpolation" and
the matching introduction sentence.

## Why the new fit window matters mechanically

The slope is fitted by least squares on `log_2(E_X(r))` against `r`.
For field `P` at `d=3` the values were:

- `r=3`: `7.7e-7`
- `r=4`: `3.2e-7`
- `r=5`: `8.8e-8`
- `r=6`: `1.2e-9`   ← falls four orders of magnitude in one step
- `r=7..9`: `~1e-17`  ← floor

A linear fit of `log_2` over `r=3..9` is dominated by the cliff at
`r=5 → r=6` and the flat tail; the slope returned by such a fit is
steeper than what the asymptotic regime `r=3, 4, 5` actually shows
(rate ~1.3–1.85 per doubling of `r`). When the floor detector kicks
in (which it does for `P` at `d=3` since the absolute value drops
below `1e-14`), the slope overlay is suppressed entirely; otherwise
the overlay would have shown a misleadingly steep slope.

The new windows keep every primary field above the floor, so the
plotted slope reflects the actual asymptotic rate, not the fit
artifact.

## Implications for the manuscript

- The prior summary statements:
  - line 79: *"convergence rates close to those of polynomial interpolation"*
  - lines 129–131: *"empirical convergence rates consistent with polynomial interpolation"*

  are not supported by the corrected data and should be revisited.
  The convergence section
  ([flow-cell-1D.tex](../research/papers/manuscripts/flow-cell-1D.tex#L1378))
  has already been rewritten to report the new per-`d` slopes,
  and currently includes the line *"higher polynomial degree does
  not improve the observed asymptotic rate"*. **That line is also
  unsupported** — the table does not measure the asymptotic rate
  at `d=3, 4`, it measures a transition slope. The line should be
  replaced (along with the abstract / intro sentences) with a
  narrower claim that names which `d` is and is not in the
  asymptotic regime.

  Suggested replacement language:

  > *"For `d=1` and `d=2` the adjacent-level differences exhibit a
  > stable per-step slope across the chosen refinement window, so
  > the fitted rates of about `1.0` and `1.5–1.6` are interpreted
  > as the asymptotic rates of the discretization in this
  > diagnostic. For `d=3` and `d=4` the per-step slope is still
  > climbing across the window (the rate over the last refinement
  > step is roughly `2`, while earlier steps in the same window
  > sit closer to `1`), and the largest refinement at which a
  > non-saturated adjacent-level difference can be computed in
  > double precision still lies in the pre-asymptotic regime.
  > The asymptotic rate at `d=3` and `d=4` is therefore not
  > measured by the present diagnostic."*

- The follow-ups to actually measure the asymptotic rate at high `d`
  are independent of the manuscript wording fix:

  1. Use a reference solution at a much finer fixed mesh (not
     adjacent-level): replace `||X_r - X_{r+1}||` with
     `||X_r - X_\text{ref}||` for an `X_\text{ref}` computed at, say,
     `r=12` with `d=1` (which sits well below `1e-14` only if the
     reference resolves the asymptotic regime — this needs a
     high-precision or better-conditioned solver).
  2. Improve the regularity bottleneck so the asymptotic regime
     starts at coarser `h` (mesh-align with the membrane edge
     `y = 1-φ`; consider strong enforcement of inlet/outlet
     conditions; check the regularization terms reported by the
     solver, which were `0.0` in this run).
  3. Re-run with `varphi=0` (no membrane) as a control: if the rate
     climbs to the predicted `d` / `d+1` at `varphi=0`, the
     measured-rate gap at `varphi=0.1` is geometric/regularity, not
     a property of the formulation.

## Reproducibility

To regenerate the new CSVs and figures from a clean state:

```bash
. /dolfinx-env/bin/activate

# Per-degree convergence runs.
python -u scripts/run_flow_cell_1d_convergence.py --ks 1 \
  --refinement-min 3 --refinement-max 10 --error-mode adjacent-level
python -u scripts/run_flow_cell_1d_convergence.py --ks 2 \
  --refinement-min 1 --refinement-max 8  --error-mode adjacent-level
python -u scripts/run_flow_cell_1d_convergence.py --ks 3 \
  --refinement-min 0 --refinement-max 6  --error-mode adjacent-level
python -u scripts/run_flow_cell_1d_convergence.py --ks 4 \
  --refinement-min 0 --refinement-max 5  --error-mode adjacent-level

# Per-degree plot runs.
python -u scripts/plot_flowcell_1d.py --ks 1 \
  --refinement-min 3 --refinement-max 10
python -u scripts/plot_flowcell_1d.py --ks 2 \
  --refinement-min 1 --refinement-max 8
python -u scripts/plot_flowcell_1d.py --ks 3 \
  --refinement-min 0 --refinement-max 6
python -u scripts/plot_flowcell_1d.py --ks 4 \
  --refinement-min 0 --refinement-max 5

# Rebuild the PDF.
./scripts/build_paper.sh flow-cell-1D.tex
```

The fit-diagnostics CSVs in
`artifacts/simulations/flow-cell-1d/output-flowcell-phi=0.10-k=*-unstructured*-fit-diagnostics.csv`
should all show `fit_displayed=True` and `precision_limited=False`
for the eight primary fields. The PNGs picked up by the manuscript
are:

- `convergence-flow-cell-varphi0.10-k=1-all.png`
- `convergence-flow-cell-varphi0.10-k=2-all-rmin=1-rmax=8.png`
- `convergence-flow-cell-varphi0.10-k=3-all-rmin=0-rmax=6.png`
- `convergence-flow-cell-varphi0.10-k=4-all-rmin=0-rmax=5.png`
- `output-flowcell-phi=0.10-k=1-unstructured-velocity-bottom.png`
- `output-flowcell-phi=0.10-k=2-unstructured-rmin=1-rmax=8-velocity-bottom.png`
- `output-flowcell-phi=0.10-k=3-unstructured-rmin=0-rmax=6-velocity-bottom.png`
- `output-flowcell-phi=0.10-k=4-unstructured-rmin=0-rmax=5-velocity-bottom.png`

Unit-test gate:

```bash
. /dolfinx-env/bin/activate
pytest -q tests/unit/test_flow_cell_1d_convergence_script.py \
        tests/unit/test_plot_flowcell_1d_script.py \
        tests/unit/test_legacy_1d_artifacts.py
```

(10 tests, all pass at the time of writing.)
