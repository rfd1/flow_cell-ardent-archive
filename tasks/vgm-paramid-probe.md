# VGM gas-mobility parameter-identification probe

Re-fit of the manuscript Section 9 parameter-identification problem
(`fit-legacy-1d.json`, Figure 10) with the VGM gas-mobility model
substituted for the Brooks–Corey-like form in manuscript equation (54).
Same experimental data (`research/data/compare_to_flow_cell/sept3.csv`),
same Nelder-Mead initial guess `(K* = 0.76262665, Π* = 0.76627054)`,
same scipy bounds `[(0.7, 0.8), (0.75, 0.9)]`, same objective (max-of-
residuals, eq. 60), same mesh (`varphi=0.10`, polynomial degree `k=3`,
`num_refinements=4`), and the same outlet-stabilization parameter.

> **Stop-and-surface signal.** The VGM optimum lands on the **lower
> bound** of the `k_yy_scale` search interval (`0.7`). Per the task
> stopping rules, this is reported here rather than masked, and the
> author should treat the bounded optimum below as a strict-bounds
> result, not a global minimum. The bounds in the existing fit script
> were chosen tight around the Corey optimum (interior on both axes);
> they are not appropriate for VGM, where the simplex pushes against
> `K* = 0.7` and would prefer a smaller value if allowed. No widened-
> bounds rerun was performed — that is the author's call to make
> before any manuscript revision.

## 1. Optimal parameter values

Both fits use `k=3`, `varphi=0.10`, `num_refinements=4` on the
unstructured mesh; the dimensionless scales `(K*, Π*)` are scipy's
`x` vector and the dimensional `(K, Π)` columns are the resulting
solver inputs.

| parameter | Corey optimum | VGM optimum | note |
| --------- | ------------- | ----------- | ---- |
| `K*` (`k_yy_scale`) | 0.7628559991078115 | **0.7000000000000000** | VGM at lower bound (search domain `[0.7, 0.8]`). |
| `Π*` (`pi_scale`)   | 0.7660587661335116 | 0.7607525570993325 | Both interior; VGM 0.7% lower. |
| `K` (dim-less, derived) | 47.85643153567892 | 43.91327080622576 | -8.2% under VGM. |
| `Π` (dim-less, derived) | 3.369547785776558e-08 | 3.346226882772262e-08 | -0.7% under VGM. |
| objective (eq. 60) | 0.803851925511993 | 1.425581390829510 | VGM 77% worse under max-norm. |
| Nelder-Mead status | "Optimization terminated successfully." | "Optimization terminated successfully." | Both reported convergence; VGM converged onto the active bound. |
| objective evaluations | 58 | 47 | |

`K*` heading to its lower bound is the dominant discrepancy: under VGM,
the simplex preferred to *reduce* dimensionless permeability by
8% relative to the Corey fit, and the bound `0.7` blocked further
descent. The pi-scale shift is small (-0.7%) and interior.

Source files:

- Corey: `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d.json`
- VGM:   `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm.json`

## 2. Experimental fit quality

Per-experiment outlet flow rates at the three averaged operating points
used by the manuscript objective. Gas flow rates are reported in mol/s
(simulation: `solver.Ug_out * pi * p_f * l_x * l_y`); liquid flow rates
match the units used in the manuscript Figure 10 lower panel
(`solver.Ul_out * pi * p_f * l_x * l_y`, the convention preserved from
`compare_legacy_1d.py`).

The `err_*` columns are the dimensionless residuals
`|u_g/(πp_f l_x l_y) - U_g_out|` and the analogous water residual,
which are exactly the per-experiment terms fed to the max-norm
objective (eq. 60).

### Gas flow rate (mol/s)

| exp | Pw (psig) | Q̃_g (exp) | Q_g^Corey | Q_g^VGM | err_gas Corey | err_gas VGM |
| --- | --------- | --------- | --------- | ------- | ------------- | ----------- |
| 1 | 63.50 | 1.21815e-04 | 1.21932e-04 | 1.21310e-04 | 5.39e-05 | 2.33e-04 |
| 2 | 42.00 | 1.31872e-04 | 1.50933e-04 | 1.50151e-04 | 8.74e-03 | 8.44e-03 |
| 3 | 21.75 | 1.58319e-04 | 1.68093e-04 | 1.73328e-04 | 4.48e-03 | 6.93e-03 |

Gas residuals are very small under both models; both overshoot the
exp. 2 measurement by ~14–15% in dimensional terms but agree closely
at the high- and low-pressure endpoints.

### Liquid flow rate (mol/min, per existing Figure 10 convention)

| exp | Pw (psig) | Q̃_L (exp) | Q_L^Corey | Q_L^VGM | err_water Corey | err_water VGM |
| --- | --------- | --------- | --------- | ------- | --------------- | ------------- |
| 1 | 63.50 | 0.07428 | 0.07255 | 0.07121 | 0.7938 | 1.4171 |
| 2 | 42.00 | 0.03964 | 0.04138 | 0.04271 | 0.7951 | 1.4171 |
| 3 | 21.75 | 0.01684 | 0.01510 | 0.01711 | 0.7951 | **0.1288** |

Two distinct residual structures emerge:

- **Corey** mis-predicts the liquid flow rate by a roughly *uniform*
  dimensional offset of about 1.7e-3 mol/min across all three
  experiments (≈2% at exp 1, 4% at exp 2, 10% at exp 3). The
  dimensionless residual is therefore ≈0.795 at every operating
  point.
- **VGM** is *closer* than Corey at the low-pressure endpoint
  (residual 0.129 vs Corey 0.795 at exp 3) but *worse* at the two
  higher-pressure operating points (residual 1.417 vs 0.795 at
  exps 1 and 2).

Because the manuscript objective is the **max** of the residuals over
the three experiments (not an average), the worst-case residual sets
the score, and VGM's larger high-Pw water residual dominates:

| objective term | Corey | VGM |
| -------------- | ----- | --- |
| `max_err_gas` (eq. 60, gas term) | 0.008739 | 0.008439 |
| `max_err_water` (eq. 60, liquid term) | 0.795113 | 1.417143 |
| sum (eq. 60 objective) | **0.803852** | **1.425581** |

VGM improves the gas term by ~3% and degrades the liquid term by ~78%.
The liquid term dominates both fits.

Source files:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-corey-vs-vgm-experiments.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-corey-vs-vgm-objective.json`

## 3. Reproduction of Figure 10

Overlay figure with the same axes as the published Figure 10 (gas
outlet flow rate vs Pw on top, liquid outlet flow rate vs Pw on
bottom; experimental data as open circles, simulation as connected
diamonds), with the Corey simulation in blue and VGM in red.

![Figure 10 overlay (Corey vs VGM)](../artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-corey-vs-vgm.png)

File: `artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-corey-vs-vgm.png`

Visually, the two simulation traces are nearly indistinguishable on
both panels. Differences:

- **Top panel (gas).** VGM lifts the gas curve by ~1–4% at the
  low-pressure end (Pw ≲ 30 psig) but tracks Corey to within line
  thickness from Pw≈30 upward. Both miss the exp. 2 cluster at
  Pw=42 (experimental ~0.0080 mol/s vs simulation ~0.0090–0.0095) by
  a similar margin.
- **Bottom panel (liquid).** VGM lifts the liquid curve by ~5–14%
  across the pressure range. The lift moves the curve closer to the
  three exp. 3 points at Pw≈22 and farther from exp. 1 at
  Pw≈63 — consistent with the per-experiment table in §2.

Smooth-sweep CSVs feeding the figure:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-corey-smooth.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-vgm-smooth.csv`

## 4. σ_min* summary

Sigma-min sampling was enabled at every Newton solve during the VGM
Nelder-Mead sweep (interval = 1) to mirror the Corey sigma artifact
that supports the Section 9 sentence.

| quantity | Corey | VGM |
| -------- | ----- | --- |
| objective evaluations | 58 | 47 |
| Newton solves sampled (`N`) | 174 | **141** |
| `σ_min^*` worst-case (sampled) | 6.195e-10 | **3.916e-10** |
| `σ_min^*` below soft-warn (1e-13) | 0 | 0 |
| `σ_min^*` below hard-fail (10·eps ≈ 2.22e-15) | 0 | 0 |

VGM's worst-case `σ_min^*` is comparable to Corey's (slightly smaller
but both ~4–6 × 10⁻¹⁰, three orders of magnitude above the soft-warn
threshold and seven orders above the hard-fail floor). No conditioning
regression observed during the VGM sweep.

Source: `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/sigma-min-paramid-vgm.csv`

## 5. Interpretation

The VGM experimental fit is **(c) substantially worse than the Corey
fit under the manuscript's max-norm objective**, but with a caveat
that complicates the headline.

Direct comparison: Corey's eq.-60 objective at its optimum is
0.8039, VGM's is 1.4256 — VGM is 77% worse on the manuscript metric.
The full degradation is concentrated in the liquid-flow-rate term,
which jumps from 0.7951 (Corey, max over the three experiments) to
1.4171 (VGM, max over the three experiments). The gas term is a wash:
Corey 0.00874, VGM 0.00844.

Per-experiment, however, the picture is not uniformly bad for VGM.
VGM is strictly *better* than Corey at the lowest-pressure operating
point (exp 3, residual 0.1288 vs 0.7951 — ~6× closer to the
experiment) and *worse* at the two higher-pressure points
(exps 1 and 2, residual 1.4171 vs 0.7951). The two residual
structures are qualitatively different:

- **Corey** sits roughly 2–10% below the measured liquid flow rate
  in dimensional terms across all three operating points,
  producing an essentially constant 0.795 dimensionless residual
  that the max-norm objective cannot distinguish between
  experiments. This is consistent with a small, systematic
  permeability mismatch.
- **VGM** flips the slope of the residual: it is too high at high
  Pw and very close at low Pw. The dimensional liquid-flow error
  goes from -0.0031 mol/min (sim too low) at exp 1 to +0.0003
  mol/min (essentially no error) at exp 3.

Two things complicate the "(c) substantially worse" verdict.

1. **The VGM optimum is bounded, not free.** `K* = 0.7` is the
   active lower bound of the search domain. The simplex was
   trying to push to a smaller permeability. Whether a widened
   search would close the gap to Corey's 0.804, partially close
   it, or stay near 1.4 is unknown from this run alone. The bound
   was chosen for the Corey problem and is not appropriate for
   VGM.

2. **The objective is max-norm, not average-norm.** Under the
   sum or RMS of residuals, VGM's exp-3 advantage would offset
   part of its exp-1/exp-2 disadvantage. Under max-norm it does
   not. Whichever norm is preferred is a manuscript-level
   question; this report uses eq. 60 as written.

The visual overlay (§3) shows the two simulation traces tracking
within 5–14% of each other across the full sweep, both passing close
to the highest-Pw experimental cluster, both missing the Pw=42
cluster by a similar margin, and VGM passing somewhat closer to the
low-Pw cluster than Corey. Neither curve passes through every
measurement; the experimental scatter at Pw=42 (gas, top panel) and
the simulation lift above all three high-Pw gas points are both
present in both fits.

## 6. Reproducibility

```bash
. /dolfinx-env/bin/activate

# 1. VGM Nelder-Mead parameter-id sweep with sigma-min sampled at every
#    Newton solve. Writes:
#      artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm.json
#      artifacts/simulations/flow-cell-1d/compare_to_flow_cell/sigma-min-paramid-vgm.csv
python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
    --gas-mobility vgm --sigma-min-sample-interval 1

# 2. Per-experiment evaluation at both optima + 10-point smooth sweep
#    at each optimum + Figure 10 overlay PNG. Writes:
#      artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-corey-vs-vgm-experiments.csv
#      artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-corey-vs-vgm-objective.json
#      artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-corey-smooth.csv
#      artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-vgm-smooth.csv
#      artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-corey-vs-vgm.png
python research/experiments/compare_to_flow_cell/compare_corey_vs_vgm.py
```

The two scripts are independent and idempotent; step 2 only requires
that step 1 has been run at least once (it reads the resulting
`fit-legacy-1d-vgm.json`).

Test gate (run after the implementation pass to confirm no Corey-path
regressions):

```bash
pytest tests/unit/test_flow_cell_pressure_saturation.py \
       tests/unit/test_flow_cell_1d_convergence_script.py
```
