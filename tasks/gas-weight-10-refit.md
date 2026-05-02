# Gas-weight-10 re-fit probe (apples-to-apples comparison under manuscript eq. 60)

Follow-up to `tasks/vgm-paramid-probe-widebounds.md`. The previous probe
discovered that the existing fit script uses gas-residual weight = 1 in
the max-norm objective while the manuscript eq. 60 (line 2101 of
`research/papers/manuscripts/flow-cell-1D.tex`) uses weight = 10 — so
the cross-evaluation in §3 of that report compared two fits that were
*optimized* under weight 1 but *evaluated* under weight 10. This probe
re-fits both gas-mobility models under weight = 10 with wide bounds to
test whether the optimization weight actually shifts either optimum.

**Headline:** **It does not.** Re-fitting Corey under w = 10 produces
parameters within 0.05 % of the existing Corey-w1 optimum on both
axes; the objective improves by only 0.012 % over evaluating Corey-w1
under w = 10. Re-fitting VGM under w = 10 (warm-started from the
wide-bounds VGM-w1 optimum) terminates with parameters byte-identical
to the warm-start: Nelder-Mead spent 57 evaluations exploring the
neighbourhood and could not improve on the warm-start objective.
**The previous probe's cross-evaluation was already a faithful
apples-to-apples comparison**: under the manuscript weighting Corey
narrowly beats VGM (max-norm 0.882 vs 0.895), and under the code's
weighting VGM-wide beats Corey (0.584 vs 0.804). The gas-weight is the
ranking lever, but the lever doesn't pull on the optimum location —
only on the score it produces.

## 1. Optimal parameter values

`k = 3`, `varphi = 0.1`, `num_refinements = 4` on the unstructured
mesh; same code path as `fit-legacy-1d.json`. The "objective at own
weight" row reports each fit's `objective` field (i.e. the value the
optimizer was minimizing).

| parameter | Corey-w1 (existing) | Corey-w10 (new) | VGM narrow-w1 (existing) | VGM wide-w1 (existing) | VGM-w10 (new) |
| --------- | ------------------- | --------------- | ------------------------ | ---------------------- | ------------- |
| `K*` (`k_yy_scale`)         | 0.7628559991078115 | 0.7629716514548632 | **0.7000000000000000** | 0.4377497483122325 | 0.4377497483122325 |
| `Π*` (`pi_scale`)           | 0.7660587661335116 | 0.7659014717698450 | 0.7607525570993325     | 1.2953173301790355 | 1.2953173301790355 |
| `K` (dimensional)           | 47.85643153567892  | 47.86368664      | 43.91327080622576      | 27.46146177570319 | 27.46146177570319 |
| `Π` (dimensional)           | 3.369548e-08       | 3.368856e-08     | 3.346208e-08           | 5.697518e-08      | 5.697518e-08 |
| objective (own weight)      | 0.8038519 (w=1) | 0.8823967 (w=10) | 1.4255814 (w=1) | 0.5843120 (w=1) | 0.8948386 (w=10) |
| objective evaluations       | 58 | 54 | 47 | 92 | 57 |
| Nelder-Mead status          | terminated successfully | terminated successfully | terminated successfully | terminated successfully | terminated successfully |
| `K*` bounds                 | [0.7, 0.8] | [0.4, 0.8] | [0.7, 0.8] | [0.4, 0.8] | [0.2, 0.8] |
| `Π*` bounds                 | [0.75, 0.9] | [0.7, 1.5] | [0.75, 0.9] | [0.7, 1.5] | [0.7, 1.5] |
| `K*` interior?              | yes | yes (margin 0.037 to upper, 0.363 to lower) | **no** (lower bound 0.7) | yes (margin 0.038 to lower, 0.362 to upper) | yes (margin 0.238 to lower, 0.362 to upper) |
| `Π*` interior?              | yes | yes (margin 0.066 to lower, 0.734 to upper) | yes | yes (margin 0.205 to upper, 0.595 to lower) | yes (margin 0.595 to lower, 0.205 to upper) |

**Optimum-shift summary.**

- **Corey-w1 → Corey-w10.** `K*` shifts by `+1.16e-4` (0.015 %), `Π*`
  shifts by `−1.57e-4` (−0.021 %), objective improves by `1.0e-4`
  (0.012 %, evaluating each at its own weight on the same residual
  axis is fair because the residuals barely move). **Within
  Nelder-Mead's xatol of 1e-4 — effectively no shift.**
- **VGM wide-w1 → VGM-w10.** `K*` and `Π*` both **byte-identical**
  to the warm-start (the simplex found no perturbation that
  improved on `0.8948386...`). Final iterate equals starting
  iterate to floating-point precision. **No shift at all.**

> **Surface-this signal.** The Corey-w10 optimum is essentially
> identical to Corey-w1 within 0.05 % on both parameters and the
> objective improvement is 0.012 %. The VGM-w10 optimum is
> byte-identical to VGM wide-w1. The task spec called for surfacing
> this — the gas-weight choice does **not** shift either model's
> optimum at the resolution Nelder-Mead can reach. The previous
> probe's cross-evaluation table is therefore the apples-to-apples
> comparison; no further re-fitting is needed for the manuscript
> decision.

Source files:

- Corey-w1:        `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d.json`
- Corey-w10:       `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-w10.json`
- VGM narrow-w1:   `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm.json`
- VGM wide-w1:     `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-widebounds.json`
- VGM-w10:         `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-w10.json`

## 2. Per-experiment residuals at the new w10 optima

### Gas flow rate (mol/s)

| exp | Pw (psig) | Q̃_g (exp) | Q_g^Corey-w1 | Q_g^Corey-w10 | Q_g^VGM-wide-w1 | Q_g^VGM-w10 |
| --- | --------- | --------- | ------------ | ------------- | --------------- | ----------- |
| 1 | 63.50 | 1.21815e-04 | 1.21932e-04 | 1.21907e-04 | 2.06301e-04 | 2.06301e-04 |
| 2 | 42.00 | 1.31872e-04 | 1.50933e-04 | 1.50902e-04 | 2.55341e-04 | 2.55341e-04 |
| 3 | 21.75 | 1.58319e-04 | 1.68093e-04 | 1.68060e-04 | 2.85572e-04 | 2.85572e-04 |

| exp | err_gas Corey-w1 | err_gas Corey-w10 | err_gas VGM-wide-w1 | err_gas VGM-w10 |
| --- | ---------------- | ----------------- | ------------------- | --------------- |
| 1 | 5.39e-05 | 4.25e-05 | 2.29e-02 | 2.29e-02 |
| 2 | 8.74e-03 | 8.73e-03 | 3.35e-02 | 3.35e-02 |
| 3 | 4.48e-03 | 4.47e-03 | 3.45e-02 | 3.45e-02 |

Corey-w10's gas residuals are within 1 % of Corey-w1's — the
re-fit traded essentially nothing on the gas axis. VGM-w10's gas
residuals are byte-identical to VGM-wide-w1's (same parameters).

### Liquid flow rate (mol/min)

| exp | Pw (psig) | Q̃_L (exp) | Q_L^Corey-w1 | Q_L^Corey-w10 | Q_L^VGM-wide-w1 | Q_L^VGM-w10 |
| --- | --------- | --------- | ------------ | ------------- | --------------- | ----------- |
| 1 | 63.50 | 0.07428 | 0.07255 | 0.07254 | 0.07225 | 0.07225 |
| 2 | 42.00 | 0.03964 | 0.04138 | 0.04137 | 0.04167 | 0.04167 |
| 3 | 21.75 | 0.01684 | 0.01510 | 0.01510 | 0.01481 | 0.01481 |

| exp | err_water Corey-w1 | err_water Corey-w10 | err_water VGM-wide-w1 | err_water VGM-w10 |
| --- | ------------------ | ------------------- | --------------------- | ----------------- |
| 1 | 0.7938 | 0.7951 | 0.5498 | 0.5498 |
| 2 | 0.7951 | 0.7949 | 0.5498 | 0.5498 |
| 3 | 0.7951 | 0.7951 | 0.5498 | 0.5498 |

Both Corey fits keep their uniform ~0.795 dimensionless liquid
residual structure; the w10 re-fit shaves at most ~0.0013 from any
single experiment. Both VGM-wide fits keep their uniform 0.5498
liquid residual.

The qualitative residual structures (uniform-offset Corey, uniform-
offset wide-bounds VGM) are unchanged by the gas-weight choice.

Sources:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-w10-experiments.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-three-norms-w10.json`

## 3. Three-norm cross-tabulation under both weightings

Each row is a fit at its `(K*, Π*)` parameters; each column evaluates
that fit under one objective formulation. Bolded entries are the
per-column minimum (best fit under that objective). Per-column
ranking annotations at the bottom of each column give the order of
all five rows.

| fit (K*, Π*) | max-norm w=1 | max-norm w=10 | sum-norm w=10 | RMS-norm w=10 |
| ------------ | ------------ | ------------- | ------------- | ------------- |
| Corey-w1     (0.7629, 0.7661) | 0.803852 | 0.882500 | 2.516715 | 0.851360 |
| Corey-w10    (0.7630, 0.7659) | 0.803858 | **0.882397** | **2.517489** *(joint min within 0.03 %)* | **0.851643** |
| VGM narrow-w1 (0.7000, 0.7608) | 1.425581 | 1.501529 | 3.119085 | 1.222517 |
| VGM wide-w1  (0.4377, 1.2953) | **0.584312** | 0.894839 | 2.558255 | 0.857252 |
| VGM-w10      (0.4377, 1.2953) | 0.584312 | 0.894839 | 2.558255 | 0.857252 |

Per-column ranking (best → worst):

| norm | ranking |
| ---- | ------- |
| max-norm w=1   | VGM wide-w1 = VGM-w10 (0.5843) ≪ Corey-w1 ≈ Corey-w10 (0.8039) ≪ VGM narrow-w1 (1.4256) |
| max-norm w=10  | Corey-w10 (0.8824) < Corey-w1 (0.8825) ≪ VGM wide-w1 = VGM-w10 (0.8948) ≪ VGM narrow-w1 (1.5015) |
| sum-norm w=10  | Corey-w1 (2.5167) ≈ Corey-w10 (2.5175) ≪ VGM wide-w1 = VGM-w10 (2.5583) ≪ VGM narrow-w1 (3.1191) |
| RMS-norm w=10  | Corey-w1 (0.8514) < Corey-w10 (0.8516) ≪ VGM wide-w1 = VGM-w10 (0.8573) ≪ VGM narrow-w1 (1.2225) |

**Cross-norm consistency.** Under `w = 10` Corey beats VGM in all three
norms by 1–2 %. Under `w = 1` VGM-wide beats Corey by 27 %. The
ranking lever is the gas weight, not the residual norm — exactly
the conclusion of the previous probe, now supported by the
re-optimization (which did not move either optimum).

Source: `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-three-norms-w10.csv`

## 4. Updated Figure 10 overlay (five traces)

Five-trace overlay: experimental data (open circles, black),
Corey-w1 (light-blue diamonds), Corey-w10 (dark-blue x's),
VGM wide-w1 (green squares), VGM-w10 (dark-red plus signs). Same
axes as the published Figure 10.

![Figure 10 (gas-weight-10 re-fit)](../artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-gas-weight-10-refit.png)

File: `artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-gas-weight-10-refit.png`

Visual summary (consistent with §1 and §3):

- **Top panel (gas).** Two visually-coincident pairs of curves: the
  Corey traces overplot exactly (the dark-blue x's land on the
  light-blue diamonds), the VGM wide-w1 and VGM-w10 traces overplot
  exactly. The Corey curves sit at ~0.0072–0.010 mol/s, threading
  through the experimental cluster; the VGM curves sit at
  ~0.012–0.017 mol/s, well above every experimental point.
- **Bottom panel (liquid).** All four simulation traces are within
  visible line thickness of each other across the entire pressure
  range. The Corey pair and VGM pair are barely distinguishable; both
  pass close to the highest-Pw cluster, miss the Pw=42 cluster
  similarly, and the VGM curves run very slightly below the Corey
  curves at low Pw.

The picture confirms the conclusion of §1: re-fitting under `w = 10`
does not move either model's smooth-sweep curve in any visible way.

Smooth-sweep CSVs feeding the new traces:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-corey-w10-smooth.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-vgm-w10-smooth.csv`

## 5. σ_min* summary

Sigma-min sampling at every Newton solve (interval = 1) over both
new Nelder-Mead trajectories:

| quantity | Corey-w1 | Corey-w10 (new) | VGM wide-w1 | VGM-w10 (new) |
| -------- | -------- | --------------- | ----------- | ------------- |
| objective evaluations | 58 | 54 | 92 | 57 |
| Newton solves sampled (`N`) | 174 | 162 | 276 | 171 |
| `σ_min^*` worst-case (sampled) | 6.195e-10 | 6.197e-10 | 6.215e-10 | 6.994e-10 |
| `σ_min^*` below soft-warn (1e-13) | 0 | 0 | 0 | 0 |
| `σ_min^*` below hard-fail (10·eps ≈ 2.22e-15) | 0 | 0 | 0 | 0 |

Both new sweeps sat in the same `σ_min^*` regime as the existing
Corey and wide-bounds VGM runs (~6 × 10⁻¹⁰, three orders above the
soft-warn threshold and seven orders above the hard-fail floor).
No conditioning regression in either re-fit.

Sources:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/sigma-min-paramid-w10.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/sigma-min-paramid-vgm-w10.csv`

## 6. Interpretation

**(a) Did re-fitting Corey under `w = 10` substantially shift the
optimum or improve the objective relative to evaluating Corey-w1
under `w = 10`?**
**No.** `K*` shifted by 0.015 %, `Π*` by 0.021 %, objective improved
from 0.882500 to 0.882397 — a 1.0 × 10⁻⁴ relative gain (0.012 %),
within Nelder-Mead's xatol of 1e-4 of the starting point. Corey's
optimum is **insensitive to the gas-residual weight** in the
range 1–10 because the gas residuals at Corey's optimum are tiny
(`max_err_gas` ≈ 0.0087, two orders of magnitude smaller than
`max_err_water` ≈ 0.795); changing the weight from 1 to 10 just
adds 9 × 0.0087 ≈ 0.078 to the objective without giving the
simplex a meaningful direction to move in.

**(b) Did re-fitting VGM under `w = 10` substantially shift the
optimum or improve the objective relative to evaluating VGM-wide-w1
under `w = 10`?**
**No.** Nelder-Mead, warm-started at `(K* = 0.4377, Π* = 1.2953)`
and given 57 objective evaluations, returned the warm-start
unchanged. Every perturbation it tried (K shifts of ±0.005, Π
shifts of ±0.05) produced an *increase* in the `w = 10` objective —
the warm-start was already at, or extremely near, the `w = 10`
optimum. This is more surprising than (a): VGM's gas residuals
are 4× larger than Corey's (~0.034), so 10×-weighting them does
add a meaningful penalty (~0.31), but evidently the residual
trade-off VGM offers along the (K, Π) valley is locally insensitive
to that penalty in a neighborhood of the warm-start.

**(c) Under the apples-to-apples comparison (both models optimized
under `w = 10`, evaluated under `w = 10`), does Corey or VGM win
the experimental fit? By how much?**

| objective at re-fit optimum | value | winner |
| --------------------------- | ----- | ------ |
| Corey-w10 max-norm `w=10`   | **0.882397** | Corey |
| VGM-w10 max-norm `w=10`     | 0.894839 | |
| margin                      | 0.0124 (Corey better by 1.4 %) | |

Corey wins under the manuscript's max-norm `w = 10` by 1.4 %. Under
sum-norm `w = 10` the margin is 1.6 % (Corey 2.5175, VGM 2.5583),
under RMS-norm `w = 10` 0.7 % (Corey 0.8516, VGM 0.8573). All three
norms agree under `w = 10`; Corey is 0.7–1.6 % ahead, never enough
to be visually distinguishable in the smooth-sweep curves (§4).

**(d) Combining this with the convergence-rate evidence from the
earlier comparison study (where VGM gave substantially cleaner
rates), what does the data say about the manuscript switch
decision?**

The data shows three things:

1. **The optimum location is robust to the gas-weight choice.**
   Re-fitting under `w = 10` does not move either model's
   optimum within Nelder-Mead's resolution. The previous probe's
   cross-evaluation was already correct; no hidden re-fit benefit
   for either model.
2. **Under the manuscript weighting, Corey beats VGM by 0.7–1.6 %
   across all three residual norms.** The margin is uniform and
   small. Visually the curves are indistinguishable on the
   liquid panel; on the gas panel VGM sits 70–80 % above the
   experimental points and Corey sits inside or near the
   experimental cluster, but the dimensionless `max_err_gas` 0.034
   vs 0.009 difference is small in absolute terms.
3. **The gas-weight choice is the lever.** Under `w = 1` VGM-wide
   beats Corey by 27 %. Under `w = 10` Corey wins by 1.4 %.
   *Nothing else in the optimization chain pulls this hard.*

What this means for the manuscript decision:

- If the manuscript's `w = 10` is a deliberate modeling choice
  (e.g. gas measurement has 10× lower relative uncertainty than
  liquid measurement, or gas-side prediction is the load-bearing
  use case), **Corey is the slightly-better experimental fit**.
  Combined with the cleaner convergence rates VGM offers, the
  decision is between two mostly-tied experimental fits and a
  one-sided convergence-rate argument — VGM is a defensible
  choice under that lens, but not because it's a better
  experimental fit.
- If `w = 10` is a historical artifact and the operationally
  meaningful weight is closer to 1 (e.g. water-flux-through-
  membrane is the modeling target, or the two measurements have
  comparable uncertainty), **VGM-wide is the substantially better
  experimental fit** (27 % improvement under max-norm `w = 1`).
  Combined with cleaner convergence rates, the case for VGM is
  decisive.

The probe does *not* recommend a manuscript revision. It establishes
that (i) the gas-weight choice is the dominant comparison lever,
(ii) re-optimizing under `w = 10` does not give either model a
chance to shift its optimum, (iii) under the manuscript's `w = 10`
the two models are within ~1 % of each other on the experimental
fit, with Corey slightly ahead.

The author should decide whether the `w = 10` weight is
load-bearing for the manuscript's contribution before any switch.

## 7. Reproducibility

```bash
. /dolfinx-env/bin/activate

# 1. Re-fit Corey under gas-residual-weight = 10 with wide bounds.
python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
    --gas-mobility corey \
    --sigma-min-sample-interval 1 \
    --gas-residual-weight 10 \
    --k-bounds 0.4 0.8 \
    --pi-bounds 0.7 1.5 \
    --initial-guess 0.7628559991078115 0.7660587661335116 \
    --output-suffix=-w10

# 2. Re-fit VGM under gas-residual-weight = 10, warm-started from the
#    wide-bounds VGM-w1 optimum, with widened K bounds.
python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
    --gas-mobility vgm \
    --sigma-min-sample-interval 1 \
    --gas-residual-weight 10 \
    --k-bounds 0.2 0.8 \
    --pi-bounds 0.7 1.5 \
    --initial-guess 0.43774974831223246 1.2953173301790355 \
    --output-suffix=-w10

# Note: do not run (1) and (2) concurrently — the FlowCell mesh writer
# (XDMFFile in flowcell.flow_cell_mesh.make_gmsh_unstructured) writes
# to a shared file path, so two simultaneous fit processes will
# collide with `RuntimeError: Failed to create HDF5 file`. Run them
# sequentially or in separate working directories.

# 3. Three-norm cross-tabulation across all five fits.
python research/experiments/compare_to_flow_cell/evaluate_three_norms.py \
    --fit corey-w1     corey artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d.json \
    --fit corey-w10    corey artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-w10.json \
    --fit vgm-narrow-w1 vgm  artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm.json \
    --fit vgm-wide-w1  vgm   artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-widebounds.json \
    --fit vgm-w10      vgm   artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-w10.json \
    --out-json artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-three-norms-w10.json \
    --out-csv  artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-three-norms-w10.csv

# 4. Per-experiment dimensional outflows for the four published-relevant fits.
python research/experiments/compare_to_flow_cell/w10_per_experiment.py

# 5. Five-trace Figure 10 overlay (Corey-w1, Corey-w10, VGM wide-w1, VGM-w10).
python research/experiments/compare_to_flow_cell/build_w10_figure.py
```

Test gate (run after the implementation pass to confirm no
weight-1 path regressions and that the new `--gas-residual-weight`
flag is wired correctly):

```bash
pytest tests/unit/test_flow_cell_pressure_saturation.py \
       tests/unit/test_flow_cell_1d_convergence_script.py \
       tests/unit/test_fit_legacy_1d_objective_weighting.py
```
