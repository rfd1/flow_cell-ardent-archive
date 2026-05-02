# VGM gas-mobility parameter-identification probe — wide-bounds extension

Follow-up to `tasks/vgm-paramid-probe.md`. The previous probe reported a
narrow-bounds VGM optimum that was *bounded*, not free: the simplex
pushed against the lower bound of the `K*` search interval, returning
`K* = 0.7000` with the box `[0.7, 0.8] × [0.75, 0.9]`. This probe rerun
the same Nelder-Mead sweep with widened bounds (per task spec
`K* ∈ [0.4, 0.8]`, `Π* ∈ [0.7, 0.9]`), discovered the optimum had
migrated onto the *upper* `Π*` bound, widened `Π*` once more (to
`[0.7, 1.5]`, warm-started from the previous bounded result on user
direction), and finally produced an interior optimum at
`K* = 0.4377`, `Π* = 1.2953`, objective `0.584` (max-norm, gas weight 1
— same code path as the original `fit-legacy-1d-vgm.json` so the fit
score is directly comparable to the existing artifacts).

The interior optimum sits **substantially below Corey's optimum**
(`0.804`) under that same gas-weight-1 max-norm — but the manuscript
formal eq. 60 weights the gas term by 10, and re-evaluating both fits
under that weighting flips the ranking back to a near-tie with Corey
narrowly ahead (Corey `0.882`, wide-bounds VGM `0.895` under max-norm
× 10). This gas-weight discrepancy between code and manuscript is the
dominant driver of the comparison and is surfaced explicitly in §3
below.

> **Stop-and-surface signal (resolved).** The first wide-bounds run
> (`Π* ∈ [0.7, 0.9]`) converged with `Π* = 0.8999898`, within
> Nelder-Mead's tolerance of the upper bound. One widening to
> `Π* ∈ [0.7, 1.1]` was performed per the task's escape clause, but
> *also* terminated with `Π* = 1.0996`, again on the upper bound. At
> that point the task spec calls for stop-and-surface; the user
> directed a second widening to `Π* ∈ [0.7, 1.5]`, warm-started from
> the bounded result, which produced the interior optimum reported
> here. The two intermediate (bounded) results are preserved as
> `fit-legacy-1d-vgm-widebounds-pi09.json` and
> `fit-legacy-1d-vgm-widebounds-pi11.json` for traceability.

## 1. Optimal parameter values

| parameter | Corey | VGM (narrow bounds) | VGM (wide bounds, interior) |
| --------- | ----- | ------------------- | --------------------------- |
| `K*` (`k_yy_scale`)         | 0.7628559991078115 | **0.7000000000000000** | 0.4377497483122325 |
| `Π*` (`pi_scale`)           | 0.7660587661335116 | 0.7607525570993325     | 1.2953173301790355 |
| `K` (dimensional)           | 47.85643153567892  | 43.91327080622576      | 27.46146177570319 |
| `Π` (dimensional)           | 3.369547785776558e-08 | 3.346208160029270e-08 | 5.697518042658997e-08 |
| objective (max-norm, gas weight 1) | 0.8038519255 | 1.4255813908 | **0.5843120203** |
| Nelder-Mead status          | Optimization terminated successfully. | Optimization terminated successfully. | Optimization terminated successfully. |
| objective evaluations       | 58 | 47 | 92 (warm-started) |
| K* on bound?                | no | **yes** (lower, 0.7) | no (interior, 0.038 from lower) |
| Π* on bound?                | no | no | no (interior, 0.205 from upper) |
| `K*` bounds                 | [0.7, 0.8] | [0.7, 0.8] | [0.4, 0.8] |
| `Π*` bounds                 | [0.75, 0.9] | [0.75, 0.9] | [0.7, 1.5] |

The wide-bounds optimum (a) interior on both axes, (b) clearly
distinct from the narrow-bounds VGM result — `K` drops by 37%
relative to Corey while `Π` rises by 69%. Both axes shifted, and
neither motion was permitted under the original narrow box. The
narrow-bounds VGM result was a **strict-bounds shadow of the true
optimum**.

The two intermediate (bounded) attempts:

| attempt | `K*` bounds | `Π*` bounds | `K*` result | `Π*` result | objective | bound hit |
| ------- | ----------- | ----------- | ----------- | ----------- | --------- | --------- |
| narrow (previous probe) | [0.7, 0.8] | [0.75, 0.9] | 0.7000 | 0.7608 | 1.4256 | K (lower) |
| step 1 (this probe)     | [0.4, 0.8] | [0.7, 0.9]  | 0.6024 | 0.8999898 | 1.1034 | Π (upper) |
| widen Π                  | [0.4, 0.8] | [0.7, 1.1]  | 0.5048 | 1.0996 | 0.7912 | Π (upper) |
| widen Π again (warm-start) | [0.4, 0.8] | [0.7, 1.5] | **0.4377** | **1.2953** | **0.5843** | none |

Each widening reduced `K*` and increased `Π*`. The two parameters are
strongly correlated along the objective valley: lowering `K` reduces
the simulated outflow, raising `Π` reinflates the dimensionless target,
and the simplex tracks that trough until it is no longer fenced in.
The objective dropped monotonically along the journey
(1.43 → 1.10 → 0.79 → 0.58), so the narrow-bounds VGM headline figure
of "VGM is 77 % worse than Corey under eq. 60" was driven entirely by
the bound, not by the model.

Source files:

- Corey:        `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d.json`
- VGM (narrow): `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm.json`
- VGM (wide):   `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-widebounds.json`
- Intermediate (Π=0.9 bound): `…/fit-legacy-1d-vgm-widebounds-pi09.json`
- Intermediate (Π=1.1 bound): `…/fit-legacy-1d-vgm-widebounds-pi11.json`

## 2. Experimental fit quality at the wide-bounds VGM optimum

Per-experiment outlet flow rates at the three averaged operating
points used by the manuscript objective; same units and conventions
as §2 of the previous probe report (gas: mol/s; liquid: mol/min,
matching the published Figure 10 lower panel).

### Gas flow rate (mol/s)

| exp | Pw (psig) | Q̃_g (exp) | Q_g^Corey | Q_g^VGM_narrow | Q_g^VGM_wide | err_gas Corey | err_gas VGM_narrow | err_gas VGM_wide |
| --- | --------- | --------- | --------- | -------------- | ------------ | ------------- | ------------------ | ---------------- |
| 1 | 63.50 | 1.21815e-04 | 1.21932e-04 | 1.21310e-04 | 2.06301e-04 | 5.39e-05 | 2.33e-04 | 2.29e-02 |
| 2 | 42.00 | 1.31872e-04 | 1.50933e-04 | 1.50151e-04 | 2.55341e-04 | 8.74e-03 | 8.44e-03 | 3.35e-02 |
| 3 | 21.75 | 1.58319e-04 | 1.68093e-04 | 1.73328e-04 | 2.85572e-04 | 4.48e-03 | 6.93e-03 | 3.45e-02 |

The wide-bounds VGM **substantially over-predicts the gas outflow**:
~70 % above the experimental value at exp 1, almost 2× at exp 3. The
dimensionless gas residuals are uniformly 4 – 8× larger than Corey's
and 5× larger than the narrow-bounds VGM's. This is the axis along
which the wide-bounds fit *pays* for its liquid-flow-rate gain.

### Liquid flow rate (mol/min)

| exp | Pw (psig) | Q̃_L (exp) | Q_L^Corey | Q_L^VGM_narrow | Q_L^VGM_wide | err_water Corey | err_water VGM_narrow | err_water VGM_wide |
| --- | --------- | --------- | --------- | -------------- | ------------ | --------------- | -------------------- | ------------------ |
| 1 | 63.50 | 0.07428 | 0.07255 | 0.07121 | 0.07225 | 0.7938 | 1.4171 | **0.5498** |
| 2 | 42.00 | 0.03964 | 0.04138 | 0.04271 | 0.04167 | 0.7951 | 1.4171 | **0.5498** |
| 3 | 21.75 | 0.01684 | 0.01510 | 0.01711 | 0.01481 | 0.7951 | 0.1288 | **0.5498** |

The wide-bounds VGM converges onto a residual structure
**qualitatively identical to Corey's**: a uniform dimensionless
liquid residual (~0.5498) across all three experiments, smaller
than Corey's uniform 0.795 by 31 %. The narrow-bounds VGM's
slope-flip residual structure (large at high Pw, small at low Pw)
is gone. With both `K` and `Π` freed, the simplex chose to
distribute the liquid residual evenly rather than zero one
experiment at the cost of the others — the same compromise Corey
makes, just at a lower water-residual magnitude.

Comparing the three optima under the original code's objective
(max-norm of dimensionless residuals, gas weight = 1):

| objective term | Corey | VGM (narrow) | VGM (wide) |
| -------------- | ----- | ------------ | ---------- |
| `max_err_gas`            | 0.008739 | 0.008439 | **0.034503** |
| `max_err_water`          | 0.795113 | 1.417143 | **0.549809** |
| sum (eq. 60, weight 1)  | **0.803852** | **1.425581** | **0.584312** |

Wide-bounds VGM **wins** under this weighting (the original
`fit-legacy-1d-results.py` code, matching the previous probe report)
by 27 %. The win is driven by the water term — the gas term is
nearly 4× *worse* than Corey, but with a 1:1 weighting the water
term still dominates.

Source: `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-corey-vs-vgm-experiments-widebounds.csv`

## 3. Three-norm evaluation (manuscript eq. 60 weighting, gas weight = 10)

The manuscript text (eq. 60, lines 1406–1407 of
`research/papers/manuscripts/flow-cell.tex`) defines the objective as

```
max_i |Q̃_L(i)/Π − Q_L^mod(K,i)| + 10 max_i |Q̃_g(i)/Π − Q_g^mod(K,i)|
```

i.e. with a weight of **10** on the gas term. The fit script
(`fit_legacy_1d_results.py`) currently uses weight **1**, matching the
previous probe's reported objective values 0.804 / 1.426. To answer
"does the ranking depend on the norm" cleanly the table below uses
the manuscript weighting (gas = 10) consistently across max-norm,
sum-norm, and RMS-norm:

| norm | Corey | VGM (narrow) | VGM (wide) |
| ---- | ----- | ------------ | ---------- |
| max-norm  (eq. 60)            | **0.882500** | 1.501529 | 0.894839 |
| sum-norm                      | **2.516715** | 3.119085 | 2.558255 |
| RMS-norm                      | **0.851360** | 1.222517 | 0.857252 |

Bolded values are the per-norm minima.

**No ranking flip across norms.** Corey wins all three with the
manuscript's gas weighting. The margins are uniformly slim
(1.4 % under max-norm, 1.6 % under sum-norm, 0.7 % under RMS-norm).
Per the task's branching rule, **step 3 (re-optimization under
non-max norms) is not required** — the conclusion would be the same
regardless of which non-max norm we used to fit.

**However, the gas-weight choice flips the ranking — not the
norm choice.** Side-by-side under max-norm only:

| variant | Corey | VGM (narrow) | VGM (wide) | winner |
| ------- | ----- | ------------ | ---------- | ------ |
| gas weight = 1 (current code, previous probe) | 0.803852 | 1.425581 | **0.584312** | VGM (wide) |
| gas weight = 10 (manuscript eq. 60)            | **0.882500** | 1.501529 | 0.894839 | Corey |

The wide-bounds VGM's gas residuals are ~0.034 dimensionless versus
Corey's ~0.009; multiplying that by 10× pushes 0.25 of "extra"
penalty onto the VGM fit and lifts its score above Corey's. Under
weight = 1 that penalty is divided by 10 and the water-term
advantage (Corey 0.795 → VGM-wide 0.550) wins.

The wide-bounds VGM was *fit* under weight = 1 (matching the previous
probe code path so the JSON's `objective` field is directly
comparable). A re-fit of the same gas-mobility model under weight = 10
would shift the optimum trade gas residual against water residual
differently — likely landing somewhere between the two columns above.
That re-fit is *not* run here because the task spec gates step 3 on a
ranking flip across norms (which did not occur), but the author should
recognize this as the dominant open lever for the manuscript decision.

Sources:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-three-norms.json`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/compare-three-norms.csv`

## 4. Updated Figure 10 overlay

Three-trace overlay: experimental data (open circles), Corey (blue
diamonds), narrow-bounds VGM (red diamonds), wide-bounds VGM
(green squares). Same axes as the published Figure 10.

![Figure 10 overlay (Corey vs narrow VGM vs wide VGM)](../artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-corey-vs-vgm-widebounds.png)

File: `artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-corey-vs-vgm-widebounds.png`

Visual summary:

- **Top panel (gas).** The wide-bounds VGM trace sits visibly *above*
  every experimental point and above the Corey trace by ~1–4× across
  the entire pressure range. This is the gas-residual hit visible in
  §2.1: the wide-bounds VGM trades gas accuracy for liquid accuracy.
- **Bottom panel (liquid).** The wide-bounds VGM tracks the
  experimental liquid points more closely than either Corey or the
  narrow-bounds VGM. It passes nearly through the highest-Pw cluster
  (exp 1 ≈ 0.074 mol/min), the mid-pressure cluster (exp 2 ≈ 0.040),
  and the low-pressure cluster (exp 3 ≈ 0.017) by margins smaller
  than the visible scatter inside each experimental cluster.

The qualitative reading is *exactly opposite* between panels: Corey
wins in the gas panel, wide-bounds VGM wins in the liquid panel.
Whether either fit is "better overall" depends on how you weight
gas-vs-liquid agreement — which is exactly the gas-weight question
in §3.

Smooth-sweep CSV feeding the new green trace:
`artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-vgm-widebounds-smooth.csv`

## 5. σ_min* summary

Sigma-min sampling at every Newton solve (interval = 1) over the
full wide-bounds Nelder-Mead trajectory:

| quantity | Corey | VGM (narrow) | VGM (wide) |
| -------- | ----- | ------------ | ---------- |
| objective evaluations | 58 | 47 | 92 |
| Newton solves sampled (`N`) | 174 | 141 | 276 |
| `σ_min^*` worst-case (sampled) | 6.195e-10 | 3.916e-10 | 6.215e-10 |
| `σ_min^*` below soft-warn (1e-13) | 0 | 0 | 0 |
| `σ_min^*` below hard-fail (10·eps ≈ 2.22e-15) | 0 | 0 | 0 |

The wide-bounds run sampled 276 Newton solves and held a
worst-case `σ_min^*` of 6.21e-10 — same order of magnitude as the
narrow-bounds VGM run (3.92e-10) and Corey baseline (6.20e-10).
No conditioning regression. No soft-warn or hard-fail triggers.

Source: `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/sigma-min-paramid-vgm-widebounds.csv`

## 6. Interpretation

**(a) Did widening the bounds substantially change the VGM
objective value, and is the wide-bounds optimum still interior?**
Yes and yes. The objective dropped from 1.4256 (narrow bounds, K\*
on lower bound) to 0.5843 (wide bounds, both axes interior) — a
59 % reduction under the gas-weight-1 max-norm. The wide-bounds
optimum is comfortably interior on both axes (K\* = 0.4377 with
margin 0.0377 to the lower K-bound; Π\* = 1.2953 with margin
0.2047 to the upper Π-bound, both well above Nelder-Mead's xatol
of 1e-4). The narrow-bounds VGM number reported in the previous
probe was *not* the model's objective floor; it was the box's
floor.

**(b) Does the Corey-vs-VGM ranking depend on the objective norm?**
**No, not under a fixed gas weighting.** With gas weight = 10
(manuscript eq. 60) Corey wins all three norms by 1–2 % margins
(max 0.8825 vs 0.8948, sum 2.5167 vs 2.5583, RMS 0.8514 vs 0.8573).
With gas weight = 1 (the existing fit code) wide-bounds VGM wins
all three norms by 27 – 28 % margins (max 0.584 vs 0.804,
sum 1.740 vs 2.397, RMS 0.581 vs 0.800; computed from the same
per-experiment residuals as §3 with the gas term un-weighted).
The genuine ranking lever is the **gas-vs-liquid weighting**, not
the residual aggregation norm — all three norms agree within each
weighting.

**(c) Combining the convergence-rate improvement (from the previous
comparison study showing VGM gives much cleaner rates) with the
experimental-fit results from this probe, is there a defensible case
for switching the manuscript to VGM?**

The data supports a *qualified* switch, with the gas-weight
discrepancy as the deciding lever:

- **Convergence-rate evidence (from prior `compare_corey_vs_vgm`
  work):** VGM gives substantially cleaner observed convergence
  rates than Corey. That is unambiguous and is the chief
  *theoretical* argument for VGM.
- **Wide-bounds experimental fit, weight = 1 (current code):**
  VGM is **better** than Corey under all three norms by ~27 % under
  max-norm. A clean win.
- **Wide-bounds experimental fit, weight = 10 (manuscript eq. 60):**
  VGM is **slightly worse** than Corey under all three norms (by
  1–2 %). Effectively a tie, with Corey nominally ahead.
- **Per-experiment qualitative residual:** wide-bounds VGM has a
  uniform-offset residual structure on the *liquid* outflow (matching
  Corey's) but an over-prediction of *gas* outflow by 70 %–80 % across
  the pressure range (visible in Figure 10 top panel). That gas-side
  over-prediction is the entire reason the gas weighting matters.

The defensible reading: **once the bounds are wide enough for a free
optimum, the experimental-fit cost of switching to VGM is small (1–2 %
worse under the manuscript weighting) and the experimental-fit
benefit is large (27 % better under the code's weighting)**. Combined
with the cleaner convergence rates, the case for VGM is reasonable
but rests on whether the manuscript's 10× gas weighting is a load-
bearing modeling choice or a historical artifact. If the gas weight
is reduced — for any of: (i) the gas measurement having larger
relative uncertainty than the liquid measurement, (ii) the modeling
goal being liquid-side prediction (water flux through a membrane),
(iii) a literature norm with weight = 1 — VGM wins decisively. If the
weight = 10 stands as a deliberate modeling choice, the wide-bounds
VGM is at parity with Corey, and the convergence-rate argument
becomes the deciding consideration.

This probe did not re-optimize VGM under weight = 10; the task spec
gated that on a ranking flip across norms (which did not occur).
The author should consider whether a weight = 10 re-fit is
warranted before any manuscript revision.

## 7. Reproducibility

```bash
. /dolfinx-env/bin/activate

# 1. Wide-bounds VGM Nelder-Mead sweep with interior optimum.
#    NOTE: the canonical run is the third one below; the first two are the
#    bounded attempts preserved for traceability of §1's bound-search journey.
#
#    Step 1a — initial wide-bounds run (per task spec). Π* hit upper bound 0.9.
python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
    --gas-mobility vgm --sigma-min-sample-interval 1 \
    --k-bounds 0.4 0.8 --pi-bounds 0.7 0.9 \
    --output-suffix=-widebounds-pi09
#
#    Step 1b — first widening (escape clause). Π* hit upper bound 1.1.
python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
    --gas-mobility vgm --sigma-min-sample-interval 1 \
    --k-bounds 0.4 0.8 --pi-bounds 0.7 1.1 \
    --output-suffix=-widebounds-pi11
#
#    Step 1c — second widening (warm-started, user-directed). Interior optimum.
python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
    --gas-mobility vgm --sigma-min-sample-interval 1 \
    --k-bounds 0.4 0.8 --pi-bounds 0.7 1.5 \
    --initial-guess 0.5047929013430996 1.099635870380031 \
    --output-suffix=-widebounds

# 2. Three-norm evaluation at all three optima (gas weight = 10, manuscript eq. 60).
python research/experiments/compare_to_flow_cell/evaluate_three_norms.py \
    --fit corey corey artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d.json \
    --fit vgm-narrow vgm artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm.json \
    --fit vgm-wide vgm artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-widebounds.json

# 3. Per-experiment dimensional outflows at the wide-bounds optimum.
python research/experiments/compare_to_flow_cell/widebounds_per_experiment.py

# 4. Three-trace Figure 10 overlay (Corey, narrow VGM, wide VGM).
python research/experiments/compare_to_flow_cell/build_widebounds_figure.py
```

Test gate (run after the implementation pass to confirm no Corey-path
regressions):

```bash
pytest tests/unit/test_flow_cell_pressure_saturation.py \
       tests/unit/test_flow_cell_1d_convergence_script.py
```
