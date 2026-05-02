# Corrected relative-w10 bounded refit

## Headline

The Corey corrected-objective fit is `K*=0.822943065929`, `Pi*=0.713924842207`, with gas term `0.066931908713`, water term `0.067472728068`, and relative-w10 objective `0.736791815197`. The bounded VGM corrected-objective fit is `K*=0.730108902816`, `Pi*=0.712759944466`, with gas term `0.066882009400`, water term `0.059719480744`, and relative-w10 objective `0.728539574741`. VGM is slightly better than Corey under the corrected fit objective and is also comparable: the VGM/Corey objective ratio is `0.988799766384`. The VGM fit is interior and not boundary-suspicious; the Corey fit is interior but close to the Corey `Pi*` lower bound used here. A manuscript decision is not edited in this task, but the corrected-objective fit story is ready for author review before manuscript edits.

## 1. Setup and reproducibility

Environment activation:

```bash
. /dolfinx-env/bin/activate
```

Pre-checks run before fitting:

```bash
python -m py_compile \
  research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
  research/experiments/compare_to_flow_cell/evaluate_three_norms.py \
  research/experiments/compare_to_flow_cell/relative_objective_surface.py

python -m pytest -q \
  tests/unit/test_fit_legacy_1d_relative_objective.py \
  tests/unit/test_fit_legacy_1d_objective_weighting.py
```

Result: `py_compile` passed with no output; `pytest` reported `12 passed`.

Final artifact-producing refit command:

```bash
python -u research/experiments/compare_to_flow_cell/run_relative_bounded_refit.py \
  --output-suffix rel-w10-bounded-refit \
  --optimizer-method ReducedScalar \
  --maxfev-per-start 80 \
  --corey-k-bounds 0.4 0.9 \
  --corey-pi-bounds 0.7 1.5 \
  --corey-start 0.7629716515 0.7659014718 \
  --corey-start 0.70 0.70 \
  --corey-start 0.80 0.70 \
  --corey-start 0.70 0.85 \
  --corey-start 0.90 0.80 \
  --vgm-k-bounds 0.60 1.05 \
  --vgm-pi-bounds 0.55 0.85 \
  --vgm-start 0.80 0.70 \
  --vgm-start 0.95 0.70 \
  --vgm-start 0.80 0.60 \
  --vgm-start 0.80 0.80 \
  --vgm-start 0.65 0.70 \
  --vgm-start 0.90 0.68 \
  --vgm-start 0.75 0.72 \
  --vgm-start 0.85 0.68
```

Norm cross-tabulation command:

```bash
python -u research/experiments/compare_to_flow_cell/evaluate_three_norms.py \
  --fit corey-rel-w10-bounded-refit corey artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-rel-w10-bounded-refit.json \
  --fit vgm-rel-w10-bounded-refit vgm artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-rel-w10-bounded-refit.json \
  --out-json artifacts/simulations/flow-cell-1d/compare_to_flow_cell/evaluate-three-norms-rel-w10-bounded-refit.json \
  --out-csv artifacts/simulations/flow-cell-1d/compare_to_flow_cell/evaluate-three-norms-rel-w10-bounded-refit.csv
```

Code changes:

- Added `research/experiments/compare_to_flow_cell/run_relative_bounded_refit.py`.
- The legacy single-start `fit_legacy_1d_results.py` defaults were not changed.
- The wrapper uses `ReducedScalar`: for fixed `K*`, `Pi*` only rescales dimensional outlet flow and does not enter the dimensionless FlowCell solve, so the wrapper caches the three FlowCell solves for each `K*`, runs a bounded inner `Pi*` search, and runs a bounded scalar `K*` search.
- Direct two-dimensional Nelder-Mead and Powell attempts were interrupted before artifact writes because they spent too many solves crawling along/reoptimizing the `Pi*` direction. The final artifacts were produced only by the reduced bounded run.

Corey bounds note: the previous Corey wide-fit lower/pi bounds were retained, and the Corey `K*` upper bound was set to `0.9` so the requested `(0.90, 0.80)` start is actually in bounds.

New artifacts:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-results-rel-w10-bounded-refit.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-starts-rel-w10-bounded-refit.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-residuals-rel-w10-bounded-refit.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-results-rel-w10-bounded-refit.json`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-rel-w10-bounded-refit.json`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d-vgm-rel-w10-bounded-refit.json`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/evaluate-three-norms-rel-w10-bounded-refit.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/evaluate-three-norms-rel-w10-bounded-refit.json`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-corey-rel-w10-bounded-refit-smooth.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-vgm-rel-w10-bounded-refit-smooth.csv`
- `artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-relative-w10-bounded-refit.png`

No manuscript edits, convergence figure regeneration, or sigma-min certification were run. No new surface was run; the prior extended surface raw data remains the surface diagnostic input.

## 2. Objective definition

The corrected relative objective is:

```text
objective = water_term + 10 * gas_term
```

where `gas_term` and `water_term` are maximum dimensional relative residuals over the three averaged experiments:

```text
gas_term   = max_i abs(Q_g_exp(i) - Q_g_model_dim(i)) / abs(Q_g_exp(i))
water_term = max_i abs(Q_L_exp(i) - Q_L_model_dim(i)) / abs(Q_L_exp(i))
```

Denominator guard result:

| denominator | minimum fitted-experiment value | status |
| --- | ---: | --- |
| `abs(Q_g_exp)` | `1.2181479693494136e-04` | nonzero |
| `abs(Q_L_exp)` | `1.683591529387334e-02` | nonzero |

## 3. Corey relative-w10 refit

All requested Corey starts were included. Because the final method is the reduced bounded scalar refit, the start points are diagnostic seeds and all map to the same start-independent bounded optimum.

| start `K*` | start `Pi*` | final `K*` | final `Pi*` | gas term | water term | objective | status | evals |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0.7629716515 | 0.7659014718 | 0.822943065929 | 0.713924842207 | 0.066931908713 | 0.067472728068 | 0.736791815197 | success, Solution found | 14 |
| 0.70 | 0.70 | 0.822943065929 | 0.713924842207 | 0.066931908713 | 0.067472728068 | 0.736791815197 | success, Solution found | 14 |
| 0.80 | 0.70 | 0.822943065929 | 0.713924842207 | 0.066931908713 | 0.067472728068 | 0.736791815197 | success, Solution found | 14 |
| 0.70 | 0.85 | 0.822943065929 | 0.713924842207 | 0.066931908713 | 0.067472728068 | 0.736791815197 | success, Solution found | 14 |
| 0.90 | 0.80 | 0.822943065929 | 0.713924842207 | 0.066931908713 | 0.067472728068 | 0.736791815197 | success, Solution found | 14 |

Selected Corey corrected-objective result:

| `K*` | `Pi*` | gas term | water term | relative-w10 objective | bound status |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.822943065929 | 0.713924842207 | 0.066931908713 | 0.067472728068 | 0.736791815197 | interior |

The old Corey-w10 point evaluated under the relative objective was:

```text
old Corey-w10 relative objective = 1.546058948485111
```

The corrected-objective Corey refit improves that value by `0.809267133288`, reducing the objective ratio to `0.476561269491` of the old evaluated-relative value.

Boundary note: the Corey point is not on a bound, but `Pi*` is `0.013924842207` above the Corey lower bound `0.7`. This is surfaced as a near-bound result, not hidden. The VGM-specific stop gate below is separate.

## 4. VGM bounded relative-w10 refit

All requested VGM starts were included. The final method is start-independent after reducing the exact objective, and the requested seed objectives are recorded in `fit-starts-rel-w10-bounded-refit.csv`.

| start `K*` | start `Pi*` | final `K*` | final `Pi*` | gas term | water term | objective | status | evals | bound status |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0.80 | 0.70 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |
| 0.95 | 0.70 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |
| 0.80 | 0.60 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |
| 0.80 | 0.80 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |
| 0.65 | 0.70 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |
| 0.90 | 0.68 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |
| 0.75 | 0.72 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |
| 0.85 | 0.68 | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | success, Solution found | 14 | interior |

Selected VGM corrected-objective result:

| `K*` | `Pi*` | gas term | water term | relative-w10 objective | bound status |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | interior |

VGM surface anchor:

```text
K* = 0.8
Pi* = 0.7
gas term = 0.083403934559
water term = 0.155660071583
objective = 0.989699417173
```

The optimizer improved on the sampled-grid anchor by `0.261159842432`, with a fitted/anchor objective ratio of `0.736122061001`.

VGM distance to bounds:

| bound | distance |
| --- | ---: |
| `K*` lower `0.60` | 0.130108902816 |
| `K*` upper `1.05` | 0.319891097184 |
| `Pi*` lower `0.55` | 0.162759944466 |
| `Pi*` upper `0.85` | 0.137240055534 |

The VGM result is not boundary-suspicious under the `0.02` rule.

## 5. Direct Corey vs VGM corrected-objective comparison

| model | `K*` | `Pi*` | gas term | water term | relative-w10 objective | max gas miss % | max water miss % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corey | 0.822943065929 | 0.713924842207 | 0.066931908713 | 0.067472728068 | 0.736791815197 | 6.693190871 | 6.747272807 |
| VGM | 0.730108902816 | 0.712759944466 | 0.066882009400 | 0.059719480744 | 0.728539574741 | 6.688200940 | 5.971948074 |

Ratios/differences:

| comparison | value |
| --- | ---: |
| VGM objective / Corey objective | 0.988799766384 |
| VGM objective - Corey objective | -0.008252240456 |
| VGM gas term / Corey gas term | 0.999254476465 |
| VGM water term / Corey water term | 0.885090650014 |

VGM is slightly better under the corrected fit objective and well within the 10% comparability band. The practical difference is small: VGM has essentially the same maximum gas miss and a modestly smaller maximum water miss.

## 6. Per-experiment dimensional residuals

Signed relative residual is `(Q_model - Q_exp) / Q_exp`; absolute relative residual is `abs(Q_model - Q_exp) / abs(Q_exp)`.

| model | exp | `Pw` avg | `Q_g` exp | `Q_g` model | gas signed rel. | gas abs rel. | `Q_L` exp | `Q_L` model | water signed rel. | water abs rel. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corey | 1 | 63.5 | 1.218147969349e-04 | 1.136615030340e-04 | -0.066931884353 | 0.066931884353 | 7.427809914573e-02 | 7.365321794382e-02 | -0.008412724734 | 0.008412724734 |
| Corey | 2 | 42.0 | 1.318719755958e-04 | 1.406984186282e-04 | 0.066931908713 | 0.066931908713 | 3.964113192553e-02 | 4.231582724025e-02 | 0.067472728068 | 0.067472728068 |
| Corey | 3 | 21.75 | 1.583186907650e-04 | 1.575258026582e-04 | -0.005008177512 | 0.005008177512 | 1.683591529387e-02 | 1.570085388631e-02 | -0.067419049558 | 0.067419049558 |
| VGM | 1 | 63.5 | 1.218147969349e-04 | 1.136675788175e-04 | -0.066882007132 | 0.066882007132 | 7.427809914573e-02 | 6.984224963410e-02 | -0.059719480744 | 0.059719480744 |
| VGM | 2 | 42.0 | 1.318719755958e-04 | 1.406918383071e-04 | 0.066882009400 | 0.066882009400 | 3.964113192553e-02 | 4.200755760618e-02 | 0.059696218693 | 0.059696218693 |
| VGM | 3 | 21.75 | 1.583186907650e-04 | 1.627503296476e-04 | 0.027991886878 | 0.027991886878 | 1.683591529387e-02 | 1.697299142766e-02 | 0.008141887827 | 0.008141887827 |

The old wide-w1 VGM failure mode, large gas over-prediction, is not present here. VGM has one gas under-prediction near `-6.69%`, one over-prediction near `+6.69%`, and one smaller over-prediction near `+2.80%`.

## 7. Legacy/norm cross-tabulation

Source: `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/evaluate-three-norms-rel-w10-bounded-refit.csv`

| model/fit | eq60 max | eq60 sum | eq60 RMS | relative objective | gas term | water term |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corey relative-w10 bounded | 1.359205645604 | 2.268998466926 | 0.878313899865 | 0.736791815197 | 0.066931908713 | 0.067472728068 |
| VGM relative-w10 bounded | 2.229189755776 | 3.524752271959 | 1.467217198366 | 0.728539574741 | 0.066882009400 | 0.059719480744 |

Under the corrected relative objective, VGM is slightly lower than Corey. Under the legacy eq. 60 norm summaries, Corey is lower. This is expected because the task is specifically correcting the dimensional relative-error objective, not reasserting the old normalization.

## 8. Candidate Figure 10 overlay

Candidate overlay:
`artifacts/figures/flow-cell-1d/compare_to_flow_cell/figure10-relative-w10-bounded-refit.png`

Smooth-sweep data:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-corey-rel-w10-bounded-refit-smooth.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-vgm-rel-w10-bounded-refit-smooth.csv`

The overlay shows the Corey and VGM gas curves nearly on top of each other across the pressure sweep. VGM does not sit visibly above the experimental gas cluster in the old wide-w1 sense. In the water panel, VGM is slightly lower than Corey over much of the sweep and closer on the maximum relative-water residual.

## 9. Refit gates

| gate | evaluation | result |
| --- | --- | --- |
| A. Corrected-objective Corey baseline | Corey refit completed cleanly with objective `0.736791815197`, improving over the old Corey-w10 evaluated-relative point `1.546058948485111`. It did not hit a bound, but `Pi*` is only `0.013924842207` above the Corey lower bound. | Pass with near-bound note. |
| B. VGM multi-start consistency | The reduced scalar optimizer is start-independent after exact reduction of `Pi*`; all requested VGM starts map to the same final point and objective. Requested VGM start objectives ranged from `0.881870220376` to `2.297765071519`, and the final objective is `0.728539574741`. | Pass. |
| C. VGM boundary status | VGM distances to bounds are `0.130109`, `0.319891`, `0.162760`, and `0.137240`; all exceed `0.02`. | Pass. |
| D. Gas prediction is not hidden | VGM gas term `0.066882009400` is essentially identical to Corey gas term `0.066931908713`; ratio `0.999254476465`. Per-experiment gas residuals do not show large hidden over-prediction. | Pass. |
| E. Manuscript-readiness | Both corrected-objective refits completed, VGM is not boundary-suspicious, and the residual table/overlay do not reveal hidden gas mismatch. No manuscript edits were made. | Pass for author review before manuscript edits. |

## 10. Interpretation and recommended next action

The corrected-objective bounded refit changes the comparison materially relative to the old Corey-w10 evaluated-relative reference. Corey improves from `1.546058948485111` to `0.736791815197`, so the old Corey reference was not a corrected-objective optimum. VGM also improves from the sampled anchor `0.989699417173` to `0.728539574741`, and lands slightly below Corey by `0.008252240456` on the corrected objective.

The result supports a cautious corrected-objective story: VGM is not merely viable, it is slightly better than Corey on the fitted corrected objective and comparable in gas prediction. The evidence is still a diagnostic/refit artifact set, not a manuscript edit. The next task should be author review of these fitted residuals and overlay before any manuscript update.

Gate passed: corrected-objective fit story is ready for author review before manuscript edits.
