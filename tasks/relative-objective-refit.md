# Relative-objective re-fit diagnostic (stopped at surface-map gate)

Follow-up to `tasks/objective-normalization-diagnostic.md` and
`tasks/gas-weight-10-refit.md`. This pass implemented the corrected
relative-error objective and ran the required pre-fit VGM surface map.

**Headline:** the relative objective behaves as expected: VGM's high-`Pi`
wide-bounds eq. 60 optimum is heavily penalized, and the best sampled VGM
relative-w10 grid point reduces the gas relative miss to 8.34%. However,
the best grid point is exactly the requested wide-bounds corner
`(K* = 0.8, Pi* = 0.7)`, with every sampled `K*` column improving as
`Pi*` decreases and the best `Pi* = 0.7` edge improving as `K*`
increases. That trips the stop gate: the current wide bounds are not wide
enough for a responsible Nelder-Mead run. No relative-objective refits,
multi-starts, updated Figure 10 overlay, or sigma-min refit summaries were
run after this gate.

## 1. Objective implementation and denominator guard

Implemented:

- `research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py`
  now accepts `--objective {eq60,relative}`, defaulting to `eq60`.
- The relative formulation uses dimensional simulated flow
  `Q_model_dim = characteristic_flux * solver.U*_out` and residual
  `abs(Q_exp - Q_model_dim) / abs(Q_exp)`.
- `--gas-residual-weight` controls the gas term in both formulations.
- `research/experiments/compare_to_flow_cell/evaluate_three_norms.py`
  now evaluates a fourth `relative` column alongside eq. 60 max/sum/RMS.

Experimental denominator check:

| denominator set | min `Q_g` | min `Q_L` | status |
| --- | ---: | ---: | --- |
| three averaged experiments used by the fit | `1.2181479693494136e-04` | `1.683591529387334e-02` | OK |
| raw CSV rows, including the extra unused `Pw=6` row | `1.1536503349747571e-04` | `1.4967913497662395e-03` | OK |

No zero or near-zero relative denominator was found.

## 2. Unit gate

Added `tests/unit/test_fit_legacy_1d_relative_objective.py`.

Checks:

- `objective="eq60"` reproduces the existing Corey-w1 and VGM-wide-w1
  w1 objective values byte-identically via `float.hex()`.
- The Corey-w10 dimensional table from `tasks/gas-weight-10-refit.md` §2
  gives relative gas residuals
  `[0.000760674094236, 0.144306459459825, 0.061531702360061]`,
  relative water residuals
  `[0.023342980955874, 0.043730982941715, 0.102994353886865]`, and
  relative-w10 objective
  `0.102994353886865 + 10 * 0.144306459459825 = 1.546058948485111`.

Verification:

```bash
python -m py_compile \
  research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
  research/experiments/compare_to_flow_cell/evaluate_three_norms.py \
  research/experiments/compare_to_flow_cell/relative_objective_surface.py

python -m pytest -q \
  tests/unit/test_fit_legacy_1d_relative_objective.py \
  tests/unit/test_fit_legacy_1d_objective_weighting.py
# 12 passed
```

## 3. Existing optima under relative-w10

Source:
`artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-points-rel-w10-surface.csv`

| fit | `K*` | `Pi*` | gas term | water term | relative-w10 objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| Corey-w10 | `0.7629716515` | `0.7659014718` | `0.1443064595` | `0.1029943539` | `1.5460589485` |
| VGM narrow-w1 | `0.7000000000` | `0.7607525571` | `0.1386112733` | `0.0774342946` | `1.4635470274` |
| VGM wide-w1 | `0.4377497483` | `1.2953173302` | `0.9362791395` | `0.1204448342` | `9.4832362292` |

The old VGM wide-bounds eq. 60 optimum is exactly the problematic high-`Pi`
state: gas over-prediction is the dominant relative error. The narrow VGM
w1 point is already slightly better than Corey-w10 under the corrected
relative objective.

Per-experiment relative residuals at the existing optima:

| fit | exp | gas relative miss | water relative miss |
| --- | ---: | ---: | ---: |
| Corey-w10 | 1 | `0.0007606741` | `0.0233429810` |
| Corey-w10 | 2 | `0.1443064595` | `0.0437309829` |
| Corey-w10 | 3 | `0.0615317024` | `0.1029943539` |
| VGM narrow-w1 | 1 | `0.0041451458` | `0.0413269298` |
| VGM narrow-w1 | 2 | `0.1386112733` | `0.0774342946` |
| VGM narrow-w1 | 3 | `0.0948052898` | `0.0165761789` |
| VGM wide-w1 | 1 | `0.6935638050` | `0.0272979487` |
| VGM wide-w1 | 2 | `0.9362791395` | `0.0511539199` |
| VGM wide-w1 | 3 | `0.8037799450` | `0.1204448342` |

Full dimensional and per-experiment surface details are in
`artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-experiments-rel-w10-surface.csv`.

## 4. VGM 5x5 surface map

Grid:

- `K* in {0.2, 0.35, 0.5, 0.65, 0.8}`
- `Pi* in {0.7, 0.9, 1.1, 1.3, 1.5}`

Point-level terms:

| `K*` | `Pi*` | gas term | water term | objective |
| ---: | ---: | ---: | ---: | ---: |
| 0.20 | 0.70 | 0.145224 | 0.885037 | 2.337280 |
| 0.20 | 0.90 | 0.331629 | 0.852190 | 4.168480 |
| 0.20 | 1.10 | 0.627546 | 0.819344 | 7.094809 |
| 0.20 | 1.30 | 0.923464 | 0.786497 | 10.021137 |
| 0.20 | 1.50 | 1.219382 | 0.753651 | 12.947466 |
| 0.35 | 0.70 | 0.085440 | 0.668333 | 1.522731 |
| 0.35 | 0.90 | 0.344284 | 0.573571 | 4.016408 |
| 0.35 | 1.10 | 0.643013 | 0.478809 | 6.908944 |
| 0.35 | 1.30 | 0.941743 | 0.384047 | 9.801479 |
| 0.35 | 1.50 | 1.240473 | 0.289285 | 12.694014 |
| 0.50 | 0.70 | 0.084437 | 0.418814 | 1.263185 |
| 0.50 | 0.90 | 0.345873 | 0.252761 | 3.711487 |
| 0.50 | 1.10 | 0.644955 | 0.086708 | 6.536262 |
| 0.50 | 1.30 | 0.944038 | 0.239232 | 9.679613 |
| 0.50 | 1.50 | 1.243121 | 0.429883 | 12.861092 |
| 0.65 | 0.70 | 0.083829 | 0.186362 | 1.024648 |
| 0.65 | 0.90 | 0.346789 | 0.169672 | 3.637564 |
| 0.65 | 1.10 | 0.646076 | 0.429599 | 6.890356 |
| 0.65 | 1.30 | 0.945362 | 0.689526 | 10.143148 |
| 0.65 | 1.50 | 1.244649 | 0.949453 | 13.395940 |
| 0.80 | 0.70 | 0.083404 | 0.155660 | 0.989699 |
| 0.80 | 0.90 | 0.347414 | 0.485849 | 3.959986 |
| 0.80 | 1.10 | 0.646839 | 0.816037 | 7.284427 |
| 0.80 | 1.30 | 0.946264 | 1.146226 | 10.608868 |
| 0.80 | 1.50 | 1.245690 | 1.476414 | 13.933310 |

Best sampled grid point:

| point | gas term | water term | objective |
| --- | ---: | ---: | ---: |
| VGM `(K*=0.8, Pi*=0.7)` | `0.0834039346` | `0.1556600715` | `0.9896994172` |

Per-experiment dimensional rates at the best grid point:

| exp | `Q_g` exp | `Q_g` model | gas relative miss | `Q_L` exp | `Q_L` model | water relative miss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.218147969e-04` | `1.116549637e-04` | `0.0834039346` | `0.0742780991` | `0.0757393799` | `0.0196731035` |
| 2 | `1.318719756e-04` | `1.382003063e-04` | `0.0479884366` | `0.0396411319` | `0.0458116734` | `0.1556600715` |
| 3 | `1.583186908e-04` | `1.605476559e-04` | `0.0140789786` | `0.0168359153` | `0.0188244717` | `0.1181139499` |

Heatmap:

![VGM relative-w10 surface](../artifacts/figures/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-surface.png)

File:
`artifacts/figures/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-surface.png`

## 5. Stop-gate evaluation

| gate | result | action |
| --- | --- | --- |
| VGM grid minimum exceeds Corey-w10 relative-w10 by more than 2x | No. VGM grid min `0.989699`; Corey-w10 `1.546059`; ratio `0.640`. | VGM has a viable sampled basin. |
| Grid is monotonic toward a corner | **Yes.** The minimum is the high-`K*`, low-`Pi*` corner `(0.8, 0.7)`. For every sampled `K*`, objective increases monotonically as `Pi*` increases; along `Pi*=0.7`, objective decreases monotonically as `K*` increases. | **Stop before Nelder-Mead.** Widen bounds before fitting. |
| Water term dominates gas term by more than 10x at every grid point | No. `water/gas` ranges from `0.134` to `7.822`; the gas term remains load-bearing under `w=10`. | Gas weighting is still meaningful. |

Because the second gate tripped, I did not launch the Corey/VGM relative
refits or the requested VGM multi-starts.

## 6. Interpretation

1. **Did VGM shift relative to its eq. 60 optimum?** The surface map says
   yes, strongly: the corrected relative objective moves away from the
   VGM wide-w1 point `(K*=0.4377, Pi*=1.2953)` toward **larger `K*` and
   smaller `Pi*`**. The best sampled point is `(0.8, 0.7)`, but it is a
   boundary point, not a fitted optimum.
2. **Did multi-start runs converge to the same basin?** Not run. The
   monotone-to-corner surface gate stopped the workflow before any
   Nelder-Mead.
3. **Headline relative misses.** Existing Corey-w10 has gas/water terms
   `0.1443/0.1030`; VGM narrow-w1 has `0.1386/0.0774`; VGM wide-w1 has
   `0.9363/0.1204`; the best sampled VGM grid point has `0.0834/0.1557`.
4. **Does VGM still over-predict gas substantially?** At the old VGM
   wide-w1 optimum, yes: gas relative misses are 69-94%. At the best
   sampled relative grid point, no: gas misses are `8.34%`, `4.80%`, and
   `1.41%`, with one under-prediction and two mild over-predictions. The
   corrected objective is pulling VGM toward a gas-fitting region.
5. **How does VGM-relative-w10 compare to Corey-relative-w10?** There is
   no fitted VGM-relative-w10 optimum yet. On the pre-fit grid, the best
   sampled VGM point beats Corey-w10 on the new objective
   (`0.9897` vs `1.5461`). Eq. 60 evaluation at new optima is unavailable
   because the stop gate prevented fitting.

## 7. Recommended next diagnostic

Before fitting, widen the VGM surface in the direction indicated by the
corner gate: lower `Pi*` below `0.7` and raise `K*` above `0.8`. A focused
next grid should include the current best point and extend at least one
step beyond it in both active directions. Only launch Nelder-Mead after the
new surface has an interior basin or a non-monotone boundary profile.

## 8. Reproducibility

```bash
. /dolfinx-env/bin/activate

python -m pytest -q \
  tests/unit/test_fit_legacy_1d_relative_objective.py \
  tests/unit/test_fit_legacy_1d_objective_weighting.py

python research/experiments/compare_to_flow_cell/relative_objective_surface.py
```

Generated artifacts:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-points-rel-w10-surface.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-experiments-rel-w10-surface.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-surface.json`
- `artifacts/figures/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-surface.png`
