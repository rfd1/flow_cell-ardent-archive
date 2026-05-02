# Extended VGM relative-w10 surface diagnostic

## Headline

The extended VGM grid has sampled minimum `K*=0.8, Pi*=0.7`, with gas term `0.083403934559`, water term `0.155660071583`, and relative-w10 objective `0.989699417173`. This sampled point beats the Corey-w10 relative objective on the grid comparison (`0.989699417173 < 1.546058948485111`), but no corrected-objective VGM refit has been run. The old corner no longer behaves like a monotone push toward still-lower `Pi*` or still-higher `K*`: the `Pi*` slices turn upward below and above `0.7`, and the active `Pi*=0.7` row worsens as `K*` increases beyond `0.8`. Gate result: VGM remains viable and the surface passes for a future bounded VGM relative-w10 refit.

## 1. Setup and reproducibility

Commands run:

```bash
. /dolfinx-env/bin/activate

python -m py_compile \
  research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
  research/experiments/compare_to_flow_cell/evaluate_three_norms.py \
  research/experiments/compare_to_flow_cell/relative_objective_surface.py

python -m pytest -q \
  tests/unit/test_fit_legacy_1d_relative_objective.py \
  tests/unit/test_fit_legacy_1d_objective_weighting.py

python -u research/experiments/compare_to_flow_cell/relative_objective_surface.py \
  --output-suffix=-rel-w10-vgm-extended-corner \
  --k-grid 0.8 0.95 1.1 1.25 1.4 \
  --pi-grid 0.3 0.45 0.6 0.7 0.8
```

Results:

- `py_compile`: passed with no output.
- `pytest`: `12 passed in 2.87s`.
- No manuscript edits were made.
- No Corey/VGM Nelder-Mead refits, Figure 10 regeneration, sigma-min summaries, or manuscript edits were run.

Code change:

- `research/experiments/compare_to_flow_cell/relative_objective_surface.py` now also writes a grid-only surface CSV named `relative-objective-surface{suffix}.csv`. Existing point, experiment, JSON, and heatmap outputs are preserved.

New artifacts:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-vgm-extended-corner.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-points-rel-w10-vgm-extended-corner.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-experiments-rel-w10-vgm-extended-corner.csv`
- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-vgm-extended-corner.json`
- `artifacts/figures/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-vgm-extended-corner.png`

## 2. Anchor regression check

The anchor `(K*=0.8, Pi*=0.7)` reproduces the previous diagnostic value to normal floating-point tolerance.

| quantity | previous diagnostic | extended run | difference |
| --- | ---: | ---: | ---: |
| gas term | `0.0834039346` | `0.083403934559` | `-4.1e-11` |
| water term | `0.1556600715` | `0.155660071583` | `+8.3e-11` |
| objective | `0.9896994172` | `0.989699417173` | `-2.7e-11` |

## 3. Extended 5x5 surface

Surface raw data:
`artifacts/simulations/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-vgm-extended-corner.csv`

Heatmap:

![VGM relative-w10 extended surface](../artifacts/figures/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-vgm-extended-corner.png)

Heatmap path:
`artifacts/figures/flow-cell-1d/compare_to_flow_cell/relative-objective-surface-rel-w10-vgm-extended-corner.png`

| `K*` | `Pi*` | gas term | water term | relative-w10 objective |
| ---: | ---: | ---: | ---: | ---: |
| 0.80 | 0.30 | 0.607173114811 | 0.562997241362 | 6.634728389471 |
| 0.80 | 0.45 | 0.410759672216 | 0.344495862042 | 4.452092584207 |
| 0.80 | 0.60 | 0.214346229622 | 0.125994482723 | 2.269456778943 |
| 0.80 | 0.70 | 0.083403934559 | 0.155660071583 | 0.989699417173 |
| 0.80 | 0.80 | 0.197701070400 | 0.320754367523 | 2.297765071519 |
| 0.95 | 0.30 | 0.607032145408 | 0.473986556152 | 6.544308010228 |
| 0.95 | 0.45 | 0.410548218111 | 0.210979834228 | 4.316462015342 |
| 0.95 | 0.60 | 0.214064290815 | 0.203477619905 | 2.344120528058 |
| 0.95 | 0.70 | 0.083075005951 | 0.404057223223 | 1.234807282734 |
| 0.95 | 0.80 | 0.198107668827 | 0.604636826540 | 2.585713514811 |
| 1.10 | 0.30 | 0.606919888418 | 0.384393730905 | 6.453592615084 |
| 1.10 | 0.45 | 0.410379832627 | 0.080540542244 | 4.184338868512 |
| 1.10 | 0.60 | 0.213839776836 | 0.440720722992 | 2.579118491349 |
| 1.10 | 0.70 | 0.082813072975 | 0.680840843491 | 1.508971573241 |
| 1.10 | 0.80 | 0.198420764614 | 0.920960963989 | 2.905168610129 |
| 1.25 | 0.30 | 0.606825345646 | 0.294325270652 | 6.362578727109 |
| 1.25 | 0.45 | 0.410238018468 | 0.265306817008 | 4.367687001693 |
| 1.25 | 0.60 | 0.213650691291 | 0.687075756011 | 2.823582668924 |
| 1.25 | 0.70 | 0.082592473173 | 0.968255048679 | 1.794179780411 |
| 1.25 | 0.80 | 0.198670911632 | 1.249434341348 | 3.236143457664 |
| 1.40 | 0.30 | 0.606744273757 | 0.203866393617 | 6.271309131192 |
| 1.40 | 0.45 | 0.410116410636 | 0.452031029409 | 4.553195135771 |
| 1.40 | 0.60 | 0.213488547515 | 0.936041372545 | 3.070926847694 |
| 1.40 | 0.70 | 0.082403305434 | 1.258714934636 | 2.082747988977 |
| 1.40 | 0.80 | 0.198875626127 | 1.581388496726 | 3.570144757995 |

Objective matrix:

| `Pi* \ K*` | 0.80 | 0.95 | 1.10 | 1.25 | 1.40 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 6.634728 | 6.544308 | 6.453593 | 6.362579 | 6.271309 |
| 0.45 | 4.452093 | 4.316462 | 4.184339 | 4.367687 | 4.553195 |
| 0.60 | 2.269457 | 2.344121 | 2.579118 | 2.823583 | 3.070927 |
| 0.70 | 0.989699 | 1.234807 | 1.508972 | 1.794180 | 2.082748 |
| 0.80 | 2.297765 | 2.585714 | 2.905169 | 3.236143 | 3.570145 |

Gas-term matrix:

| `Pi* \ K*` | 0.80 | 0.95 | 1.10 | 1.25 | 1.40 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.607173 | 0.607032 | 0.606920 | 0.606825 | 0.606744 |
| 0.45 | 0.410760 | 0.410548 | 0.410380 | 0.410238 | 0.410116 |
| 0.60 | 0.214346 | 0.214064 | 0.213840 | 0.213651 | 0.213489 |
| 0.70 | 0.083404 | 0.083075 | 0.082813 | 0.082592 | 0.082403 |
| 0.80 | 0.197701 | 0.198108 | 0.198421 | 0.198671 | 0.198876 |

Water-term matrix:

| `Pi* \ K*` | 0.80 | 0.95 | 1.10 | 1.25 | 1.40 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.562997 | 0.473987 | 0.384394 | 0.294325 | 0.203866 |
| 0.45 | 0.344496 | 0.210980 | 0.080541 | 0.265307 | 0.452031 |
| 0.60 | 0.125994 | 0.203478 | 0.440721 | 0.687076 | 0.936041 |
| 0.70 | 0.155660 | 0.404057 | 0.680841 | 0.968255 | 1.258715 |
| 0.80 | 0.320754 | 0.604637 | 0.920961 | 1.249434 | 1.581388 |

Water/gas ratio matrix:

| `Pi* \ K*` | 0.80 | 0.95 | 1.10 | 1.25 | 1.40 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.927 | 0.781 | 0.633 | 0.485 | 0.336 |
| 0.45 | 0.839 | 0.514 | 0.196 | 0.647 | 1.102 |
| 0.60 | 0.588 | 0.951 | 2.061 | 3.216 | 4.385 |
| 0.70 | 1.866 | 4.864 | 8.221 | 11.723 | 15.275 |
| 0.80 | 1.622 | 3.052 | 4.641 | 6.289 | 7.952 |

The viable region is defined by objective `<= 2 * 1.546058948485111 = 3.092117896970222`. It contains 13 sampled points. Water/gas ratios over all 25 points range from `0.196259` to `15.275054`; over the viable region they range from `0.587808` to `15.275054`.

## 4. Best sampled points

| rank | `K*` | `Pi*` | gas term | water term | objective | water/gas |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.80 | 0.70 | 0.083403934559 | 0.155660071583 | 0.989699417173 | 1.866 |
| 2 | 0.95 | 0.70 | 0.083075005951 | 0.404057223223 | 1.234807282734 | 4.864 |
| 3 | 1.10 | 0.70 | 0.082813072975 | 0.680840843491 | 1.508971573241 | 8.221 |
| 4 | 1.25 | 0.70 | 0.082592473173 | 0.968255048679 | 1.794179780411 | 11.723 |
| 5 | 1.40 | 0.70 | 0.082403305434 | 1.258714934636 | 2.082747988977 | 15.275 |
| 6 | 0.80 | 0.60 | 0.214346229622 | 0.125994482723 | 2.269456778943 | 0.588 |
| 7 | 0.80 | 0.80 | 0.197701070400 | 0.320754367523 | 2.297765071519 | 1.622 |
| 8 | 0.95 | 0.60 | 0.214064290815 | 0.203477619905 | 2.344120528058 | 0.951 |
| 9 | 1.10 | 0.60 | 0.213839776836 | 0.440720722992 | 2.579118491349 | 2.061 |
| 10 | 0.95 | 0.80 | 0.198107668827 | 0.604636826540 | 2.585713514811 | 3.052 |

Direct comparisons:

| reference | objective | comparison to sampled minimum |
| --- | ---: | --- |
| Corey-w10 relative objective | `1.546058948485111` | sampled VGM grid minimum is lower by `0.556359531312` |
| previous VGM best grid point at `(0.8, 0.7)` | `0.9896994172` | reproduced by the sampled minimum |
| old VGM wide-w1 relative objective | `9.4832362292` | sampled VGM grid minimum is much lower; the old wide-w1 point remains heavily penalized |

## 5. Per-experiment residuals

The best sampled point and the anchor are the same point, `(K*=0.8, Pi*=0.7)`. I also include `(0.95, 0.7)` as the next-best high-`K*` neighbor, `(1.1, 0.7)` as the best point that is just below Corey-w10, and `(0.8, 0.6)` as the lower-`Pi*` diagnostic neighbor.

| point | exp | `Pw` avg | `Q_g` exp | `Q_g` model | gas rel. | `Q_L` exp | `Q_L` model | water rel. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(0.8, 0.7)` best/anchor | 1 | 63.5 | 1.218147969349e-04 | 1.116549635831e-04 | 0.083403934559 | 7.427809914573e-02 | 7.573937987724e-02 | 0.019673103490 |
| `(0.8, 0.7)` best/anchor | 2 | 42.0 | 1.318719755958e-04 | 1.382003055359e-04 | 0.047988436600 | 3.964113192553e-02 | 4.581167335869e-02 | 0.155660071583 |
| `(0.8, 0.7)` best/anchor | 3 | 21.75 | 1.583186907650e-04 | 1.605476562174e-04 | 0.014078978557 | 1.683591529387e-02 | 1.882447174760e-02 | 0.118113949792 |
| `(0.95, 0.7)` neighbor | 1 | 63.5 | 1.218147969349e-04 | 1.116950319546e-04 | 0.083075005951 | 7.427809914573e-02 | 9.116631704628e-02 | 0.227364702312 |
| `(0.95, 0.7)` neighbor | 2 | 42.0 | 1.318719755958e-04 | 1.382472221066e-04 | 0.048344210224 | 3.964113192553e-02 | 5.565841761677e-02 | 0.404057223223 |
| `(0.95, 0.7)` neighbor | 3 | 21.75 | 1.583186907650e-04 | 1.617066064751e-04 | 0.021399341378 | 1.683591529387e-02 | 2.352216670494e-02 | 0.397142138955 |
| `(1.1, 0.7)` near-Corey | 1 | 63.5 | 1.218147969349e-04 | 1.117269392669e-04 | 0.082813072975 | 7.427809914573e-02 | 1.066941481446e-01 | 0.436414627888 |
| `(1.1, 0.7)` near-Corey | 2 | 42.0 | 1.318719755958e-04 | 1.382833495966e-04 | 0.048618169037 | 3.964113192553e-02 | 6.557983631830e-02 | 0.654338136497 |
| `(1.1, 0.7)` near-Corey | 3 | 21.75 | 1.583186907650e-04 | 1.625152575412e-04 | 0.026507083630 | 1.683591529387e-02 | 2.829849406349e-02 | 0.680840843491 |
| `(0.8, 0.6)` lower-Pi side | 1 | 63.5 | 1.218147969349e-04 | 9.570425449977e-05 | 0.214346229622 | 7.427809914573e-02 | 6.491946846621e-02 | 0.125994482723 |
| `(0.8, 0.6)` lower-Pi side | 2 | 42.0 | 1.318719755958e-04 | 1.184574047451e-04 | 0.101724197200 | 3.964113192553e-02 | 3.926714859316e-02 | 0.009434224357 |
| `(0.8, 0.6)` lower-Pi side | 3 | 21.75 | 1.583186907650e-04 | 1.376122767577e-04 | 0.130789446952 | 1.683591529387e-02 | 1.613526149795e-02 | 0.041616614464 |

## 6. Stop-gate evaluation

| gate | evaluation | result |
| --- | --- | --- |
| A. Viability against Corey | Threshold is `2 * 1.546058948485111 = 3.092117896970222`; sampled VGM minimum is `0.989699417173`. | Pass. VGM remains viable on the corrected objective. |
| B. Corner/monotonicity | The sampled minimum is on the low-`K*` edge of this extended grid and interior in `Pi*`; it is not a corner. For every sampled `K*`, objective decreases from `Pi*=0.3` to `Pi*=0.7` and then increases at `Pi*=0.8`. Along `Pi*=0.7`, objective increases as `K*` increases above `0.8`. The surface does not continue toward lower `Pi*` or higher `K*`. | Pass as a non-monotone boundary profile, not as an interior grid minimum. |
| C. Gas remains load-bearing | Water/gas ratios span `0.196259` to `15.275054` over all points and `0.587808` to `15.275054` over the viable region. Water exceeds gas by more than 10x at two viable high-`K*`, `Pi*=0.7` points, but this is not true across the viable region. The best three sampled points have ratios `1.866`, `4.864`, and `8.221`. | Pass. Gas weighting remains meaningful. |
| D. Refit readiness | The extended grid turned the prior monotone corner into a non-monotone boundary basin candidate. The prior lower-`K*` grid point `(0.65, 0.7)` had objective `1.024648`, while the new high-side neighbor `(0.95, 0.7)` has `1.234807`; together they bracket the sampled minimum near `K*=0.8`. | Pass for a future bounded VGM relative-w10 refit. Do not treat this as a fitted optimum. |

Monotonicity details:

| slice | objective sequence | interpretation |
| --- | --- | --- |
| `K*=0.80`, increasing `Pi*` | `6.634728, 4.452093, 2.269457, 0.989699, 2.297765` | non-monotone, sampled low at `Pi*=0.7` |
| `K*=0.95`, increasing `Pi*` | `6.544308, 4.316462, 2.344121, 1.234807, 2.585714` | non-monotone, sampled low at `Pi*=0.7` |
| `K*=1.10`, increasing `Pi*` | `6.453593, 4.184339, 2.579118, 1.508972, 2.905169` | non-monotone, sampled low at `Pi*=0.7` |
| `K*=1.25`, increasing `Pi*` | `6.362579, 4.367687, 2.823583, 1.794180, 3.236143` | non-monotone, sampled low at `Pi*=0.7` |
| `K*=1.40`, increasing `Pi*` | `6.271309, 4.553195, 3.070927, 2.082748, 3.570145` | non-monotone, sampled low at `Pi*=0.7` |
| `Pi*=0.30`, increasing `K*` | `6.634728, 6.544308, 6.453593, 6.362579, 6.271309` | monotone toward higher `K*`, but not viable |
| `Pi*=0.45`, increasing `K*` | `4.452093, 4.316462, 4.184339, 4.367687, 4.553195` | non-monotone, sampled low at `K*=1.1`, not viable |
| `Pi*=0.60`, increasing `K*` | `2.269457, 2.344121, 2.579118, 2.823583, 3.070927` | worsens toward higher `K*` |
| `Pi*=0.70`, increasing `K*` | `0.989699, 1.234807, 1.508972, 1.794180, 2.082748` | worsens toward higher `K*` |
| `Pi*=0.80`, increasing `K*` | `2.297765, 2.585714, 2.905169, 3.236143, 3.570145` | worsens toward higher `K*` |

## 7. Interpretation

The extended surface answers the key question: the corrected VGM relative-w10 surface does not continue to run toward still-lower `Pi*` and still-higher `K*`. Lowering `Pi*` from `0.7` to `0.6`, `0.45`, or `0.3` sharply worsens the gas term. Raising `K*` above `0.8` at `Pi*=0.7` slightly improves the gas term but increases the water term enough to worsen the weighted objective.

This is still a sampled-grid result, not a fitted VGM optimum. The sampled minimum beats Corey-w10 on the corrected grid comparison, but that does not establish that a corrected-objective VGM refit beats Corey after fitting. The useful conclusion is narrower: the extended diagnostic shows a plausible local basin near the old anchor and removes the previous monotone-corner objection to a bounded refit.

## 8. Recommended next action

Gate passed: run a bounded VGM relative-w10 refit next.

Recommended bounds:

| parameter | proposed bound | rationale |
| --- | ---: | --- |
| `K*` | `[0.60, 1.05]` | brackets the old lower-side point `(0.65, 0.7)`, the sampled minimum `(0.8, 0.7)`, and the high-side neighbor `(0.95, 0.7)` without reopening the old wide high-`Pi*` basin |
| `Pi*` | `[0.55, 0.85]` | brackets the sampled valley at `Pi*=0.7`; both `Pi*=0.6` and `Pi*=0.8` are worse than the sampled minimum |

Recommended multi-start seeds:

| seed | reason |
| --- | --- |
| `(0.8, 0.7)` | best sampled point and anchor |
| `(0.95, 0.7)` | next-best high-`K*` neighbor |
| `(0.8, 0.6)` | lower-`Pi*` side of the basin |
| `(0.8, 0.8)` | upper-`Pi*` side of the basin |
| `(0.65, 0.7)` | previous-grid lower-`K*` bracket point |
| `(0.9, 0.68)` | interior perturbation near the sampled low band |

Do not edit the manuscript or claim the experimental-fit story is finalized until the bounded corrected-objective refit, comparison plots, and any follow-up verification are actually run.
