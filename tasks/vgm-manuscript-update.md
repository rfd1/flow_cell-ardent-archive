# VGM-only corrected-objective manuscript update

## Headline

The ordinary direct evaluation path reproduced the final corrected-objective VGM fit at `K*=0.730108902816`, `Pi*=0.712759944466` to normal floating-point tolerance. The manuscript has been updated to use VGM gas mobility, the corrected dimensional relative-error objective, VGM-only parameter identification, and VGM-only Figure 10. Clean and latexdiff PDFs build successfully. Final recommendation: Ready for author PDF review.

## 1. Sanity Check

Environment:

```bash
. /dolfinx-env/bin/activate
```

Command:

```bash
python - <<'PY'
import math
from research.experiments.compare_to_flow_cell import relative_objective_surface as ros

K = 0.730108902816
Pi = 0.712759944466
expected = {
    "gas_term": 0.066882009400,
    "water_term": 0.059719480744,
    "objective": 0.728539574741,
}

p_fin, averaged, denom = ros.load_experiment_averages()
summary, rows = ros.solve_point(
    p_fin=p_fin,
    averaged=averaged,
    gas_mobility="vgm",
    k_yy_scale=K,
    pi_scale=Pi,
    k=3,
    varphi=0.1,
    num_refinements=4,
)

print("denominator_report", denom)
print("summary", summary)
for key, target in expected.items():
    actual = float(summary[key])
    diff = actual - target
    print(f"{key}: actual={actual:.15f} expected={target:.15f} diff={diff:.3e}")
    if not math.isclose(actual, target, rel_tol=5e-10, abs_tol=5e-10):
        raise SystemExit(f"{key} sanity check failed")

for row in rows:
    gas_signed = (float(row["Vgas_model"]) - float(row["Vgas_exp"])) / float(row["Vgas_exp"])
    water_signed = (float(row["Vwater_model"]) - float(row["Vwater_exp"])) / float(row["Vwater_exp"])
    print(row["experiment_index"], gas_signed, water_signed)

print("ordinary direct VGM sanity check PASSED")
PY
```

Result:

| quantity | expected | ordinary-path value | difference |
| --- | ---: | ---: | ---: |
| gas term | `0.066882009400` | `0.066882009414360` | `1.436e-11` |
| water term | `0.059719480744` | `0.059719480865962` | `1.220e-10` |
| objective | `0.728539574741` | `0.728539575009564` | `2.686e-10` |

Denominator guard:

- `min_abs_gas_flow = 1.2181479693494136e-04`
- `min_abs_water_flow = 1.683591529387334e-02`

Conclusion: ordinary direct VGM sanity check passed.

## 2. Manuscript Edits

Edited:

- `research/papers/manuscripts/flow-cell-1D.tex`

Changes:

- Replaced the gas mobility model with the van Genuchten-Mualem gas relative mobility and documented the polynomial continuation used near high saturation.
- Replaced the parameter-identification objective with the corrected dimensional relative-error objective using experimental dimensional flow rates in the denominators.
- Removed manuscript-facing Corey comparison language.
- Removed legacy-objective and Nelder-Mead objective narrative from manuscript-facing text.
- Kept ReducedScalar out of the manuscript.
- Updated the parameter-identification section to present the final VGM fit as the experimental fit.
- Updated Section 9 convergence-rate and sigma-min values to match the regenerated VGM artifacts.
- Regenerated Figure 10 as VGM-only using the final corrected-objective VGM fit.
- Checked that no separate conclusion section contained stale Corey or legacy-objective language.

Forbidden manuscript-facing terms checked absent in source and PDF text:

- `Corey`
- `corey`
- `eq60`
- `legacy`
- `Nelder`
- `ReducedScalar`
- `parameter-identification.png`

## 3. Regenerated Artifacts

VGM-only Figure 10 and simulation input:

- `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results-vgm-relative-w10-final.csv`
- `artifacts/figures/flow-cell-1d/parameter-identification-results-vgm-relative-w10-final.png`
- `artifacts/figures/flow-cell-1d/s-out-results-vgm-relative-w10-final.png`

VGM convergence figures:

- `artifacts/figures/flow-cell-1d/convergence-flow-cell-varphi0.10-k=1-all-gas=vgm.png`
- `artifacts/figures/flow-cell-1d/convergence-flow-cell-varphi0.10-k=2-all-rmin=1-rmax=8-gas=vgm.png`
- `artifacts/figures/flow-cell-1d/convergence-flow-cell-varphi0.10-k=3-all-rmin=0-rmax=6-gas=vgm.png`
- `artifacts/figures/flow-cell-1d/convergence-flow-cell-varphi0.10-k=4-all-rmin=0-rmax=5-gas=vgm.png`

VGM bottom-flux figures:

- `artifacts/figures/flow-cell-1d/output-flowcell-phi=0.10-k=1-unstructured-gas=vgm-velocity-bottom.png`
- `artifacts/figures/flow-cell-1d/output-flowcell-phi=0.10-k=2-unstructured-rmin=1-rmax=8-gas=vgm-velocity-bottom.png`
- `artifacts/figures/flow-cell-1d/output-flowcell-phi=0.10-k=3-unstructured-rmin=0-rmax=6-gas=vgm-velocity-bottom.png`
- `artifacts/figures/flow-cell-1d/output-flowcell-phi=0.10-k=4-unstructured-rmin=0-rmax=5-gas=vgm-velocity-bottom.png`

VGM sigma-min summaries:

- `artifacts/simulations/flow-cell-1d/sigma-min-summary-flowcell-phi=0.10-N=8-label=vgm-final-k1.csv`
- `artifacts/simulations/flow-cell-1d/sigma-min-summary-flowcell-phi=0.10-N=8-label=vgm-final-k2.csv`
- `artifacts/simulations/flow-cell-1d/sigma-min-summary-flowcell-phi=0.10-N=8-label=vgm-final-k3.csv`
- `artifacts/simulations/flow-cell-1d/sigma-min-summary-flowcell-phi=0.10-N=8-label=vgm-final-k4.csv`
- `artifacts/simulations/flow-cell-1d/sigma-min-summary-flowcell-phi=0.10-N=8-label=vgm-final.csv`

Internal VGM sigma scaling artifact was also created but is not used as a manuscript figure:

- `artifacts/simulations/flow-cell-1d/sigma-min-scaling-vgm-final-vs-h.png`

## 4. Final VGM Fit

| parameter | value |
| --- | ---: |
| `K*` | `0.730108902816` |
| `Pi*` | `0.712759944466` |
| gas term | `0.066882009400` |
| water term | `0.059719480744` |
| corrected relative-w10 objective | `0.728539574741` |
| max gas miss | `6.688%` |
| max water miss | `5.972%` |

The final VGM fit is interior and not boundary-suspicious. The old one-sided hidden gas-overprediction pattern is not present.

## 5. Per-Experiment Residuals

Signed relative residual is `(Q_model - Q_exp) / Q_exp`.

| exp | `Pw` avg | `Q_g` exp | `Q_g` model | gas signed rel. | gas abs rel. | `Q_L` exp | `Q_L` model | water signed rel. | water abs rel. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 63.50 | `1.218147969349e-04` | `1.136675788149e-04` | `-0.066882007153` | `0.066882007153` | `7.427809914573e-02` | `6.984224962504e-02` | `-0.059719480866` | `0.059719480866` |
| 2 | 42.00 | `1.318719755958e-04` | `1.406918383091e-04` | `0.066882009414` | `0.066882009414` | `3.964113192553e-02` | `4.200755760456e-02` | `0.059696218652` | `0.059696218652` |
| 3 | 21.75 | `1.583186907650e-04` | `1.627503296431e-04` | `0.027991886850` | `0.027991886850` | `1.683591529387e-02` | `1.697299142795e-02` | `0.008141887844` | `0.008141887844` |

## 6. Verification

Commands:

```bash
. /dolfinx-env/bin/activate

python -m py_compile \
  research/experiments/compare_to_flow_cell/run_legacy_1d.py \
  research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py \
  research/experiments/compare_to_flow_cell/evaluate_three_norms.py \
  research/experiments/compare_to_flow_cell/relative_objective_surface.py \
  research/experiments/compare_to_flow_cell/run_relative_bounded_refit.py

python -m pytest -q \
  tests/unit/test_fit_legacy_1d_relative_objective.py \
  tests/unit/test_fit_legacy_1d_objective_weighting.py
```

Result:

- `py_compile`: passed.
- `pytest`: `12 passed in 2.09s`.

PDF builds:

```bash
LATEX_FORCE_REBUILD=1 ./scripts/build_paper.sh flow-cell-1D.tex
LATEXDIFF_BASE=HEAD ./scripts/build_latexdiff.sh flow-cell-1D.tex
```

Build results:

- Clean PDF: `artifacts/papers/flow-cell-1D.pdf`
- Latexdiff PDF: `artifacts/papers/flow-cell-1D-latexdiff.pdf`

PDF spot-check:

- Clean PDF has 29 pages.
- Latexdiff PDF has 30 pages.
- VGM gas mobility text appears on page 16.
- Corrected dimensional relative-error objective text appears on page 21.
- Final fit values appear on page 22.
- Figure 10 is the VGM-only experimental overlay on page 24.
- The sigma-min table text reports all 25 VGM configurations.

## 7. Issues and Author Review Notes

No blocking issues were found.

Non-blocking LaTeX notes:

- The builds report existing float-placement and small overfull/underfull box warnings.
- The latexdiff command warns that the old checked-out `.bbl` is not available for flattening, but the latexdiff PDF still builds successfully.

Author review should focus on the edited manuscript pages for:

- VGM gas mobility and continuation wording.
- Corrected dimensional relative-error objective.
- The Figure 10 overlay and caption.
- Updated convergence-rate and sigma-min interpretation.
- Final VGM residual narrative.

## 8. Recommendation

Ready for author PDF review.
