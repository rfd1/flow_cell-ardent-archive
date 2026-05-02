---
description: "Rerun the parameter-identification workflow: fit K_yy and pi scale factors against experimental data, sweep with fitted parameters, and regenerate the comparison figure."
agent: "agent"
argument-hint: "k value and refinement level (e.g. k=3 ref=4), or 'defaults'"
---

# Parameter Identification — Paper Reproduction Workflow

Fit the two scale parameters (`K_yy_scale`, `pi_scale`) against experimental two-phase flow data, run a simulation sweep with the fitted values, and regenerate the parameter-identification figure for the manuscript.

## Context

- Fitting script: [papers/flow-cell-2d/experiments/compare_to_flow_cell/fit_two_phase_results.py](papers/flow-cell-2d/experiments/compare_to_flow_cell/fit_two_phase_results.py)
- Sweep script: [papers/flow-cell-2d/experiments/compare_to_flow_cell/run.py](papers/flow-cell-2d/experiments/compare_to_flow_cell/run.py)
- Comparison/figure script: [papers/flow-cell-2d/experiments/compare_to_flow_cell/compare.py](papers/flow-cell-2d/experiments/compare_to_flow_cell/compare.py)
- Experimental data: [papers/flow-cell-2d/data/compare_to_flow_cell/sept3.csv](papers/flow-cell-2d/data/compare_to_flow_cell/sept3.csv)
- Solver API: `MemoFlowCell` + `MemoParameters` from `flowcell_2d.memo_flow_cell`
- Previous fitted values: `K_yy_scale ≈ 0.7626`, `pi_scale ≈ 0.7664` (in `run.py`)

## Steps

1. **Activate the environment** — `source /dolfinx-env/bin/activate`

2. **Run the parameter fit** (Nelder-Mead optimization, solves many times — expect this to be slow):
   ```
   PYTHONPATH=papers/flow-cell-2d/src python papers/flow-cell-2d/experiments/compare_to_flow_cell/fit_two_phase_results.py
   ```
   - Optimizes `[K_yy_scale, pi_scale]` to minimize max abs error between simulated and experimental outlet flow rates
   - Default: k=3, varphi=0.1, num_refinements=4
   - Reports the optimized parameter pair on stdout

3. **Update fitted constants** — if the optimized values changed, update `FITTED_K_YY_SCALE` and `FITTED_PI_SCALE` in `run.py` and note the shift from the previous values.

4. **Run the simulation sweep** with the (possibly updated) fitted parameters:
   ```
   PYTHONPATH=papers/flow-cell-2d/src python papers/flow-cell-2d/experiments/compare_to_flow_cell/run.py
   ```
   - Sweeps all experimental conditions from `sept3.csv`
   - Writes `results.csv` with simulated outlet velocities and mass-balance errors

5. **Generate the comparison figure**:
   ```
   PYTHONPATH=papers/flow-cell-2d/src python papers/flow-cell-2d/experiments/compare_to_flow_cell/compare.py
   ```
   - Produces `parameter-identification.png` (experimental circles vs simulated diamonds for gas and water outlet flow rates)

6. **Interpret the results** — report:
   - New vs old fitted parameters and magnitude of any shift
   - Per-condition gas and water outlet errors (simulated − experimental)
   - Whether fit quality improved, degraded, or held steady
   - Any mass-balance anomalies or solver convergence issues in the sweep

7. **Rebuild the manuscript** to embed the updated figure: `make -C papers/flow-cell-2d latex`

## Key parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `K_yy_scale` | ~0.763 | Permeability scale factor (multiplies K_G, K_L) |
| `pi_scale` | ~0.766 | Interface tension scale factor |
| k | 3 | Polynomial order (memo degree d = k−1) |
| varphi | 0.1 | Penalty parameter |
| num_refinements | 4 | Mesh refinement level |

## Expected outputs

```
papers/flow-cell-2d/artifacts/simulations/compare_to_flow_cell/results.csv
papers/flow-cell-2d/artifacts/figures/parameter-identification.png
papers/flow-cell-2d/artifacts/figures/s-out.png
papers/flow-cell-2d/artifacts/papers/flow-cell.pdf
```

## Checklist cross-reference

This prompt addresses the historical Phase 3 items now archived at
`papers/archive/notes/FIRST_DRAFT_CHECKLIST.md`:
- [ ] Rerun the parameter-identification workflow with the new outlet calculation and record updated optimal parameters
- [ ] Regenerate the parameter-identification comparison figure and note any shift in fitted parameters or fit quality
