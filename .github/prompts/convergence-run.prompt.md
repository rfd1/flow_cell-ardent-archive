---
description: "Run the paper's convergence study end-to-end: solve on refined meshes, write CSV results, generate manuscript figures, and interpret convergence rates."
agent: "agent"
argument-hint: "k values to run (e.g. 1,2,3,4) or 'all'"
---

# Convergence Study — Paper Reproduction Workflow

Run the paper-local convergence study for `papers/flow-cell-2d/latex/flow-cell.tex`.

## Context

- Active convergence script: [papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py](papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py)
- Plotting script: [papers/flow-cell-2d/scripts/plot_flowcell.py](papers/flow-cell-2d/scripts/plot_flowcell.py)
- Batch orchestrator: [papers/flow-cell-2d/scripts/run_flow_cell_2d_suite.sh](papers/flow-cell-2d/scripts/run_flow_cell_2d_suite.sh)
- CSV outputs land in `papers/flow-cell-2d/artifacts/simulations/`
- Figures land in `papers/flow-cell-2d/artifacts/figures/`
- Solver API: `MemoFlowCell` from `flowcell_2d.memo_flow_cell`

## Steps

1. **Activate the environment** — `source /dolfinx-env/bin/activate`

2. **Run the convergence study** for the requested polynomial orders.
   Default (all k): `make suite-flow-cell-2d`
   Single k: `FLOWCELL_2D_KS={user input} make -C papers/flow-cell-2d suite`
   - Each k produces `papers/flow-cell-2d/artifacts/simulations/output-flowcell-phi=0.10-k={k}-unstructured.csv`
   - Logs land under `papers/flow-cell-2d/artifacts/simulations/test-results-k{k}.txt`

3. **Generate manuscript figures** from the CSV data:
   `PYTHONPATH=papers/flow-cell-2d/src python papers/flow-cell-2d/scripts/plot_flowcell.py --ks {same k values}`
   - Produces convergence figures under `papers/flow-cell-2d/artifacts/figures/`
   - Produces bottom gas velocity figures under `papers/flow-cell-2d/artifacts/figures/`

4. **Interpret the results** — read each CSV and report:
   - Number of DOFs at each refinement level
   - Convergence slope ± error for each field (P, S, Vg, Vs, Ug, Ul, T)
   - Mass-balance error trends (E_MBG, E_MBL)
   - Bottom gas velocity convergence (E_Ugbot)
   - Flag any anomalous slopes that disagree with expected rates for RT_k / DG_{k-1} (order k for fluxes, k+1 for scalars)

5. **Rebuild the manuscript** to embed updated figures: `make -C papers/flow-cell-2d latex`

## Key parameters

| Flag | Default | Meaning |
|------|---------|---------|
| `--N` | 4 | Base unstructured mesh resolution |
| `--varphi` | 0.1 | Active-width fraction |
| `--ks` | 1,2,3,4 | Polynomial orders (memo degree d = k−1) |
| `FLOW_CELL_MEMO_NU_FIXED` | 1.0e-3 | Env var overriding ν parameter |

## Expected outputs

```
papers/flow-cell-2d/artifacts/simulations/output-flowcell-phi=0.10-k={k}-unstructured.csv
papers/flow-cell-2d/artifacts/simulations/test-results-k{k}.txt
papers/flow-cell-2d/artifacts/figures/convergence-flow-cell-varphi0.10-k={k}-all.png
papers/flow-cell-2d/artifacts/figures/output-flowcell-phi=0.10-k={k}-unstructured-velocity-bottom.png
papers/flow-cell-2d/artifacts/papers/flow-cell.pdf
```
