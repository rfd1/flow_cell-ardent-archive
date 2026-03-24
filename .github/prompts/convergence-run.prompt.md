---
description: "Run the paper's convergence study end-to-end: solve on refined meshes, write CSV results, generate manuscript figures, and interpret convergence rates."
agent: "agent"
argument-hint: "k values to run (e.g. 1,2,3,4) or 'all'"
---

# Convergence Study — Paper Reproduction Workflow

Run the memo-solver convergence study that produces the manuscript's convergence and gas-velocity figures (Figures 3–10 in `flow-cell.tex`).

## Context

- Active convergence script: [scripts/run_flow_cell_unstructured_convergence.py](scripts/run_flow_cell_unstructured_convergence.py)
- Plotting script: [scripts/plot_flowcell.py](scripts/plot_flowcell.py)
- Batch orchestrator: [scripts/run_convergence_suite.sh](scripts/run_convergence_suite.sh)
- CSV outputs land in `artifacts/simulations/`
- Figures land in `artifacts/figures/`
- Solver API: `MemoFlowCell` from `src/flowcell/memo_flow_cell.py`

## Steps

1. **Activate the environment** — `source /dolfinx-env/bin/activate`

2. **Run the convergence study** for the requested polynomial orders.
   Default (all k): `./scripts/run_convergence_suite.sh`
   Single k: `python scripts/run_flow_cell_unstructured_convergence.py --ks {user input}`
   - Each k produces `artifacts/simulations/output-flowcell-phi=0.10-k={k}-unstructured.csv`
   - Redirect stdout to `artifacts/simulations/test-results-k{k}.txt` for logs

3. **Generate manuscript figures** from the CSV data:
   `python scripts/plot_flowcell.py --ks {same k values}`
   - Produces `artifacts/figures/convergence-flow-cell-varphi0.10-k={k}-all.png` (2×2 subplot: P/S, Vg/Vs, Ug/Ul, mass-balance)
   - Produces `artifacts/figures/...-velocity-bottom.png` (bottom gas velocity)

4. **Interpret the results** — read each CSV and report:
   - Number of DOFs at each refinement level
   - Convergence slope ± error for each field (P, S, Vg, Vs, Ug, Ul, T)
   - Mass-balance error trends (E_MBG, E_MBL)
   - Bottom gas velocity convergence (E_Ugbot)
   - Flag any anomalous slopes that disagree with expected rates for RT_k / DG_{k-1} (order k for fluxes, k+1 for scalars)

5. **Rebuild the manuscript** to embed updated figures: `make latex`

## Key parameters

| Flag | Default | Meaning |
|------|---------|---------|
| `--N` | 4 | Base unstructured mesh resolution |
| `--varphi` | 0.1 | Active-width fraction |
| `--ks` | 1,2,3,4 | Polynomial orders (memo degree d = k−1) |
| `FLOW_CELL_MEMO_NU_FIXED` | 1.0e-3 | Env var overriding ν parameter |

## Expected outputs

```
artifacts/simulations/output-flowcell-phi=0.10-k={k}-unstructured.csv
artifacts/simulations/test-results-k{k}.txt
artifacts/figures/convergence-flow-cell-varphi0.10-k={k}-all.png
artifacts/figures/output-flowcell-phi=0.10-k={k}-unstructured-velocity-bottom.png
artifacts/papers/flow-cell.pdf
```
