# Retarget run_flow_cell_1d_suite.sh

- [x] Confirm the manuscript-facing `flow-cell-1D.tex` command sequence that should be orchestrated by the shell wrapper.
- [x] Update `scripts/run_flow_cell_1d_suite.sh` to run the active 1D workflow with manuscript defaults.
- [x] Preserve artifact locations/names used by the manuscript workflow.
- [x] Verify the updated wrapper by exercising its command flow and checking its output/help behavior.

## Review

- `scripts/run_flow_cell_1d_suite.sh` now runs the active `flow-cell-1D.tex` workflow end to end: diagnostics, diagnostic plots, convergence solves, convergence plots, fit, compare-to-experiment sweep, and comparison figures.
- The wrapper keeps manuscript-default arguments by delegating to the existing active 1D Python entrypoints without overriding their defaults.
- Added `FLOWCELL_1D_DRY_RUN=1` to print the command sequence without launching the expensive solves; verified with a dry run and `sh -n`.
