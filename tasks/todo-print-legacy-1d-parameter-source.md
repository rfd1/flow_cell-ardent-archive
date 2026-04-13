# Print Legacy 1D Parameter Source

- [x] Inspect how `run_legacy_1d.py` resolves the fit-parameter input file.
- [x] Update `run_legacy_1d.py` to print the fit-parameter source path during execution.
- [x] Verify the new message appears in script output with a lightweight run.

## Review

- `research/experiments/compare_to_flow_cell/run_legacy_1d.py` now prints the resolved fit-parameter JSON path before loading the scales.
- Verified with `python research/experiments/compare_to_flow_cell/run_legacy_1d.py --num-points 0`, which printed `Reading input parameters from /workspace-flowcell/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-legacy-1d.json` and completed successfully.
