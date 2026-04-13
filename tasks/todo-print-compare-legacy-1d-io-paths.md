# Print Compare Legacy 1D I/O Paths

- [x] Inspect `compare_legacy_1d.py` to identify every data file it reads and writes.
- [x] Update `compare_legacy_1d.py` to print each read/write path to stdout.
- [x] Verify the new stdout messages appear during a script run.

## Review

- `research/experiments/compare_to_flow_cell/compare_legacy_1d.py` now prints absolute paths for both input CSV reads and both output figure writes.
- Verified with `python research/experiments/compare_to_flow_cell/compare_legacy_1d.py --results-file artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results.csv`.
- Verified stdout:
  `Reading experiment data from /workspace-flowcell/research/data/compare_to_flow_cell/sept3.csv`
  `Reading simulation data from /workspace-flowcell/artifacts/simulations/flow-cell-1d/compare_to_flow_cell/results.csv`
  `Writing comparison figure to /workspace-flowcell/artifacts/figures/flow-cell-1d/parameter-identification.png`
  `Writing saturation figure to /workspace-flowcell/artifacts/figures/flow-cell-1d/s-out.png`
