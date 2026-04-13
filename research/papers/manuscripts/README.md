# Manuscript Inventory

- `flow-cell-1D.tex`: primary submission draft and current first-paper target.
- `flow-cell.tex`: preserved 2D/memo future-paper manuscript.
- `flow-cell-transformed-2D.tex`: standalone note deriving a pressure-like transformed 2D formulation with separated principal second-order operators.
- `memo-new-linearization.tex`: supporting solver note aligned with the preserved memo-style formulation.
- `memo-conforming-trace-space.tex`: exploratory note on a conforming outlet-trace reformulation and its continuous/discrete spaces.
- `wellposedness_final.tex`: archival draft focused on frozen-subproblem well-posedness theory.
- `flow-cell-old.tex` and `flow-cell-old-old.tex`: archival manuscript snapshots retained for historical reference.
- `chatgpt-NK-analysis.tex` and `adaptive-outlet-regularized-newton.tex`: supporting notes retained for research context rather than the active 1D submission workflow.

## Build Commands

- `make latex`: build `flow-cell-1D.tex`
- `make DOC=flow-cell.tex latex`: build the preserved 2D/memo manuscript

The legacy 1D reproduction scripts reserve the historical manuscript filenames
for manuscript-default runs. If you change the convergence window, diagnostic
mesh, or compare-to-experiment settings, they will write suffixed artifact names
instead of overwriting the paper-ready files.

## Figure Reproduction For `flow-cell-1D.tex`

`sh scripts/run_flow_cell_1d_suite.sh` now runs the manuscript-default active
1D workflow end to end. The entries below list the underlying commands when you
want to rerun only one artifact family.

| Figure | Source |
| --- | --- |
| `flow-cell-sketch.png` | tracked source figure in `research/papers/figures/` |
| `test-results-k1_plot.png` | `python scripts/run_flow_cell_1d_diagnostics.py --ks 1,2,3,4` then `python scripts/plot_test_results_1d.py --ks 1,2,3,4` |
| `convergence-flow-cell-varphi0.10-k={1,2,3,4}-all.png` | `python scripts/run_flow_cell_1d_convergence.py --ks 1,2,3,4` then `python scripts/plot_flowcell_1d.py --ks 1,2,3,4` |
| `output-flowcell-phi=0.10-k={1,2,3,4}-unstructured-velocity-bottom.png` | `python scripts/run_flow_cell_1d_convergence.py --ks 1,2,3,4` then `python scripts/plot_flowcell_1d.py --ks 1,2,3,4` |
| `parameter-identification.png` | `python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py`, `python research/experiments/compare_to_flow_cell/run_legacy_1d.py`, and `python research/experiments/compare_to_flow_cell/compare_legacy_1d.py` |
