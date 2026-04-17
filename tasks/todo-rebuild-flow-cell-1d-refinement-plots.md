- [x] Update the legacy 1D artifact helpers so manuscript-default convergence outputs map to adjacent-level errors without suffixes, while diagnostic fixed-reference outputs remain suffixed.
- [x] Rebuild `scripts/run_flow_cell_1d_convergence.py` around adjacent-level self-convergence rows and add CSV metadata for `comparison_refinement` and `error_mode`.
- [x] Add a dedicated semilogy refinement-fit helper and refit the 1D manuscript plotter around the new adjacent-level CSV contract, precision-floor detection, and diagnostics sidecars.
- [x] Refresh the `flow-cell-1D.tex` convergence prose and captions to describe adjacent-level errors and the updated slope interpretation.
- [x] Extend unit coverage for the convergence driver, artifact naming, semilogy fit helper, and plotter contract; then run focused verification and record the outcome.

## Review

- Manuscript-default 1D convergence now uses adjacent-level self-convergence rows `||X_r - X_{r+1}||`, with unsuffixed artifact names reserved for that default and suffixed names used for diagnostic fixed-reference reruns.
- The 1D plotter now uses semilogy fits in refinement count `r`, so the overlaid rate lines are straight on the displayed axes instead of being curved by a log-log fit mismatch.
- Precision-limited traces are still plotted, but the workflow suppresses misleading slope overlays and records the reason in per-`k` diagnostics sidecars under `artifacts/simulations/flow-cell-1d/`.
- Real workflow verification showed that `d=1` retains broad visible adjacent-level slopes, while for `d>=2` most primary variables hit the floating-point floor on the current `r=3..10` ladder; the manuscript text was updated to describe that behavior explicitly.
- Verification:
- `python -m py_compile scripts/run_flow_cell_1d_convergence.py scripts/plot_flowcell_1d.py src/flowcell/legacy_1d_artifacts.py src/flowcell/plot_convergence.py tests/unit/test_flow_cell_1d_convergence_script.py tests/unit/test_legacy_1d_artifacts.py tests/unit/test_plot_convergence.py tests/unit/test_plot_flowcell_1d_script.py`
- `pytest -q tests/unit/test_flow_cell_1d_convergence_script.py tests/unit/test_legacy_1d_artifacts.py tests/unit/test_plot_convergence.py tests/unit/test_plot_flowcell_1d_script.py`
- `. /dolfinx-env/bin/activate && python -u scripts/run_flow_cell_1d_convergence.py --ks 3,4 --error-mode adjacent-level`
- `. /dolfinx-env/bin/activate && python -u scripts/plot_flowcell_1d.py --ks 3,4 --error-mode adjacent-level`
- `. /dolfinx-env/bin/activate && python -u scripts/run_flow_cell_1d_convergence.py --ks 1,2 --error-mode adjacent-level`
- `. /dolfinx-env/bin/activate && python -u scripts/plot_flowcell_1d.py --ks 1,2 --error-mode adjacent-level`
- `./scripts/build_paper.sh flow-cell-1D.tex`
