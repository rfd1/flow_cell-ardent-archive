# Repository Notes

- The main goal of this repository is to support publication of `research/papers/manuscripts/flow-cell-1D.tex`, which is now the primary manuscript.
- `research/papers/manuscripts/flow-cell.tex` is preserved as the future 2D/memo manuscript and should not be treated as the active submission target.
- The external goal of the project is to land a first publishable simulation paper in finite element methods (FEM) and two-phase flow now, while preserving the more ambitious 2D route for later publication.
- The internal research goal is still to preserve and study the robust nonlinear-solver work, but that solver effort is now a future-paper track rather than the current manuscript gate.

## 1D-First Manuscript Status

- The active manuscript-facing workflow is the revived 1D path.
- The current first-draft paper is `research/papers/manuscripts/flow-cell-1D.tex`.
- The current 1D figure-reproduction workflow is:
  - `scripts/run_flow_cell_1d_convergence.py`
  - `scripts/plot_flowcell_1d.py`
  - `scripts/run_flow_cell_1d_diagnostics.py`
  - `scripts/run_flow_cell_1d_suite.sh`
  - `scripts/plot_test_results_1d.py`
  - `research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py`
  - `research/experiments/compare_to_flow_cell/run_legacy_1d.py`
  - `research/experiments/compare_to_flow_cell/compare_legacy_1d.py`

## Preserved 2D/Memo Research Track

- `REGULARIZATION_EXPERIMENT_PLAN.md` and `FIRST_DRAFT_CHECKLIST.md` are now preserved decision documents for the 2D/memo future-paper path rather than the active 1D first draft.
- The manufactured frozen-linearization benchmark and the memo-only validation workflow remain useful preserved research assets.
- Keep the 2D/memo results and scripts intact for later reuse and study.

## Active Solver Surface

- Manuscript-facing 1D workflow:
  - `flowcell.flow_cell` (`FlowCell`, `Parameters`) is the primary public surface for the current 1D paper.
  - The new `1d` scripts listed above are the authoritative reproduction path for `flow-cell-1D.tex`.
- Future-paper solver research:
  - `flowcell.memo_flow_cell` (`MemoFlowCell`, `MemoParameters`, `MemoIterationControls`, `MemoState`, `MemoDiagnostics`) is preserved for the future 2D/memo paper.
  - `flowcell.flow_cell_2d_petsc` remains the internal memo-faithful reference backend used for cross-validation.
- Historical comparison surfaces:
  - `flowcell.flow_cell_2d.py` and `flowcell.flow_cell_petsc.py` remain historical/reference-only surfaces.

## Figure Reproduction For `flow-cell-1D.tex`

- `flow-cell-sketch.png`: tracked source figure in `research/papers/figures/`.
- `test-results-k1_plot.png`: `sh scripts/run_flow_cell_1d_suite.sh` then `python scripts/plot_test_results_1d.py`.
- `convergence-flow-cell-varphi0.10-k={1,2,3,4}-all.png`: `python scripts/run_flow_cell_1d_convergence.py --ks 1,2,3,4` then `python scripts/plot_flowcell_1d.py --ks 1,2,3,4`.
- `output-flowcell-phi=0.10-k={1,2,3,4}-unstructured-velocity-bottom.png`: `python scripts/run_flow_cell_1d_convergence.py --ks 1,2,3,4` then `python scripts/plot_flowcell_1d.py --ks 1,2,3,4`.
- `parameter-identification.png`: `python research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py`, `python research/experiments/compare_to_flow_cell/run_legacy_1d.py`, and `python research/experiments/compare_to_flow_cell/compare_legacy_1d.py`.

## LaTeX Build

- Use `make latex` to compile the default manuscript, `flow-cell-1D.tex`.
- Use `make DOC=flow-cell.tex latex` to compile the preserved 2D/memo manuscript.
- Convenience targets: `make latex-flow-cell`, `make latex-flow-cell-1d`, `make latex-flow-cell-2d`, `make latex-new-linearization`, and archival `make latex-wellposedness`.
- Use `make latex-force` to force a clean rebuild (sets `LATEX_FORCE_REBUILD`).
- Use `make latexdiff` to build a diff PDF against `HEAD` into `artifacts/papers/`.
- Built PDFs are written to `artifacts/papers/`.

## Repo Map

- `src/flowcell/`: reusable Python package and solver utilities.
- `tests/unit/`: fast pure-Python test coverage.
- `tests/integration/`: solver-focused pytest coverage (tests marked `slow` require the full FEM stack).
- `scripts/`: stable entry points for convergence studies, plotting, and paper builds.
- `docs/`: Sphinx source for repo guides and API reference.
- `research/data/`: versioned reference and experimental datasets.
- `research/experiments/`: experiment-specific analysis scripts and notes.
- `research/papers/`: LaTeX sources, tracked figures, and slide assets.
- `artifacts/`: generated meshes, figures, simulation outputs, built PDFs, and docs output.

## Common Commands

- `python -m pip install -e ".[dev]"`: install the package in editable mode with dev dependencies.
- `pytest --collect-only -q`: verify test discovery.
- `pytest tests/unit -q`: run the fast unit suite.
- `pytest tests/integration/test_memo_flow_cell_integration.py -q`: run the preserved memo-solver integration test.
- `pytest tests/integration/test_flow_cell_2d_petsc_integration.py -q`: run the preserved memo reference-backend integration test.
- `pytest -m slow -q`: run the slow solver-backed regression layer.
- `make docs`: build the Sphinx site into `artifacts/docs/html`.
- `make docs-clean`: remove the generated docs output.
- `./scripts/build_paper.sh presentation-aiche.tex`: build a slide deck or manuscript by name.

## Environment Notes

- The FEM stack (`dolfinx`, `petsc4py`, `mpi4py`, `ufl`, `gmsh`, `multiphenicsx`) is **not** in `pyproject.toml`; it is pre-installed in the devcontainer image `dolfinx/dolfinx:v0.10.0-r1`.
- Set `HDF5_USE_FILE_LOCKING=FALSE` when running integration tests outside pytest (conftest sets this automatically).
- CI runs inside the same `dolfinx/dolfinx:v0.10.0-r1` container on GitHub Actions.

## Workflow Notes

- Generated outputs should go under `artifacts/`, not the repo root or `research/`.
- Generated HTML docs should go under `artifacts/docs/html`.
- Versioned paper assets belong in `research/papers/figures/`; routine regenerated figures belong in `artifacts/figures/`.
- Experimental raw and reference data should stay versioned under `research/data/`.
- The 1D manuscript outputs should live under `artifacts/.../flow-cell-1d/` so the preserved 2D/memo results remain reusable for later work.
- The historical manuscript filenames in the legacy 1D workflow are reserved for manuscript-default runs. If a script is run with exploratory settings, it should write a suffixed artifact name instead of replacing the canonical paper asset.
