# Repository Notes

- The main goal of this repository is to support publication of `research/papers/manuscripts/flow-cell.tex`, which is the primary manuscript.
- The external goal of the project is to demonstrate expertise in finite element methods (FEM) and two-phase flow.
- The internal research goal is to make a robust nonlinear solver.
- Manuscript status: Phase 1 (restructuring) is complete; solver migration is complete in code, but manuscript alignment, validation framing, and archival cleanup are still in progress — see `FIRST_DRAFT_CHECKLIST.md` for details.

## Active Solver Surface

- `flowcell.memo_flow_cell` (`MemoFlowCell`, `MemoParameters`, `MemoIterationControls`, `MemoState`, `MemoDiagnostics`) is the **primary public API**.
- `flowcell.flow_cell_2d_petsc` is the internal memo-faithful reference backend used for cross-validation; it is not the recommended public entry point.
- Legacy modules (`flow_cell.py`, `flow_cell_2d.py`, `flow_cell_petsc.py`) are retained for historical reference only — do not treat them as the recommended starting point.
- `scripts/run_memo_manufactured_convergence.py` and `scripts/plot_memo_manufactured.py` are the primary manuscript-validation workflow.
- `scripts/run_flow_cell_unstructured_convergence.py` and `scripts/plot_flowcell.py` are the active physical-study mesh-sensitivity and solver-diagnostics workflow.

## LaTeX Build

- Use `make latex` to compile the default manuscript, `flow-cell.tex`.
- Use `make DOC=<filename>.tex latex` to compile a different manuscript through the same entry point.
- Convenience targets: `make latex-flow-cell`, `make latex-new-linearization`, and archival `make latex-wellposedness`.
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
- `pytest tests/integration/test_memo_flow_cell_integration.py -q`: run the active memo-solver integration test.
- `pytest tests/integration/test_flow_cell_2d_petsc_integration.py -q`: run the reference-backend integration test.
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
