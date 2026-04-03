# Repository Notes

- The main goal of this repository is to support publication of `research/papers/manuscripts/flow-cell.tex`, which is the primary manuscript.
- The external goal of the project is to demonstrate expertise in finite element methods (FEM) and two-phase flow.
- The internal research goal is to make a robust nonlinear solver.
- Manuscript status: manuscript restructuring and solver migration are complete in code. The central remaining submission work is now governed by `REGULARIZATION_EXPERIMENT_PLAN.md` and `FIRST_DRAFT_CHECKLIST.md`.

## Submission Decision Docs

- `REGULARIZATION_EXPERIMENT_PLAN.md` is the authoritative submission-decision memo for gate order, regularization-policy selection, and escalation rules.
- `FIRST_DRAFT_CHECKLIST.md` is the phased execution tracker for manuscript alignment, validation evidence, theory framing, and archival cleanup.
- `MEMO_MULTIPHENICS_PRIMARY_SOLVER_CHECKLIST.md` is the migration tracker for the staged rollout of the DOLFINx/multiphenicsx-backed implementation.
- Phase 1 (manuscript restructuring) and Phase 2 (solver migration) are complete. Phase 3 (numerical validation and evidence) is in progress; Phases 4 and 5 open only after Phase 3 names the manuscript policy.
- Follow Gate 1, then Gate 2, then Gate 3, and only then Gate 4 if a named failure class opens it.
- Gate 2 is a hard prerequisite before manuscript policy selection counts as decisive evidence.
- Prefer the smallest exact-Newton control set that survives the gates. Policy hierarchy: (1) exact Newton with fixed or theory-guided `nu` only; (2) exact Newton with `mu + nu`, only if the trace-margin story actually needs `mu`; (3) `theta + nu`, only as a diagnostic comparison unless every exact-Newton existing-control variant fails; (4) `tau`-based variants, only after Gate 4 opens.
- `tau` stays out of scope unless Gate 4 opens.
- The manufactured frozen-linearization benchmark is the primary validation track; the unstructured physical study is the secondary solver-diagnostics track.
- Until Gate 2 closes, sparse or dense direct solves are the checked manuscript default and the iterative fieldsplit route remains performance-track work. The live iterative GMRES plus fieldsplit-Schur route is documented and has integration coverage, but is not yet the checked submission default.
- Every compared policy on every required problem suite must record the common scorecard defined in `REGULARIZATION_EXPERIMENT_PLAN.md` (policy name, applied controls, convergence, iterations, line-search rejections, residual, fallback usage, linear backend, preconditioner profile, Krylov diagnostics, wall-clock, memory proxy, acceptance summary, failure class). Preserve policy-specific artifact names so comparison runs do not overwrite one another.

## Active Solver Surface

- `flowcell.memo_flow_cell` (`MemoFlowCell`, `MemoParameters`, `MemoIterationControls`, `MemoState`, `MemoDiagnostics`) is the **primary public API**.
- The default implementation backend is `multiphenicsx` (changed from `reference`). Override via the `FLOWCELL_MEMO_IMPLEMENTATION_BACKEND` environment variable (`reference` or `multiphenicsx`). Only dense and sparse direct solves are supported on the multiphenics backend; public iterative solves are still guarded.
- `flowcell.flow_cell_2d_petsc` is the internal memo-faithful reference backend used for cross-validation; it is not the recommended public entry point.
- Legacy modules (`flow_cell.py`, `flow_cell_2d.py`, `flow_cell_petsc.py`) are retained for historical reference only — do not treat them as the recommended starting point.
- `scripts/run_memo_manufactured_convergence.py` and `scripts/plot_memo_manufactured.py` are the primary manuscript-validation workflow and the Gate-3 manufactured-validation path.
- `scripts/run_flow_cell_unstructured_convergence.py` and `scripts/plot_flowcell.py` are the active physical-study mesh-sensitivity and solver-diagnostics workflow and the Gate-3 physical-study diagnostics path.
- `scripts/benchmark_linear_backends.py` benchmarks sparse-direct versus iterative solver configurations and records backend, preconditioner, Krylov, wall-clock, and memory diagnostics (Gate-2 work).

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
- Manuscript-facing policy comparisons must preserve policy-specific artifact naming and comparison-ready outputs; see `REGULARIZATION_EXPERIMENT_PLAN.md` for the full artifact and scorecard contract.
