# Repository Notes

- The main goal of this repository is to support publication of `research/papers/manuscripts/flow-cell.tex`, which is the primary manuscript.
- The external goal of the project is to demonstrate expertise in finite element methods (FEM) and two-phase flow.
- The internal research goal is to make a robust nonlinear solver.
- Manuscript status: manuscript restructuring, solver migration, the default-backend flip to `multiphenicsx`, and the float64 clean-rebuild CI gate are complete. The active submission work is the Phase 3 gate sequence in `REGULARIZATION_EXPERIMENT_PLAN.md` and `FIRST_DRAFT_CHECKLIST.md`.

## Submission Decision Docs

- `REGULARIZATION_EXPERIMENT_PLAN.md` is the authoritative submission-decision memo for gate order, the required policy set, scorecard fields, manuscript selection rules, and Gate 4 escalation criteria.
- `FIRST_DRAFT_CHECKLIST.md` is the phased execution tracker. Treat the still-open Phase 3, Phase 4, and Phase 5 items as the active submission backlog; do not reopen finished Phase 1 or Phase 2 tasks unless a regression forces it.
- `MEMO_MULTIPHENICS_PRIMARY_SOLVER_CHECKLIST.md` is now mostly historical for submission planning; its float64 and spike-workflow Gate 2 prerequisites are closed (CI run `23928822288` on `2026-04-03`).
- Phase 3 (numerical validation and evidence) is the active submission phase. Phase 4 opens only after Phase 3 names the manuscript policy, and Phase 5 remains final submission cleanup and comparison work.
- Follow Gate 1, then Gate 2, then Gate 3. Open Gate 4 only if Gate 3 records a named failure class showing the existing controls are insufficient.
- Gate 2 entry conditions are satisfied, but Gate 2 itself is not closed until runtime and memory benchmarking plus the shared scorecard outputs are recorded for the manuscript-facing runs.
- Gate 2 is a hard prerequisite before physical-study policy comparisons count as decisive manuscript evidence.
- Choose the manuscript policy for the full theory-to-computation loop: `hypothesis_verifiable = true` for the linearized well-posedness layer and `nk_story_viable = true` for the nonlinear convergence layer. Do not automatically prefer the least-regularized option if moderate regularization gives a cleaner verifiable theorem story.
- Gate 3 compares the existing-control set from `REGULARIZATION_EXPERIMENT_PLAN.md`: `auto`, `exact-newton-nu-1e-2`, `exact-newton-nu-1e-3`, `exact-newton-nu-1e-4`, `exact-newton-mu-nu`, `memo-theta-nu`, and diagnostic `stress-unregularized`.
- Policy hierarchy: (1) exact Newton with fixed `nu`; (2) exact Newton with `mu + nu` if `effective_liquid_margin` needs help; (3) `theta + nu` if reduced `theta` gives the cleanest coercivity and convergence story; (4) theory-guided adaptive `auto` as the reference baseline; (5) `tau`-based variants only after Gate 4 opens.
- If a Gate 3 policy satisfies `hypothesis_verifiable = true` but not `nk_story_viable`, proceed to Phase 4b to tighten the Newton-Kantorovich argument; this does not open Gate 4 by itself.
- `tau` stays out of scope unless Gate 4 opens because of a named `trace-margin failure` or `linear conditioning or preconditioner failure`. `globalization failure` routes back to damping and backtracking work, and `resource-limit failure` routes back to Gate 2.
- The manufactured frozen-linearization benchmark is the primary validation track. The unstructured physical study is the secondary solver-diagnostics and mesh-sensitivity track. The reduced nonlinear manufactured benchmark stays parked unless it is explicitly revived as a solver-path diagnostic.
- Until Gate 2 closes, sparse or dense direct solves are the checked manuscript default. The documented iterative GMRES plus fieldsplit-Schur route remains performance-track work rather than the checked submission default.
- Every compared policy on every required problem suite must preserve policy-specific artifact naming and record the common scorecard from `REGULARIZATION_EXPERIMENT_PLAN.md`: requested and applied controls, convergence and iteration counts, line-search rejections, residuals, fallback usage, backend and preconditioner or factor-solver diagnostics, Krylov diagnostics, wall-clock, memory proxy, manufactured or physical acceptance summary, minimum well-posedness margins (`delta_G`, `delta_tilde_S_nu`), `margins_all_positive`, `hypothesis_verifiable`, residual contraction ratios, observed convergence order, `nk_convergence_observed`, `nk_story_viable`, and any named failure class.

## Active Solver Surface

- `flowcell.memo_flow_cell` (`MemoFlowCell`, `MemoParameters`, `MemoIterationControls`, `MemoState`, `MemoDiagnostics`) is the **primary public API**.
- The default implementation backend is `multiphenicsx` (changed from `reference`). Override via the `FLOWCELL_MEMO_IMPLEMENTATION_BACKEND` environment variable (`reference` or `multiphenicsx`). Dense and sparse direct solves are the checked manuscript default; the public memo path also documents the iterative GMRES plus fieldsplit-Schur route with integration coverage, but that route remains performance-track work until Gate 2 closes.
- `flowcell.flow_cell_2d_petsc` is the internal memo-faithful reference backend used for cross-validation; it is not the recommended public entry point.
- Legacy modules (`flow_cell.py`, `flow_cell_2d.py`, `flow_cell_petsc.py`) are retained for historical reference only — do not treat them as the recommended starting point.
- The active memo linear algebra is still built around sequential `PETSc.COMM_SELF` objects, so true distributed-memory scaling remains follow-on work rather than an assumed current capability.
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
