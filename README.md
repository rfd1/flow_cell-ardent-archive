Flow Cell
=========

This repo is organized around the memo-only flow-cell solver, tests, research
assets, and generated artifacts.

Repo Map
--------

- `src/flowcell/`: reusable Python package, including the active memo solver API
- `tests/unit/`: fast pure-Python coverage
- `tests/integration/`: solver-focused pytest coverage
- `scripts/`: stable entrypoints for convergence studies, plotting, and paper builds
- `docs/`: Sphinx source for repo guides and API reference
- `research/data/`: versioned reference and experimental datasets
- `research/experiments/`: experiment-specific analysis scripts and notes
- `research/papers/`: LaTeX sources, tracked figures, and slide assets
- `artifacts/`: generated meshes, figures, simulation outputs, and built PDFs

Common Commands
---------------

- `python -m pip install -e ".[dev]"`: install the package in editable mode
- `pytest --collect-only -q`: verify test discovery
- `pytest tests/unit -q`: run the fast unit suite
- `pytest tests/integration/test_memo_flow_cell_integration.py -q`: run the active memo-solver integration test
- `make docs`: bootstrap a local docs environment under `artifacts/docs/.venv` if needed and build the Sphinx site into `artifacts/docs/html`
- `make latex`: build `research/papers/manuscripts/flow-cell.tex`
- `make latex-force`: force a clean rebuild of the selected manuscript
- `make latexdiff`: build `artifacts/papers/flow-cell-latexdiff.pdf` against `HEAD`
- `make latex DOC=wellposedness_final.tex`: build another manuscript
- `./scripts/build_paper.sh presentation-aiche.tex`: build a slide deck or manuscript by name

Agent Environments
------------------

- Local Codex and GitHub Copilot work best when the repo is opened in the devcontainer, which builds on `dolfinx/dolfinx:v0.10.0-r1` and installs the FEM stack plus `multiphenicsx`.
- GitHub Copilot coding agent bootstraps the hosted FEM environment through `.github/workflows/copilot-setup-steps.yml`, which runs `./tools/setup.sh` before the agent starts.
- Codex cloud environments should use `./tools/setup.sh` as the setup script. For follow-up runs on a cached container, `SKIP_APT=1 ./tools/setup.sh` is the intended maintenance command.
- The editable package install in `pyproject.toml` only covers the pure-Python repo dependencies; the FEM stack remains an environment concern by design.

Workflow Notes
--------------

- Generated outputs should go under `artifacts/`, not the repo root or `research/`.
- Generated HTML docs should go under `artifacts/docs/html`.
- Versioned paper assets live in `research/papers/figures/`; routine regenerated figures live in `artifacts/figures/`.
- Experimental raw/reference data stays versioned under `research/data/`.

Paper Workflow
--------------

- The paper-facing solver, figure, and parameter-fit workflow is documented in [docs/memo-solver.rst](docs/memo-solver.rst#paper-workflow) and [docs/workflows/scripts.rst](docs/workflows/scripts.rst).

Active Solver Surface
---------------------

- `flowcell.memo_flow_cell` is the public solver entry point.
- `flowcell.flow_cell_2d_petsc` is kept as the internal memo reference backend for validation.
- Older solver modules remain in the repo for historical reference, but they are no longer the recommended starting point.
