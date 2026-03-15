# Repository Notes

- The main goal of this repository is to support publication of `research/papers/manuscripts/flow-cell.tex`, which is the primary manuscript.
- The external goal of the project is to demonstrate expertise in finite element methods (FEM) and two-phase flow.
- The internal research goal is to make a robust nonlinear solver

## LaTeX Build

- Use `make latex` to compile the default manuscript, `flow-cell.tex`.
- Use `make DOC=<filename>.tex latex` to compile a different manuscript through the same entry point.
- Convenience targets are available for common papers: `make latex-flow-cell`, `make latex-wellposedness`, and `make latex-new-linearization`.
- Built PDFs are written to `artifacts/papers/`.

## Repo Map

- `src/flowcell/`: reusable Python package and solver utilities.
- `tests/unit/`: fast pure-Python test coverage.
- `tests/integration/`: solver-focused pytest coverage.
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
- `pytest tests/integration/test_flow_cell_petsc.py -q`: run a representative solver integration test.
- `make docs`: build the Sphinx site into `artifacts/docs/html`.
- `./scripts/build_paper.sh presentation-aiche.tex`: build a slide deck or manuscript by name.

## Workflow Notes

- Generated outputs should go under `artifacts/`, not the repo root or `research/`.
- Generated HTML docs should go under `artifacts/docs/html`.
- Versioned paper assets belong in `research/papers/figures/`; routine regenerated figures belong in `artifacts/figures/`.
- Experimental raw and reference data should stay versioned under `research/data/`.
