Flow Cell
=========

This repo is organized around reusable solver code, tests, research assets,
and generated artifacts.

Repo Map
--------

- `src/flowcell/`: reusable Python package and solver utilities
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
- `pytest tests/integration/test_flow_cell_petsc.py -q`: run a representative solver integration test
- `make docs`: build the Sphinx site into `artifacts/docs/html`
- `make latex`: build `research/papers/manuscripts/flow-cell.tex`
- `make latex-force`: force a clean rebuild of the selected manuscript
- `make latexdiff`: build `artifacts/papers/flow-cell-latexdiff.pdf` against `HEAD`
- `make latex DOC=wellposedness_final.tex`: build another manuscript
- `./scripts/build_paper.sh presentation-aiche.tex`: build a slide deck or manuscript by name

Workflow Notes
--------------

- Generated outputs should go under `artifacts/`, not the repo root or `research/`.
- Generated HTML docs should go under `artifacts/docs/html`.
- Versioned paper assets live in `research/papers/figures/`; routine regenerated figures live in `artifacts/figures/`.
- Experimental raw/reference data stays versioned under `research/data/`.
