Flow Cell
=========

This repo is now organized around finishing
`research/papers/manuscripts/flow-cell-1D.tex` as the first submission-ready
simulation paper. The newer memo and fully 2D work remains in the repo as a
preserved future-paper path rather than the active manuscript target.

Repo Map
--------

- `src/flowcell/`: reusable Python package, including the legacy 1D solver and the preserved memo solver API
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
- `pytest tests/integration/test_memo_flow_cell_integration.py -q`: run the preserved memo-solver integration test
- `pytest -m slow -q`: run the slower solver-backed regression layer
- `make docs`: bootstrap a local docs environment under `artifacts/docs/.venv` if needed and build the Sphinx site into `artifacts/docs/html`
- `make latex`: build `research/papers/manuscripts/flow-cell-1D.tex`
- `make DOC=flow-cell.tex latex`: build the preserved 2D/memo manuscript
- `make latex-force`: force a clean rebuild of the selected manuscript
- `make latexdiff`: build `artifacts/papers/flow-cell-1D-latexdiff.pdf` against `HEAD`
- `make latex DOC=memo-new-linearization.tex`: build a supporting solver note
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

- Primary manuscript: `research/papers/manuscripts/flow-cell-1D.tex`
- Preserved future manuscript: `research/papers/manuscripts/flow-cell.tex`
- Manuscript roles are tracked in [research/papers/manuscripts/README.md](research/papers/manuscripts/README.md).
- The 1D manuscript-facing solver stack is `flowcell.flow_cell` plus:
  - `scripts/run_flow_cell_1d_convergence.py`
  - `scripts/plot_flowcell_1d.py`
  - `scripts/run_flow_cell_1d_diagnostics.py`
  - `scripts/run_flow_cell_1d_suite.sh`
  - `scripts/plot_test_results_1d.py`
  - `research/experiments/compare_to_flow_cell/fit_legacy_1d_results.py`
  - `research/experiments/compare_to_flow_cell/run_legacy_1d.py`
  - `research/experiments/compare_to_flow_cell/compare_legacy_1d.py`
- The preserved memo and 2D path remains available through `flowcell.memo_flow_cell`, `flowcell.flow_cell_2d_petsc`, `scripts/run_memo_manufactured_convergence.py`, `scripts/plot_memo_manufactured.py`, `scripts/run_flow_cell_unstructured_convergence.py`, and `scripts/plot_flowcell.py`.
- The legacy 1D scripts now reserve the historical manuscript filenames for the manuscript-default runs. If you change refinement windows, mesh size, compare-to-experiment settings, or diagnostic settings, the scripts write suffixed artifact names instead of overwriting the paper-ready files.

Figure Reproduction For `flow-cell-1D.tex`
------------------------------------------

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

Active Solver Surface
---------------------

- `flowcell.flow_cell` is the manuscript-facing 1D solver surface for the current submission draft.
- `flowcell.memo_flow_cell` is preserved for the future 2D/memo paper and related solver research.
- `flowcell.flow_cell_2d_petsc` remains the preserved memo reference backend for cross-validation work.
- `flowcell.flow_cell_2d.py` and `flowcell.flow_cell_petsc.py` remain legacy and comparison-only surfaces.
