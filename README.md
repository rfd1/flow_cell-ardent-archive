Flow Cell
=========

This repository is organized around two self-contained paper projects:

- `papers/flow-cell-1d/`: the active 1D flow-cell paper, including LaTeX, `flowcell_1d`, scripts, data, tests, and paper-local artifacts.
- `papers/flow-cell-2d/`: the preserved 2D/memo extension, including LaTeX, `flowcell_2d`, scripts, data, tests, and paper-local artifacts.
- `papers/archive/`: old manuscripts, slides, notes, and superseded helper material.

Repo Map
--------

- `papers/flow-cell-1d/src/flowcell_1d/`: 1D solver package and utilities.
- `papers/flow-cell-2d/src/flowcell_2d/`: 2D/memo solver package and utilities.
- `papers/*/scripts/`: paper-specific reproduction and plotting entrypoints.
- `papers/*/experiments/`: paper-specific analysis workflows.
- `papers/*/data/`: copied raw/reference data needed by that paper.
- `papers/*/latex/`: LaTeX source for the paper.
- `papers/*/artifacts/`: canonical paper-local outputs plus generated rerun outputs.
- `papers/archive/notes/`: superseded planning notes and historical review material.
- `scripts/`: root-level build wrappers for LaTeX/docs compatibility.
- `docs/`: Sphinx source for repo guides and API reference.

Common Commands
---------------

- `python -m pip install -e ".[dev]"`: install both paper packages in editable mode.
- `pytest --collect-only -q`: verify test discovery.
- `pytest papers/flow-cell-1d/tests/unit -q`: run the 1D unit suite.
- `pytest papers/flow-cell-2d/tests/unit -q`: run the 2D/memo unit suite.
- `make -C papers/flow-cell-1d latex`: build the 1D manuscript.
- `make -C papers/flow-cell-2d latex`: build the 2D/memo manuscript.
- `FLOWCELL_1D_DRY_RUN=1 papers/flow-cell-1d/scripts/run_flow_cell_1d_suite.sh`: print the 1D reproduction workflow.
- `make suite-flow-cell-2d-dry-run`: print the 2D/memo reproduction workflow.
- `make latex`: compatibility target for the default 1D manuscript.
- `make latex-flow-cell-2d`: compatibility target for the 2D/memo manuscript.
- `make docs`: build the Sphinx site into `artifacts/docs/html`.

1D Numerical Manuscript Artifacts
---------------------------------

The current 1D manuscript lives at `papers/flow-cell-1d/latex/manuscript_tipm.tex`.
The detailed numerical diagnostics and proof material live in
`papers/flow-cell-1d/latex/supplementary_information.tex`.
The manuscript-facing numerical workflow is:

```bash
cd papers/flow-cell-1d
FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
make verify-artifacts
make latex
```

`run_flow_cell_1d_manuscript_artifacts.sh` regenerates the rational
gas-mobility convergence ladders and supplementary convergence figures, the
sigma-min summary and trace CSVs used by the SI table, the staged VGM-tail
diagnostic used by the SI, the rational gas-mobility profile and
parameter-identification artifacts, and the compiled PDFs. For faster audits,
`make verify-artifacts` is non-solving: it checks that the current TeX, CSVs,
generated figures, inline numerical values, and PDFs agree with the artifact
contracts.

Artifact Policy
---------------

Generated exploratory outputs stay ignored by default. Canonical paper outputs that are directly referenced by a manuscript may be tracked under `papers/*/artifacts/`; GitHub Actions regenerates and uploads the full artifact bundle on push without committing generated files back to the repo.

Paper Workflows
---------------

- 1D paper: `papers/flow-cell-1d/latex/manuscript_tipm.tex`
- 1D package: `flowcell_1d`
- 1D suite: `papers/flow-cell-1d/scripts/run_flow_cell_1d_suite.sh`
- 2D/memo paper: `papers/flow-cell-2d/latex/flow-cell.tex`
- 2D/memo package: `flowcell_2d`
- 2D/memo suite: `papers/flow-cell-2d/scripts/run_flow_cell_2d_suite.sh`
