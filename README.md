Flow Cell 1D
============

This repository is focused on the active 1D flow-cell paper:

- `papers/flow-cell-1d/`: LaTeX, `flowcell_1d`, scripts, data, tests, and paper-local artifacts.

Repo Map
--------

- `papers/flow-cell-1d/src/flowcell_1d/`: 1D solver package and utilities.
- `papers/flow-cell-1d/scripts/`: reproduction and plotting entrypoints.
- `papers/flow-cell-1d/experiments/`: analysis workflows.
- `papers/flow-cell-1d/data/`: copied raw/reference data needed by the paper.
- `papers/flow-cell-1d/latex/`: LaTeX source for the paper and supplementary information.
- `papers/flow-cell-1d/artifacts/`: canonical paper-local outputs plus generated rerun outputs.
- `scripts/`: root-level LaTeX helpers.

Common Commands
---------------

- `python -m pip install -e ".[dev]"`: install the 1D package in editable mode.
- `pytest --collect-only -q`: verify test discovery.
- `pytest papers/flow-cell-1d/tests/unit -q`: run the 1D unit suite.
- `make -C papers/flow-cell-1d latex`: build the 1D manuscript.
- `FLOWCELL_1D_DRY_RUN=1 papers/flow-cell-1d/scripts/run_flow_cell_1d_suite.sh`: print the 1D reproduction workflow.
- `make latex`: compatibility target for the default 1D manuscript.
- `make verify-artifacts`: verify manuscript-facing numerical and PDF artifacts.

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

Generated exploratory outputs stay ignored by default. Canonical paper outputs that are directly referenced by the manuscript may be tracked under `papers/flow-cell-1d/artifacts/`; GitHub Actions regenerates and uploads the full artifact bundle on push without committing generated files back to the repo.

Paper Workflows
---------------

- 1D paper: `papers/flow-cell-1d/latex/manuscript_tipm.tex`
- 1D package: `flowcell_1d`
- 1D suite: `papers/flow-cell-1d/scripts/run_flow_cell_1d_suite.sh`
