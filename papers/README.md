# Paper Project Inventory

- `flow-cell-1d/`: active 1D submission project.

The active project is self-contained:

- `latex/`: manuscript source.
- `src/`: paper-local Python package.
- `scripts/`: reproduction and plotting entrypoints.
- `experiments/`: analysis workflows.
- `data/`: raw/reference data required by the project.
- `figures/`: tracked source figures.
- `artifacts/`: canonical and generated paper outputs.
- `artifacts/MANIFEST.md`: paper-local artifact policy and tracked-output list.

Build commands:

- `make -C papers/flow-cell-1d latex`
- `make latex` from the repo root remains a compatibility wrapper for the 1D paper.
- `make suite-flow-cell-1d-dry-run` prints the paper reproduction commands without running solver jobs.
