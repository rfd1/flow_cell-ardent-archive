Flow Cell 1D TIPM Submission
============================

This repository is focused on one submission goal: prepare
`latex/manuscript_tipm.tex` for *Transport in Porous Media*.

Repo Map
--------

- `latex/`: manuscript, supplementary information, notes, and bibliography.
- `src/flowcell_1d/`: Python package used by the manuscript computations and checks.
- `scripts/`: manuscript artifact, plotting, verification, and LaTeX helper entrypoints.
- `experiments/`: calibration/legacy-data workflows still used by manuscript artifacts.
- `data/`: raw/reference data needed by the active paper workflows.
- `assets/`: editable figure sources and non-submission source images.
- `artifacts/`: first-class manuscript outputs and source data needed to verify them.
- `tasks/`: local planning and review notes.

Common Commands
---------------

- `python -m pip install -e ".[dev]"`: install the package in editable mode.
- `pytest --collect-only -q`: verify test discovery.
- `pytest tests/unit -q`: run the unit suite.
- `make latex`: build `latex/manuscript_tipm.tex`.
- `make latex-si`: build `latex/supplementary_information.tex`.
- `make latexdiff`: build a diff PDF against `LATEXDIFF_BASE` (default `HEAD`).
- `make verify-artifacts`: check manuscript-facing PDFs, figures, tables, inline values, and source CSVs.
- `make update-artifacts`: regenerate the manuscript-facing artifact bundle.
- `make suite-dry-run`: print the legacy broad 1D reproduction workflow without solver work.

Devcontainer Without VS Code
----------------------------

The `.devcontainer/` image (DOLFINx v0.10.0 + PETSc + multiphenicsx + TeX
Live) is also usable from a plain terminal: `tools/devcontainer.sh` drives
the same `docker-compose.yml` service that VS Code attaches to.

For a VS-Code-terminal-like experience, put the forwarding shims on PATH:

    export PATH="$PWD/.devcontainer/cli-bin:$PATH"

then `python`/`python3`, `pytest`, `pip`, `mpirun`, `flake8`, `make`,
`latexmk`, `latexdiff`, `gmsh`, and `ipython` invoked from anywhere inside
the checkout transparently run inside the devcontainer (starting it on
demand), with the working directory preserved — the container mounts the
checkout at its host path in addition to `/workspace-flowcell`. Outside the
checkout the same commands fall back to the host tools. Environment
variables the repo's tooling understands (`FORCE`, `FLOWCELL_*`, `LATEX*`,
`SIGMA_LABEL`, `DOC`, `SI_DOC`, …) are forwarded across the container
boundary; export others via `tools/devcontainer.sh exec bash -c 'VAR=… cmd'`.

The wrapper itself:

- `./tools/devcontainer.sh up`: build the image if needed and start the
  container.
- `./tools/devcontainer.sh exec CMD [ARGS...]`: run one command in the
  container, e.g. `./tools/devcontainer.sh exec pytest tests/unit -q`.
  Commands run as the `vscode` user, or as `root` when the checkout is
  root-owned (CI-like sandboxes); override with `DEVCONTAINER_EXEC_USER`.
- `./tools/devcontainer.sh shell`: interactive shell in the container.
- `./tools/devcontainer.sh status` / `down`: inspect or stop it.

Claude Code on the web sessions bring the container up automatically through
the `.claude/hooks/session-start.sh` SessionStart hook, and get the shims on
PATH, so `python3 -c 'import dolfinx'` or `pytest tests/unit -q` work
directly there. Inside that sandbox the script also bootstraps Docker
itself: it starts `dockerd`, pulls through `mirror.gcr.io` (the egress
policy blocks Docker Hub's blob CDN), and stages the sandbox's
TLS-interception CA into `.devcontainer/extra-certs/` so image builds can
reach apt, PyPI, and GitHub.

Manuscript Artifact Workflow
----------------------------

The active manuscript source is `latex/manuscript_tipm.tex`.
The supplementary diagnostics and proof material are in
`latex/supplementary_information.tex`.

The manuscript-facing numerical workflow is:

```bash
FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
make verify-artifacts
make latex
make latex-si
```

`run_flow_cell_1d_manuscript_artifacts.sh` regenerates the selected C2
dry-end capped VGM convergence ladders, Kirchhoff-transform plot,
supplementary convergence and flux-diagnostic figures, sigma-min summary CSVs,
the final capped relative-w10 parameter-identification artifacts, copied
model-selection evidence, and the compiled PDFs.

For faster audits, `make verify-artifacts` is non-solving: it checks that the
current TeX, CSVs, generated figures, inline numerical values, and PDFs agree
with the artifact contracts.

Artifact Policy
---------------

Canonical paper outputs that are directly referenced by the manuscript or
needed by the verifier may be tracked under `artifacts/`. Exploratory runs,
temporary solver output, LaTeX intermediates, caches, and broad regenerated
bundles stay ignored, preferably under `scratch/` or ignored subdirectories.

The GitHub workflow should run tests and the non-solving verifier. It should
not regenerate or upload heavyweight paper artifact bundles.
