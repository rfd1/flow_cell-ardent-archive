# CLAUDE.md

Read `AGENTS.md` for workflow, manuscript-writing, and verification rules.

## Where commands run

The FEM solver stack (dolfinx, petsc4py, gmsh, multiphenicsx) and TeX Live
exist only inside the devcontainer, not on the host. In Claude Code on the
web the container is started automatically by `.claude/hooks/session-start.sh`,
and `.devcontainer/cli-bin` is on PATH: `python`/`python3`, `pytest`, `pip`,
`mpirun`, `flake8`, `make`, `latexmk`, `latexdiff`, `gmsh`, and `ipython`
invoked from inside the repo are forwarded into the container transparently,
with the working directory preserved. So just run, from the repo:

- `pytest tests/unit -q`
- `make verify-artifacts`
- `make latex` (and `make latex-si`)
- `python3 scripts/<script>.py ...`

The checkout is bind-mounted into the container at its host path (plus
`/workspace-flowcell`), so host-side edits are immediately visible and repo
paths mean the same thing on both sides. Environment variables the repo's
tooling understands (`FORCE`, `FLOWCELL_*`, `LATEX*`, `SIGMA_LABEL`, `DOC`,
`SI_DOC`, …) are forwarded across the container boundary; for anything else
use `./tools/devcontainer.sh exec bash -c 'VAR=… cmd'`. In this sandbox
in-container commands run as root, matching the root-owned checkout (locally
they run as `vscode`).

Outside the repo directory the same command names fall back to the host
tools, which do NOT have the solver stack — run solver/test/LaTeX work from
inside the repo.

Keep git operations on the host: the sandbox's credentials and git proxy
exist only there.

If forwarding fails because the container is not running, run
`./tools/devcontainer.sh up`; `./tools/devcontainer.sh status` diagnoses
daemon/image/container state, and `./tools/devcontainer.sh shell` gives an
interactive in-container shell.
