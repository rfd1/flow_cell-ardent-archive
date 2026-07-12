# CLAUDE.md

Read `AGENTS.md` for workflow, manuscript-writing, and verification rules.

## Where commands must run

The FEM solver stack (dolfinx, petsc4py, gmsh, multiphenicsx) and TeX Live
exist only inside the devcontainer, not on the host. In Claude Code on the
web the container is started automatically by `.claude/hooks/session-start.sh`.
Run anything that imports the solver stack, runs tests, or builds LaTeX
through it:

- `./tools/devcontainer.sh exec pytest tests/unit -q`
- `./tools/devcontainer.sh exec make verify-artifacts`
- `./tools/devcontainer.sh exec make latex` (and `make latex-si`)
- `./tools/devcontainer.sh exec bash -c '...'` for compound commands

`exec` runs in `/workspace-flowcell` (this repo, bind-mounted), so host-side
edits are immediately visible inside the container. In this sandbox commands
run as root, matching the root-owned checkout (locally they run as `vscode`).

Keep git operations on the host: the sandbox's credentials and git proxy
exist only there.

If a command fails because the container is not running, run
`./tools/devcontainer.sh up`; `./tools/devcontainer.sh status` diagnoses
daemon/image/container state.
