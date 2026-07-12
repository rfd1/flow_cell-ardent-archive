#!/bin/bash
set -euo pipefail

# SessionStart hook for Claude Code on the web: bring up the repo devcontainer
# so solver, test, and LaTeX commands run in the same environment VS Code
# users get. No-op outside the remote sandbox. See tools/devcontainer.sh.

if [[ "${CLAUDE_CODE_REMOTE:-}" != "true" ]]; then
    exit 0
fi

REPO_ROOT="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOG_FILE="/var/log/flowcell-devcontainer-up.log"

if "${REPO_ROOT}/tools/devcontainer.sh" up >"${LOG_FILE}" 2>&1; then
    # Put the forwarding shims (python3, pytest, make, ... into the
    # container) on PATH for every shell of this session.
    if [[ -n "${CLAUDE_ENV_FILE:-}" ]]; then
        path_line="export PATH=\"${REPO_ROOT}/.devcontainer/cli-bin:\${PATH}\""
        grep -qsxF "${path_line}" "${CLAUDE_ENV_FILE}" || \
            printf '%s\n' "${path_line}" >> "${CLAUDE_ENV_FILE}"
    fi
    echo "The Flow Cell devcontainer is running: the same image the VS Code devcontainer uses (DOLFINx v0.10.0 + PETSc + multiphenicsx + TeX Live)."
    echo "The FEM/solver stack exists only inside that container, but python3/python/pytest/pip/mpirun/flake8/make/latexmk/gmsh/ipython invoked from inside this repo are forwarded into it automatically (via .devcontainer/cli-bin on PATH), so from the repo root just run e.g.:"
    echo "  python3 -c 'import dolfinx, multiphenicsx'"
    echo "  pytest tests/unit -q"
    echo "  make verify-artifacts"
    echo "Container control (shell/status/down): ./tools/devcontainer.sh"
else
    status=$?
    echo "WARNING: devcontainer startup failed (exit ${status}). Last lines of ${LOG_FILE}:"
    tail -n 20 "${LOG_FILE}" 2>/dev/null || true
    echo "Diagnose with ./tools/devcontainer.sh status; the full log is at ${LOG_FILE}."
fi
