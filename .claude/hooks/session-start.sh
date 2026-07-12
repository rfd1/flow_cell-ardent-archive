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
    echo "The Flow Cell devcontainer is running: the same image the VS Code devcontainer uses (DOLFINx v0.10.0 + PETSc + multiphenicsx + TeX Live)."
    echo "The FEM/solver stack only exists inside that container, so run repo commands through it, e.g.:"
    echo "  ./tools/devcontainer.sh exec pytest tests/unit -q"
    echo "  ./tools/devcontainer.sh exec make verify-artifacts"
    echo "  ./tools/devcontainer.sh exec make latex"
else
    status=$?
    echo "WARNING: devcontainer startup failed (exit ${status}). Last lines of ${LOG_FILE}:"
    tail -n 20 "${LOG_FILE}" 2>/dev/null || true
    echo "Diagnose with ./tools/devcontainer.sh status; the full log is at ${LOG_FILE}."
fi
