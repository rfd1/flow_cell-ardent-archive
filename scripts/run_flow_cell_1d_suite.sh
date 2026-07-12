#!/usr/bin/env sh
set -eu

if [ -f /dolfinx-env/bin/activate ]; then
    . /dolfinx-env/bin/activate
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
COMPARE_DIR="$PROJECT_ROOT/experiments/compare_to_flow_cell"

export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HDF5_USE_FILE_LOCKING=FALSE

KS=${FLOWCELL_1D_KS:-1,2,3,4}
DRY_RUN=${FLOWCELL_1D_DRY_RUN:-0}

run_python() {
    script_path=$1
    shift
    printf '%s' "[flow-cell-1d-suite] python3 -u $script_path"
    for arg in "$@"
    do
        printf ' %s' "$arg"
    done
    printf '\n'
    if [ "$DRY_RUN" = "1" ]; then
        return 0
    fi
    python3 -u "$script_path" "$@"
}

printf '%s\n' "[flow-cell-1d-suite] Starting active manuscript_tipm.tex workflow"

run_python "$SCRIPT_DIR/run_flow_cell_1d_diagnostics.py" --ks "$KS"
run_python "$SCRIPT_DIR/plot_test_results_1d.py" --ks "$KS"

run_python "$SCRIPT_DIR/run_flow_cell_1d_convergence.py" --ks "$KS"
run_python "$SCRIPT_DIR/plot_flowcell_1d.py" --ks "$KS"

run_python "$COMPARE_DIR/fit_legacy_1d_results.py"
run_python "$COMPARE_DIR/run_legacy_1d.py"
run_python "$COMPARE_DIR/compare_legacy_1d.py"

printf '%s\n' "[flow-cell-1d-suite] Completed active manuscript_tipm.tex workflow"
