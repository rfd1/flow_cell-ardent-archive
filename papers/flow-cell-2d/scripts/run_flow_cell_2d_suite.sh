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

DRY_RUN=${FLOWCELL_2D_DRY_RUN:-0}
MEMO_KS=${FLOWCELL_2D_MEMO_KS:-1}
MEMO_REFINEMENT_MIN=${FLOWCELL_2D_MEMO_REFINEMENT_MIN:-0}
MEMO_REFINEMENT_MAX=${FLOWCELL_2D_MEMO_REFINEMENT_MAX:-3}

run_python() {
    script_path=$1
    shift
    printf '%s' "[flow-cell-2d-suite] python3 -u $script_path"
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

run_sh() {
    script_path=$1
    shift
    printf '%s' "[flow-cell-2d-suite] sh $script_path"
    for arg in "$@"
    do
        printf ' %s' "$arg"
    done
    printf '\n'
    if [ "$DRY_RUN" = "1" ]; then
        FLOWCELL_2D_DRY_RUN=1 sh "$script_path" "$@"
        return 0
    fi
    sh "$script_path" "$@"
}

printf '%s\n' "[flow-cell-2d-suite] Starting active flow-cell.tex workflow"

run_sh "$SCRIPT_DIR/run_convergence_suite.sh"
run_python "$SCRIPT_DIR/run_memo_manufactured_convergence.py" \
    --kind frozen \
    --ks "$MEMO_KS" \
    --refinement-min "$MEMO_REFINEMENT_MIN" \
    --refinement-max "$MEMO_REFINEMENT_MAX"
run_python "$SCRIPT_DIR/plot_memo_manufactured.py" --kind frozen --ks "$MEMO_KS"
run_python "$COMPARE_DIR/run.py"
run_python "$COMPARE_DIR/compare.py"

printf '%s\n' "[flow-cell-2d-suite] Completed active flow-cell.tex workflow"
