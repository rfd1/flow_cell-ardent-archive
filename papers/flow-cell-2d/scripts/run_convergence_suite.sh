#!/usr/bin/env sh
set -eu

if [ -f /dolfinx-env/bin/activate ]; then
    . /dolfinx-env/bin/activate
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OUTPUT_DIR="$PROJECT_ROOT/artifacts/simulations"
KS=${FLOWCELL_2D_KS:-1,2,3,4}
DRY_RUN=${FLOWCELL_2D_DRY_RUN:-0}

mkdir -p "$OUTPUT_DIR"

for i in $(printf '%s' "$KS" | tr ',' ' ')
do
    printf '%s\n' "[flow-cell-2d-convergence] python3 -u $SCRIPT_DIR/run_flow_cell_unstructured_convergence.py --ks ${i}"
    if [ "$DRY_RUN" = "1" ]; then
        continue
    fi
    PYTHONPATH="$SCRIPT_DIR:$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
        python3 -u "$SCRIPT_DIR/run_flow_cell_unstructured_convergence.py" --ks "${i}" \
        > "$OUTPUT_DIR/test-results-k${i}.txt" 2>&1
done
