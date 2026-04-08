#!/usr/bin/env sh
set -eu

. /dolfinx-env/bin/activate

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OUTPUT_DIR="$PROJECT_ROOT/artifacts/simulations/flow-cell-1d"

mkdir -p "$OUTPUT_DIR"
export HDF5_USE_FILE_LOCKING=FALSE

for i in 1 2 3 4
do
    PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
      python3 -u "$SCRIPT_DIR/run_flow_cell_1d_convergence.py" --ks "${i}" \
      > "$OUTPUT_DIR/test-results-k${i}.txt" 2>&1
done
