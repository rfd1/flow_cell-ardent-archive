#!/usr/bin/env sh
set -eu

. /dolfinx-env/bin/activate

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OUTPUT_DIR="$PROJECT_ROOT/artifacts/simulations"

mkdir -p "$OUTPUT_DIR"

for i in 1 2 3 4
do
    PYTHONPATH="$SCRIPT_DIR:$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
      python3 -u -c "import run_flow_cell_unstructured_convergence as m; m.test_unstructured(k=${i})" \
      > "$OUTPUT_DIR/test-results-k${i}.txt" 2>&1
done
