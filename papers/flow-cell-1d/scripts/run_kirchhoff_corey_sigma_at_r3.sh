#!/usr/bin/env bash
# Sample sigma_min* at r=3 for the Kirchhoff+Corey baseline at both
# varphi values, using the formulation-comparison labelling convention
# so scripts/aggregate_formulation_comparison.py can find the values.
set -euo pipefail

cd "$(dirname "$0")/.."
. /dolfinx-env/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

run_sigma_sample () {
    local varphi="$1"
    local label_suffix="$2"

    # d=1
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=1 --varphi="${varphi}" \
        --refinement-min=3 --refinement-max=10 \
        --formulation=kirchhoff --gas-mobility=corey \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k1"
    # d=2
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=2 --varphi="${varphi}" \
        --refinement-min=1 --refinement-max=8 \
        --formulation=kirchhoff --gas-mobility=corey \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k2"
    # d=3
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=3 --varphi="${varphi}" \
        --refinement-min=0 --refinement-max=6 \
        --formulation=kirchhoff --gas-mobility=corey \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k3"
    # d=4
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=4 --varphi="${varphi}" \
        --refinement-min=0 --refinement-max=5 \
        --formulation=kirchhoff --gas-mobility=corey \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k4"
}

run_sigma_sample "0.10" "kirchhoff-corey-phi010"
run_sigma_sample "1.00" "kirchhoff-corey-phi100"

echo "[sigma-baseline] done"
