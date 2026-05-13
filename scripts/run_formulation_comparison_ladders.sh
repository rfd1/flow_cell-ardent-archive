#!/usr/bin/env bash
# Run the 6 new formulation-comparison convergence branches.
# Each (formulation, gas_mobility, varphi) triple runs the full per-degree ladder.
# Sigma diagnostics are recorded up through r=3 to keep cost bounded while
# still giving sigma_min_star at the representative r=3 sample.
set -euo pipefail

cd "$(dirname "$0")/.."
. /dolfinx-env/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

run_ladder () {
    local varphi="$1"
    local formulation="$2"
    local gas="$3"
    local label_suffix="$4"

    # d=1: r in [3, 9]   --refinement-min=3 --refinement-max=10
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=1 --varphi="${varphi}" \
        --refinement-min=3 --refinement-max=10 \
        --formulation="${formulation}" --gas-mobility="${gas}" \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k1"

    # d=2: r in [1, 7]   --refinement-min=1 --refinement-max=8
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=2 --varphi="${varphi}" \
        --refinement-min=1 --refinement-max=8 \
        --formulation="${formulation}" --gas-mobility="${gas}" \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k2"

    # d=3: r in [0, 5]   --refinement-min=0 --refinement-max=6
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=3 --varphi="${varphi}" \
        --refinement-min=0 --refinement-max=6 \
        --formulation="${formulation}" --gas-mobility="${gas}" \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k3"

    # d=4: r in [0, 4]   --refinement-min=0 --refinement-max=5
    python scripts/run_flow_cell_1d_convergence.py \
        --ks=4 --varphi="${varphi}" \
        --refinement-min=0 --refinement-max=5 \
        --formulation="${formulation}" --gas-mobility="${gas}" \
        --sigma-min-diagnostics --sigma-min-refinement-max=3 \
        --sigma-run-label="${label_suffix}-k4"
}

# Branch 3: Kirchhoff + VGM, phi=0.10
run_ladder "0.10" "kirchhoff" "vgm" "kirchhoff-vgm-phi010"
# Branch 4: Kirchhoff + VGM, phi=1.00
run_ladder "1.00" "kirchhoff" "vgm" "kirchhoff-vgm-phi100"
# Branch 5: pressure-saturation + Corey, phi=0.10
run_ladder "0.10" "pressure-saturation" "corey" "ps-corey-phi010"
# Branch 6: pressure-saturation + Corey, phi=1.00
run_ladder "1.00" "pressure-saturation" "corey" "ps-corey-phi100"
# Branch 7: pressure-saturation + VGM, phi=0.10
run_ladder "0.10" "pressure-saturation" "vgm" "ps-vgm-phi010"
# Branch 8: pressure-saturation + VGM, phi=1.00
run_ladder "1.00" "pressure-saturation" "vgm" "ps-vgm-phi100"

echo "[ladders] all branches complete"
