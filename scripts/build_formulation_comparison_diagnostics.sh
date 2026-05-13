#!/usr/bin/env bash
# Generate fit-diagnostics CSVs for each of the eight branches in the
# formulation-comparison study by invoking scripts/plot_flowcell_1d.py
# with matching --formulation, --gas-mobility, and per-degree windows.
set -euo pipefail

cd "$(dirname "$0")/.."
. /dolfinx-env/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

run_diagnostics () {
    local varphi="$1"
    local formulation="$2"
    local gas="$3"

    python scripts/plot_flowcell_1d.py \
        --ks=1 --varphi="${varphi}" \
        --refinement-min=3 --refinement-max=10 \
        --formulation="${formulation}" --gas-mobility="${gas}"
    python scripts/plot_flowcell_1d.py \
        --ks=2 --varphi="${varphi}" \
        --refinement-min=1 --refinement-max=8 \
        --formulation="${formulation}" --gas-mobility="${gas}"
    python scripts/plot_flowcell_1d.py \
        --ks=3 --varphi="${varphi}" \
        --refinement-min=0 --refinement-max=6 \
        --formulation="${formulation}" --gas-mobility="${gas}"
    python scripts/plot_flowcell_1d.py \
        --ks=4 --varphi="${varphi}" \
        --refinement-min=0 --refinement-max=5 \
        --formulation="${formulation}" --gas-mobility="${gas}"
}

# Existing baselines (already plotted before; rerunning is harmless).
run_diagnostics "0.10" "kirchhoff" "corey"
run_diagnostics "1.00" "kirchhoff" "corey"
# New branches.
run_diagnostics "0.10" "kirchhoff" "vgm"
run_diagnostics "1.00" "kirchhoff" "vgm"
run_diagnostics "0.10" "pressure-saturation" "corey"
run_diagnostics "1.00" "pressure-saturation" "corey"
run_diagnostics "0.10" "pressure-saturation" "vgm"
run_diagnostics "1.00" "pressure-saturation" "vgm"

echo "[diagnostics] all branches done"
