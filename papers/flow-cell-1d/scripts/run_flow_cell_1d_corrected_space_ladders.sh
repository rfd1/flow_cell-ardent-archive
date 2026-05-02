#!/usr/bin/env bash
# Run corrected-space 1D convergence ladders into an isolated experiment folder.
#
# Defaults:
#   - varphi=0.10
#   - branches: Kirchhoff+VGM and pressure-saturation+VGM
#   - manuscript refinement windows:
#       d=1: N=8, rmin=3, rmax=10
#       d=2: N=8, rmin=1, rmax=8
#       d=3: N=2, rmin=2, rmax=8
#       d=4: N=8, rmin=0, rmax=5
#
# Useful overrides:
#   RUN_ID=my-label ./scripts/run_flow_cell_1d_corrected_space_ladders.sh
#   OUT_ROOT=artifacts/experiments/my-run ./scripts/run_flow_cell_1d_corrected_space_ladders.sh
#   BRANCHES="kirchhoff:vgm" ./scripts/run_flow_cell_1d_corrected_space_ladders.sh
#   VARPHIS="0.10 1.00" ./scripts/run_flow_cell_1d_corrected_space_ladders.sh
#   CGW_GRADIENT_MODEL=neglected ./scripts/run_flow_cell_1d_corrected_space_ladders.sh
#   SIGMA_MAX=3 ./scripts/run_flow_cell_1d_corrected_space_ladders.sh
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

cd "$PROJECT_ROOT"
if [[ -f /dolfinx-env/bin/activate ]]; then
    . /dolfinx-env/bin/activate
fi

export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

RUN_ID="${RUN_ID:-corrected-spaces-$(date +%Y%m%d-%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-artifacts/experiments/flow-cell-1d-corrected-spaces/$RUN_ID}"
BRANCHES="${BRANCHES:-kirchhoff:vgm pressure-saturation:vgm}"
VARPHIS="${VARPHIS:-0.10}"
CGW_GRADIENT_MODEL="${CGW_GRADIENT_MODEL:-full}"
SIGMA_MAX="${SIGMA_MAX:-3}"
DRY_RUN="${DRY_RUN:-0}"
export RUN_ID OUT_ROOT BRANCHES VARPHIS CGW_GRADIENT_MODEL SIGMA_MAX DRY_RUN

python - <<'PY'
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


project_root = Path.cwd()
out_root = project_root / os.environ["OUT_ROOT"]
branches = tuple(os.environ["BRANCHES"].split())
varphis = tuple(float(value) for value in os.environ["VARPHIS"].split())
cgw_gradient_model = os.environ["CGW_GRADIENT_MODEL"]
sigma_max = int(os.environ["SIGMA_MAX"])
dry_run = os.environ.get("DRY_RUN", "0") == "1"

windows = {
    1: {"N": 8, "refinement_min": 3, "refinement_max": 10},
    2: {"N": 8, "refinement_min": 1, "refinement_max": 8},
    3: {"N": 2, "refinement_min": 2, "refinement_max": 8},
    4: {"N": 8, "refinement_min": 0, "refinement_max": 5},
}


def load_script_module(name: str, relative_path: str):
    path = project_root / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = load_script_module(
    "run_flow_cell_1d_convergence_isolated",
    "scripts/run_flow_cell_1d_convergence.py",
)
plot = load_script_module(
    "plot_flowcell_1d_isolated",
    "scripts/plot_flowcell_1d.py",
)

simulation_dir = out_root / "simulations" / "flow-cell-1d"
figure_dir = out_root / "figures" / "flow-cell-1d"
simulation_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)
run.SIMULATION_DIR = simulation_dir
plot.SIMULATION_DIR = simulation_dir
plot.FIGURE_DIR = figure_dir

print(f"[corrected-ladders] output root: {out_root}")
print(f"[corrected-ladders] simulations: {simulation_dir}")
print(f"[corrected-ladders] figures: {figure_dir}")

for branch in branches:
    try:
        formulation, gas_mobility = branch.split(":", 1)
    except ValueError as exc:
        raise ValueError(
            f"Branch {branch!r} must have the form formulation:gas_mobility"
        ) from exc

    for varphi in varphis:
        phi_token = f"phi{int(round(varphi * 100)):03d}"
        cgw_token = "" if cgw_gradient_model == "full" else f"-cgw{cgw_gradient_model}"
        sigma_label = (
            f"corrected-{formulation.replace('-', '')}-{gas_mobility}"
            f"{cgw_token}-{phi_token}"
        )
        all_sigma_rows = []

        print(
            "[corrected-ladders] branch "
            f"formulation={formulation} gas={gas_mobility} "
            f"cgw={cgw_gradient_model} varphi={varphi:0.2f}"
        )
        for degree, window in windows.items():
            print(
                "[corrected-ladders] run "
                f"d={degree} N={window['N']} "
                f"rmin={window['refinement_min']} rmax={window['refinement_max']}"
            )
            if dry_run:
                continue

            output_path, sigma_rows = run.write_convergence_csv(
                N=window["N"],
                k=degree,
                varphi=varphi,
                refinement_min=window["refinement_min"],
                refinement_max=window["refinement_max"],
                sigma_min_diagnostics=True,
                sigma_min_refinement_max=sigma_max,
                sigma_run_label=sigma_label,
                formulation=formulation,
                gas_mobility=gas_mobility,
                cgw_gradient_model=cgw_gradient_model,
            )
            all_sigma_rows.extend(sigma_rows)
            print(f"[corrected-ladders] wrote {output_path}")

            plot.build_manuscript_plots(
                ks=(degree,),
                N=window["N"],
                varphi=varphi,
                refinement_min=window["refinement_min"],
                refinement_max=window["refinement_max"],
                formulation=formulation,
                gas_mobility=gas_mobility,
                cgw_gradient_model=cgw_gradient_model,
            )

        if dry_run:
            continue

        sigma_rows_by_N = {}
        for row in all_sigma_rows:
            sigma_rows_by_N.setdefault(int(row["N"]), []).append(row)
        for N_value, sigma_rows in sorted(sigma_rows_by_N.items()):
            summary_path = run.write_sigma_summary(
                sigma_rows,
                N=N_value,
                varphi=varphi,
                label=sigma_label,
            )
            print(f"[corrected-ladders] wrote {summary_path}")

print("[corrected-ladders] complete")
PY
