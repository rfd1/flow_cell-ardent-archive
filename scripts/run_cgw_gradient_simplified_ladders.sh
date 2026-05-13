#!/usr/bin/env bash
# Run the cgw-gradient simplified 1D convergence ladders into an isolated folder.
#
# Defaults:
#   - cgw models: neglected and full baseline
#   - branches: Kirchhoff+VGM and pressure-saturation+VGM
#   - varphi values: 0.10 and 1.00
#   - manuscript refinement windows:
#       d=1: N=8, rmin=3, rmax=10
#       d=2: N=8, rmin=1, rmax=8
#       d=3: N=2, rmin=2, rmax=8
#       d=4: N=8, rmin=0, rmax=5
#
# Useful overrides:
#   RUN_ID=my-label ./scripts/run_cgw_gradient_simplified_ladders.sh
#   CGW_GRADIENT_MODELS="neglected" ./scripts/run_cgw_gradient_simplified_ladders.sh
#   BRANCHES="kirchhoff:vgm" ./scripts/run_cgw_gradient_simplified_ladders.sh
#   VARPHIS="0.10" ./scripts/run_cgw_gradient_simplified_ladders.sh
#   DRY_RUN=1 ./scripts/run_cgw_gradient_simplified_ladders.sh
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

cd "$PROJECT_ROOT"
if [[ -f /dolfinx-env/bin/activate ]]; then
    . /dolfinx-env/bin/activate
fi

export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

RUN_ID="${RUN_ID:-cgw-gradient-$(date +%Y%m%d-%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-artifacts/experiments/flow-cell-1d-cgw-gradient-neglected/$RUN_ID}"
BRANCHES="${BRANCHES:-kirchhoff:vgm pressure-saturation:vgm}"
VARPHIS="${VARPHIS:-0.10 1.00}"
CGW_GRADIENT_MODELS="${CGW_GRADIENT_MODELS:-neglected full}"
SIGMA_MAX="${SIGMA_MAX:-3}"
DRY_RUN="${DRY_RUN:-0}"
export RUN_ID OUT_ROOT BRANCHES VARPHIS CGW_GRADIENT_MODELS SIGMA_MAX DRY_RUN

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
cgw_models = tuple(value for value in os.environ["CGW_GRADIENT_MODELS"].split() if value)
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
    "run_flow_cell_1d_convergence_cgw",
    "scripts/run_flow_cell_1d_convergence.py",
)
plot = load_script_module(
    "plot_flowcell_1d_cgw",
    "scripts/plot_flowcell_1d.py",
)

simulation_dir = out_root / "simulations" / "flow-cell-1d"
figure_dir = out_root / "figures" / "flow-cell-1d"
simulation_dir.mkdir(parents=True, exist_ok=True)
figure_dir.mkdir(parents=True, exist_ok=True)
run.SIMULATION_DIR = simulation_dir
plot.SIMULATION_DIR = simulation_dir
plot.FIGURE_DIR = figure_dir

print(f"[cgw-ladders] output root: {out_root}")
print(f"[cgw-ladders] simulations: {simulation_dir}")
print(f"[cgw-ladders] figures: {figure_dir}")

for cgw_model in cgw_models:
    for branch in branches:
        try:
            formulation, gas_mobility = branch.split(":", 1)
        except ValueError as exc:
            raise ValueError(
                f"Branch {branch!r} must have the form formulation:gas_mobility"
            ) from exc

        for varphi in varphis:
            phi_token = f"phi{int(round(varphi * 100)):03d}"
            sigma_label = (
                f"cgw-{cgw_model}-{formulation.replace('-', '')}-"
                f"{gas_mobility}-{phi_token}"
            )
            all_sigma_rows = []

            print(
                "[cgw-ladders] branch "
                f"cgw={cgw_model} formulation={formulation} "
                f"gas={gas_mobility} varphi={varphi:0.2f}"
            )
            for degree, window in windows.items():
                print(
                    "[cgw-ladders] run "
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
                    cgw_gradient_model=cgw_model,
                )
                all_sigma_rows.extend(sigma_rows)
                print(f"[cgw-ladders] wrote {output_path}")

                plot.build_manuscript_plots(
                    ks=(degree,),
                    N=window["N"],
                    varphi=varphi,
                    refinement_min=window["refinement_min"],
                    refinement_max=window["refinement_max"],
                    formulation=formulation,
                    gas_mobility=gas_mobility,
                    cgw_gradient_model=cgw_model,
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
                print(f"[cgw-ladders] wrote {summary_path}")

print("[cgw-ladders] complete")
PY

if [[ "$DRY_RUN" != "1" ]]; then
    python scripts/aggregate_cgw_gradient_simplified.py \
        --simulation-dir "$OUT_ROOT/simulations/flow-cell-1d" \
        --out "$OUT_ROOT/cgw-gradient-simplified-report.md" \
        --varphis "$VARPHIS" \
        --cgw-gradient-models "$CGW_GRADIENT_MODELS"
fi
