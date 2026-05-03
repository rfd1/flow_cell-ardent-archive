#!/usr/bin/env bash
# Regenerate the data-derived artifacts used by latex/flow-cell-1D.tex.
#
# This is the manuscript-facing workflow, not the legacy broad suite. It writes
# the exact VGM/per-degree-window convergence figures, the sigma-min summaries,
# the final relative-w10 VGM parameter-identification artifacts, and the PDF.
#
# Useful controls:
#   FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_CONVERGENCE=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_PARAMID=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_LATEX=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_VERIFY=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

cd "$PROJECT_ROOT"
if [[ -f /dolfinx-env/bin/activate ]]; then
    . /dolfinx-env/bin/activate
fi

export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

FORCE="${FORCE:-0}"
RUN_CONVERGENCE="${RUN_CONVERGENCE:-1}"
RUN_PARAMID="${RUN_PARAMID:-1}"
RUN_LATEX="${RUN_LATEX:-1}"
RUN_VERIFY="${RUN_VERIFY:-1}"
SIGMA_LABEL="${SIGMA_LABEL:-manuscript-kirchhoff-vgm-phi010}"
export SIGMA_LABEL

SIM_DIR="$PROJECT_ROOT/artifacts/simulations/flow-cell-1d"
FIG_DIR="$PROJECT_ROOT/artifacts/figures/flow-cell-1d"
COMPARE_SIM_DIR="$SIM_DIR/compare_to_flow_cell"
COMPARE_FIG_DIR="$FIG_DIR/compare_to_flow_cell"
mkdir -p "$SIM_DIR" "$FIG_DIR" "$COMPARE_SIM_DIR" "$COMPARE_FIG_DIR"

remove_if_force() {
    if [[ "$FORCE" != "1" ]]; then
        return 0
    fi
    for path in "$@"; do
        rm -f -- "$path"
    done
}

remove_glob_if_force() {
    if [[ "$FORCE" != "1" ]]; then
        return 0
    fi
    local matches=()
    shopt -s nullglob
    matches=("$@")
    shopt -u nullglob
    if ((${#matches[@]})); then
        rm -f -- "${matches[@]}"
    fi
}

if [[ "$RUN_CONVERGENCE" = "1" ]]; then
    remove_glob_if_force \
        "$SIM_DIR"/sigma-min-summary-flowcell-phi=0.10-N=*-label="$SIGMA_LABEL".csv \
        "$SIM_DIR"/sigma-min-trace-flowcell-phi=0.10-k=*-label="$SIGMA_LABEL".csv

    python3 - <<'PY'
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


project_root = Path.cwd()
sigma_label = os.environ["SIGMA_LABEL"]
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


run = load_script_module("run_flow_cell_1d_convergence_manuscript", "scripts/run_flow_cell_1d_convergence.py")
plot = load_script_module("plot_flowcell_1d_manuscript", "scripts/plot_flowcell_1d.py")

all_sigma_rows = []
for degree, window in windows.items():
    print(
        "[manuscript-artifacts] convergence "
        f"d={degree} N={window['N']} "
        f"rmin={window['refinement_min']} rmax={window['refinement_max']}",
        flush=True,
    )
    output_path, sigma_rows = run.write_convergence_csv(
        N=window["N"],
        k=degree,
        varphi=0.10,
        refinement_min=window["refinement_min"],
        refinement_max=window["refinement_max"],
        sigma_min_diagnostics=True,
        sigma_run_label=sigma_label,
        formulation="kirchhoff",
        gas_mobility="vgm",
        cgw_gradient_model="full",
    )
    all_sigma_rows.extend(sigma_rows)
    print(f"[manuscript-artifacts] wrote {output_path}", flush=True)
    plot.build_manuscript_plots(
        ks=(degree,),
        N=window["N"],
        varphi=0.10,
        refinement_min=window["refinement_min"],
        refinement_max=window["refinement_max"],
        formulation="kirchhoff",
        gas_mobility="vgm",
        cgw_gradient_model="full",
    )

sigma_rows_by_N = {}
for row in all_sigma_rows:
    sigma_rows_by_N.setdefault(int(row["N"]), []).append(row)
for N_value, sigma_rows in sorted(sigma_rows_by_N.items()):
    summary_path = run.write_sigma_summary(
        sigma_rows,
        N=N_value,
        varphi=0.10,
        label=sigma_label,
    )
    print(f"[manuscript-artifacts] wrote {summary_path}", flush=True)
PY
fi

if [[ "$RUN_PARAMID" = "1" ]]; then
    remove_if_force \
        "$COMPARE_SIM_DIR/fit-results-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-starts-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-residuals-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-results-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-legacy-1d-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-legacy-1d-vgm-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/results-corey-relative-w10-final-smooth.csv" \
        "$COMPARE_SIM_DIR/results-vgm-relative-w10-final-smooth.csv" \
        "$COMPARE_SIM_DIR/results-vgm-relative-w10-final.csv" \
        "$FIG_DIR/parameter-identification-results-vgm-relative-w10-final.png" \
        "$FIG_DIR/s-out-results-vgm-relative-w10-final.png" \
        "$COMPARE_FIG_DIR/figure10-relative-w10-bounded-refit.png"

    python3 -u experiments/compare_to_flow_cell/run_relative_bounded_refit.py \
        --output-suffix relative-w10-final \
        --optimizer-method ReducedScalar \
        --maxfev-per-start 80 \
        --corey-k-bounds 0.4 0.9 \
        --corey-pi-bounds 0.7 1.5 \
        --corey-start 0.7629716515 0.7659014718 \
        --corey-start 0.70 0.70 \
        --corey-start 0.80 0.70 \
        --corey-start 0.70 0.85 \
        --corey-start 0.90 0.80 \
        --vgm-k-bounds 0.60 1.05 \
        --vgm-pi-bounds 0.55 0.85 \
        --vgm-start 0.80 0.70 \
        --vgm-start 0.95 0.70 \
        --vgm-start 0.80 0.60 \
        --vgm-start 0.80 0.80 \
        --vgm-start 0.65 0.70 \
        --vgm-start 0.90 0.68 \
        --vgm-start 0.75 0.72 \
        --vgm-start 0.85 0.68

    python3 -u experiments/compare_to_flow_cell/run_legacy_1d.py \
        --gas-mobility vgm \
        --fit-file "$COMPARE_SIM_DIR/fit-legacy-1d-vgm-relative-w10-final.json" \
        --results-file "$COMPARE_SIM_DIR/results-vgm-relative-w10-final.csv"

    python3 -u experiments/compare_to_flow_cell/compare_legacy_1d.py \
        --results-file "$COMPARE_SIM_DIR/results-vgm-relative-w10-final.csv"
fi

if [[ "$RUN_LATEX" = "1" ]]; then
    LATEX_FORCE_REBUILD=1 make latex-force
fi

if [[ "$RUN_VERIFY" = "1" ]]; then
    python3 scripts/verify_manuscript_artifacts.py --sigma-label "$SIGMA_LABEL"
fi

printf '%s\n' "[manuscript-artifacts] complete"
