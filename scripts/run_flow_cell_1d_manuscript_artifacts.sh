#!/usr/bin/env bash
# Regenerate the data-derived artifacts used by submission/manuscript_tipm.tex and
# latex/supplementary_information.tex.
#
# This is the manuscript-facing workflow, not the legacy broad suite. It writes
# the selected C2 dry-end capped VGM convergence figures, the Kirchhoff
# transform plot, sigma-min summaries, capped parameter-identification
# artifacts, copied model-selection evidence, and the PDFs.
#
# Useful controls:
#   FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_CONVERGENCE=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_MODEL_SELECTION=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_PARAMID=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_SENSITIVITY=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_TRANSFORM=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_LATEX=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_VERIFY=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
REPO_ROOT="$PROJECT_ROOT"

cd "$PROJECT_ROOT"
if [[ -f /dolfinx-env/bin/activate ]]; then
    . /dolfinx-env/bin/activate
fi

export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

FORCE="${FORCE:-0}"
RUN_CONVERGENCE="${RUN_CONVERGENCE:-1}"
RUN_MODEL_SELECTION="${RUN_MODEL_SELECTION:-1}"
RUN_PARAMID="${RUN_PARAMID:-1}"
RUN_SENSITIVITY="${RUN_SENSITIVITY:-1}"
RUN_TRANSFORM="${RUN_TRANSFORM:-1}"
RUN_LATEX="${RUN_LATEX:-1}"
RUN_VERIFY="${RUN_VERIFY:-1}"
SIGMA_LABEL="${SIGMA_LABEL:-manuscript-kirchhoff-capped-vgm-bm0p18-sc0p15-phi010}"
GAS_MOBILITY="${GAS_MOBILITY:-capped-raw-vgm}"
LAMBDA_G_B="${LAMBDA_G_B:--0.1}"
RAW_VGM_B="${RAW_VGM_B:--0.18}"
RAW_VGM_CAP_S_C="${RAW_VGM_CAP_S_C:-0.15}"
MODEL_SELECTION_SOURCE="${MODEL_SELECTION_SOURCE:-$REPO_ROOT/scratch/exploratory-artifacts/constitutive_model_search_capped_vgm_bm0p18_nosigma_20260506T144939Z}"
export SIGMA_LABEL GAS_MOBILITY LAMBDA_G_B RAW_VGM_B RAW_VGM_CAP_S_C MODEL_SELECTION_SOURCE

SIM_DIR="$PROJECT_ROOT/artifacts/simulations/flow-cell-1d"
FIG_DIR="$PROJECT_ROOT/artifacts/figures/flow-cell-1d"
COMPARE_SIM_DIR="$SIM_DIR/compare_to_flow_cell"
COMPARE_FIG_DIR="$FIG_DIR/compare_to_flow_cell"
MODEL_SELECTION_DEST="$SIM_DIR/model-selection/capped-vgm-bm0p18-sc0p15"
mkdir -p "$SIM_DIR" "$FIG_DIR" "$COMPARE_SIM_DIR" "$COMPARE_FIG_DIR" "$MODEL_SELECTION_DEST"
export SIM_DIR FIG_DIR COMPARE_SIM_DIR MODEL_SELECTION_DEST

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
gas_mobility = os.environ["GAS_MOBILITY"]
lambda_g_b = float(os.environ["LAMBDA_G_B"])
raw_vgm_b = float(os.environ["RAW_VGM_B"])
raw_vgm_cap_s_c = float(os.environ["RAW_VGM_CAP_S_C"])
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
        f"rmin={window['refinement_min']} rmax={window['refinement_max']} "
        f"gas={gas_mobility}",
        flush=True,
    )
    output_path, sigma_rows = run.write_convergence_csv(
        N=window["N"],
        k=degree,
        varphi=0.10,
        refinement_min=window["refinement_min"],
        refinement_max=window["refinement_max"],
        sigma_min_diagnostics=True,
        banach_certificate_diagnostics=True,
        sigma_run_label=sigma_label,
        formulation="kirchhoff",
        kirchhoff_inverse_surrogate="dense-table-tangent",
        gas_mobility=gas_mobility,
        lambda_g_b=lambda_g_b,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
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
        gas_mobility=gas_mobility,
        lambda_g_b=lambda_g_b,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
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

if [[ "$RUN_TRANSFORM" = "1" ]]; then
    remove_if_force "$FIG_DIR/kirchhoff-transform-phi-psi.png"
    python3 -u scripts/plot_kirchhoff_transform.py
fi

if [[ "$RUN_MODEL_SELECTION" = "1" ]]; then
    if [[ ! -d "$MODEL_SELECTION_SOURCE" ]]; then
        printf '%s\n' "[manuscript-artifacts] WARNING: MODEL_SELECTION_SOURCE=$MODEL_SELECTION_SOURCE does not exist;" >&2
        printf '%s\n' "[manuscript-artifacts] skipping model-selection copy (committed evidence under $MODEL_SELECTION_DEST is reused)" >&2
        RUN_MODEL_SELECTION=0
    fi
fi

if [[ "$RUN_MODEL_SELECTION" = "1" ]]; then
    mkdir -p "$MODEL_SELECTION_DEST"
    cp -f "$MODEL_SELECTION_SOURCE"/candidate_profile.csv "$MODEL_SELECTION_DEST"/
    cp -f "$MODEL_SELECTION_SOURCE"/convergence_rates.csv "$MODEL_SELECTION_DEST"/
    cp -f "$MODEL_SELECTION_SOURCE"/fit_residuals.csv "$MODEL_SELECTION_DEST"/
    cp -f "$MODEL_SELECTION_SOURCE"/physical_asymptotic_screen.csv "$MODEL_SELECTION_DEST"/
    cp -f "$MODEL_SELECTION_SOURCE"/reviewer_gate_summary.md "$MODEL_SELECTION_DEST"/
    cp -f "$MODEL_SELECTION_SOURCE"/summary.md "$MODEL_SELECTION_DEST"/
    if [[ -f "$MODEL_SELECTION_SOURCE/manifest.json" ]]; then
        cp -f "$MODEL_SELECTION_SOURCE"/manifest.json "$MODEL_SELECTION_DEST"/
    fi
    printf '%s\n' "[manuscript-artifacts] copied capped VGM model-selection evidence to $MODEL_SELECTION_DEST"
fi

if [[ "$RUN_PARAMID" = "1" ]]; then
    REFIT_SUFFIX="capped-vgm-bm0p18-sc0p15-relative-w10-final"
    REFIT_FIT_FILE="$COMPARE_SIM_DIR/fit-legacy-1d-capped-vgm-$REFIT_SUFFIX.json"
    refit_outputs=(
        "$COMPARE_SIM_DIR/fit-results-$REFIT_SUFFIX.csv"
        "$COMPARE_SIM_DIR/fit-starts-$REFIT_SUFFIX.csv"
        "$COMPARE_SIM_DIR/fit-residuals-$REFIT_SUFFIX.csv"
        "$COMPARE_SIM_DIR/fit-results-$REFIT_SUFFIX.json"
        "$REFIT_FIT_FILE"
    )
    remove_if_force \
        "${refit_outputs[@]}" \
        "$COMPARE_SIM_DIR/results-$REFIT_SUFFIX.csv" \
        "$FIG_DIR/parameter-identification-results-$REFIT_SUFFIX.png" \
        "$FIG_DIR/parameter-identification-results-$REFIT_SUFFIX.pdf" \
        "$FIG_DIR/s-out-results-$REFIT_SUFFIX.png"

    refit_outputs_missing=0
    for path in "${refit_outputs[@]}"; do
        if [[ ! -f "$path" ]]; then
            refit_outputs_missing=1
        fi
    done
    if [[ "$refit_outputs_missing" = "0" ]]; then
        printf '%s\n' "[manuscript-artifacts] refit outputs for suffix $REFIT_SUFFIX already exist; reusing them (set FORCE=1 to refit)"
    else
        python3 -u experiments/compare_to_flow_cell/run_relative_bounded_refit.py \
            --models capped-vgm \
            --output-suffix "$REFIT_SUFFIX" \
            --k 3 \
            --varphi 0.10 \
            --num-refinements 4 \
            --raw-vgm-b "$RAW_VGM_B" \
            --raw-vgm-cap-s-c "$RAW_VGM_CAP_S_C"
    fi

    python3 -u experiments/compare_to_flow_cell/run_legacy_1d.py \
        --gas-mobility "$GAS_MOBILITY" \
        --raw-vgm-b "$RAW_VGM_B" \
        --raw-vgm-cap-s-c "$RAW_VGM_CAP_S_C" \
        --fit-file "$REFIT_FIT_FILE" \
        --results-file "$COMPARE_SIM_DIR/results-$REFIT_SUFFIX.csv"

    python3 -u experiments/compare_to_flow_cell/compare_legacy_1d.py \
        --results-file "$COMPARE_SIM_DIR/results-$REFIT_SUFFIX.csv"
fi

if [[ "$RUN_SENSITIVITY" = "1" ]]; then
    remove_if_force \
        "$SIM_DIR/regularization-sensitivity-capped-vgm-bm0p18-sc0p15-w10.csv" \
        "$SIM_DIR/regularization-sensitivity-summary-capped-vgm-bm0p18-sc0p15-w10.csv"

    python3 -u scripts/run_regularization_sensitivity.py \
        --fit-file "$COMPARE_SIM_DIR/fit-legacy-1d-capped-vgm-capped-vgm-bm0p18-sc0p15-relative-w10-final.json" \
        --mode oat
fi

if [[ "$RUN_LATEX" = "1" ]]; then
    LATEX_FORCE_REBUILD=1 make latex-force
    LATEX_FORCE_REBUILD=1 make latex-si
fi

if [[ "$RUN_VERIFY" = "1" ]]; then
    python3 scripts/verify_manuscript_artifacts.py --sigma-label "$SIGMA_LABEL"
fi

printf '%s\n' "[manuscript-artifacts] complete"
