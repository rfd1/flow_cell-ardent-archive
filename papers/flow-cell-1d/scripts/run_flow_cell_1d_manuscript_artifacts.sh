#!/usr/bin/env bash
# Regenerate the data-derived artifacts used by latex/manuscript_tipm.tex and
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
#   RUN_TRANSFORM=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_LATEX=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_VERIFY=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=$(CDPATH= cd -- "$PROJECT_ROOT/../.." && pwd)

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
RUN_TRANSFORM="${RUN_TRANSFORM:-1}"
RUN_LATEX="${RUN_LATEX:-1}"
RUN_VERIFY="${RUN_VERIFY:-1}"
SIGMA_LABEL="${SIGMA_LABEL:-manuscript-kirchhoff-capped-vgm-bm0p18-sc0p15-phi010}"
GAS_MOBILITY="${GAS_MOBILITY:-capped-raw-vgm}"
LAMBDA_G_B="${LAMBDA_G_B:--0.1}"
RAW_VGM_B="${RAW_VGM_B:--0.18}"
RAW_VGM_CAP_S_C="${RAW_VGM_CAP_S_C:-0.15}"
MODEL_SELECTION_SOURCE="${MODEL_SELECTION_SOURCE:-$REPO_ROOT/artifacts/constitutive_model_search_capped_vgm_bm0p18_nosigma_20260506T144939Z}"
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
        printf '%s\n' "[manuscript-artifacts] missing MODEL_SELECTION_SOURCE=$MODEL_SELECTION_SOURCE" >&2
        exit 1
    fi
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
    remove_if_force \
        "$COMPARE_SIM_DIR/fit-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-starts-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-residuals-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-legacy-1d-capped-vgm-bm0p18-sc0p15-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/results-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv" \
        "$FIG_DIR/parameter-identification-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.png" \
        "$FIG_DIR/parameter-identification-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.pdf" \
        "$FIG_DIR/s-out-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.png"

    python3 - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


source_dir = Path(os.environ["MODEL_SELECTION_SOURCE"])
compare_dir = Path(os.environ["COMPARE_SIM_DIR"])
suffix = "capped-vgm-bm0p18-sc0p15-relative-w10-final"
candidate = "capped-vgm-bm0p18-sc0p15"

profile = pd.read_csv(source_dir / "candidate_profile.csv")
rows = profile[profile["candidate"].astype(str) == candidate]
if rows.empty:
    raise RuntimeError(f"No {candidate} row in {source_dir / 'candidate_profile.csv'}")
row = rows.iloc[0]

summary = pd.DataFrame(
    [
        {
            "model": str(row["gas_mobility"]),
            "candidate": candidate,
            "final_k_yy_scale": float(row["K_star"]),
            "final_pi_scale": float(row["Q_pi_star"]),
            "gas_term": float(row["gas_term"]),
            "water_term": float(row["water_term"]),
            "objective": float(row["weighted_objective"]),
            "raw_vgm_b": float(row["raw_vgm_b"]),
            "raw_vgm_cap_s_c": float(row["raw_vgm_cap_s_c"]),
            "lambda_g_b": float(row["lambda_g_b"]),
            "baseline_objective": float(row["baseline_weighted_objective"]),
            "objective_ratio": float(row["fit_objective_relative_to_baseline"]),
            "fit_gate_pass": bool(row["fit_gate_pass"]),
            "staged_gate_pass": bool(row["staged_gate_pass"]),
            "production_gate_pass": bool(row["production_gate_pass"]),
            "production_advisory_d4_gate_pass": bool(row["production_advisory_d4_gate_pass"]),
        }
    ]
)
fit_results_csv = compare_dir / f"fit-results-{suffix}.csv"
fit_starts_csv = compare_dir / f"fit-starts-{suffix}.csv"
fit_residuals_csv = compare_dir / f"fit-residuals-{suffix}.csv"
fit_results_json = compare_dir / f"fit-results-{suffix}.json"
fit_legacy_json = compare_dir / f"fit-legacy-1d-{suffix}.json"

summary.to_csv(fit_results_csv, index=False)
pd.DataFrame(
    [
        {
            "model": str(row["gas_mobility"]),
            "candidate": candidate,
            "start_k_yy_scale": float(row["K_star"]),
            "start_pi_scale": float(row["Q_pi_star"]),
            "final_k_yy_scale": float(row["K_star"]),
            "final_pi_scale": float(row["Q_pi_star"]),
            "objective": float(row["weighted_objective"]),
            "source": str(source_dir / "candidate_profile.csv"),
        }
    ]
).to_csv(fit_starts_csv, index=False)

residuals = pd.read_csv(source_dir / "fit_residuals.csv")
residual_rows = residuals[residuals["candidate"].astype(str) == candidate]
if residual_rows.empty:
    raise RuntimeError(f"No {candidate} residual rows in {source_dir / 'fit_residuals.csv'}")
residual_rows.to_csv(fit_residuals_csv, index=False)

payload = {
    "gas_mobility": str(row["gas_mobility"]),
    "candidate": candidate,
    "k_yy_scale": float(row["K_star"]),
    "pi_scale": float(row["Q_pi_star"]),
    "lambda_g_b": float(row["lambda_g_b"]),
    "raw_vgm_b": float(row["raw_vgm_b"]),
    "raw_vgm_cap_s_c": float(row["raw_vgm_cap_s_c"]),
    "gas_term": float(row["gas_term"]),
    "water_term": float(row["water_term"]),
    "objective": float(row["weighted_objective"]),
    "baseline_objective": float(row["baseline_weighted_objective"]),
    "objective_ratio": float(row["fit_objective_relative_to_baseline"]),
    "fit_gate_pass": bool(row["fit_gate_pass"]),
    "staged_gate_pass": bool(row["staged_gate_pass"]),
    "production_gate_pass": bool(row["production_gate_pass"]),
    "production_advisory_d4_gate_pass": bool(row["production_advisory_d4_gate_pass"]),
    "model_selection_source": str(source_dir),
    "fit_results_csv": str(fit_results_csv),
    "fit_starts_csv": str(fit_starts_csv),
    "fit_residuals_csv": str(fit_residuals_csv),
}
fit_results_json.write_text(json.dumps(payload, indent=2) + "\n")
fit_legacy_json.write_text(json.dumps(payload, indent=2) + "\n")
print(f"[manuscript-artifacts] wrote {fit_results_csv}")
print(f"[manuscript-artifacts] wrote {fit_legacy_json}")
PY

    python3 -u experiments/compare_to_flow_cell/run_legacy_1d.py \
        --gas-mobility "$GAS_MOBILITY" \
        --raw-vgm-b "$RAW_VGM_B" \
        --raw-vgm-cap-s-c "$RAW_VGM_CAP_S_C" \
        --fit-file "$COMPARE_SIM_DIR/fit-legacy-1d-capped-vgm-bm0p18-sc0p15-relative-w10-final.json" \
        --results-file "$COMPARE_SIM_DIR/results-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv"

    python3 -u experiments/compare_to_flow_cell/compare_legacy_1d.py \
        --results-file "$COMPARE_SIM_DIR/results-capped-vgm-bm0p18-sc0p15-relative-w10-final.csv"
fi

if [[ "$RUN_LATEX" = "1" ]]; then
    LATEX_FORCE_REBUILD=1 make latex-force
    LATEX_FORCE_REBUILD=1 make latex-si
fi

if [[ "$RUN_VERIFY" = "1" ]]; then
    python3 scripts/verify_manuscript_artifacts.py --sigma-label "$SIGMA_LABEL"
fi

printf '%s\n' "[manuscript-artifacts] complete"
