#!/usr/bin/env bash
# Regenerate the data-derived artifacts used by latex/manuscript_tipm.tex and
# latex/supplementary_information.tex.
#
# This is the manuscript-facing workflow, not the legacy broad suite. It writes
# the exact rational/per-degree-window convergence figures, the sigma-min summaries,
# the final relative-w10 rational parameter-identification artifacts, and the PDF.
#
# Useful controls:
#   FORCE=1 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_CONVERGENCE=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
#   RUN_VGM_TAIL=0 ./scripts/run_flow_cell_1d_manuscript_artifacts.sh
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
RUN_VGM_TAIL="${RUN_VGM_TAIL:-1}"
RUN_PARAMID="${RUN_PARAMID:-1}"
RUN_LATEX="${RUN_LATEX:-1}"
RUN_VERIFY="${RUN_VERIFY:-1}"
SIGMA_LABEL="${SIGMA_LABEL:-manuscript-kirchhoff-rational-phi010}"
LAMBDA_G_B="${LAMBDA_G_B:-0.25}"
export SIGMA_LABEL
export LAMBDA_G_B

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
lambda_g_b = float(os.environ["LAMBDA_G_B"])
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
        gas_mobility="rational",
        lambda_g_b=lambda_g_b,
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
        gas_mobility="rational",
        lambda_g_b=lambda_g_b,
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

if [[ "$RUN_VGM_TAIL" = "1" ]]; then
    remove_if_force \
        "$SIM_DIR/output-flowcell-phi=0.10-k=1-unstructured-rmax=6-gas=vgm-tail.csv"

    python3 - <<'PY'
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


project_root = Path.cwd()


def load_script_module(name: str, relative_path: str):
    path = project_root / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = load_script_module("run_flow_cell_1d_convergence_vgm_tail", "scripts/run_flow_cell_1d_convergence.py")
print(
    "[manuscript-artifacts] VGM-tail staged diagnostic "
    "d=1 N=8 rmin=3 rmax=6",
    flush=True,
)
output_path, _sigma_rows = run.write_convergence_csv(
    N=8,
    k=1,
    varphi=0.10,
    refinement_min=3,
    refinement_max=6,
    formulation="kirchhoff",
    gas_mobility="vgm-tail",
    cgw_gradient_model="full",
)
print(f"[manuscript-artifacts] wrote {output_path}", flush=True)
PY
fi

if [[ "$RUN_PARAMID" = "1" ]]; then
    remove_if_force \
        "$COMPARE_SIM_DIR/fit-results-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-profile-rational-lambda-g-b-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-profile-rational-lambda-g-b-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-starts-rational-lambda-g-b-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-residuals-rational-lambda-g-b-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-results-rational-b025-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-results-rational-b0p25-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-starts-rational-b025-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-starts-rational-b0p25-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-residuals-rational-b025-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-residuals-rational-b0p25-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-results-rational-b025-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-results-rational-b0p25-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-starts-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-residuals-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/fit-results-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-legacy-1d-rational-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-legacy-1d-rational-rational-b025-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-legacy-1d-rational-rational-b0p25-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/fit-legacy-1d-vgm-relative-w10-final.json" \
        "$COMPARE_SIM_DIR/results-rational-relative-w10-final.csv" \
        "$COMPARE_SIM_DIR/results-vgm-relative-w10-final-smooth.csv" \
        "$COMPARE_SIM_DIR/results-vgm-relative-w10-final.csv" \
        "$FIG_DIR/parameter-identification-results-rational-relative-w10-final.png" \
        "$FIG_DIR/parameter-identification-results-vgm-relative-w10-final.png" \
        "$FIG_DIR/s-out-results-rational-relative-w10-final.png" \
        "$FIG_DIR/s-out-results-vgm-relative-w10-final.png" \
        "$COMPARE_FIG_DIR/figure10-relative-w10-bounded-refit.png"

    python3 -u scripts/run_rational_b_sweep.py \
        --lambda-g-bs=-0.5,-0.25,-0.1,0,0.25,0.5,0.75,1.0 \
        --N 8 --k 1 --varphi 0.10 --refinement-min 3 --refinement-max 6

    python3 -u experiments/compare_to_flow_cell/run_relative_bounded_refit.py \
        --output-suffix relative-w10-final \
        --models rational \
        --profile-lambda-g-b \
        --profile-gates-csv "$SIM_DIR/rational-b-sweep-phi=0.10-k=1-N=8-rmin=3-rmax=6.csv" \
        --lambda-g-b-grid=-0.5,-0.25,-0.1,0,0.25 \
        --optimizer-method ReducedScalar \
        --maxfev-per-start 6 \
        --x-tolerance 1e-3 \
        --rational-k-bounds 0.4 0.9 \
        --rational-pi-bounds 0.7 1.5 \
        --rational-start 0.7629716515 0.7659014718

    selected_b=$(python3 - <<'PY'
import json
from pathlib import Path
payload = json.loads(Path("artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-profile-rational-lambda-g-b-relative-w10-final.json").read_text())
print(float(payload["selected_lambda_g_b"]))
PY
)
    selected_suffix=$(python3 - <<'PY'
import json
from pathlib import Path
payload = json.loads(Path("artifacts/simulations/flow-cell-1d/compare_to_flow_cell/fit-profile-rational-lambda-g-b-relative-w10-final.json").read_text())
print(f"rational-b{float(payload['selected_lambda_g_b']):g}".replace(".", "p").replace("-", "m") + "-relative-w10-final")
PY
)

    python3 -u experiments/compare_to_flow_cell/run_relative_bounded_refit.py \
        --output-suffix "$selected_suffix" \
        --models rational \
        --lambda-g-b "$selected_b" \
        --optimizer-method ReducedScalar \
        --maxfev-per-start 80 \
        --x-tolerance 1e-5 \
        --rational-k-bounds 0.4 0.9 \
        --rational-pi-bounds 0.7 1.5 \
        --rational-start 0.7680972652267805 0.713414920254786

    python3 - <<'PY'
from pathlib import Path
import json

compare_dir = Path("artifacts/simulations/flow-cell-1d/compare_to_flow_cell")
profile_json = compare_dir / "fit-profile-rational-lambda-g-b-relative-w10-final.json"
payload = json.loads(profile_json.read_text())
selected_b = float(payload["selected_lambda_g_b"])
selected_suffix = f"rational-b{selected_b:g}".replace(".", "p").replace("-", "m") + "-relative-w10-final"
source = compare_dir / f"fit-legacy-1d-rational-{selected_suffix}.json"
target = compare_dir / "fit-legacy-1d-rational-relative-w10-final.json"
fit = json.loads(source.read_text())
fit["profile_selection_rule"] = (
    "lowest objective among staged-gate-passing values; if within 1%, "
    "choose mildest curvature with b=-0.1 as tie-breaker"
)
fit["profile_gate_source"] = "artifacts/simulations/flow-cell-1d/rational-b-sweep-phi=0.10-k=1-N=8-rmin=3-rmax=6.csv"
fit["profile_refined_selected_fit_source"] = str(source)
target.write_text(json.dumps(fit, indent=2) + "\n")
payload["selected"] = fit
payload["selected_lambda_g_b"] = selected_b
profile_json.write_text(json.dumps(payload, indent=2) + "\n")
PY

    python3 -u experiments/compare_to_flow_cell/run_legacy_1d.py \
        --gas-mobility rational \
        --fit-file "$COMPARE_SIM_DIR/fit-legacy-1d-rational-relative-w10-final.json" \
        --results-file "$COMPARE_SIM_DIR/results-rational-relative-w10-final.csv"

    python3 -u experiments/compare_to_flow_cell/compare_legacy_1d.py \
        --results-file "$COMPARE_SIM_DIR/results-rational-relative-w10-final.csv"
fi

if [[ "$RUN_LATEX" = "1" ]]; then
    LATEX_FORCE_REBUILD=1 make latex-force
fi

if [[ "$RUN_VERIFY" = "1" ]]; then
    python3 scripts/verify_manuscript_artifacts.py --sigma-label "$SIGMA_LABEL"
fi

printf '%s\n' "[manuscript-artifacts] complete"
