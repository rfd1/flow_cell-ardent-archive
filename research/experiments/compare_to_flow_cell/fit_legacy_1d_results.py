"""Fit the legacy 1D flow-cell scales against the tracked experiment data."""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from petsc4py import PETSc
from scipy.optimize import minimize


PETSc.Sys.pushErrorHandler("python")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.flow_cell import FlowCell, Parameters
from flowcell.legacy_1d_artifacts import fit_filename
from flowcell.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell.units import psig_to_Pa


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_K_YY_SCALE = 0.76262665
DEFAULT_PI_SCALE = 0.76627054
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4
SIGMA_MIN_PARAMID_FILENAME = "sigma-min-paramid.csv"
SIGMA_MIN_HARD_FAIL_THRESHOLD = 10.0 * np.finfo(np.float64).eps
SIGMA_MIN_SOFT_WARN_THRESHOLD = 1.0e-13
OBJECTIVE_EVALUATION_COUNT = 0
SIGMA_MIN_SAMPLE_INTERVAL = 0
SIGMA_MIN_ROWS: list[dict[str, float | int | str | bool]] = []


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def _sigma_min_fit_path(*, k: int, varphi: float, num_refinements: int) -> Path:
    del k, varphi, num_refinements
    return OUTPUT_DIR / SIGMA_MIN_PARAMID_FILENAME


def _finite_iterate_sigma_values(solver: FlowCell) -> np.ndarray:
    values = [
        float(entry["linearized_sigma_min"])
        for entry in solver.linearized_sigma_min_results
        if np.isfinite(float(entry.get("linearized_sigma_min", float("nan"))))
    ]
    return np.asarray(values, dtype=float)


def objective(x, *, k: int = 3, varphi: float = 0.1, num_refinements: int = 4) -> float:
    global OBJECTIVE_EVALUATION_COUNT
    OBJECTIVE_EVALUATION_COUNT += 1
    evaluation = OBJECTIVE_EVALUATION_COUNT
    sample_sigma = (
        SIGMA_MIN_SAMPLE_INTERVAL > 0
        and evaluation % SIGMA_MIN_SAMPLE_INTERVAL == 0
    )
    k_yy_scale = x[0]
    pi_scale = x[1]

    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02
    u_gas = u_gas.to_numpy()
    u_water = u_water.to_numpy()

    p_fin = df_exp["Pfin (psig)"][0]
    p_ws = df_exp["Pw (psig)"].to_numpy()

    max_err_gas = 0.0
    max_err_water = 0.0
    for index in range(3):
        p_w = float(np.mean(p_ws[index * 3:(index + 1) * 3]))
        u_g = float(np.mean(u_gas[index * 3:(index + 1) * 3]))
        u_w = float(np.mean(u_water[index * 3:(index + 1) * 3]))

        params = Parameters(p_f__psig=p_fin, p_w__psig=p_w)
        params.scale()
        params.K_yy *= k_yy_scale

        try:
            with _quiet_solver_output():
                solver = FlowCell(
                    k=k,
                    varphi=varphi,
                    structured=False,
                    num_refinements=num_refinements,
                    parameter_update="fixed",
                    theta_fixed=1.0,
                    mu_fixed=0.0,
                    nu_fixed=DEFAULT_OUTLET_REGULARIZATION,
                    sigma_min_diagnostics=sample_sigma,
                    **params.make_kwargs(),
                )
                solver.assemble()
                _, _, ug, _, _, ul, _ = solver.solve_iteratively()
        except AssertionError:
            penalty = 1.0e6 + 1.0e3 * (index + 1)
            print("Objective penalty, x:", penalty, x)
            return penalty

        pi = params.pi * pi_scale
        characteristic_flux = pi * params.p_f * params.l_x * params.l_y
        u_water_dimensionless = u_w / characteristic_flux
        u_gas_dimensionless = u_g / characteristic_flux
        solver.compute_dimensionless_outlet_velocities(ug, ul)
        max_err_gas = max(max_err_gas, abs(u_gas_dimensionless - solver.Ug_out))
        max_err_water = max(max_err_water, abs(u_water_dimensionless - solver.Ul_out))
        if sample_sigma:
            star = solver.linearized_sigma_min_star_result
            if star is None or not np.isfinite(star.value):
                raise RuntimeError(
                    "Sampled parameter-identification solve did not produce a finite sigma_min_star"
                )
            if star.value <= SIGMA_MIN_HARD_FAIL_THRESHOLD:
                raise RuntimeError(
                    "Sampled parameter-identification solve produced "
                    f"sigma_min_star={star.value:.6e}, below hard threshold "
                    f"{SIGMA_MIN_HARD_FAIL_THRESHOLD:.6e}, at evaluation "
                    f"{evaluation}, experiment {index + 1}"
                )
            if star.value <= SIGMA_MIN_SOFT_WARN_THRESHOLD:
                print(
                    "Sigma-min soft warning: "
                    f"sigma_min_star={star.value:.6e} at evaluation "
                    f"{evaluation}, experiment {index + 1}",
                    file=sys.stderr,
                )
            values = _finite_iterate_sigma_values(solver)
            if values.size == 0:
                raise RuntimeError(
                    "Sampled parameter-identification solve did not record per-iterate sigma_min values"
                )
            SIGMA_MIN_ROWS.append(
                {
                    "objective_evaluation": evaluation,
                    "experiment_index": index + 1,
                    "k": k,
                    "varphi": varphi,
                    "num_refinements": num_refinements,
                    "k_yy_scale": float(k_yy_scale),
                    "pi_scale": float(pi_scale),
                    "K": float(params.K_yy),
                    "Pi": float(pi),
                    "newton_iterations": int(len(solver.iteration_history)),
                    "min_k_sigma_min": float(np.min(values)),
                    "sigma_min_star": float(star.value),
                    "sigma_min_star_method": star.method,
                    "sigma_min_hard_fail_threshold": float(SIGMA_MIN_HARD_FAIL_THRESHOLD),
                    "sigma_min_soft_warn_threshold": float(SIGMA_MIN_SOFT_WARN_THRESHOLD),
                    "sigma_min_star_above_hard_threshold": bool(star.value > SIGMA_MIN_HARD_FAIL_THRESHOLD),
                    "sigma_min_star_below_soft_warn_threshold": bool(star.value <= SIGMA_MIN_SOFT_WARN_THRESHOLD),
                    "sigma_min_star_converged": bool(star.converged),
                }
            )

    objective_value = max_err_gas + max_err_water
    print("Objective, x:", objective_value, x)
    return float(objective_value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, help="Polynomial degree.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument("--num-refinements", type=int, default=4, help="Refinement level used during fitting.")
    parser.add_argument(
        "--sigma-min-sample-interval",
        type=int,
        default=0,
        help="Record sigma_min_star every N objective evaluations; 0 disables sampling.",
    )
    args = parser.parse_args()
    global OBJECTIVE_EVALUATION_COUNT, SIGMA_MIN_SAMPLE_INTERVAL, SIGMA_MIN_ROWS
    OBJECTIVE_EVALUATION_COUNT = 0
    SIGMA_MIN_SAMPLE_INTERVAL = int(args.sigma_min_sample_interval)
    SIGMA_MIN_ROWS = []
    fit_file = OUTPUT_DIR / fit_filename(
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )

    result = minimize(
        lambda x: objective(x, k=args.k, varphi=args.varphi, num_refinements=args.num_refinements),
        [DEFAULT_K_YY_SCALE, DEFAULT_PI_SCALE],
        method="Nelder-Mead",
        bounds=[(0.7, 0.8), (0.75, 0.9)],
    )
    payload = {
        "k_yy_scale": float(result.x[0]),
        "pi_scale": float(result.x[1]),
        "objective": float(result.fun),
        "success": bool(result.success),
        "message": str(result.message),
        "k": args.k,
        "varphi": args.varphi,
        "num_refinements": args.num_refinements,
        "objective_evaluations": OBJECTIVE_EVALUATION_COUNT,
        "sigma_min_sample_interval": SIGMA_MIN_SAMPLE_INTERVAL,
        "sigma_min_sampled_newton_solves": len(SIGMA_MIN_ROWS),
        "sigma_min_star_worst_sampled": (
            float(min(row["sigma_min_star"] for row in SIGMA_MIN_ROWS))
            if SIGMA_MIN_ROWS else None
        ),
        "sigma_min_star_below_soft_warn_count": sum(
            1 for row in SIGMA_MIN_ROWS
            if bool(row.get("sigma_min_star_below_soft_warn_threshold", False))
        ),
    }
    if SIGMA_MIN_ROWS:
        sigma_file = _sigma_min_fit_path(
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
        )
        with sigma_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(SIGMA_MIN_ROWS[0]))
            writer.writeheader()
            writer.writerows(SIGMA_MIN_ROWS)
        payload["sigma_min_file"] = str(sigma_file)
    fit_file.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {fit_file}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
