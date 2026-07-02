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
PROJECT_ROOT = BASE_DIR.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d.legacy_1d_artifacts import fit_filename
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.units import psig_to_Pa


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_K_YY_SCALE = 0.76262665
DEFAULT_PI_SCALE = 0.76627054
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4
SIGMA_MIN_PARAMID_FILENAME = "sigma-min-paramid.csv"
SIGMA_MIN_PARAMID_VGM_FILENAME = "sigma-min-paramid-vgm.csv"
SIGMA_MIN_HARD_FAIL_THRESHOLD = 10.0 * np.finfo(np.float64).eps
SIGMA_MIN_SOFT_WARN_THRESHOLD = 1.0e-13
OBJECTIVE_EVALUATION_COUNT = 0
SIGMA_MIN_SAMPLE_INTERVAL = 0
SIGMA_MIN_ROWS: list[dict[str, float | int | str | bool]] = []
NORM_CHOICES = ("max", "sum", "rms")
OBJECTIVE_CHOICES = ("eq60", "relative")
GAS_WEIGHT = 1.0
RELATIVE_DENOMINATOR_FLOOR = 1.0e-30


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def _sigma_min_fit_path(
    *,
    k: int,
    varphi: float,
    num_refinements: int,
    gas_mobility: str = "corey",
    output_suffix: str = "",
) -> Path:
    del k, varphi, num_refinements
    if gas_mobility == "vgm":
        base = SIGMA_MIN_PARAMID_VGM_FILENAME
    else:
        base = SIGMA_MIN_PARAMID_FILENAME
    if output_suffix:
        stem, ext = base.rsplit(".", 1)
        base = f"{stem}{output_suffix}.{ext}"
    return OUTPUT_DIR / base


def _finite_iterate_sigma_values(solver: FlowCell) -> np.ndarray:
    values = [
        float(entry["linearized_sigma_min"])
        for entry in solver.linearized_sigma_min_results
        if np.isfinite(float(entry.get("linearized_sigma_min", float("nan"))))
    ]
    return np.asarray(values, dtype=float)


def _aggregate_norm(values: list[float], norm: str) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=float)
    if norm == "max":
        return float(np.max(np.abs(arr)))
    if norm == "sum":
        return float(np.sum(np.abs(arr)))
    if norm == "rms":
        return float(np.sqrt(np.mean(arr * arr)))
    raise ValueError(f"Unknown norm: {norm}")


def validate_relative_denominators(
    gas_flows: np.ndarray,
    water_flows: np.ndarray,
    *,
    floor: float = RELATIVE_DENOMINATOR_FLOOR,
) -> dict[str, float]:
    """Return denominator minima and reject zero/near-zero relative flows."""
    gas_min = float(np.min(np.abs(gas_flows)))
    water_min = float(np.min(np.abs(water_flows)))
    if gas_min <= floor or water_min <= floor:
        raise ValueError(
            "Relative objective is undefined for zero or near-zero experimental "
            f"flows: min(|Q_g|)={gas_min:.6e}, min(|Q_L|)={water_min:.6e}, "
            f"floor={floor:.6e}"
        )
    return {"min_abs_gas_flow": gas_min, "min_abs_water_flow": water_min}


def relative_residual(
    experimental_flow: float,
    modeled_flow: float,
    *,
    floor: float = RELATIVE_DENOMINATOR_FLOOR,
) -> float:
    """Relative error with the experimental measurement as denominator."""
    denominator = abs(float(experimental_flow))
    if denominator <= floor:
        raise ValueError(
            "Relative objective is undefined for a zero or near-zero experimental "
            f"flow: |Q_exp|={denominator:.6e}, floor={floor:.6e}"
        )
    return float(abs(float(experimental_flow) - float(modeled_flow)) / denominator)


def compose_objective(
    err_gas: list[float],
    err_water: list[float],
    *,
    norm: str = "max",
    gas_residual_weight: float = 1.0,
    objective: str = "eq60",
) -> float:
    """Combine per-experiment residuals into the scalar objective.

    Pulled out for unit-testing the weighting/aggregation logic without
    needing to run the FlowCell solver.
    """
    if objective not in OBJECTIVE_CHOICES:
        raise ValueError(f"Unknown objective: {objective}")
    gas_term = _aggregate_norm(list(err_gas), norm)
    water_term = _aggregate_norm(list(err_water), norm)
    return float(water_term + gas_residual_weight * gas_term)


def objective(
    x,
    *,
    k: int = 3,
    varphi: float = 0.1,
    num_refinements: int = 4,
    gas_mobility: str = "corey",
    norm: str = "max",
    objective_formulation: str = "eq60",
) -> float:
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
    if objective_formulation == "relative":
        averaged_gas = np.asarray(
            [float(np.mean(u_gas[index * 3:(index + 1) * 3])) for index in range(3)],
            dtype=float,
        )
        averaged_water = np.asarray(
            [float(np.mean(u_water[index * 3:(index + 1) * 3])) for index in range(3)],
            dtype=float,
        )
        validate_relative_denominators(averaged_gas, averaged_water)
    elif objective_formulation != "eq60":
        raise ValueError(f"Unknown objective: {objective_formulation}")

    err_gas_values: list[float] = []
    err_water_values: list[float] = []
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
                    gas_mobility=gas_mobility,
                    **params.make_kwargs(),
                )
                solver.assemble()
                _, _, ug, _, _, ul, _ = solver.solve_iteratively()
        except AssertionError:
            penalty = 1.0e6 + 1.0e3 * (index + 1)
            print("Objective penalty, x:", penalty, x)
            return penalty

        pi = params.pi * pi_scale
        # Molar-rate unit Q_pi = pi * p_out * l_x * l_y (outlet-pressure
        # normalized), matching run_legacy_1d and the manuscript scale.
        characteristic_flux = pi * params.p_ref * params.l_x * params.l_y
        u_water_dimensionless = u_w / characteristic_flux
        u_gas_dimensionless = u_g / characteristic_flux
        solver.compute_dimensionless_outlet_velocities(ug, ul)
        if objective_formulation == "eq60":
            err_gas_values.append(abs(u_gas_dimensionless - solver.Ug_out))
            err_water_values.append(abs(u_water_dimensionless - solver.Ul_out))
        else:
            err_gas_values.append(
                relative_residual(u_g, solver.Ug_out * characteristic_flux)
            )
            err_water_values.append(
                relative_residual(u_w, solver.Ul_out * characteristic_flux)
            )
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

    objective_value = compose_objective(
        err_gas_values,
        err_water_values,
        norm=norm,
        gas_residual_weight=GAS_WEIGHT,
        objective=objective_formulation,
    )
    print(
        f"Objective ({objective_formulation}, {norm}, gas_residual_weight={GAS_WEIGHT}), x:",
        objective_value,
        x,
    )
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
    parser.add_argument(
        "--gas-mobility",
        choices=("corey", "vgm"),
        default="corey",
        help="Gas-mobility model used during the parameter-identification sweep.",
    )
    parser.add_argument(
        "--norm",
        choices=NORM_CHOICES,
        default="max",
        help="Norm used to aggregate per-experiment residuals into the objective.",
    )
    parser.add_argument(
        "--objective",
        choices=OBJECTIVE_CHOICES,
        default="eq60",
        help="Residual formulation to minimize: manuscript eq. 60 or dimensional relative error.",
    )
    parser.add_argument(
        "--gas-residual-weight",
        "--gas-weight",
        dest="gas_residual_weight",
        type=float,
        default=1.0,
        help="Weight applied to the gas-residual term in the objective (manuscript eq. 60 uses 10).",
    )
    parser.add_argument(
        "--k-bounds",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=(0.7, 0.8),
        help="Lower and upper bounds for the k_yy_scale search interval.",
    )
    parser.add_argument(
        "--pi-bounds",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=(0.75, 0.9),
        help="Lower and upper bounds for the pi_scale search interval.",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="",
        help="Suffix injected before the .json/.csv extension on the output artifacts (e.g. '-widebounds').",
    )
    parser.add_argument(
        "--initial-guess",
        type=float,
        nargs=2,
        metavar=("K_YY_SCALE", "PI_SCALE"),
        default=(DEFAULT_K_YY_SCALE, DEFAULT_PI_SCALE),
        help="Initial Nelder-Mead simplex centre (k_yy_scale, pi_scale).",
    )
    args = parser.parse_args()
    global OBJECTIVE_EVALUATION_COUNT, SIGMA_MIN_SAMPLE_INTERVAL, SIGMA_MIN_ROWS, GAS_WEIGHT
    OBJECTIVE_EVALUATION_COUNT = 0
    SIGMA_MIN_SAMPLE_INTERVAL = int(args.sigma_min_sample_interval)
    SIGMA_MIN_ROWS = []
    GAS_WEIGHT = float(args.gas_residual_weight)
    if args.objective == "relative":
        df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
        d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
        u_gas = (df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas).to_numpy()
        u_water = (df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02).to_numpy()
        averaged_gas = np.asarray(
            [float(np.mean(u_gas[index * 3:(index + 1) * 3])) for index in range(3)],
            dtype=float,
        )
        averaged_water = np.asarray(
            [float(np.mean(u_water[index * 3:(index + 1) * 3])) for index in range(3)],
            dtype=float,
        )
        denominator_report = validate_relative_denominators(averaged_gas, averaged_water)
        print(
            "Relative-objective experimental denominator minima: "
            f"min(|Q_g|)={denominator_report['min_abs_gas_flow']:.6e}, "
            f"min(|Q_L|)={denominator_report['min_abs_water_flow']:.6e}"
        )
    base_fit_name = fit_filename(
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )
    if args.gas_mobility == "vgm":
        # Inject "-vgm" before the .json suffix so the Corey artifact is not overwritten.
        stem, ext = base_fit_name.rsplit(".", 1)
        base_fit_name = f"{stem}-vgm.{ext}"
    if args.output_suffix:
        stem, ext = base_fit_name.rsplit(".", 1)
        base_fit_name = f"{stem}{args.output_suffix}.{ext}"
    fit_file = OUTPUT_DIR / base_fit_name

    result = minimize(
        lambda x: objective(
            x,
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
            gas_mobility=args.gas_mobility,
            norm=args.norm,
            objective_formulation=args.objective,
        ),
        [float(args.initial_guess[0]), float(args.initial_guess[1])],
        method="Nelder-Mead",
        bounds=[tuple(args.k_bounds), tuple(args.pi_bounds)],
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
        "gas_mobility": args.gas_mobility,
        "norm": args.norm,
        "objective_formulation": args.objective,
        "gas_weight": GAS_WEIGHT,
        "k_bounds": list(args.k_bounds),
        "pi_bounds": list(args.pi_bounds),
        "initial_guess": [float(args.initial_guess[0]), float(args.initial_guess[1])],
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
            gas_mobility=args.gas_mobility,
            output_suffix=args.output_suffix,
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
