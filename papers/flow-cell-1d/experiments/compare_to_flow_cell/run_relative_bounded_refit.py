"""Run corrected relative-w10 multi-start bounded flow-cell refits.

This is a narrow wrapper around ``fit_legacy_1d_results.objective`` for the
post-surface diagnostic. It preserves the legacy single-start fit script while
adding multi-start bookkeeping, final dimensional residuals, selected-fit JSONs,
and a suffix-specific Figure 10 candidate overlay.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import fit_legacy_1d_results as fit_driver
from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.units import psig_to_Pa


SIM_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4
GAS_WEIGHT = 10.0
BOUND_EDGE_TOLERANCE = 1.0e-8
VGM_BOUNDARY_SUSPICIOUS_DISTANCE = 0.02

DEFAULT_COREY_STARTS = (
    (0.7629716515, 0.7659014718),
    (0.70, 0.70),
    (0.80, 0.70),
    (0.70, 0.85),
    (0.90, 0.80),
)
DEFAULT_VGM_STARTS = (
    (0.80, 0.70),
    (0.95, 0.70),
    (0.80, 0.60),
    (0.80, 0.80),
    (0.65, 0.70),
    (0.90, 0.68),
    (0.75, 0.72),
    (0.85, 0.68),
)


def _quiet_solver_output():
    return fit_driver._quiet_solver_output()


def _suffix_token(output_suffix: str) -> str:
    token = output_suffix.strip()
    token = token[1:] if token.startswith("-") else token
    if not token:
        raise ValueError("--output-suffix must not be empty")
    return token


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _fail_if_outputs_exist(paths: list[Path]) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing artifacts:\n" + "\n".join(existing)
        )


def _load_experiment_averages() -> tuple[float, list[dict[str, float]], dict[str, float]]:
    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = (df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas).to_numpy()
    u_water = (df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02).to_numpy()
    p_fin = float(df_exp["Pfin (psig)"][0])
    p_ws = df_exp["Pw (psig)"].to_numpy()
    averaged = []
    for index in range(3):
        averaged.append(
            {
                "experiment_index": float(index + 1),
                "Pw_psig_avg": float(np.mean(p_ws[index * 3:(index + 1) * 3])),
                "Vgas_exp": float(np.mean(u_gas[index * 3:(index + 1) * 3])),
                "Vwater_exp": float(np.mean(u_water[index * 3:(index + 1) * 3])),
            }
        )
    gas_values = np.asarray([entry["Vgas_exp"] for entry in averaged], dtype=float)
    water_values = np.asarray([entry["Vwater_exp"] for entry in averaged], dtype=float)
    denominator_report = fit_driver.validate_relative_denominators(gas_values, water_values)
    return p_fin, averaged, denominator_report


def _solve_outlet(
    *,
    p_fin: float,
    p_w: float,
    k: int,
    varphi: float,
    num_refinements: int,
    k_yy_scale: float,
    pi_scale: float,
    gas_mobility: str,
) -> dict[str, float]:
    params = Parameters(p_f__psig=p_fin, p_w__psig=float(p_w))
    params.scale()
    params.K_yy *= float(k_yy_scale)
    pi = params.pi * float(pi_scale)
    characteristic_flux = pi * params.p_f * params.l_x * params.l_y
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
            gas_mobility=gas_mobility,
            **params.make_kwargs(),
        )
        solver.assemble()
        _, _, ug, _, _, ul, _ = solver.solve_iteratively()
    solver.compute_dimensionless_outlet_velocities(ug, ul)
    return {
        "Ug_out": float(solver.Ug_out),
        "Ul_out": float(solver.Ul_out),
        "Vgas_model": float(solver.Ug_out * characteristic_flux),
        "Vwater_model": float(solver.Ul_out * characteristic_flux),
        "characteristic_flux": float(characteristic_flux),
        "K": float(params.K_yy),
        "Pi": float(pi),
    }


class RelativeObjectiveEvaluator:
    """Cached dimensional relative objective.

    ``pi_scale`` only rescales the dimensional outlet flow; it does not enter
    the dimensionless FlowCell solve. For each new ``k_yy_scale`` we solve the
    three experiments once at ``pi_scale = 1`` and reuse those coefficients for
    all subsequent ``pi_scale`` evaluations.
    """

    def __init__(
        self,
        *,
        model: str,
        p_fin: float,
        averaged: list[dict[str, float]],
        k: int,
        varphi: float,
        num_refinements: int,
        coefficient_cache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.model = model
        self.p_fin = p_fin
        self.averaged = averaged
        self.k = k
        self.varphi = varphi
        self.num_refinements = num_refinements
        self.coefficient_cache = coefficient_cache
        self.objective_evaluations = 0
        self.solver_k_evaluations = 0

    def _coefficients(self, k_yy_scale: float) -> tuple[np.ndarray, np.ndarray]:
        key = (self.model, float(k_yy_scale))
        if key not in self.coefficient_cache:
            gas_coefficients = []
            water_coefficients = []
            for entry in self.averaged:
                outlet = _solve_outlet(
                    p_fin=self.p_fin,
                    p_w=float(entry["Pw_psig_avg"]),
                    k=self.k,
                    varphi=self.varphi,
                    num_refinements=self.num_refinements,
                    k_yy_scale=float(k_yy_scale),
                    pi_scale=1.0,
                    gas_mobility=self.model,
                )
                gas_coefficients.append(float(outlet["Vgas_model"]))
                water_coefficients.append(float(outlet["Vwater_model"]))
            self.coefficient_cache[key] = (
                np.asarray(gas_coefficients, dtype=float),
                np.asarray(water_coefficients, dtype=float),
            )
            self.solver_k_evaluations += 1
        return self.coefficient_cache[key]

    def terms(self, k_yy_scale: float, pi_scale: float) -> dict[str, float]:
        gas_coefficients, water_coefficients = self._coefficients(k_yy_scale)
        gas_exp = np.asarray([entry["Vgas_exp"] for entry in self.averaged], dtype=float)
        water_exp = np.asarray([entry["Vwater_exp"] for entry in self.averaged], dtype=float)
        gas_model = float(pi_scale) * gas_coefficients
        water_model = float(pi_scale) * water_coefficients
        gas_errors = np.abs(gas_model - gas_exp) / np.abs(gas_exp)
        water_errors = np.abs(water_model - water_exp) / np.abs(water_exp)
        gas_term = float(np.max(gas_errors))
        water_term = float(np.max(water_errors))
        return {
            "gas_term": gas_term,
            "water_term": water_term,
            "objective": float(water_term + GAS_WEIGHT * gas_term),
        }

    def objective(self, x: np.ndarray) -> float:
        self.objective_evaluations += 1
        k_yy_scale = float(x[0])
        pi_scale = float(x[1])
        terms = self.terms(k_yy_scale, pi_scale)
        print(
            f"Objective (relative, max, gas_residual_weight={GAS_WEIGHT}, cached), x:",
            terms["objective"],
            np.asarray([k_yy_scale, pi_scale]),
        )
        return float(terms["objective"])

    def optimize_pi(
        self,
        *,
        k_yy_scale: float,
        pi_bounds: tuple[float, float],
        x_tolerance: float,
    ) -> tuple[float, dict[str, float], object]:
        result = minimize_scalar(
            lambda pi_scale: self.terms(float(k_yy_scale), float(pi_scale))["objective"],
            method="bounded",
            bounds=pi_bounds,
            options={"xatol": float(x_tolerance)},
        )
        terms = self.terms(float(k_yy_scale), float(result.x))
        return float(result.x), terms, result


def _evaluate_fit_residuals(
    *,
    model: str,
    p_fin: float,
    averaged: list[dict[str, float]],
    k_yy_scale: float,
    pi_scale: float,
    k: int,
    varphi: float,
    num_refinements: int,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    residual_rows: list[dict[str, object]] = []
    gas_abs_values = []
    water_abs_values = []
    for entry in averaged:
        outlet = _solve_outlet(
            p_fin=p_fin,
            p_w=float(entry["Pw_psig_avg"]),
            k=k,
            varphi=varphi,
            num_refinements=num_refinements,
            k_yy_scale=k_yy_scale,
            pi_scale=pi_scale,
            gas_mobility=model,
        )
        gas_exp = float(entry["Vgas_exp"])
        water_exp = float(entry["Vwater_exp"])
        gas_model = float(outlet["Vgas_model"])
        water_model = float(outlet["Vwater_model"])
        gas_signed = (gas_model - gas_exp) / gas_exp
        water_signed = (water_model - water_exp) / water_exp
        gas_abs = abs(gas_signed)
        water_abs = abs(water_signed)
        gas_abs_values.append(gas_abs)
        water_abs_values.append(water_abs)
        residual_rows.append(
            {
                "model": model,
                "experiment_index": int(entry["experiment_index"]),
                "Pw_psig_avg": float(entry["Pw_psig_avg"]),
                "Q_g_exp": gas_exp,
                "Q_g_model": gas_model,
                "gas_signed_relative_residual": gas_signed,
                "gas_abs_relative_residual": gas_abs,
                "Q_L_exp": water_exp,
                "Q_L_model": water_model,
                "water_signed_relative_residual": water_signed,
                "water_abs_relative_residual": water_abs,
            }
        )
    gas_term = float(np.max(gas_abs_values))
    water_term = float(np.max(water_abs_values))
    return (
        {
            "gas_term": gas_term,
            "water_term": water_term,
            "objective": float(water_term + GAS_WEIGHT * gas_term),
        },
        residual_rows,
    )


def _bound_report(
    *,
    k_yy_scale: float,
    pi_scale: float,
    k_bounds: tuple[float, float],
    pi_bounds: tuple[float, float],
) -> dict[str, object]:
    distances = {
        "distance_k_low": float(k_yy_scale - k_bounds[0]),
        "distance_k_high": float(k_bounds[1] - k_yy_scale),
        "distance_pi_low": float(pi_scale - pi_bounds[0]),
        "distance_pi_high": float(pi_bounds[1] - pi_scale),
    }
    active = [
        name.removeprefix("distance_")
        for name, distance in distances.items()
        if distance <= BOUND_EDGE_TOLERANCE
    ]
    if len(active) >= 2:
        status = "corner"
    elif len(active) == 1:
        status = "edge"
    else:
        status = "interior"
    suspicious = any(
        distance <= VGM_BOUNDARY_SUSPICIOUS_DISTANCE
        for distance in distances.values()
    )
    return {
        **distances,
        "bound_status": status,
        "active_bounds": ",".join(active),
        "boundary_suspicious": bool(suspicious),
    }


def _check_starts_in_bounds(
    *,
    model: str,
    starts: list[tuple[float, float]],
    k_bounds: tuple[float, float],
    pi_bounds: tuple[float, float],
) -> None:
    for start in starts:
        k_start, pi_start = start
        if not (k_bounds[0] <= k_start <= k_bounds[1]) or not (
            pi_bounds[0] <= pi_start <= pi_bounds[1]
        ):
            raise ValueError(
                f"{model} start {start} is outside bounds "
                f"K={k_bounds}, Pi={pi_bounds}"
            )


def _run_reduced_scalar(
    *,
    model: str,
    starts: list[tuple[float, float]],
    k_bounds: tuple[float, float],
    pi_bounds: tuple[float, float],
    optimizer_options: dict[str, float | int],
    p_fin: float,
    averaged: list[dict[str, float]],
    k: int,
    varphi: float,
    num_refinements: int,
) -> tuple[list[dict[str, object]], dict[str, object], list[dict[str, object]]]:
    _check_starts_in_bounds(
        model=model, starts=starts, k_bounds=k_bounds, pi_bounds=pi_bounds
    )
    coefficient_cache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
    evaluator = RelativeObjectiveEvaluator(
        model=model,
        p_fin=p_fin,
        averaged=averaged,
        k=k,
        varphi=varphi,
        num_refinements=num_refinements,
        coefficient_cache=coefficient_cache,
    )
    pi_x_tolerance = float(optimizer_options.get("pi_xatol", 1.0e-8))
    best_by_k: dict[float, tuple[float, dict[str, float], object]] = {}

    def objective_k(k_yy_scale: float) -> float:
        pi_scale, terms, pi_result = evaluator.optimize_pi(
            k_yy_scale=float(k_yy_scale),
            pi_bounds=pi_bounds,
            x_tolerance=pi_x_tolerance,
        )
        best_by_k[float(k_yy_scale)] = (pi_scale, terms, pi_result)
        evaluator.objective_evaluations += 1
        print(
            f"Objective (relative, max, gas_residual_weight={GAS_WEIGHT}, reduced), x:",
            terms["objective"],
            np.asarray([float(k_yy_scale), pi_scale]),
        )
        return float(terms["objective"])

    scalar_options: dict[str, float | int] = {
        "xatol": float(optimizer_options.get("xatol", 1.0e-4)),
    }
    if "maxiter" in optimizer_options:
        scalar_options["maxiter"] = int(optimizer_options["maxiter"])
    result = minimize_scalar(
        objective_k,
        method="bounded",
        bounds=k_bounds,
        options=scalar_options,
    )
    final_k = float(result.x)
    final_pi, terms, pi_result = evaluator.optimize_pi(
        k_yy_scale=final_k,
        pi_bounds=pi_bounds,
        x_tolerance=pi_x_tolerance,
    )
    validation_terms, residuals = _evaluate_fit_residuals(
        model=model,
        p_fin=p_fin,
        averaged=averaged,
        k_yy_scale=final_k,
        pi_scale=final_pi,
        k=k,
        varphi=varphi,
        num_refinements=num_refinements,
    )
    if abs(float(validation_terms["objective"]) - float(terms["objective"])) > 1.0e-8:
        raise RuntimeError(
            "Reduced objective validation mismatch: "
            f"reduced={terms['objective']:.12e}, "
            f"direct={validation_terms['objective']:.12e}"
        )
    optimizer_solver_k_evaluations = int(evaluator.solver_k_evaluations)
    start_terms_by_index = [
        evaluator.terms(float(start[0]), float(start[1])) for start in starts
    ]
    total_solver_k_evaluations = int(evaluator.solver_k_evaluations)
    bound_report = _bound_report(
        k_yy_scale=final_k,
        pi_scale=final_pi,
        k_bounds=k_bounds,
        pi_bounds=pi_bounds,
    )
    rows: list[dict[str, object]] = []
    for start_index, start in enumerate(starts, start=1):
        start_terms = start_terms_by_index[start_index - 1]
        row = {
            "model": model,
            "start_index": start_index,
            "start_k_yy_scale": float(start[0]),
            "start_pi_scale": float(start[1]),
            "start_objective": start_terms["objective"],
            "final_k_yy_scale": final_k,
            "final_pi_scale": final_pi,
            "gas_term": terms["gas_term"],
            "water_term": terms["water_term"],
            "objective": terms["objective"],
            "optimizer_fun": float(result.fun),
            "objective_minus_optimizer_fun": float(terms["objective"] - result.fun),
            "success": bool(result.success and pi_result.success),
            "status": int(0 if result.success and pi_result.success else 1),
            "message": f"K search: {result.message}; Pi search: {pi_result.message}",
            "evals": int(getattr(result, "nfev", evaluator.objective_evaluations)),
            "nfev": int(getattr(result, "nfev", evaluator.objective_evaluations)),
            "nit": int(getattr(result, "nit", -1)),
            "inner_pi_evals_at_final_k": int(getattr(pi_result, "nfev", -1)),
            "solver_k_evaluations": optimizer_solver_k_evaluations,
            "solver_k_evaluations_including_start_diagnostics": total_solver_k_evaluations,
            "coefficient_cache_size": int(len(coefficient_cache)),
            "optimizer_method": "ReducedScalar",
            "optimizer_options": json.dumps(optimizer_options, sort_keys=True),
            "bounds_method": "scipy.optimize.minimize_scalar bounded K plus bounded Pi search",
            "objective_evaluator": "cached linear pi_scale dimensional relative objective",
            "start_role": "diagnostic seed; reduced scalar optimizer is start-independent",
            "k_bounds_low": float(k_bounds[0]),
            "k_bounds_high": float(k_bounds[1]),
            "pi_bounds_low": float(pi_bounds[0]),
            "pi_bounds_high": float(pi_bounds[1]),
            **bound_report,
        }
        rows.append(row)
    best_row = rows[0]
    return rows, best_row, residuals


def _run_multistart(
    *,
    model: str,
    starts: list[tuple[float, float]],
    k_bounds: tuple[float, float],
    pi_bounds: tuple[float, float],
    optimizer_method: str,
    optimizer_options: dict[str, float | int],
    p_fin: float,
    averaged: list[dict[str, float]],
    k: int,
    varphi: float,
    num_refinements: int,
) -> tuple[list[dict[str, object]], dict[str, object], list[dict[str, object]]]:
    if optimizer_method == "ReducedScalar":
        return _run_reduced_scalar(
            model=model,
            starts=starts,
            k_bounds=k_bounds,
            pi_bounds=pi_bounds,
            optimizer_options=optimizer_options,
            p_fin=p_fin,
            averaged=averaged,
            k=k,
            varphi=varphi,
            num_refinements=num_refinements,
        )
    _check_starts_in_bounds(
        model=model, starts=starts, k_bounds=k_bounds, pi_bounds=pi_bounds
    )
    rows: list[dict[str, object]] = []
    best_row: dict[str, object] | None = None
    best_residuals: list[dict[str, object]] = []
    coefficient_cache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray]] = {}
    for start_index, start in enumerate(starts, start=1):
        evaluator = RelativeObjectiveEvaluator(
            model=model,
            p_fin=p_fin,
            averaged=averaged,
            k=k,
            varphi=varphi,
            num_refinements=num_refinements,
            coefficient_cache=coefficient_cache,
        )
        result = minimize(
            evaluator.objective,
            [float(start[0]), float(start[1])],
            method=optimizer_method,
            bounds=[k_bounds, pi_bounds],
            options=optimizer_options,
        )
        terms = evaluator.terms(float(result.x[0]), float(result.x[1]))
        validation_terms, residuals = _evaluate_fit_residuals(
            model=model,
            p_fin=p_fin,
            averaged=averaged,
            k_yy_scale=float(result.x[0]),
            pi_scale=float(result.x[1]),
            k=k,
            varphi=varphi,
            num_refinements=num_refinements,
        )
        if abs(float(validation_terms["objective"]) - float(terms["objective"])) > 1.0e-8:
            raise RuntimeError(
                "Cached objective validation mismatch: "
                f"cached={terms['objective']:.12e}, "
                f"direct={validation_terms['objective']:.12e}"
            )
        bound_report = _bound_report(
            k_yy_scale=float(result.x[0]),
            pi_scale=float(result.x[1]),
            k_bounds=k_bounds,
            pi_bounds=pi_bounds,
        )
        row = {
            "model": model,
            "start_index": start_index,
            "start_k_yy_scale": float(start[0]),
            "start_pi_scale": float(start[1]),
            "final_k_yy_scale": float(result.x[0]),
            "final_pi_scale": float(result.x[1]),
            "gas_term": terms["gas_term"],
            "water_term": terms["water_term"],
            "objective": terms["objective"],
            "optimizer_fun": float(result.fun),
            "objective_minus_optimizer_fun": float(terms["objective"] - result.fun),
            "success": bool(result.success),
            "status": int(getattr(result, "status", -1)),
            "message": str(result.message),
            "evals": int(evaluator.objective_evaluations),
            "nfev": int(getattr(result, "nfev", evaluator.objective_evaluations)),
            "nit": int(getattr(result, "nit", -1)),
            "solver_k_evaluations": int(evaluator.solver_k_evaluations),
            "coefficient_cache_size": int(len(coefficient_cache)),
            "optimizer_method": optimizer_method,
            "optimizer_options": json.dumps(optimizer_options, sort_keys=True),
            "bounds_method": "scipy.optimize.minimize explicit bounds",
            "objective_evaluator": "cached linear pi_scale dimensional relative objective",
            "k_bounds_low": float(k_bounds[0]),
            "k_bounds_high": float(k_bounds[1]),
            "pi_bounds_low": float(pi_bounds[0]),
            "pi_bounds_high": float(pi_bounds[1]),
            **bound_report,
        }
        rows.append(row)
        if best_row is None or float(row["objective"]) < float(best_row["objective"]):
            best_row = row
            best_residuals = residuals
    if best_row is None:
        raise RuntimeError(f"No {model} optimization rows were produced")
    return rows, best_row, best_residuals


def _basin_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    objectives = np.asarray([float(row["objective"]) for row in rows], dtype=float)
    final_k = np.asarray([float(row["final_k_yy_scale"]) for row in rows], dtype=float)
    final_pi = np.asarray([float(row["final_pi_scale"]) for row in rows], dtype=float)
    best = float(np.min(objectives))
    close = np.isclose(objectives, best, rtol=1.0e-5, atol=1.0e-6)
    return {
        "best_objective": best,
        "worst_objective": float(np.max(objectives)),
        "objective_spread": float(np.max(objectives) - best),
        "final_k_min": float(np.min(final_k)),
        "final_k_max": float(np.max(final_k)),
        "final_pi_min": float(np.min(final_pi)),
        "final_pi_max": float(np.max(final_pi)),
        "starts_within_tolerance_of_best": int(np.count_nonzero(close)),
        "num_starts": int(len(rows)),
        "all_starts_close_to_best": bool(np.all(close)),
    }


def _fit_payload(
    *,
    selected: dict[str, object],
    k: int,
    varphi: float,
    num_refinements: int,
) -> dict[str, object]:
    return {
        "k_yy_scale": float(selected["final_k_yy_scale"]),
        "pi_scale": float(selected["final_pi_scale"]),
        "objective": float(selected["objective"]),
        "success": bool(selected["success"]),
        "status": int(selected["status"]),
        "message": str(selected["message"]),
        "k": int(k),
        "varphi": float(varphi),
        "num_refinements": int(num_refinements),
        "gas_mobility": str(selected["model"]),
        "norm": "max",
        "objective_formulation": "relative",
        "gas_weight": GAS_WEIGHT,
        "k_bounds": [float(selected["k_bounds_low"]), float(selected["k_bounds_high"])],
        "pi_bounds": [float(selected["pi_bounds_low"]), float(selected["pi_bounds_high"])],
        "initial_guess": [
            float(selected["start_k_yy_scale"]),
            float(selected["start_pi_scale"]),
        ],
        "selected_start_index": int(selected["start_index"]),
        "optimizer_method": str(selected["optimizer_method"]),
        "optimizer_options": json.loads(str(selected["optimizer_options"])),
        "bounds_method": str(selected["bounds_method"]),
        "objective_evaluator": str(selected["objective_evaluator"]),
        "objective_evaluations": int(selected["evals"]),
        "nfev": int(selected["nfev"]),
        "nit": int(selected["nit"]),
        "solver_k_evaluations": int(selected["solver_k_evaluations"]),
        "solver_k_evaluations_including_start_diagnostics": int(
            selected.get(
                "solver_k_evaluations_including_start_diagnostics",
                selected["solver_k_evaluations"],
            )
        ),
        "gas_term": float(selected["gas_term"]),
        "water_term": float(selected["water_term"]),
        "bound_status": str(selected["bound_status"]),
        "active_bounds": str(selected["active_bounds"]),
        "boundary_suspicious": bool(selected["boundary_suspicious"]),
        "distance_to_bounds": {
            "k_low": float(selected["distance_k_low"]),
            "k_high": float(selected["distance_k_high"]),
            "pi_low": float(selected["distance_pi_low"]),
            "pi_high": float(selected["distance_pi_high"]),
        },
        "sigma_min_sample_interval": 0,
        "sigma_min_sampled_newton_solves": 0,
        "sigma_min_star_worst_sampled": None,
        "sigma_min_star_below_soft_warn_count": 0,
    }


def _smooth_sweep(
    *,
    p_fin: float,
    fit: dict[str, object],
    gas_mobility: str,
    num_points: int = 10,
) -> pd.DataFrame:
    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    p_w_max = float(df_exp["Pw (psig)"].max())
    p_ws = sorted(np.linspace(20.0, p_w_max, num_points).tolist(), reverse=True)
    rows = []
    for p_w in p_ws:
        try:
            result = _solve_outlet(
                p_fin=p_fin,
                p_w=p_w,
                k=int(fit["k"]),
                varphi=float(fit["varphi"]),
                num_refinements=int(fit["num_refinements"]),
                k_yy_scale=float(fit["k_yy_scale"]),
                pi_scale=float(fit["pi_scale"]),
                gas_mobility=gas_mobility,
            )
            rows.append(
                {
                    "Pw (psig)": p_w,
                    "Vg out mixed": result["Vgas_model"],
                    "Vl out mixed": result["Vwater_model"],
                }
            )
        except AssertionError:
            rows.append(
                {"Pw (psig)": p_w, "Vg out mixed": np.nan, "Vl out mixed": np.nan}
            )
    return pd.DataFrame(rows)


def _write_candidate_overlay(
    *,
    p_fin: float,
    corey_fit: dict[str, object],
    vgm_fit: dict[str, object],
    corey_smooth_path: Path,
    vgm_smooth_path: Path,
    figure_path: Path,
) -> None:
    corey_smooth = _smooth_sweep(p_fin=p_fin, fit=corey_fit, gas_mobility="corey")
    vgm_smooth = _smooth_sweep(p_fin=p_fin, fit=vgm_fit, gas_mobility="vgm")
    corey_smooth.to_csv(corey_smooth_path, index=False)
    vgm_smooth.to_csv(vgm_smooth_path, index=False)

    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02
    dps = df_exp["Pw (psig)"]

    fig, ax = plt.subplots(nrows=2, figsize=(5.4, 5.4), sharex=True)
    ax[0].plot(dps, u_gas * 60.0, "o", label="Experiment", mfc="None", color="black")
    ax[1].plot(dps, u_water, "o", label="Experiment", mfc="None", color="black")
    ax[0].plot(
        corey_smooth["Pw (psig)"],
        corey_smooth["Vg out mixed"] * 60.0,
        "--d",
        label="Corey relative-w10",
        mfc="None",
        color="tab:blue",
    )
    ax[1].plot(
        corey_smooth["Pw (psig)"],
        corey_smooth["Vl out mixed"],
        "--d",
        label="Corey relative-w10",
        mfc="None",
        color="tab:blue",
    )
    ax[0].plot(
        vgm_smooth["Pw (psig)"],
        vgm_smooth["Vg out mixed"] * 60.0,
        ":+",
        label="VGM relative-w10",
        color="tab:red",
        linewidth=2.0,
    )
    ax[1].plot(
        vgm_smooth["Pw (psig)"],
        vgm_smooth["Vl out mixed"],
        ":+",
        label="VGM relative-w10",
        color="tab:red",
        linewidth=2.0,
    )
    ax[1].set_xlabel("Water inlet pressure (psig)")
    ax[0].set_ylabel("Outlet flow rate (mol/s)")
    ax[1].set_ylabel("Outlet flow rate (mol/min)")
    ax[0].grid()
    ax[1].grid()
    ax[0].set_xlim([10.0, 70.0])
    ax[0].legend(facecolor="None", fontsize=8)
    ax[1].legend(facecolor="None", fontsize=8)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.98, hspace=0.04)
    fig.savefig(figure_path, transparent=True, dpi=150)
    plt.close(fig)


def _parse_starts(
    values: list[list[float]] | None,
    default: tuple[tuple[float, float], ...],
) -> list[tuple[float, float]]:
    if values is None:
        return [(float(k), float(pi)) for k, pi in default]
    return [(float(k), float(pi)) for k, pi in values]


def _optimizer_options(
    *,
    method: str,
    maxfev_per_start: int | None,
    x_tolerance: float,
    f_tolerance: float,
) -> dict[str, float | int]:
    options: dict[str, float | int] = {}
    if method == "Nelder-Mead":
        options["xatol"] = float(x_tolerance)
        options["fatol"] = float(f_tolerance)
    elif method == "Powell":
        options["xtol"] = float(x_tolerance)
        options["ftol"] = float(f_tolerance)
    elif method == "ReducedScalar":
        options["xatol"] = float(x_tolerance)
        options["pi_xatol"] = 1.0e-8
    else:
        raise ValueError(f"Unknown optimizer method: {method}")
    if maxfev_per_start is not None:
        if method == "ReducedScalar":
            options["maxiter"] = int(maxfev_per_start)
        else:
            options["maxfev"] = int(maxfev_per_start)
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-suffix", default="rel-w10-bounded-refit")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--varphi", type=float, default=0.1)
    parser.add_argument("--num-refinements", type=int, default=4)
    parser.add_argument("--corey-k-bounds", type=float, nargs=2, default=(0.4, 0.9))
    parser.add_argument("--corey-pi-bounds", type=float, nargs=2, default=(0.7, 1.5))
    parser.add_argument("--vgm-k-bounds", type=float, nargs=2, default=(0.60, 1.05))
    parser.add_argument("--vgm-pi-bounds", type=float, nargs=2, default=(0.55, 0.85))
    parser.add_argument(
        "--optimizer-method",
        choices=("Nelder-Mead", "Powell", "ReducedScalar"),
        default="ReducedScalar",
        help="Bounded scipy optimizer used for each multi-start run.",
    )
    parser.add_argument(
        "--maxfev-per-start",
        type=int,
        default=None,
        help="Optional maximum objective evaluations per start.",
    )
    parser.add_argument("--x-tolerance", type=float, default=1.0e-4)
    parser.add_argument("--f-tolerance", type=float, default=1.0e-4)
    parser.add_argument(
        "--corey-start",
        action="append",
        nargs=2,
        type=float,
        metavar=("K_YY_SCALE", "PI_SCALE"),
    )
    parser.add_argument(
        "--vgm-start",
        action="append",
        nargs=2,
        type=float,
        metavar=("K_YY_SCALE", "PI_SCALE"),
    )
    args = parser.parse_args()

    suffix = _suffix_token(args.output_suffix)
    paths = {
        "fit_results_csv": SIM_DIR / f"fit-results-{suffix}.csv",
        "fit_starts_csv": SIM_DIR / f"fit-starts-{suffix}.csv",
        "fit_residuals_csv": SIM_DIR / f"fit-residuals-{suffix}.csv",
        "fit_results_json": SIM_DIR / f"fit-results-{suffix}.json",
        "corey_fit_json": SIM_DIR / f"fit-legacy-1d-{suffix}.json",
        "vgm_fit_json": SIM_DIR / f"fit-legacy-1d-vgm-{suffix}.json",
        "corey_smooth_csv": SIM_DIR / f"results-corey-{suffix}-smooth.csv",
        "vgm_smooth_csv": SIM_DIR / f"results-vgm-{suffix}-smooth.csv",
        "figure": FIGURE_DIR / f"figure10-relative-w10-bounded-refit.png",
    }
    _fail_if_outputs_exist(list(paths.values()))

    p_fin, averaged, denominator_report = _load_experiment_averages()
    print(
        "Relative-objective experimental denominator minima: "
        f"min(|Q_g|)={denominator_report['min_abs_gas_flow']:.6e}, "
        f"min(|Q_L|)={denominator_report['min_abs_water_flow']:.6e}"
    )

    corey_starts = _parse_starts(args.corey_start, DEFAULT_COREY_STARTS)
    vgm_starts = _parse_starts(args.vgm_start, DEFAULT_VGM_STARTS)
    corey_bounds = (tuple(float(v) for v in args.corey_k_bounds), tuple(float(v) for v in args.corey_pi_bounds))
    vgm_bounds = (tuple(float(v) for v in args.vgm_k_bounds), tuple(float(v) for v in args.vgm_pi_bounds))
    optimizer_options = _optimizer_options(
        method=args.optimizer_method,
        maxfev_per_start=args.maxfev_per_start,
        x_tolerance=args.x_tolerance,
        f_tolerance=args.f_tolerance,
    )

    print("Running Corey relative-w10 multi-start refit")
    corey_rows, corey_best, corey_residuals = _run_multistart(
        model="corey",
        starts=corey_starts,
        k_bounds=corey_bounds[0],
        pi_bounds=corey_bounds[1],
        optimizer_method=args.optimizer_method,
        optimizer_options=optimizer_options,
        p_fin=p_fin,
        averaged=averaged,
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )
    print("Running VGM bounded relative-w10 multi-start refit")
    vgm_rows, vgm_best, vgm_residuals = _run_multistart(
        model="vgm",
        starts=vgm_starts,
        k_bounds=vgm_bounds[0],
        pi_bounds=vgm_bounds[1],
        optimizer_method=args.optimizer_method,
        optimizer_options=optimizer_options,
        p_fin=p_fin,
        averaged=averaged,
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )

    corey_fit = _fit_payload(
        selected=corey_best,
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )
    vgm_fit = _fit_payload(
        selected=vgm_best,
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )
    selected_rows = [
        {**corey_best, "selected": True},
        {**vgm_best, "selected": True},
    ]
    all_start_rows = corey_rows + vgm_rows
    residual_rows = corey_residuals + vgm_residuals

    paths["corey_fit_json"].write_text(json.dumps(corey_fit, indent=2) + "\n")
    paths["vgm_fit_json"].write_text(json.dumps(vgm_fit, indent=2) + "\n")
    _write_csv(paths["fit_results_csv"], selected_rows)
    _write_csv(paths["fit_starts_csv"], all_start_rows)
    _write_csv(paths["fit_residuals_csv"], residual_rows)

    _write_candidate_overlay(
        p_fin=p_fin,
        corey_fit=corey_fit,
        vgm_fit=vgm_fit,
        corey_smooth_path=paths["corey_smooth_csv"],
        vgm_smooth_path=paths["vgm_smooth_csv"],
        figure_path=paths["figure"],
    )

    payload = {
        "suffix": suffix,
        "objective_formulation": "relative",
        "norm": "max",
        "gas_weight": GAS_WEIGHT,
        "optimizer_method": args.optimizer_method,
        "optimizer_options": optimizer_options,
        "bounds_method": (
            "scipy.optimize.minimize_scalar bounded K plus bounded Pi search"
            if args.optimizer_method == "ReducedScalar"
            else "scipy.optimize.minimize explicit bounds"
        ),
        "objective_evaluator": "cached linear pi_scale dimensional relative objective",
        "relative_denominator_report": denominator_report,
        "corey": {
            "bounds": {"k": list(corey_bounds[0]), "pi": list(corey_bounds[1])},
            "starts": corey_starts,
            "selected": corey_fit,
            "basin_summary": _basin_summary(corey_rows),
        },
        "vgm": {
            "bounds": {"k": list(vgm_bounds[0]), "pi": list(vgm_bounds[1])},
            "starts": vgm_starts,
            "selected": vgm_fit,
            "basin_summary": _basin_summary(vgm_rows),
            "boundary_suspicious_threshold": VGM_BOUNDARY_SUSPICIOUS_DISTANCE,
        },
        "artifacts": {name: str(path) for name, path in paths.items()},
    }
    paths["fit_results_json"].write_text(json.dumps(payload, indent=2) + "\n")

    for name, path in paths.items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
