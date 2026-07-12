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
from flowcell_1d.legacy_1d_artifacts import (
    CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    CONVERGENCE_DEFAULT_GAS_M,
    CONVERGENCE_DEFAULT_GAS_POWER,
    CONVERGENCE_DEFAULT_LAMBDA_G_B,
    CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    CONVERGENCE_DEFAULT_LIQUID_POWER,
    CONVERGENCE_DEFAULT_RAW_VGM_B,
    CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    normalize_gas_mobility,
)
from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.units import psig_to_Pa
from flowcell_1d.vgm_gas_tail import VGMGasTailSpec
from flowcell_1d.vgm_gas_regularization import DEFAULT_ALPHA, DEFAULT_CHI


SIM_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
GAS_WEIGHT = 10.0
BOUND_EDGE_TOLERANCE = 1.0e-8
VGM_BOUNDARY_SUSPICIOUS_DISTANCE = 0.02

DEFAULT_RATIONAL_STARTS = (
    (0.7629716515, 0.7659014718),
    (0.70, 0.70),
    (0.80, 0.70),
    (0.70, 0.85),
    (0.90, 0.80),
)
DEFAULT_COREY_STARTS = DEFAULT_RATIONAL_STARTS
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
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
) -> dict[str, float]:
    params = Parameters(p_f__psig=p_fin, p_w__psig=float(p_w))
    params.scale()
    params.K_yy *= float(k_yy_scale)
    pi = params.pi * float(pi_scale)
    # Molar-rate unit Q_pi = pi * p_out * l_x * l_y (outlet-pressure
    # normalized), matching run_legacy_1d and the manuscript scale.
    characteristic_flux = pi * params.p_ref * params.l_x * params.l_y

    def build_solver(refinements: int) -> FlowCell:
        built = FlowCell(
            k=k,
            varphi=varphi,
            structured=False,
            num_refinements=refinements,
            parameter_update="fixed",
            theta_fixed=1.0,
            mu_fixed=0.0,
            # Shift-free fit path: the mesh-continuation retry below is the
            # only solver-level aid (same Newton path as the mesh study).
            nu_fixed=0.0,
            gas_mobility=gas_mobility,
            liquid_mobility=liquid_mobility,
            liquid_power=liquid_power,
            gas_power=gas_power,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            lambda_g_b=lambda_g_b,
            gas_tail_spec=gas_tail_spec,
            gas_alpha=gas_alpha,
            gas_chi=gas_chi,
            gas_m=gas_m,
            capillary_model=capillary_model,
            capillary_bc_beta=capillary_bc_beta,
            **params.make_kwargs(),
        )
        built.assemble()
        return built

    used_mesh_continuation = False
    with _quiet_solver_output():
        solver = build_solver(num_refinements)
        try:
            _, _, ug, _, _, ul, _ = solver.solve_iteratively()
        except AssertionError:
            # Cold Newton on the rho-coupled outlet trace row can stall at
            # some (k_yy_scale, p_w) trial points on the fine mesh. Retry
            # from the converged solution of the same system two refinement
            # levels coarser (mesh-continuation warm start); the converged
            # fine-mesh solution is unchanged.
            used_mesh_continuation = True
            coarse = build_solver(max(num_refinements - 2, 0))
            coarse_solution = coarse.solve_iteratively()
            solver = build_solver(num_refinements)
            _, _, ug, _, _, ul, _ = solver.solve_iteratively(
                initial_guess=coarse_solution
            )
    if used_mesh_continuation:
        print(
            "[refit] mesh-continuation retry used at "
            f"k_yy_scale={k_yy_scale:.6g}, p_w={p_w:.6g} psig, "
            f"k={k}, r={num_refinements}",
            flush=True,
        )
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
        coefficient_cache: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray]],
        liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
        liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
        gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
        raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
        raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
        lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
        gas_tail_spec: VGMGasTailSpec | None = None,
        gas_alpha: float = DEFAULT_ALPHA,
        gas_chi: float = DEFAULT_CHI,
        gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
        capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
        capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    ) -> None:
        self.model = normalize_gas_mobility(model)
        self.liquid_mobility = str(liquid_mobility)
        self.liquid_power = float(liquid_power)
        self.gas_power = float(gas_power)
        self.raw_vgm_b = float(raw_vgm_b)
        self.raw_vgm_cap_s_c = float(raw_vgm_cap_s_c)
        self.lambda_g_b = float(lambda_g_b)
        self.gas_tail_spec = gas_tail_spec
        self.gas_tail_label = "" if gas_tail_spec is None else str(gas_tail_spec.label)
        self.gas_alpha = float(gas_alpha)
        self.gas_chi = float(gas_chi)
        self.gas_m = float(gas_m)
        self.capillary_model = str(capillary_model)
        self.capillary_bc_beta = float(capillary_bc_beta)
        self.p_fin = p_fin
        self.averaged = averaged
        self.k = k
        self.varphi = varphi
        self.num_refinements = num_refinements
        self.coefficient_cache = coefficient_cache
        self.objective_evaluations = 0
        self.solver_k_evaluations = 0

    def _coefficients(self, k_yy_scale: float) -> tuple[np.ndarray, np.ndarray]:
        key = (
            self.model,
            self.liquid_mobility,
            float(self.liquid_power),
            float(self.gas_power),
            float(self.raw_vgm_b),
            float(self.raw_vgm_cap_s_c),
            float(self.lambda_g_b),
            self.gas_tail_label,
            float(self.gas_alpha),
            float(self.gas_chi),
            float(self.gas_m),
            self.capillary_model,
            float(self.capillary_bc_beta),
            float(k_yy_scale),
        )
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
                    liquid_mobility=self.liquid_mobility,
                    liquid_power=self.liquid_power,
                    gas_power=self.gas_power,
                    raw_vgm_b=self.raw_vgm_b,
                    raw_vgm_cap_s_c=self.raw_vgm_cap_s_c,
                    lambda_g_b=self.lambda_g_b,
                    gas_tail_spec=self.gas_tail_spec,
                    gas_alpha=self.gas_alpha,
                    gas_chi=self.gas_chi,
                    gas_m=self.gas_m,
                    capillary_model=self.capillary_model,
                    capillary_bc_beta=self.capillary_bc_beta,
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
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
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
            liquid_mobility=liquid_mobility,
            liquid_power=liquid_power,
            gas_power=gas_power,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            lambda_g_b=lambda_g_b,
            gas_tail_spec=gas_tail_spec,
            gas_alpha=gas_alpha,
            gas_chi=gas_chi,
            gas_m=gas_m,
            capillary_model=capillary_model,
            capillary_bc_beta=capillary_bc_beta,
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
                "liquid_mobility": str(liquid_mobility),
                "liquid_power": float(liquid_power),
                "gas_power": float(gas_power),
                "raw_vgm_b": float(raw_vgm_b),
                "raw_vgm_cap_s_c": float(raw_vgm_cap_s_c),
                "lambda_g_b": float(lambda_g_b),
                "gas_alpha": float(gas_alpha),
                "gas_chi": float(gas_chi),
                "gas_m": float(gas_m),
                "capillary_model": str(capillary_model),
                "capillary_bc_beta": float(capillary_bc_beta),
                "gas_tail_label": "" if gas_tail_spec is None else str(gas_tail_spec.label),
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
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
) -> tuple[list[dict[str, object]], dict[str, object], list[dict[str, object]]]:
    _check_starts_in_bounds(
        model=model, starts=starts, k_bounds=k_bounds, pi_bounds=pi_bounds
    )
    model = normalize_gas_mobility(model)
    coefficient_cache: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray]] = {}
    evaluator = RelativeObjectiveEvaluator(
        model=model,
        p_fin=p_fin,
        averaged=averaged,
        k=k,
        varphi=varphi,
        num_refinements=num_refinements,
        coefficient_cache=coefficient_cache,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        gas_power=gas_power,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        lambda_g_b=lambda_g_b,
        gas_tail_spec=gas_tail_spec,
        gas_alpha=gas_alpha,
        gas_chi=gas_chi,
        gas_m=gas_m,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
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
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        gas_power=gas_power,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        lambda_g_b=lambda_g_b,
        gas_tail_spec=gas_tail_spec,
        gas_alpha=gas_alpha,
        gas_chi=gas_chi,
        gas_m=gas_m,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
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
            "liquid_mobility": str(liquid_mobility),
            "liquid_power": float(liquid_power),
            "gas_power": float(gas_power),
            "raw_vgm_b": float(raw_vgm_b),
            "raw_vgm_cap_s_c": float(raw_vgm_cap_s_c),
            "lambda_g_b": float(lambda_g_b),
            "gas_alpha": float(gas_alpha),
            "gas_chi": float(gas_chi),
            "gas_m": float(gas_m),
            "capillary_model": str(capillary_model),
            "capillary_bc_beta": float(capillary_bc_beta),
            "gas_tail_label": "" if gas_tail_spec is None else str(gas_tail_spec.label),
            "gas_tail_spec": "" if gas_tail_spec is None else json.dumps(gas_tail_spec.to_dict(), sort_keys=True),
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
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = CONVERGENCE_DEFAULT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
) -> tuple[list[dict[str, object]], dict[str, object], list[dict[str, object]]]:
    model = normalize_gas_mobility(model)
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
            liquid_mobility=liquid_mobility,
            liquid_power=liquid_power,
            gas_power=gas_power,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            lambda_g_b=lambda_g_b,
            gas_tail_spec=gas_tail_spec,
            gas_alpha=gas_alpha,
            gas_chi=gas_chi,
            gas_m=gas_m,
            capillary_model=capillary_model,
            capillary_bc_beta=capillary_bc_beta,
        )
    _check_starts_in_bounds(
        model=model, starts=starts, k_bounds=k_bounds, pi_bounds=pi_bounds
    )
    rows: list[dict[str, object]] = []
    best_row: dict[str, object] | None = None
    best_residuals: list[dict[str, object]] = []
    coefficient_cache: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray]] = {}
    for start_index, start in enumerate(starts, start=1):
        evaluator = RelativeObjectiveEvaluator(
            model=model,
            p_fin=p_fin,
            averaged=averaged,
            k=k,
            varphi=varphi,
            num_refinements=num_refinements,
            coefficient_cache=coefficient_cache,
            liquid_mobility=liquid_mobility,
            liquid_power=liquid_power,
            gas_power=gas_power,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            lambda_g_b=lambda_g_b,
            gas_tail_spec=gas_tail_spec,
            gas_alpha=gas_alpha,
            gas_chi=gas_chi,
            gas_m=gas_m,
            capillary_model=capillary_model,
            capillary_bc_beta=capillary_bc_beta,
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
            liquid_mobility=liquid_mobility,
            liquid_power=liquid_power,
            gas_power=gas_power,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            lambda_g_b=lambda_g_b,
            gas_tail_spec=gas_tail_spec,
            gas_alpha=gas_alpha,
            gas_chi=gas_chi,
            gas_m=gas_m,
            capillary_model=capillary_model,
            capillary_bc_beta=capillary_bc_beta,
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
            "liquid_mobility": str(liquid_mobility),
            "liquid_power": float(liquid_power),
            "gas_power": float(gas_power),
            "raw_vgm_b": float(raw_vgm_b),
            "raw_vgm_cap_s_c": float(raw_vgm_cap_s_c),
            "lambda_g_b": float(lambda_g_b),
            "gas_alpha": float(gas_alpha),
            "gas_chi": float(gas_chi),
            "gas_m": float(gas_m),
            "capillary_model": str(capillary_model),
            "capillary_bc_beta": float(capillary_bc_beta),
            "gas_tail_label": "" if gas_tail_spec is None else str(gas_tail_spec.label),
            "gas_tail_spec": "" if gas_tail_spec is None else json.dumps(gas_tail_spec.to_dict(), sort_keys=True),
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
    gas_tail_spec: VGMGasTailSpec | None = None,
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
        "liquid_mobility": str(
            selected.get("liquid_mobility", CONVERGENCE_DEFAULT_LIQUID_MOBILITY)
        ),
        "liquid_power": float(
            selected.get("liquid_power", CONVERGENCE_DEFAULT_LIQUID_POWER)
        ),
        "gas_power": float(selected.get("gas_power", CONVERGENCE_DEFAULT_GAS_POWER)),
        "raw_vgm_b": float(selected.get("raw_vgm_b", CONVERGENCE_DEFAULT_RAW_VGM_B)),
        "raw_vgm_cap_s_c": float(
            selected.get("raw_vgm_cap_s_c", CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C)
        ),
        "lambda_g_b": float(selected.get("lambda_g_b", CONVERGENCE_DEFAULT_LAMBDA_G_B)),
        "gas_alpha": float(selected.get("gas_alpha", DEFAULT_ALPHA)),
        "gas_chi": float(selected.get("gas_chi", DEFAULT_CHI)),
        "gas_m": float(selected.get("gas_m", CONVERGENCE_DEFAULT_GAS_M)),
        "capillary_model": str(selected.get("capillary_model", CONVERGENCE_DEFAULT_CAPILLARY_MODEL)),
        "capillary_bc_beta": float(
            selected.get("capillary_bc_beta", CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA)
        ),
        "gas_tail_label": "" if gas_tail_spec is None else str(gas_tail_spec.label),
        "gas_tail_spec": None if gas_tail_spec is None else gas_tail_spec.to_dict(),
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
    gas_tail_spec: VGMGasTailSpec | None = None,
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
                liquid_mobility=str(
                    fit.get("liquid_mobility", CONVERGENCE_DEFAULT_LIQUID_MOBILITY)
                ),
                liquid_power=float(fit.get("liquid_power", CONVERGENCE_DEFAULT_LIQUID_POWER)),
                gas_power=float(fit.get("gas_power", CONVERGENCE_DEFAULT_GAS_POWER)),
                raw_vgm_b=float(fit.get("raw_vgm_b", CONVERGENCE_DEFAULT_RAW_VGM_B)),
                raw_vgm_cap_s_c=float(
                    fit.get("raw_vgm_cap_s_c", CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C)
                ),
                lambda_g_b=float(fit.get("lambda_g_b", CONVERGENCE_DEFAULT_LAMBDA_G_B)),
                gas_tail_spec=gas_tail_spec,
                gas_alpha=float(fit.get("gas_alpha", DEFAULT_ALPHA)),
                gas_chi=float(fit.get("gas_chi", DEFAULT_CHI)),
                gas_m=float(fit.get("gas_m", CONVERGENCE_DEFAULT_GAS_M)),
                capillary_model=str(fit.get("capillary_model", CONVERGENCE_DEFAULT_CAPILLARY_MODEL)),
                capillary_bc_beta=float(
                    fit.get("capillary_bc_beta", CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA)
                ),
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
    rational_fit: dict[str, object],
    vgm_fit: dict[str, object],
    rational_smooth_path: Path,
    vgm_smooth_path: Path,
    figure_path: Path,
) -> None:
    rational_smooth = _smooth_sweep(p_fin=p_fin, fit=rational_fit, gas_mobility="rational")
    vgm_smooth = _smooth_sweep(p_fin=p_fin, fit=vgm_fit, gas_mobility="vgm")
    rational_smooth.to_csv(rational_smooth_path, index=False)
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
        rational_smooth["Pw (psig)"],
        rational_smooth["Vg out mixed"] * 60.0,
        "--d",
        label="Rational relative-w10",
        mfc="None",
        color="tab:blue",
    )
    ax[1].plot(
        rational_smooth["Pw (psig)"],
        rational_smooth["Vl out mixed"],
        "--d",
        label="Rational relative-w10",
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


def _parse_lambda_g_b_grid(text: str) -> list[float]:
    values = [float(value.strip()) for value in text.split(",") if value.strip()]
    if not values:
        raise ValueError("lambda_g_b profile grid must contain at least one value")
    if any(value <= -1.0 for value in values):
        raise ValueError("lambda_g_b profile values must be greater than -1")
    return list(dict.fromkeys(values))


def _profile_refinement_values(coarse_values: list[float], best_b: float) -> list[float]:
    best_index = coarse_values.index(best_b)
    if best_index == 0:
        return [-0.75, -0.625]
    if best_index == len(coarse_values) - 1:
        return [0.5, 0.75, 1.0]
    return [
        0.5*(coarse_values[best_index - 1] + best_b),
        0.5*(best_b + coarse_values[best_index + 1]),
    ]


def _load_profile_gate_status(path: Path | None) -> dict[float, dict[str, object]]:
    if path is None:
        return {}
    df = pd.read_csv(path)
    gates: dict[float, dict[str, object]] = {}
    for _, row in df.iterrows():
        lambda_g_b = float(row["lambda_g_b"])
        if "gate_pass" in row:
            gate_pass = bool(row["gate_pass"])
        else:
            key_rates = [
                float(row[f"rate_{field}"])
                for field in ("P", "Pi", "Ug", "Ul", "E_Ugbot")
            ]
            saturation_ok = float(row["s_min"]) >= -1.0e-10 and float(row["s_max"]) <= 1.0 + 1.0e-10
            outlet_ok = (
                float(row["ug_out_min"])*float(row["ug_out_max"]) > 0.0
                and float(row["ul_out_min"])*float(row["ul_out_max"]) > 0.0
            )
            gate_pass = bool(min(key_rates) >= 0.9 and saturation_ok and outlet_ok)
        gates[lambda_g_b] = {
            "convergence_gate_status": "pass" if gate_pass else "fail",
            "convergence_gate_pass": gate_pass,
        }
    return gates


def _profile_selection_key(row: dict[str, object]) -> tuple[float, int, float]:
    b_value = float(row["lambda_g_b"])
    preferred = 0 if np.isclose(b_value, -0.1) else 1
    return (abs(b_value), preferred, b_value)


def _run_lambda_g_b_profile(
    *,
    suffix: str,
    coarse_grid: list[float],
    gates_csv: Path | None,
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
    denominator_report: dict[str, float],
) -> None:
    gates = _load_profile_gate_status(gates_csv)
    all_start_rows: list[dict[str, object]] = []
    residual_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []
    fit_by_b: dict[float, dict[str, object]] = {}
    paths = {
        "profile_csv": SIM_DIR / f"fit-profile-rational-lambda-g-b-{suffix}.csv",
        "fit_starts_csv": SIM_DIR / f"fit-starts-rational-lambda-g-b-{suffix}.csv",
        "fit_residuals_csv": SIM_DIR / f"fit-residuals-rational-lambda-g-b-{suffix}.csv",
        "profile_json": SIM_DIR / f"fit-profile-rational-lambda-g-b-{suffix}.json",
        "selected_fit_json": SIM_DIR / f"fit-legacy-1d-rational-{suffix}.json",
    }
    _fail_if_outputs_exist(list(paths.values()))

    def fit_candidate(lambda_g_b: float, stage: str) -> None:
        if lambda_g_b in fit_by_b:
            return
        print(f"Running rational lambda_g_b profile candidate b={lambda_g_b:g}")
        rows, best, residuals = _run_multistart(
            model="rational",
            starts=starts,
            k_bounds=k_bounds,
            pi_bounds=pi_bounds,
            optimizer_method=optimizer_method,
            optimizer_options=optimizer_options,
            p_fin=p_fin,
            averaged=averaged,
            k=k,
            varphi=varphi,
            num_refinements=num_refinements,
            lambda_g_b=lambda_g_b,
        )
        best = dict(best)
        best["profile_stage"] = stage
        fit_by_b[lambda_g_b] = best
        all_start_rows.extend({**row, "profile_stage": stage} for row in rows)
        residual_rows.extend({**row, "profile_stage": stage} for row in residuals)

    for lambda_g_b in coarse_grid:
        fit_candidate(float(lambda_g_b), "coarse")
    coarse_best = min((fit_by_b[float(value)] for value in coarse_grid), key=lambda row: float(row["objective"]))
    for lambda_g_b in _profile_refinement_values(coarse_grid, float(coarse_best["lambda_g_b"])):
        fit_candidate(float(lambda_g_b), "refined")

    best_objective = min(float(row["objective"]) for row in fit_by_b.values())
    for row in fit_by_b.values():
        gate = gates.get(float(row["lambda_g_b"]), {
            "convergence_gate_status": "not_evaluated",
            "convergence_gate_pass": False,
        })
        row.update(gate)
        row["selected_by_objective"] = bool(np.isclose(float(row["objective"]), best_objective))
        selected_rows.append(row)

    has_gate_data = bool(gates)
    eligible = [
        row for row in selected_rows
        if bool(row["convergence_gate_pass"]) or not has_gate_data
    ]
    if not eligible:
        raise RuntimeError("No profiled rational lambda_g_b value passed the staged convergence gate")
    eligible_best = min(float(row["objective"]) for row in eligible)
    near_best = [
        row for row in eligible
        if float(row["objective"]) <= 1.01*eligible_best
    ]
    selected = sorted(near_best, key=_profile_selection_key)[0]
    for row in selected_rows:
        row["selected"] = bool(row is selected)

    selected_fit = _fit_payload(
        selected=selected,
        k=k,
        varphi=varphi,
        num_refinements=num_refinements,
    )
    selected_fit["profile_selection_rule"] = (
        "lowest objective among staged-gate-passing values; if within 1%, "
        "choose mildest curvature with b=-0.1 as tie-breaker"
    )
    selected_fit["profile_gate_source"] = None if gates_csv is None else str(gates_csv)

    _write_csv(paths["profile_csv"], sorted(selected_rows, key=lambda row: float(row["lambda_g_b"])))
    _write_csv(paths["fit_starts_csv"], all_start_rows)
    _write_csv(paths["fit_residuals_csv"], residual_rows)
    paths["selected_fit_json"].write_text(json.dumps(selected_fit, indent=2) + "\n")
    paths["profile_json"].write_text(
        json.dumps(
            {
                "suffix": suffix,
                "coarse_grid": coarse_grid,
                "evaluated_lambda_g_b": sorted(float(value) for value in fit_by_b),
                "selected_lambda_g_b": float(selected["lambda_g_b"]),
                "selected": selected_fit,
                "relative_denominator_report": denominator_report,
                "profile_gate_source": None if gates_csv is None else str(gates_csv),
                "artifacts": {name: str(path) for name, path in paths.items()},
            },
            indent=2,
        )
        + "\n"
    )
    for name, path in paths.items():
        print(f"Wrote {name}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-suffix", default="rel-w10-bounded-refit")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--varphi", type=float, default=0.1)
    parser.add_argument("--num-refinements", type=int, default=4)
    parser.add_argument("--corey-k-bounds", type=float, nargs=2, default=(0.4, 0.9))
    parser.add_argument("--corey-pi-bounds", type=float, nargs=2, default=(0.7, 1.5))
    parser.add_argument("--rational-k-bounds", type=float, nargs=2, dest="corey_k_bounds", default=argparse.SUPPRESS)
    parser.add_argument("--rational-pi-bounds", type=float, nargs=2, dest="corey_pi_bounds", default=argparse.SUPPRESS)
    parser.add_argument("--vgm-k-bounds", type=float, nargs=2, default=(0.60, 1.05))
    parser.add_argument("--vgm-pi-bounds", type=float, nargs=2, default=(0.55, 0.85))
    parser.add_argument("--capped-vgm-k-bounds", type=float, nargs=2, default=(0.60, 1.05))
    parser.add_argument("--capped-vgm-pi-bounds", type=float, nargs=2, default=(0.55, 0.85))
    parser.add_argument(
        "--models",
        choices=("both", "rational", "corey", "vgm", "capped-vgm"),
        default="both",
        help="Which gas-mobility model(s) to refit.",
    )
    parser.add_argument(
        "--raw-vgm-b",
        type=float,
        default=-0.18,
        help="Capped raw-VGM gas-mobility exponent perturbation b for --models capped-vgm.",
    )
    parser.add_argument(
        "--raw-vgm-cap-s-c",
        type=float,
        default=0.15,
        help="Capped raw-VGM saturation cap s_c for --models capped-vgm.",
    )
    parser.add_argument(
        "--lambda-g-b",
        type=float,
        default=CONVERGENCE_DEFAULT_LAMBDA_G_B,
        help="Rational gas-mobility curvature for a single rational fit.",
    )
    parser.add_argument(
        "--profile-lambda-g-b",
        action="store_true",
        help="Fit K and Pi over a lambda_g_b profile and write the selected rational fit.",
    )
    parser.add_argument(
        "--lambda-g-b-grid",
        default="-0.5,-0.25,-0.1,0,0.25",
        help="Comma-separated coarse lambda_g_b profile grid.",
    )
    parser.add_argument(
        "--profile-gates-csv",
        type=Path,
        default=None,
        help="Optional staged convergence sweep summary used to gate lambda_g_b profile candidates.",
    )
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
        "--rational-start",
        action="append",
        nargs=2,
        type=float,
        metavar=("K_YY_SCALE", "PI_SCALE"),
        dest="corey_start",
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--vgm-start",
        action="append",
        nargs=2,
        type=float,
        metavar=("K_YY_SCALE", "PI_SCALE"),
    )
    parser.add_argument(
        "--capped-vgm-start",
        action="append",
        nargs=2,
        type=float,
        metavar=("K_YY_SCALE", "PI_SCALE"),
    )
    args = parser.parse_args()

    suffix = _suffix_token(args.output_suffix)
    run_rational = args.models in ("both", "rational", "corey")
    run_vgm = args.models in ("both", "vgm")
    run_capped_vgm = args.models == "capped-vgm"
    if args.profile_lambda_g_b and args.models not in ("rational", "corey"):
        raise ValueError("--profile-lambda-g-b expects --models rational or --models corey")
    paths = {
        "fit_results_csv": SIM_DIR / f"fit-results-{suffix}.csv",
        "fit_starts_csv": SIM_DIR / f"fit-starts-{suffix}.csv",
        "fit_residuals_csv": SIM_DIR / f"fit-residuals-{suffix}.csv",
        "fit_results_json": SIM_DIR / f"fit-results-{suffix}.json",
    }
    if run_rational:
        paths["rational_fit_json"] = SIM_DIR / f"fit-legacy-1d-rational-{suffix}.json"
    if run_vgm:
        paths["vgm_fit_json"] = SIM_DIR / f"fit-legacy-1d-vgm-{suffix}.json"
    if run_capped_vgm:
        paths["capped_vgm_fit_json"] = SIM_DIR / f"fit-legacy-1d-capped-vgm-{suffix}.json"
    if run_rational and run_vgm:
        paths["rational_smooth_csv"] = SIM_DIR / f"results-rational-{suffix}-smooth.csv"
        paths["vgm_smooth_csv"] = SIM_DIR / f"results-vgm-{suffix}-smooth.csv"
        paths["figure"] = FIGURE_DIR / f"figure10-relative-w10-bounded-refit.png"

    p_fin, averaged, denominator_report = _load_experiment_averages()
    print(
        "Relative-objective experimental denominator minima: "
        f"min(|Q_g|)={denominator_report['min_abs_gas_flow']:.6e}, "
        f"min(|Q_L|)={denominator_report['min_abs_water_flow']:.6e}"
    )

    rational_starts = _parse_starts(args.corey_start, DEFAULT_RATIONAL_STARTS)
    vgm_starts = _parse_starts(args.vgm_start, DEFAULT_VGM_STARTS)
    capped_vgm_starts = _parse_starts(args.capped_vgm_start, DEFAULT_VGM_STARTS)
    rational_bounds = (tuple(float(v) for v in args.corey_k_bounds), tuple(float(v) for v in args.corey_pi_bounds))
    vgm_bounds = (tuple(float(v) for v in args.vgm_k_bounds), tuple(float(v) for v in args.vgm_pi_bounds))
    capped_vgm_bounds = (
        tuple(float(v) for v in args.capped_vgm_k_bounds),
        tuple(float(v) for v in args.capped_vgm_pi_bounds),
    )
    optimizer_options = _optimizer_options(
        method=args.optimizer_method,
        maxfev_per_start=args.maxfev_per_start,
        x_tolerance=args.x_tolerance,
        f_tolerance=args.f_tolerance,
    )

    if args.profile_lambda_g_b:
        _run_lambda_g_b_profile(
            suffix=suffix,
            coarse_grid=_parse_lambda_g_b_grid(args.lambda_g_b_grid),
            gates_csv=args.profile_gates_csv,
            starts=rational_starts,
            k_bounds=rational_bounds[0],
            pi_bounds=rational_bounds[1],
            optimizer_method=args.optimizer_method,
            optimizer_options=optimizer_options,
            p_fin=p_fin,
            averaged=averaged,
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
            denominator_report=denominator_report,
        )
        return

    _fail_if_outputs_exist(list(paths.values()))

    selected_rows = []
    all_start_rows = []
    residual_rows = []
    rational_rows: list[dict[str, object]] = []
    vgm_rows: list[dict[str, object]] = []
    capped_vgm_rows: list[dict[str, object]] = []
    rational_fit = None
    vgm_fit = None
    capped_vgm_fit = None

    if run_rational:
        print("Running rational relative-w10 multi-start refit")
        rational_rows, rational_best, rational_residuals = _run_multistart(
            model="rational",
            starts=rational_starts,
            k_bounds=rational_bounds[0],
            pi_bounds=rational_bounds[1],
            optimizer_method=args.optimizer_method,
            optimizer_options=optimizer_options,
            p_fin=p_fin,
            averaged=averaged,
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
            lambda_g_b=args.lambda_g_b,
        )
        rational_fit = _fit_payload(
            selected=rational_best,
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
        )
        selected_rows.append({**rational_best, "selected": True})
        all_start_rows.extend(rational_rows)
        residual_rows.extend(rational_residuals)
        paths["rational_fit_json"].write_text(json.dumps(rational_fit, indent=2) + "\n")

    if run_vgm:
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
        vgm_fit = _fit_payload(
            selected=vgm_best,
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
        )
        selected_rows.append({**vgm_best, "selected": True})
        all_start_rows.extend(vgm_rows)
        residual_rows.extend(vgm_residuals)
        paths["vgm_fit_json"].write_text(json.dumps(vgm_fit, indent=2) + "\n")

    if run_capped_vgm:
        print("Running capped raw-VGM bounded relative-w10 multi-start refit")
        capped_vgm_rows, capped_vgm_best, capped_vgm_residuals = _run_multistart(
            model="capped-raw-vgm",
            starts=capped_vgm_starts,
            k_bounds=capped_vgm_bounds[0],
            pi_bounds=capped_vgm_bounds[1],
            optimizer_method=args.optimizer_method,
            optimizer_options=optimizer_options,
            p_fin=p_fin,
            averaged=averaged,
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
            raw_vgm_b=args.raw_vgm_b,
            raw_vgm_cap_s_c=args.raw_vgm_cap_s_c,
        )
        capped_vgm_fit = _fit_payload(
            selected=capped_vgm_best,
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
        )
        selected_rows.append({**capped_vgm_best, "selected": True})
        all_start_rows.extend(capped_vgm_rows)
        residual_rows.extend(capped_vgm_residuals)
        paths["capped_vgm_fit_json"].write_text(json.dumps(capped_vgm_fit, indent=2) + "\n")

    _write_csv(paths["fit_results_csv"], selected_rows)
    _write_csv(paths["fit_starts_csv"], all_start_rows)
    _write_csv(paths["fit_residuals_csv"], residual_rows)

    if rational_fit is not None and vgm_fit is not None:
        _write_candidate_overlay(
            p_fin=p_fin,
            rational_fit=rational_fit,
            vgm_fit=vgm_fit,
            rational_smooth_path=paths["rational_smooth_csv"],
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
        "models": args.models,
        "artifacts": {name: str(path) for name, path in paths.items()},
    }
    if rational_fit is not None:
        payload["rational"] = {
            "bounds": {"k": list(rational_bounds[0]), "pi": list(rational_bounds[1])},
            "starts": rational_starts,
            "selected": rational_fit,
            "basin_summary": _basin_summary(rational_rows),
        }
    if vgm_fit is not None:
        payload["vgm"] = {
            "bounds": {"k": list(vgm_bounds[0]), "pi": list(vgm_bounds[1])},
            "starts": vgm_starts,
            "selected": vgm_fit,
            "basin_summary": _basin_summary(vgm_rows),
            "boundary_suspicious_threshold": VGM_BOUNDARY_SUSPICIOUS_DISTANCE,
        }
    if capped_vgm_fit is not None:
        payload["capped_vgm"] = {
            "bounds": {"k": list(capped_vgm_bounds[0]), "pi": list(capped_vgm_bounds[1])},
            "starts": capped_vgm_starts,
            "raw_vgm_b": float(args.raw_vgm_b),
            "raw_vgm_cap_s_c": float(args.raw_vgm_cap_s_c),
            "selected": capped_vgm_fit,
            "basin_summary": _basin_summary(capped_vgm_rows),
            "boundary_suspicious_threshold": VGM_BOUNDARY_SUSPICIOUS_DISTANCE,
        }
    paths["fit_results_json"].write_text(json.dumps(payload, indent=2) + "\n")

    for name, path in paths.items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
