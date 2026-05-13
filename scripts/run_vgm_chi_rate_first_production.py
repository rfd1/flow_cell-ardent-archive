"""Run the chi-regularized VGM rate-first production validation study."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "compare_to_flow_cell"
EXPLORATORY_ARTIFACTS_DIR = PROJECT_ROOT / "scratch" / "exploratory-artifacts"
TASK_PATH = PROJECT_ROOT / "tasks" / "todo-vgm-chi-rate-first-production.md"

for path in (SRC_DIR, EXPERIMENT_DIR, BASE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from flowcell_1d.legacy_1d_artifacts import CONVERGENCE_DEFAULT_LAMBDA_G_B
from flowcell_1d.van_genuchten_m import VGM_TAIL_Q, VGM_TAIL_SC_G
from flowcell_1d.vgm_gas_regularization import (
    DEFAULT_ALPHA,
    DEFAULT_VGM_M,
    endpoint_theory_chi,
    rational_gas_mobility_numeric,
    stable_vgm_A_numeric,
    vgm_chi_numeric,
    vgm_chi_prime_numeric,
    vgm_chi_second_numeric,
)
from flowcell_1d.vgm_gas_tail import (
    VGMGasTailSpec,
    vgm_gas_tail_numeric,
    vgm_gas_tail_prime_numeric,
    vgm_gas_tail_second_numeric,
)

import run_flow_cell_1d_convergence as convergence
import run_relative_bounded_refit as refit


B_L2 = -0.1509125790
M_DEFAULT = DEFAULT_VGM_M
THETAS = (1.0e-2, 5.0e-3, 1.0e-3, 1.0e-4, 3.35e-5)
FIT_NEAR_Q_PI_LOWER = 0.72
FIT_NEAR_K_UPPER = 0.88
SATURATION_TOL = 1.0e-10
RATE_COMPARABLE_FRACTION = 0.5
RATE_COMPARABLE_DROP = 0.5

VARIABLES: tuple[tuple[str, str, str], ...] = (
    ("P", "P", "P"),
    ("Pi", "Pi", "Pi"),
    ("VP", "V_P", "Vp"),
    ("VPi", "V_Pi", "Vpi"),
    ("NN", "N^N", "Ug"),
    ("dNN", "(N^N)'", "dUg"),
    ("NW", "N^W", "Ul"),
    ("dNW", "(N^W)'", "dUl"),
    ("NN_inlet", "N^N(0)", "E_Ugbot"),
)
VARIABLE_BY_PROFILE_KEY = {profile: csv_name for profile, _display, csv_name in VARIABLES}
CORE_RATE_KEYS = ("P", "Pi", "VP", "VPi", "NN", "NW")
COMPARABLE_RATE_KEYS = ("P", "Pi", "NN", "NW")
STAGED_GATE_KEYS = ("P", "Pi", "NN", "NW", "NN_inlet")

PRODUCTION_WINDOWS = {
    1: {"N0": 8, "rmin": 3, "rmax": 10},
    2: {"N0": 8, "rmin": 1, "rmax": 8},
    3: {"N0": 2, "rmin": 2, "rmax": 8},
    4: {"N0": 8, "rmin": 0, "rmax": 5},
}

FINAL_LABELS = {
    "chi_1": "REPLACE_RATIONAL_WITH_CHI_1P00_RATE_FIRST",
    "chi_09": "REPLACE_RATIONAL_WITH_CHI_0P90_RATE_FIRST",
    "supplement": "CHI_RATE_VIABLE_SUPPLEMENT_ONLY",
    "keep": "KEEP_RATIONAL_RATE_FIRST",
    "gate": "GATE_RECONCILIATION_REQUIRED",
}

CANDIDATE_PROFILE_FIELDS = (
    "model_label",
    "family",
    "b",
    "chi",
    "K_star",
    "Q_pi_star",
    "gas_term",
    "water_term",
    "weighted_objective",
    "max_gas_relative_residual",
    "max_water_relative_residual",
    "fit_context_only",
    "saturation_min",
    "saturation_max",
    "outlet_sign_pass",
    "clipping_used",
    "newton_all_converged_d1",
    "newton_all_converged_d2",
    "newton_all_converged_d3",
    "newton_all_converged_d4",
    "sigma_min_solution_min",
    "sigma_min_iterate_min",
    "rate_P_d1",
    "rate_Pi_d1",
    "rate_VP_d1",
    "rate_VPi_d1",
    "rate_NN_d1",
    "rate_dNN_d1",
    "rate_NW_d1",
    "rate_dNW_d1",
    "rate_NN_inlet_d1",
    "rate_P_d2",
    "rate_Pi_d2",
    "rate_VP_d2",
    "rate_VPi_d2",
    "rate_NN_d2",
    "rate_dNN_d2",
    "rate_NW_d2",
    "rate_dNW_d2",
    "rate_NN_inlet_d2",
    "rate_P_d3",
    "rate_Pi_d3",
    "rate_VP_d3",
    "rate_VPi_d3",
    "rate_NN_d3",
    "rate_dNN_d3",
    "rate_NW_d3",
    "rate_dNW_d3",
    "rate_NN_inlet_d3",
    "rate_P_d4",
    "rate_Pi_d4",
    "rate_VP_d4",
    "rate_VPi_d4",
    "rate_NN_d4",
    "rate_dNN_d4",
    "rate_NW_d4",
    "rate_dNW_d4",
    "rate_NN_inlet_d4",
    "rate_viability_class",
    "failure_reason",
    "warnings",
)
PRODUCTION_RATE_FIELDS = (
    "model_label",
    "family",
    "degree",
    "N0",
    "refinement_window",
    "variable",
    "variable_key",
    "global_least_squares_slope",
    "R2",
    "local_adjacent_step_rates",
    "fit_points",
    "comments_warnings",
)
PRODUCTION_DIFFERENCE_FIELDS = (
    "model_label",
    "family",
    "degree",
    "N0",
    "refinement_level",
    "comparison_refinement_level",
    "variable",
    "variable_key",
    "l2_difference",
    "h_min",
    "Nv",
    "source_csv",
)
SIGMA_MIN_FIELDS = (
    "model_label",
    "family",
    "degree",
    "N0",
    "refinement_level",
    "newton_iterations",
    "sigma_min_solution",
    "sigma_min_iterate_min",
    "clipping_admissibility_warnings",
)


@dataclass(frozen=True)
class ModelSpec:
    model_label: str
    figure_token: str
    family: str
    gas_mobility: str
    b: float | None = None
    chi: float | None = None
    gas_tail_spec: VGMGasTailSpec | None = None
    fit_required: bool = False
    production_required: bool = False
    staged_required: bool = True
    optional: bool = False


def _timestamped_artifact_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return EXPLORATORY_ARTIFACTS_DIR / f"vgm_chi_rate_first_production_{stamp}"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...] | list[str] | None = None) -> None:
    _ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _json_float_list(values: list[float] | np.ndarray) -> str:
    return json.dumps([float(value) for value in values], separators=(",", ":"))


def _as_float(value: Any) -> float:
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _bool_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "pass"}
    return bool(value)


def _finite_or_blank(value: Any) -> Any:
    number = _as_float(value)
    return "" if not np.isfinite(number) else float(number)


def _unique_join(items: list[str]) -> str:
    return "; ".join(dict.fromkeys(item for item in items if item))


def _dense_shape_grid() -> np.ndarray:
    base = np.linspace(0.0, 1.0, 20001)
    endpoint = 1.0 - np.geomspace(1.0e-12, 1.0e-2, 20001)
    return np.unique(np.concatenate((base, endpoint, np.asarray([1.0]))))


def old_quadratic_tail_spec() -> VGMGasTailSpec:
    return VGMGasTailSpec(
        "quadratic-power",
        s_c=VGM_TAIL_SC_G,
        q=VGM_TAIL_Q,
        label="old-quadratic-vgm-tail",
    )


def required_models(*, include_optional_baselines: bool = False) -> list[ModelSpec]:
    models = [
        ModelSpec(
            "rational b = 0.25",
            "rational",
            "rational",
            "rational",
            b=0.25,
            fit_required=True,
            production_required=True,
        ),
        ModelSpec(
            "chi = 0.90",
            "chi_0p90",
            "chi",
            "vgm-chi",
            chi=0.90,
            fit_required=True,
            production_required=True,
        ),
        ModelSpec(
            "chi = 1.00",
            "chi_1p00",
            "chi",
            "vgm-chi",
            chi=1.00,
            fit_required=True,
            production_required=True,
        ),
        ModelSpec(
            "old quadratic VGM tail",
            "old_quadratic_tail",
            "old-quadratic-tail",
            "vgm-tail",
            gas_tail_spec=old_quadratic_tail_spec(),
            fit_required=False,
            production_required=False,
        ),
    ]
    if include_optional_baselines:
        models.extend(
            [
                ModelSpec(
                    "raw VGM",
                    "raw_vgm",
                    "raw-vgm",
                    "vgm-chi",
                    chi=0.0,
                    fit_required=False,
                    production_required=False,
                    optional=True,
                ),
                ModelSpec(
                    "rational b = -0.1509125790",
                    "rational_b_l2",
                    "rational",
                    "rational",
                    b=B_L2,
                    fit_required=False,
                    production_required=False,
                    optional=True,
                ),
            ]
        )
    return models


def _model_kwargs(model: ModelSpec) -> dict[str, Any]:
    kwargs = {
        "model": model.gas_mobility,
        "lambda_g_b": float(model.b if model.b is not None else CONVERGENCE_DEFAULT_LAMBDA_G_B),
        "gas_alpha": DEFAULT_ALPHA,
        "gas_chi": float(model.chi if model.chi is not None else 0.0),
    }
    if model.gas_tail_spec is not None and model.gas_mobility == "vgm-endpoint-tail":
        kwargs["gas_tail_spec"] = model.gas_tail_spec
    return kwargs


def _convergence_kwargs(model: ModelSpec) -> dict[str, Any]:
    kwargs = {
        "gas_mobility": model.gas_mobility,
        "lambda_g_b": float(model.b if model.b is not None else CONVERGENCE_DEFAULT_LAMBDA_G_B),
        "gas_alpha": DEFAULT_ALPHA,
        "gas_chi": float(model.chi if model.chi is not None else 0.0),
    }
    if model.gas_tail_spec is not None and model.gas_mobility == "vgm-endpoint-tail":
        kwargs["gas_tail_spec"] = model.gas_tail_spec
    return kwargs


def _model_functions(
    model: ModelSpec,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    if model.family == "rational":
        b_value = float(model.b)

        def value(saturation: np.ndarray) -> np.ndarray:
            return rational_gas_mobility_numeric(saturation, b_value)

        def first(saturation: np.ndarray) -> np.ndarray:
            theta = 1.0 - saturation
            return -(1.0 + b_value) / (1.0 + b_value * theta) ** 2

        def second(saturation: np.ndarray) -> np.ndarray:
            theta = 1.0 - saturation
            return 2.0 * b_value * (1.0 + b_value) / (1.0 + b_value * theta) ** 3

        return value, first, second
    if model.family in {"chi", "raw-vgm"}:
        chi_value = float(model.chi if model.chi is not None else 0.0)
        return (
            lambda saturation: vgm_chi_numeric(saturation, chi=chi_value, m=M_DEFAULT),
            lambda saturation: vgm_chi_prime_numeric(saturation, chi=chi_value, m=M_DEFAULT),
            lambda saturation: vgm_chi_second_numeric(saturation, chi=chi_value, m=M_DEFAULT),
        )
    if model.family == "old-quadratic-tail":
        spec = model.gas_tail_spec or old_quadratic_tail_spec()
        return (
            lambda saturation: vgm_gas_tail_numeric(saturation, spec, m=M_DEFAULT),
            lambda saturation: vgm_gas_tail_prime_numeric(saturation, spec, m=M_DEFAULT),
            lambda saturation: vgm_gas_tail_second_numeric(saturation, spec, m=M_DEFAULT),
        )
    raise ValueError(f"Unsupported model family {model.family!r}")


def shape_check(model: ModelSpec) -> dict[str, Any]:
    value, first, second = _model_functions(model)
    grid = _dense_shape_grid()
    interior = (grid > 0.0) & (grid < 1.0)
    failures: list[str] = []
    values = value(grid)
    first_values = first(grid[interior])
    second_values = second(grid[interior])
    endpoint_values = value(np.asarray([0.0, 1.0]))
    finite_second = np.isfinite(second_values)

    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(first_values)):
        failures.append("non-finite mobility or first derivative")
    if not np.any(finite_second):
        failures.append("non-finite second derivative on sampled interior")
    if not math.isclose(float(endpoint_values[0]), 1.0, rel_tol=0.0, abs_tol=5.0e-10):
        failures.append(f"lambda(0)={float(endpoint_values[0]):.6e}")
    if abs(float(endpoint_values[1])) > 5.0e-10:
        failures.append(f"lambda(1)={float(endpoint_values[1]):.6e}")
    if float(np.nanmin(values)) < -1.0e-10:
        failures.append("negative mobility")
    if float(np.nanmin(-first_values)) < -1.0e-8:
        failures.append("nonmonotone derivative")
    if float(np.nanmax(np.diff(values))) > 1.0e-8:
        failures.append("finite-difference monotonicity wiggle")

    if model.family == "chi":
        fd_points = np.linspace(0.02, 0.98, 80)
        eps = 1.0e-6
        fd_first = (value(fd_points + eps) - value(fd_points - eps)) / (2.0 * eps)
        analytic_first = first(fd_points)
        mismatch = np.max(np.abs(fd_first - analytic_first) / np.maximum(1.0, np.abs(fd_first)))
        if not np.isfinite(mismatch) or mismatch > 5.0e-4:
            failures.append(f"derivative finite-difference mismatch {mismatch:.3e}")

    theta_endpoint = THETAS[-1]
    s_endpoint = np.asarray([1.0 - theta_endpoint])
    lambda_endpoint = float(value(s_endpoint)[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        q_eff = -theta_endpoint * float(first(s_endpoint)[0]) / lambda_endpoint
    return {
        "model_label": model.model_label,
        "family": model.family,
        "b": "" if model.b is None else float(model.b),
        "chi": "" if model.chi is None else float(model.chi),
        "shape_pass": not failures,
        "shape_failure_reason": _unique_join(failures),
        "min_lambda": float(np.nanmin(values)),
        "max_lambda": float(np.nanmax(values)),
        "min_minus_dlambda_ds": float(np.nanmin(-first_values)),
        "max_abs_second_derivative": float(np.nanmax(np.abs(second_values[finite_second]))) if np.any(finite_second) else float("nan"),
        "q_eff_near_endpoint": float(q_eff),
    }


def endpoint_rows(models: list[ModelSpec]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in models:
        value, first, _second = _model_functions(model)
        q_theory, coefficient = endpoint_theory_chi(chi=float(model.chi), m=M_DEFAULT) if model.family in {"chi", "raw-vgm"} else (1.0, float("nan"))
        if model.family == "rational" and model.b is not None:
            coefficient = 1.0 + float(model.b)
        for theta in THETAS:
            saturation = 1.0 - theta
            lam = float(value(np.asarray([saturation]))[0])
            with np.errstate(divide="ignore", invalid="ignore"):
                q_eff = -theta * float(first(np.asarray([saturation]))[0]) / lam
            rows.append(
                {
                    "model_label": model.model_label,
                    "family": model.family,
                    "b": "" if model.b is None else float(model.b),
                    "chi": "" if model.chi is None else float(model.chi),
                    "theta": float(theta),
                    "saturation": float(saturation),
                    "lambda_G": float(lam),
                    "q_eff": float(q_eff),
                    "endpoint_q_theory": float(q_theory),
                    "endpoint_coefficient_theory": float(coefficient),
                }
            )
    return rows


def fit_rate(refinement: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    refinement = np.asarray(refinement, dtype=float)
    values = np.asarray(values, dtype=float)
    mask = np.isfinite(refinement) & np.isfinite(values) & (np.abs(values) > 0.0)
    if np.count_nonzero(mask) < 2:
        return {
            "slope": float("nan"),
            "r2": float("nan"),
            "local_rates": [],
            "fit_points": int(np.count_nonzero(mask)),
            "comments": "too few positive finite points",
        }
    x = refinement[mask]
    y = np.log2(np.abs(values[mask]))
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    residual = y - predicted
    total = y - float(np.mean(y))
    ss_res = float(np.sum(residual * residual))
    ss_tot = float(np.sum(total * total))
    r2 = 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    local_rates = np.log2(np.abs(values[mask][:-1]) / np.abs(values[mask][1:])) if np.count_nonzero(mask) >= 2 else np.asarray([])
    comments: list[str] = []
    display_rate = float(-slope)
    if not np.isfinite(display_rate) or display_rate <= 0.0:
        comments.append("nonpositive_rate")
    if np.isfinite(r2) and r2 < 0.97:
        comments.append("low_r2")
    if local_rates.size and float(np.max(local_rates) - np.min(local_rates)) > 1.0:
        comments.append("unstable_local_rates")
    return {
        "slope": display_rate,
        "r2": float(np.clip(r2, -np.inf, 1.0)),
        "local_rates": [float(value) for value in local_rates],
        "fit_points": int(np.count_nonzero(mask)),
        "comments": _unique_join(comments),
    }


def convergence_summary(
    csv_path: Path,
    sigma_rows: list[dict[str, Any]],
    *,
    model: ModelSpec,
    degree: int,
    N0: int,
) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    refinement = df["refinement"].to_numpy(dtype=float)
    summary: dict[str, Any] = {
        "model_label": model.model_label,
        "degree": int(degree),
        "N0": int(N0),
        "csv": str(csv_path),
    }
    rate_details: dict[str, dict[str, Any]] = {}
    for profile_key, _display, csv_name in VARIABLES:
        rate_info = fit_rate(refinement, df[csv_name].to_numpy(dtype=float))
        rate_details[profile_key] = rate_info
        summary[f"rate_{profile_key}"] = rate_info["slope"]
    summary["rate_details"] = rate_details
    summary["saturation_min"] = float(df["s_min"].min())
    summary["saturation_max"] = float(df["s_max"].max())
    summary["outlet_sign_pass"] = bool(
        float(df["ug_out"].min()) * float(df["ug_out"].max()) > 0.0
        and float(df["ul_out"].min()) * float(df["ul_out"].max()) > 0.0
    )
    summary["newton_all_converged"] = bool(df["newton_converged"].astype(bool).all()) if "newton_converged" in df else True
    low_margin = float(df["recovery_clip_low_margin"].min()) if "recovery_clip_low_margin" in df else float("nan")
    high_margin = float(df["recovery_clip_high_margin"].min()) if "recovery_clip_high_margin" in df else float("nan")
    summary["clipping_used"] = bool(
        (np.isfinite(low_margin) and low_margin < -SATURATION_TOL)
        or (np.isfinite(high_margin) and high_margin < -SATURATION_TOL)
    )
    summary["recovery_clip_low_margin_min"] = low_margin
    summary["recovery_clip_high_margin_min"] = high_margin
    if sigma_rows:
        summary["sigma_min_iterate_min"] = float(np.min([float(row["min_k_sigma_min"]) for row in sigma_rows]))
        summary["sigma_min_solution_min"] = float(np.min([float(row["sigma_min_star"]) for row in sigma_rows]))
    else:
        summary["sigma_min_iterate_min"] = float("nan")
        summary["sigma_min_solution_min"] = float("nan")
    return summary


def si_compatible_gate(summary: dict[str, Any], *, require_nn_inlet: bool = True) -> bool:
    keys = STAGED_GATE_KEYS if require_nn_inlet else STAGED_GATE_KEYS[:-1]
    rates_ok = all(np.isfinite(_as_float(summary.get(f"rate_{key}"))) and _as_float(summary.get(f"rate_{key}")) >= 0.9 for key in keys)
    saturation_ok = (
        np.isfinite(_as_float(summary.get("saturation_min")))
        and np.isfinite(_as_float(summary.get("saturation_max")))
        and _as_float(summary["saturation_min"]) >= -SATURATION_TOL
        and _as_float(summary["saturation_max"]) <= 1.0 + SATURATION_TOL
    )
    return bool(
        rates_ok
        and saturation_ok
        and _bool_value(summary.get("newton_all_converged", False))
        and _bool_value(summary.get("outlet_sign_pass", False))
    )


def _fit_candidate(
    model: ModelSpec,
    *,
    p_fin: float,
    averaged: list[dict[str, float]],
    args: argparse.Namespace,
    pi_bounds: tuple[float, float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bounds_pi = tuple(float(value) for value in (pi_bounds or args.pi_bounds))
    options: dict[str, float | int] = {"xatol": args.fit_xatol, "pi_xatol": args.pi_xatol}
    if args.fit_maxiter is not None:
        options["maxiter"] = int(args.fit_maxiter)
    _rows, best, residuals = refit._run_multistart(
        starts=[(float(args.start_k), float(args.start_pi))],
        k_bounds=(float(args.k_bounds[0]), float(args.k_bounds[1])),
        pi_bounds=(float(bounds_pi[0]), float(bounds_pi[1])),
        optimizer_method="ReducedScalar",
        optimizer_options=options,
        p_fin=p_fin,
        averaged=averaged,
        k=int(args.fit_k),
        varphi=float(args.varphi),
        num_refinements=int(args.fit_refinements),
        **_model_kwargs(model),
    )
    return dict(best), [dict(row) for row in residuals]


def apply_fit(row: dict[str, Any], best: dict[str, Any], residuals: list[dict[str, Any]]) -> None:
    gas = [float(item["gas_signed_relative_residual"]) for item in residuals]
    water = [float(item["water_signed_relative_residual"]) for item in residuals]
    row.update(
        {
            "K_star": float(best["final_k_yy_scale"]),
            "Q_pi_star": float(best["final_pi_scale"]),
            "gas_term": float(best["gas_term"]),
            "water_term": float(best["water_term"]),
            "weighted_objective": float(best["objective"]),
            "max_gas_relative_residual": float(np.max(np.abs(gas))),
            "max_water_relative_residual": float(np.max(np.abs(water))),
            "signed_gas_residuals": _json_float_list(gas),
            "signed_water_residuals": _json_float_list(water),
            "fit_context_only": True,
            "fit_residual_rows": residuals,
        }
    )


def _expected_convergence_csv(
    *,
    sim_dir: Path,
    N0: int,
    degree: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    model: ModelSpec,
) -> Path:
    return sim_dir / convergence.convergence_csv_name(
        varphi=varphi,
        k=degree,
        N=N0,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        gas_mobility=model.gas_mobility,
        lambda_g_b=float(model.b if model.b is not None else CONVERGENCE_DEFAULT_LAMBDA_G_B),
    )


def _load_existing_sigma_rows(sim_dir: Path, label: str) -> list[dict[str, Any]]:
    candidates = sorted(sim_dir.glob(f"sigma-min-summary-*-label={label}.csv"))
    if not candidates:
        return []
    return pd.read_csv(candidates[-1]).replace({np.nan: ""}).to_dict(orient="records")


def run_ladder(
    model: ModelSpec,
    *,
    artifact_dir: Path,
    label: str,
    degree: int,
    N0: int,
    refinement_min: int,
    refinement_max: int,
    k_yy_scale: float,
    args: argparse.Namespace,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any], bool]:
    sim_dir = _ensure_dir(artifact_dir / "simulations" / label)
    expected = _expected_convergence_csv(
        sim_dir=sim_dir,
        N0=N0,
        degree=degree,
        varphi=float(args.varphi),
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        model=model,
    )
    if expected.exists() and not args.force:
        sigma_rows = _load_existing_sigma_rows(sim_dir, label)
        return expected, sigma_rows, convergence_summary(expected, sigma_rows, model=model, degree=degree, N0=N0), True

    old_sim_dir = convergence.SIMULATION_DIR
    convergence.SIMULATION_DIR = sim_dir
    try:
        csv_path, sigma_rows = convergence.write_convergence_csv(
            N=int(N0),
            k=int(degree),
            varphi=float(args.varphi),
            refinement_min=int(refinement_min),
            refinement_max=int(refinement_max),
            sigma_min_diagnostics=not bool(args.no_sigma_min_diagnostics),
            sigma_min_refinement_max=int(refinement_max),
            sigma_run_label=label,
            k_yy_scale=float(k_yy_scale),
            **_convergence_kwargs(model),
        )
        if sigma_rows:
            convergence.write_sigma_summary(sigma_rows, N=int(N0), varphi=float(args.varphi), label=label)
        summary = convergence_summary(csv_path, [dict(row) for row in sigma_rows], model=model, degree=degree, N0=N0)
        return csv_path, [dict(row) for row in sigma_rows], summary, False
    finally:
        convergence.SIMULATION_DIR = old_sim_dir


def difference_rows(model: ModelSpec, degree: int, N0: int, csv_path: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(csv_path)
    rows: list[dict[str, Any]] = []
    for _, source in df.iterrows():
        for profile_key, display, csv_name in VARIABLES:
            rows.append(
                {
                    "model_label": model.model_label,
                    "family": model.family,
                    "degree": int(degree),
                    "N0": int(N0),
                    "refinement_level": int(source["refinement"]),
                    "comparison_refinement_level": int(source["comparison_refinement"]),
                    "variable": display,
                    "variable_key": profile_key,
                    "l2_difference": float(source[csv_name]),
                    "h_min": float(source["h-min"]),
                    "Nv": int(source["Nv"]),
                    "source_csv": str(csv_path),
                }
            )
    return rows


def rate_rows(model: ModelSpec, degree: int, N0: int, rmin: int, rmax: int, summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for profile_key, display, _csv_name in VARIABLES:
        details = summary["rate_details"][profile_key]
        rows.append(
            {
                "model_label": model.model_label,
                "family": model.family,
                "degree": int(degree),
                "N0": int(N0),
                "refinement_window": f"{int(rmin)}-{int(rmax - 1)}",
                "variable": display,
                "variable_key": profile_key,
                "global_least_squares_slope": _finite_or_blank(details["slope"]),
                "R2": _finite_or_blank(details["r2"]),
                "local_adjacent_step_rates": _json_float_list(details["local_rates"]),
                "fit_points": int(details["fit_points"]),
                "comments_warnings": details.get("comments", ""),
            }
        )
    return rows


def sigma_output_rows(
    model: ModelSpec,
    degree: int,
    N0: int,
    sigma_rows: list[dict[str, Any]],
    csv_path: Path,
) -> list[dict[str, Any]]:
    diagnostics_by_r: dict[int, dict[str, Any]] = {}
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            r_value = int(row["refinement"])
            low_margin = _as_float(row.get("recovery_clip_low_margin", ""))
            high_margin = _as_float(row.get("recovery_clip_high_margin", ""))
            warnings: list[str] = []
            if np.isfinite(low_margin) and low_margin < -SATURATION_TOL:
                warnings.append("inverse-Kirchhoff low clipping")
            if np.isfinite(high_margin) and high_margin < -SATURATION_TOL:
                warnings.append("inverse-Kirchhoff high clipping")
            if not _bool_value(row.get("newton_converged", True)):
                warnings.append("nonlinear solve did not converge")
            diagnostics_by_r[r_value] = {
                "newton_iterations": int(row.get("iteration_count", 0)),
                "clipping_admissibility_warnings": _unique_join(warnings),
            }
    rows: list[dict[str, Any]] = []
    for sigma in sigma_rows:
        r_value = int(sigma.get("r", sigma.get("refinement", -1)))
        diagnostics = diagnostics_by_r.get(r_value, {})
        rows.append(
            {
                "model_label": model.model_label,
                "family": model.family,
                "degree": int(degree),
                "N0": int(N0),
                "refinement_level": r_value,
                "newton_iterations": int(sigma.get("newton_iterations", diagnostics.get("newton_iterations", 0))),
                "sigma_min_solution": _finite_or_blank(sigma.get("sigma_min_star", "")),
                "sigma_min_iterate_min": _finite_or_blank(sigma.get("min_k_sigma_min", "")),
                "clipping_admissibility_warnings": diagnostics.get("clipping_admissibility_warnings", ""),
            }
        )
    return rows


def classify_candidate(
    row: dict[str, Any],
    baseline: dict[str, Any] | None,
    *,
    degrees_required: tuple[int, ...] = (1, 2),
) -> tuple[str, str, str]:
    warnings: list[str] = []
    failures: list[str] = []
    if row.get("family") != "chi":
        return "", "", ""
    for degree in degrees_required:
        if not _bool_value(row.get(f"newton_all_converged_d{degree}", False)):
            failures.append(f"d={degree} nonlinear solve failure")
        for key in CORE_RATE_KEYS:
            value = _as_float(row.get(f"rate_{key}_d{degree}", ""))
            if not np.isfinite(value) or value <= 0.0:
                failures.append(f"d={degree} {key} nonpositive or missing rate")
        for key in COMPARABLE_RATE_KEYS:
            value = _as_float(row.get(f"rate_{key}_d{degree}", ""))
            base_value = _as_float(baseline.get(f"rate_{key}_d{degree}", "")) if baseline is not None else float("nan")
            if np.isfinite(value) and np.isfinite(base_value) and base_value > 0.0:
                threshold = max(0.0, min(RATE_COMPARABLE_FRACTION * base_value, base_value - RATE_COMPARABLE_DROP))
                if value < threshold:
                    failures.append(f"d={degree} {key} rate not comparable to rational")
    if _as_float(row.get("saturation_min", "")) < -SATURATION_TOL or _as_float(row.get("saturation_max", "")) > 1.0 + SATURATION_TOL:
        failures.append("saturation left [0,1]")
    if not _bool_value(row.get("outlet_sign_pass", False)):
        failures.append("nonphysical outlet signs")
    if (
        not np.isfinite(_as_float(row.get("sigma_min_solution_min", "")))
        or _as_float(row.get("sigma_min_solution_min", "")) <= convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD
        or not np.isfinite(_as_float(row.get("sigma_min_iterate_min", "")))
        or _as_float(row.get("sigma_min_iterate_min", "")) <= convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD
    ):
        failures.append("sigma_min nonpositive or missing")
    if _bool_value(row.get("clipping_used", False)):
        warnings.append("Kirchhoff recovery clipping")
    if baseline is not None and _bool_value(row.get("clipping_used", False)) and not _bool_value(baseline.get("clipping_used", False)):
        warnings.append("clipping not seen in rational baseline")
    for degree in degrees_required:
        for key in ("dNN", "dNW", "NN_inlet"):
            value = _as_float(row.get(f"rate_{key}_d{degree}", ""))
            base_value = _as_float(baseline.get(f"rate_{key}_d{degree}", "")) if baseline is not None else float("nan")
            if np.isfinite(value) and np.isfinite(base_value) and value < base_value - 1.0:
                warnings.append(f"d={degree} {key} materially weaker than rational")
    objective = _as_float(row.get("weighted_objective", ""))
    baseline_objective = _as_float(baseline.get("weighted_objective", "")) if baseline is not None else float("nan")
    if np.isfinite(objective) and np.isfinite(baseline_objective) and objective > baseline_objective:
        warnings.append(f"fit_context_only objective worse by {objective - baseline_objective:.6g}")
    if failures:
        return "RATE_NOT_VIABLE", _unique_join(failures), _unique_join(warnings)
    gas = _as_float(row.get("max_gas_relative_residual", ""))
    water = _as_float(row.get("max_water_relative_residual", ""))
    if np.isfinite(gas) and gas <= 0.10 and np.isfinite(water) and water <= 0.10:
        cls = "RATE_VIABLE_GOOD_FIT"
    elif np.isfinite(gas) and gas <= 0.20 and np.isfinite(water) and water <= 0.20:
        cls = "RATE_VIABLE_WEAKER_FIT"
    else:
        cls = "RATE_VIABLE_POOR_FIT"
    return cls, "", _unique_join(warnings)


def final_recommendation(rows_by_label: dict[str, dict[str, Any]], *, gate_reconciliation_pass: bool) -> str:
    if not gate_reconciliation_pass:
        return FINAL_LABELS["gate"]
    chi_1 = rows_by_label.get("chi = 1.00", {})
    chi_09 = rows_by_label.get("chi = 0.90", {})
    chi_1_viable = str(chi_1.get("rate_viability_class", "")).startswith("RATE_VIABLE")
    chi_09_viable = str(chi_09.get("rate_viability_class", "")).startswith("RATE_VIABLE")
    if chi_1_viable:
        warnings = str(chi_1.get("warnings", ""))
        if "clipping not seen in rational baseline" in warnings or "materially weaker" in warnings:
            return FINAL_LABELS["supplement"]
        return FINAL_LABELS["chi_1"]
    if chi_09_viable:
        warnings = str(chi_09.get("warnings", ""))
        if "clipping not seen in rational baseline" in warnings or "materially weaker" in warnings:
            return FINAL_LABELS["supplement"]
        return FINAL_LABELS["chi_09"]
    return FINAL_LABELS["keep"]


def _empty_profile_row(model: ModelSpec) -> dict[str, Any]:
    row = {field: "" for field in CANDIDATE_PROFILE_FIELDS}
    row.update(
        {
            "model_label": model.model_label,
            "family": model.family,
            "b": "" if model.b is None else float(model.b),
            "chi": "" if model.chi is None else float(model.chi),
            "fit_context_only": True if model.fit_required else "",
            "rate_viability_class": "",
            "failure_reason": "",
            "warnings": "",
        }
    )
    return row


def _apply_production_summary(row: dict[str, Any], summary: dict[str, Any], degree: int) -> None:
    row[f"newton_all_converged_d{degree}"] = bool(summary["newton_all_converged"])
    for key in VARIABLE_BY_PROFILE_KEY:
        row[f"rate_{key}_d{degree}"] = _finite_or_blank(summary.get(f"rate_{key}", ""))
    for key in ("saturation_min", "saturation_max", "sigma_min_solution_min", "sigma_min_iterate_min"):
        current = _as_float(row.get(key, ""))
        value = _as_float(summary.get(key, ""))
        if key in {"saturation_max"}:
            row[key] = value if not np.isfinite(current) else max(current, value)
        else:
            row[key] = value if not np.isfinite(current) else min(current, value)
    row["outlet_sign_pass"] = _bool_value(row.get("outlet_sign_pass", True)) and bool(summary["outlet_sign_pass"])
    row["clipping_used"] = _bool_value(row.get("clipping_used", False)) or bool(summary["clipping_used"])


def _plot_mobility_figures(models: list[ModelSpec], artifact_dir: Path) -> None:
    fig_dir = _ensure_dir(artifact_dir / "figures")
    saturation = np.linspace(0.0, 1.0, 4001)
    theta = 1.0 - saturation
    curves = []
    for model in models:
        value, first, _second = _model_functions(model)
        values = value(saturation)
        first_values = first(saturation)
        curves.append((model.model_label, values, first_values))

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for label, values, _first in curves:
        ax.plot(saturation, values, label=label)
    ax.set_xlabel("Liquid saturation s")
    ax.set_ylabel(r"$\lambda_G(s)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "mobility_full_interval.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    zoom = saturation >= 0.95
    for label, values, _first in curves:
        ax.plot(saturation[zoom], values[zoom], label=label)
    ax.set_xlabel("Liquid saturation s")
    ax.set_ylabel(r"$\lambda_G(s)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "mobility_high_saturation_zoom.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    mask_theta = theta > 0.0
    for label, values, _first in curves:
        mask = mask_theta & (values > 0.0)
        ax.loglog(theta[mask], values[mask], label=label)
    ax.set_xlabel(r"$\theta=1-s$")
    ax.set_ylabel(r"$\lambda_G$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "endpoint_loglog_values.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for label, values, first_values in curves:
        with np.errstate(divide="ignore", invalid="ignore"):
            q_eff = -theta * first_values / values
        mask = (saturation >= 0.9) & np.isfinite(q_eff)
        ax.plot(saturation[mask], q_eff[mask], label=label)
    ax.set_xlabel("Liquid saturation s")
    ax.set_ylabel(r"$q_{\mathrm{eff}}$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "effective_endpoint_exponent.png", dpi=180)
    plt.close(fig)


def _plot_production_convergence(model: ModelSpec, degree: int, csv_path: Path, artifact_dir: Path) -> None:
    fig_dir = _ensure_dir(artifact_dir / "figures")
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for profile_key, display, csv_name in VARIABLES:
        if profile_key in {"dNN", "dNW"}:
            continue
        values = df[csv_name].to_numpy(dtype=float)
        mask = np.isfinite(values) & (np.abs(values) > 0.0)
        if np.any(mask):
            ax.semilogy(df["refinement"].to_numpy(dtype=float)[mask], np.abs(values[mask]), "o-", label=display)
    ax.set_xlabel("refinement level")
    ax.set_ylabel("adjacent L2 difference")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / f"production_convergence_{model.figure_token}_d{degree}.png", dpi=180)
    plt.close(fig)


def _plot_rate_comparison(degree: int, production_rate_rows: list[dict[str, Any]], artifact_dir: Path) -> None:
    fig_dir = _ensure_dir(artifact_dir / "figures")
    subset = [
        row for row in production_rate_rows
        if int(row["degree"]) == int(degree)
        and row["variable_key"] in {"P", "Pi", "VP", "VPi", "NN", "NW"}
    ]
    if not subset:
        return
    variables = ["P", "Pi", "VP", "VPi", "NN", "NW"]
    labels = list(dict.fromkeys(row["model_label"] for row in subset))
    x = np.arange(len(variables), dtype=float)
    width = 0.8 / max(1, len(labels))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for index, label in enumerate(labels):
        rates = []
        for variable in variables:
            match = next((row for row in subset if row["model_label"] == label and row["variable_key"] == variable), None)
            rates.append(_as_float(match["global_least_squares_slope"]) if match else np.nan)
        ax.bar(x + (index - (len(labels) - 1) / 2.0) * width, rates, width=width, label=label)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(variables)
    ax.set_ylabel("global LS rate")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / f"rate_comparison_d{degree}.png", dpi=180)
    plt.close(fig)


def _plot_outlet_fit_context(rows: list[dict[str, Any]], artifact_dir: Path) -> None:
    fig_dir = _ensure_dir(artifact_dir / "figures")
    fit_rows = [row for row in rows if row.get("fit_residual_rows")]
    if not fit_rows:
        return
    fig, axes = plt.subplots(nrows=2, figsize=(6.4, 5.2), sharex=True)
    for row in fit_rows:
        residuals = row["fit_residual_rows"]
        x = [float(item["Pw_psig_avg"]) for item in residuals]
        gas_exp = [float(item["Q_g_exp"]) for item in residuals]
        gas_model = [float(item["Q_g_model"]) for item in residuals]
        water_exp = [float(item["Q_L_exp"]) for item in residuals]
        water_model = [float(item["Q_L_model"]) for item in residuals]
        axes[0].plot(x, gas_model, "o-", label=row["model_label"])
        axes[1].plot(x, water_model, "o-", label=row["model_label"])
    reference = fit_rows[0]["fit_residual_rows"]
    axes[0].plot([float(item["Pw_psig_avg"]) for item in reference], [float(item["Q_g_exp"]) for item in reference], "kx", label="experiment")
    axes[1].plot([float(item["Pw_psig_avg"]) for item in reference], [float(item["Q_L_exp"]) for item in reference], "kx", label="experiment")
    axes[0].set_ylabel("gas outlet")
    axes[1].set_ylabel("water outlet")
    axes[1].set_xlabel("water inlet pressure (psig)")
    axes[0].grid(True, alpha=0.3)
    axes[1].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "outlet_fit_context.png", dpi=180)
    plt.close(fig)


def _write_summary(
    artifact_dir: Path,
    *,
    rows: list[dict[str, Any]],
    staged_summaries: dict[str, dict[str, Any]],
    gate_reconciliation_pass: bool,
    final_label: str,
) -> None:
    rational = next((row for row in rows if row["model_label"] == "rational b = 0.25"), {})
    chi09 = next((row for row in rows if row["model_label"] == "chi = 0.90"), {})
    chi1 = next((row for row in rows if row["model_label"] == "chi = 1.00"), {})
    lines = [
        "# Chi-Regularized VGM Rate-First Production Validation",
        "",
        "## Gate Reconciliation",
        "",
        f"Rational `b=0.25` reproduced SI-compatible pass: `{gate_reconciliation_pass}`.",
        f"Final gate reconciliation result: `{'PASS' if gate_reconciliation_pass else 'FAIL'}`.",
        "",
        "## Fitted Parameters",
        "",
        "| model | K_star | Q_pi_star | weighted objective | max gas residual | max water residual | context |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in (rational, chi09, chi1):
        lines.append(
            f"| {row.get('model_label', '')} | {_as_float(row.get('K_star', '')):.10g} | "
            f"{_as_float(row.get('Q_pi_star', '')):.10g} | {_as_float(row.get('weighted_objective', '')):.10g} | "
            f"{_as_float(row.get('max_gas_relative_residual', '')):.6g} | "
            f"{_as_float(row.get('max_water_relative_residual', '')):.6g} | fit_context_only |"
        )
    lines.extend(["", "## Staged Diagnostics", ""])
    for label, summary in staged_summaries.items():
        lines.append(
            f"- `{label}`: SI-compatible gate `{summary.get('gate_si_compatible')}`, "
            f"P `{_as_float(summary.get('rate_P')):.4g}`, Pi `{_as_float(summary.get('rate_Pi')):.4g}`, "
            f"V_P `{_as_float(summary.get('rate_VP')):.4g}`, V_Pi `{_as_float(summary.get('rate_VPi')):.4g}`, "
            f"N^N `{_as_float(summary.get('rate_NN')):.4g}`, N^W `{_as_float(summary.get('rate_NW')):.4g}`, "
            f"N^N(0) `{_as_float(summary.get('rate_NN_inlet')):.4g}`."
        )
    lines.extend(["", "## Production Rate Summary", ""])
    for row in (rational, chi09, chi1):
        lines.append(f"### {row.get('model_label', '')}")
        for degree in (1, 2, 3, 4):
            if row.get(f"rate_P_d{degree}", "") == "":
                lines.append(f"- d={degree}: not run.")
                continue
            lines.append(
                f"- d={degree}: P `{_as_float(row.get(f'rate_P_d{degree}')):.4g}`, "
                f"Pi `{_as_float(row.get(f'rate_Pi_d{degree}')):.4g}`, "
                f"V_P `{_as_float(row.get(f'rate_VP_d{degree}')):.4g}`, "
                f"V_Pi `{_as_float(row.get(f'rate_VPi_d{degree}')):.4g}`, "
                f"N^N `{_as_float(row.get(f'rate_NN_d{degree}')):.4g}`, "
                f"N^W `{_as_float(row.get(f'rate_NW_d{degree}')):.4g}`."
            )
    lines.extend(
        [
            "",
            "## Sigma-Min And Clipping",
            "",
            f"Rational sigma solution min `{_as_float(rational.get('sigma_min_solution_min', '')):.6e}`, iterate min `{_as_float(rational.get('sigma_min_iterate_min', '')):.6e}`, clipping `{rational.get('clipping_used', '')}`.",
            f"Chi 0.90 sigma solution min `{_as_float(chi09.get('sigma_min_solution_min', '')):.6e}`, iterate min `{_as_float(chi09.get('sigma_min_iterate_min', '')):.6e}`, clipping `{chi09.get('clipping_used', '')}`.",
            f"Chi 1.00 sigma solution min `{_as_float(chi1.get('sigma_min_solution_min', '')):.6e}`, iterate min `{_as_float(chi1.get('sigma_min_iterate_min', '')):.6e}`, clipping `{chi1.get('clipping_used', '')}`.",
            "",
            "## Recommendation",
            "",
            f"Chi 0.90 class: `{chi09.get('rate_viability_class', '')}`; warnings: `{chi09.get('warnings', '')}`; failures: `{chi09.get('failure_reason', '')}`.",
            f"Chi 1.00 class: `{chi1.get('rate_viability_class', '')}`; warnings: `{chi1.get('warnings', '')}`; failures: `{chi1.get('failure_reason', '')}`.",
            "",
            final_label,
        ]
    )
    (artifact_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_interpretation(artifact_dir: Path, rows_by_label: dict[str, dict[str, Any]], final_label: str) -> None:
    rational = rows_by_label.get("rational b = 0.25", {})
    chi09 = rows_by_label.get("chi = 0.90", {})
    chi1 = rows_by_label.get("chi = 1.00", {})

    def rate_text(row: dict[str, Any], key: str) -> str:
        return ", ".join(
            f"d={degree}: {_as_float(row.get(f'rate_{key}_d{degree}', '')):.4g}"
            for degree in (1, 2, 3, 4)
            if row.get(f"rate_{key}_d{degree}", "") != ""
        )

    lines = [
        "# Rate-First Interpretation",
        "",
        f"Final recommendation label: `{final_label}`.",
        "",
        f"Does chi = 1.00 give acceptable production rates? `{chi1.get('rate_viability_class', '')}`.",
        f"Does chi = 0.90 give acceptable production rates? `{chi09.get('rate_viability_class', '')}`.",
        "",
        f"V_P rates: rational `{rate_text(rational, 'VP')}`; chi 0.90 `{rate_text(chi09, 'VP')}`; chi 1.00 `{rate_text(chi1, 'VP')}`.",
        f"N^N rates: rational `{rate_text(rational, 'NN')}`; chi 0.90 `{rate_text(chi09, 'NN')}`; chi 1.00 `{rate_text(chi1, 'NN')}`.",
        f"N^W rates: rational `{rate_text(rational, 'NW')}`; chi 0.90 `{rate_text(chi09, 'NW')}`; chi 1.00 `{rate_text(chi1, 'NW')}`.",
        "",
        f"Derivative diagnostics: chi 0.90 warnings `{chi09.get('warnings', '')}`; chi 1.00 warnings `{chi1.get('warnings', '')}`.",
        f"Clipping and sigma-min diagnostics are interpreted relative to rational clipping `{rational.get('clipping_used', '')}` and sigma solution min `{_as_float(rational.get('sigma_min_solution_min', '')):.6e}`.",
        "",
        f"Objective context: rational `{_as_float(rational.get('weighted_objective', '')):.6g}`, chi 0.90 `{_as_float(chi09.get('weighted_objective', '')):.6g}`, chi 1.00 `{_as_float(chi1.get('weighted_objective', '')):.6g}`.",
        "The objective is fit_context_only in this rate-first study; it matters for manuscript context only if it implies an obviously nonphysical solution despite passing numerical diagnostics.",
    ]
    (artifact_dir / "rate_first_interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_proposed_patch(artifact_dir: Path, final_label: str) -> None:
    if final_label == FINAL_LABELS["chi_1"]:
        text = (
            "The gas mobility was regularized within the VGM algebra rather than replaced by an unrelated "
            "empirical rational law. Writing A(s)=1-s^(1/m), we use lambda_G(s)=sqrt((1-s)A(s)). "
            "This form preserves lambda_G(0)=1 and lambda_G(1)=0, is monotone and nonnegative, and gives "
            "a linear high-saturation gas endpoint. The production mesh-refinement study shows that the "
            "outlet-relevant variables retain stable low-order self-convergence comparable to the rational "
            "baseline, while derivative diagnostics remain secondary because they are not used in the "
            "outlet-flow objective.\n"
        )
    elif final_label == FINAL_LABELS["chi_09"]:
        text = (
            "We use a one-parameter VGM-derived endpoint regularization, "
            "lambda_G,chi(s)=sqrt((1-s)A(s))[chi+(1-chi)A(s)]^(2m-1/2), with A(s)=1-s^(1/m). "
            "This recovers raw VGM at chi=0 and gives a linear high-saturation endpoint for chi>0. "
            "The selected chi=0.90 was chosen from a prescribed rate-first comparison as the VGM-derived "
            "regularization with acceptable production self-convergence.\n"
        )
    elif final_label == FINAL_LABELS["supplement"]:
        text = (
            "The chi-regularized VGM candidates produced rate-viable diagnostics in the production ladder, "
            "but the warning profile is best presented as supplementary evidence rather than a main-text "
            "replacement for the rational gas law.\n"
        )
    else:
        return
    (artifact_dir / "proposed_manuscript_patch.md").write_text(text, encoding="utf-8")


def _ensure_task_file() -> None:
    if TASK_PATH.exists():
        return
    _ensure_dir(TASK_PATH.parent)
    TASK_PATH.write_text(
        "# Chi-Regularized VGM Rate-First Production Validation\n\n"
        "## Checklist\n\n"
        "- [ ] Add and run the dedicated rate-first production driver.\n"
        "- [ ] Verify requested artifacts and final recommendation label.\n\n"
        "## Review\n\nPending.\n",
        encoding="utf-8",
    )


def _write_task_review(artifact_dir: Path, final_label: str, *, tests_run: str = "") -> None:
    if not TASK_PATH.exists():
        return
    text = TASK_PATH.read_text(encoding="utf-8")
    review = (
        "## Review\n\n"
        f"- Output folder: `{artifact_dir}`\n"
        f"- Final label: `{final_label}`\n"
        f"- Tests/run notes: {tests_run or 'See command output for this run.'}\n"
    )
    if "## Review\n" in text:
        text = text.split("## Review\n", 1)[0] + review
    else:
        text = text.rstrip() + "\n\n" + review
    TASK_PATH.write_text(text, encoding="utf-8")


def run_study(args: argparse.Namespace) -> Path:
    _ensure_task_file()
    artifact_dir = Path(args.artifact_dir).expanduser() if args.artifact_dir else _timestamped_artifact_dir()
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir
    _ensure_dir(artifact_dir)

    models = required_models(include_optional_baselines=bool(args.include_optional_baselines))
    profile_rows_by_label = {model.model_label: _empty_profile_row(model) for model in models}
    shape_rows = []
    for model in models:
        print(f"[chi-rate] shape check {model.model_label}", flush=True)
        shape = shape_check(model)
        shape_rows.append(shape)
        profile_rows_by_label[model.model_label].update(shape)
    _write_csv(artifact_dir / "endpoint_values.csv", endpoint_rows(models))
    _write_csv(artifact_dir / "shape_checks.csv", shape_rows)
    _plot_mobility_figures(models, artifact_dir)

    p_fin, averaged, denominator_report = refit._load_experiment_averages()
    (artifact_dir / "relative_denominator_report.json").write_text(
        json.dumps(denominator_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    fit_residual_rows: list[dict[str, Any]] = []
    fit_widened_rows: list[dict[str, Any]] = []
    for model in [item for item in models if item.fit_required]:
        print(f"[chi-rate] fitting {model.model_label}", flush=True)
        row = profile_rows_by_label[model.model_label]
        best, residuals = _fit_candidate(model, p_fin=p_fin, averaged=averaged, args=args)
        apply_fit(row, best, residuals)
        for residual in residuals:
            fit_residual_rows.append({"model_label": model.model_label, **residual})
        warnings = []
        if float(row["Q_pi_star"]) <= FIT_NEAR_Q_PI_LOWER:
            warnings.append("Q_pi_star near lower bound; widened lower-bound check run")
            widened_best, widened_residuals = _fit_candidate(
                model,
                p_fin=p_fin,
                averaged=averaged,
                args=args,
                pi_bounds=(0.6, float(args.pi_bounds[1])),
            )
            fit_widened_rows.append(
                {
                    "model_label": model.model_label,
                    "K_star": float(widened_best["final_k_yy_scale"]),
                    "Q_pi_star": float(widened_best["final_pi_scale"]),
                    "weighted_objective": float(widened_best["objective"]),
                    "gas_term": float(widened_best["gas_term"]),
                    "water_term": float(widened_best["water_term"]),
                    "num_residual_rows": len(widened_residuals),
                    "fit_context_only": True,
                }
            )
        if float(row["K_star"]) >= FIT_NEAR_K_UPPER:
            warnings.append("K_star near upper bound")
        row["warnings"] = _unique_join([str(row.get("warnings", "")), *warnings])

    if fit_residual_rows:
        _write_csv(artifact_dir / "fit_residuals.csv", fit_residual_rows)
    if fit_widened_rows:
        _write_csv(artifact_dir / "fit_widened_lower_bound_checks.csv", fit_widened_rows)

    staged_summaries: dict[str, dict[str, Any]] = {}
    production_difference_rows: list[dict[str, Any]] = []
    production_rate_rows: list[dict[str, Any]] = []
    sigma_rows_out: list[dict[str, Any]] = []

    rational = next(model for model in models if model.model_label == "rational b = 0.25")
    print("[chi-rate] rational staged reconciliation", flush=True)
    recon_csv, recon_sigma, recon_summary, _skipped = run_ladder(
        rational,
        artifact_dir=artifact_dir,
        label="staged-reconcile-rational-b-0p25",
        degree=1,
        N0=8,
        refinement_min=3,
        refinement_max=6,
        k_yy_scale=1.0,
        args=args,
    )
    recon_summary["gate_si_compatible"] = si_compatible_gate(recon_summary)
    recon_summary["convergence_csv"] = str(recon_csv)
    staged_summaries["rational b = 0.25 reconciliation"] = recon_summary
    gate_reconciliation_pass = bool(recon_summary["gate_si_compatible"])

    if gate_reconciliation_pass:
        for model in [item for item in models if item.staged_required]:
            print(f"[chi-rate] staged diagnostics {model.model_label}", flush=True)
            row = profile_rows_by_label[model.model_label]
            k_scale = _as_float(row.get("K_star", ""))
            if not np.isfinite(k_scale):
                k_scale = 1.0
            try:
                staged_csv, staged_sigma, staged_summary, _skipped = run_ladder(
                    model,
                    artifact_dir=artifact_dir,
                    label=f"staged-{model.figure_token}",
                    degree=1,
                    N0=8,
                    refinement_min=3,
                    refinement_max=6,
                    k_yy_scale=float(k_scale),
                    args=args,
                )
                staged_summary["gate_si_compatible"] = si_compatible_gate(staged_summary)
                staged_summary["convergence_csv"] = str(staged_csv)
                staged_summaries[model.model_label] = staged_summary
                row["staged_gate_si_compatible"] = staged_summary["gate_si_compatible"]
                if staged_sigma:
                    sigma_rows_out.extend(sigma_output_rows(model, 1, 8, staged_sigma, staged_csv))
            except Exception as exc:
                staged_summaries[model.model_label] = {"gate_si_compatible": False, "failure_reason": str(exc)}
                row["failure_reason"] = _unique_join([str(row.get("failure_reason", "")), f"staged failed: {exc}"])

    selected_production_degrees = {
        int(value.strip())
        for value in str(args.production_degrees).split(",")
        if value.strip()
    }
    if gate_reconciliation_pass and not args.skip_production:
        for model in [item for item in models if item.production_required]:
            row = profile_rows_by_label[model.model_label]
            for degree, window in PRODUCTION_WINDOWS.items():
                if degree not in selected_production_degrees:
                    continue
                print(f"[chi-rate] production {model.model_label} d={degree}", flush=True)
                try:
                    csv_path, sigma_rows, summary, skipped = run_ladder(
                        model,
                        artifact_dir=artifact_dir,
                        label=f"production-{model.figure_token}-d{degree}",
                        degree=degree,
                        N0=int(window["N0"]),
                        refinement_min=int(window["rmin"]),
                        refinement_max=int(window["rmax"]),
                        k_yy_scale=float(row["K_star"]),
                        args=args,
                    )
                    summary["checkpoint_reused"] = skipped
                    _apply_production_summary(row, summary, degree)
                    production_difference_rows.extend(difference_rows(model, degree, int(window["N0"]), csv_path))
                    production_rate_rows.extend(rate_rows(model, degree, int(window["N0"]), int(window["rmin"]), int(window["rmax"]), summary))
                    sigma_rows_out.extend(sigma_output_rows(model, degree, int(window["N0"]), sigma_rows, csv_path))
                    _plot_production_convergence(model, degree, csv_path, artifact_dir)
                except Exception as exc:
                    row[f"newton_all_converged_d{degree}"] = False
                    row["failure_reason"] = _unique_join([str(row.get("failure_reason", "")), f"d={degree} production failed: {exc}"])
                    if degree in (1, 2):
                        print(f"[chi-rate] hard production failure {model.model_label} d={degree}: {exc}", flush=True)

    if production_difference_rows:
        _write_csv(artifact_dir / "production_differences.csv", production_difference_rows, PRODUCTION_DIFFERENCE_FIELDS)
    else:
        _write_csv(artifact_dir / "production_differences.csv", [], PRODUCTION_DIFFERENCE_FIELDS)
    if production_rate_rows:
        _write_csv(artifact_dir / "production_rates.csv", production_rate_rows, PRODUCTION_RATE_FIELDS)
    else:
        _write_csv(artifact_dir / "production_rates.csv", [], PRODUCTION_RATE_FIELDS)
    if sigma_rows_out:
        _write_csv(artifact_dir / "sigma_min.csv", sigma_rows_out, SIGMA_MIN_FIELDS)
    else:
        _write_csv(artifact_dir / "sigma_min.csv", [], SIGMA_MIN_FIELDS)
    for degree in (1, 2, 3, 4):
        _plot_rate_comparison(degree, production_rate_rows, artifact_dir)
    _plot_outlet_fit_context(list(profile_rows_by_label.values()), artifact_dir)

    baseline_row = profile_rows_by_label.get("rational b = 0.25")
    for label in ("chi = 0.90", "chi = 1.00"):
        cls, failure, warning = classify_candidate(profile_rows_by_label[label], baseline_row)
        profile_rows_by_label[label]["rate_viability_class"] = cls
        profile_rows_by_label[label]["failure_reason"] = _unique_join([str(profile_rows_by_label[label].get("failure_reason", "")), failure])
        profile_rows_by_label[label]["warnings"] = _unique_join([str(profile_rows_by_label[label].get("warnings", "")), warning])

    final_label = final_recommendation(profile_rows_by_label, gate_reconciliation_pass=gate_reconciliation_pass)
    profile_rows = list(profile_rows_by_label.values())
    _write_csv(artifact_dir / "candidate_profile.csv", profile_rows, CANDIDATE_PROFILE_FIELDS)
    _write_summary(
        artifact_dir,
        rows=profile_rows,
        staged_summaries=staged_summaries,
        gate_reconciliation_pass=gate_reconciliation_pass,
        final_label=final_label,
    )
    _write_interpretation(artifact_dir, profile_rows_by_label, final_label)
    _write_proposed_patch(artifact_dir, final_label)
    _write_task_review(artifact_dir, final_label)
    print(f"[chi-rate] wrote {artifact_dir}", flush=True)
    print(final_label, flush=True)
    return artifact_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--varphi", type=float, default=0.10)
    parser.add_argument("--fit-k", type=int, default=3)
    parser.add_argument("--fit-refinements", type=int, default=4)
    parser.add_argument("--start-k", type=float, default=0.7629716515)
    parser.add_argument("--start-pi", type=float, default=0.7659014718)
    parser.add_argument("--k-bounds", type=float, nargs=2, default=(0.4, 0.9))
    parser.add_argument("--pi-bounds", type=float, nargs=2, default=(0.7, 1.5))
    parser.add_argument("--fit-xatol", type=float, default=1.0e-4)
    parser.add_argument("--pi-xatol", type=float, default=1.0e-8)
    parser.add_argument("--fit-maxiter", type=int, default=None)
    parser.add_argument("--include-optional-baselines", action="store_true")
    parser.add_argument("--production-degrees", default="1,2,3,4")
    parser.add_argument("--skip-production", action="store_true")
    parser.add_argument("--no-sigma-min-diagnostics", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute ladders even when checkpoint CSVs already exist.")
    args = parser.parse_args()
    run_study(args)


if __name__ == "__main__":
    main()
