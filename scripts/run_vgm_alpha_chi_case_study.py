"""Run the VGM alpha/chi gas-mobility replacement case study."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import importlib.util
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

for path in (SRC_DIR, EXPERIMENT_DIR, BASE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from flowcell_1d.kirchhoff_transform import KirchhoffTransform
from flowcell_1d.legacy_1d_artifacts import CONVERGENCE_DEFAULT_LAMBDA_G_B
from flowcell_1d.van_genuchten_m import VGM_TAIL_Q, VGM_TAIL_SC_G
from flowcell_1d.vgm_gas_regularization import (
    DEFAULT_ALPHA,
    DEFAULT_CHI,
    endpoint_theory_alpha,
    endpoint_theory_chi,
    rational_gas_mobility_numeric,
    vgm_alpha_numeric,
    vgm_alpha_prime_numeric,
    vgm_alpha_second_numeric,
    vgm_chi_numeric,
    vgm_chi_prime_numeric,
    vgm_chi_second_numeric,
)
from flowcell_1d.vgm_gas_tail import (
    VGMGasTailSpec,
    vgm_gas_raw_numeric,
    vgm_gas_raw_prime_numeric,
    vgm_gas_raw_second_numeric,
    vgm_gas_tail_numeric,
    vgm_gas_tail_prime_numeric,
    vgm_gas_tail_second_numeric,
)

import run_flow_cell_1d_convergence as convergence
import run_relative_bounded_refit as refit


B_L2 = -0.1509125790
M_DEFAULT = 0.59
THETAS = (1.0e-2, 5.0e-3, 1.0e-3, 1.0e-4, 3.35e-5)
RATE_MAP = {
    "rate_P": "P",
    "rate_Pi": "Pi",
    "rate_VP": "Vp",
    "rate_VPi": "Vpi",
    "rate_NN": "Ug",
    "rate_dNN": "dUg",
    "rate_NW": "Ul",
    "rate_dNW": "dUl",
    "rate_NN_inlet": "E_Ugbot",
}
KEY_RATE_FIELDS = ("rate_P", "rate_Pi", "rate_NN", "rate_NW", "rate_NN_inlet")
DIAGNOSTIC_WARNING_FIELDS = (
    ("rate_VP", "V_P negative or weak slope"),
    ("rate_VPi", "V_Pi negative or weak slope"),
    ("rate_dNN", "(N^N)' negative or weak slope"),
    ("rate_dNW", "(N^W)' negative or weak slope"),
    ("rate_NN_inlet", "N^N(0) weak slope"),
)

CANDIDATE_PROFILE_FIELDS = (
    "family",
    "candidate_label",
    "alpha",
    "chi",
    "b",
    "q_endpoint_theory",
    "endpoint_coefficient_theory",
    "shape_pass",
    "min_lambda",
    "max_lambda",
    "min_minus_dlambda_ds",
    "max_abs_d2lambda_ds2",
    "q_eff_near_endpoint",
    "lambda_theta_1e_minus_2",
    "lambda_theta_5e_minus_3",
    "lambda_theta_1e_minus_3",
    "lambda_theta_1e_minus_4",
    "lambda_theta_3p35e_minus_5",
    "ratio_to_raw_theta_3p35e_minus_5",
    "ratio_to_rational025_theta_3p35e_minus_5",
    "K_star",
    "Q_pi_star",
    "gas_term",
    "water_term",
    "weighted_objective",
    "signed_gas_residuals",
    "signed_water_residuals",
    "max_gas_relative_residual",
    "max_water_relative_residual",
    "saturation_min",
    "saturation_max",
    "outlet_sign_pass",
    "clipping_used",
    "newton_converged",
    "sigma_min_solution_min",
    "sigma_min_iterate_min",
    "rate_P",
    "rate_Pi",
    "rate_VP",
    "rate_VPi",
    "rate_NN",
    "rate_dNN",
    "rate_NW",
    "rate_dNW",
    "rate_NN_inlet",
    "gate_official_SI_compatible",
    "gate_strict_diagnostic",
    "production_pass",
    "recommendation_class",
    "failure_reason",
)
STAGED_RATE_FIELDS = (
    "family",
    "candidate_label",
    "alpha",
    "chi",
    "b",
    "rate_P",
    "rate_Pi",
    "rate_VP",
    "rate_VPi",
    "rate_NN",
    "rate_dNN",
    "rate_NW",
    "rate_dNW",
    "rate_NN_inlet",
    "gate_official_SI_compatible",
    "gate_strict_diagnostic",
    "convergence_csv",
)


@dataclass(frozen=True)
class Candidate:
    family: str
    label: str
    model: str
    alpha: float | None = None
    chi: float | None = None
    b: float | None = None
    gas_tail_spec: VGMGasTailSpec | None = None
    row_type: str = "candidate"


def _timestamped_artifact_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return EXPLORATORY_ARTIFACTS_DIR / f"vgm_alpha_chi_case_study_{stamp}"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...] | None = None) -> None:
    _ensure_dir(path.parent)
    if fieldnames is None:
        fieldnames = tuple(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _json_list(values: list[float]) -> str:
    return json.dumps([float(value) for value in values], separators=(",", ":"))


def _as_float(value: Any) -> float:
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


LEGACY_FAILURE_FRAGMENTS = {
    "write_convergence_csv() got an unexpected keyword argument 'model'",
}


def _failure_parts(value: Any, *, keep_warnings: bool = False) -> list[str]:
    parts: list[str] = []
    for part in str(value or "").split(";"):
        clean = part.strip()
        if not clean or clean in LEGACY_FAILURE_FRAGMENTS:
            continue
        if not keep_warnings and clean.startswith("warnings: "):
            continue
        if clean not in parts:
            parts.append(clean)
    return parts


def _set_failure_reason(row: dict[str, Any], reasons: list[str], warnings: list[str] | None = None) -> None:
    parts = _failure_parts("; ".join(reasons), keep_warnings=False)
    if warnings:
        unique_warnings = list(dict.fromkeys(warnings))
        parts.append("warnings: " + ", ".join(unique_warnings))
    row["failure_reason"] = "; ".join(parts)


def _remove_failure_fragment(row: dict[str, Any], fragment: str) -> None:
    parts = [part for part in _failure_parts(row.get("failure_reason", ""), keep_warnings=True) if part != fragment]
    row["failure_reason"] = "; ".join(parts)


def _finite_or_blank(value: Any) -> Any:
    number = _as_float(value)
    return "" if not np.isfinite(number) else float(number)


def _rate(refinement: np.ndarray, values: np.ndarray) -> float:
    positive = np.isfinite(values) & (np.abs(values) > 0.0)
    if np.count_nonzero(positive) < 2:
        return float("nan")
    slope, _intercept = np.polyfit(refinement[positive], np.log2(np.abs(values[positive])), 1)
    return float(-slope)


def _grid() -> np.ndarray:
    base = np.linspace(0.0, 1.0, 20001)
    endpoint = 1.0 - np.geomspace(1.0e-12, 1.0e-2, 20001)
    return np.unique(np.concatenate((base, endpoint, np.asarray([1.0]))))


def _candidate_functions(
    candidate: Candidate,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    if candidate.family == "rational":
        b = float(candidate.b)

        def value(s: np.ndarray) -> np.ndarray:
            return rational_gas_mobility_numeric(s, b)

        def first(s: np.ndarray) -> np.ndarray:
            theta = 1.0 - s
            return -(1.0 + b) / (1.0 + b * theta) ** 2

        def second(s: np.ndarray) -> np.ndarray:
            theta = 1.0 - s
            return 2.0 * b * (1.0 + b) / (1.0 + b * theta) ** 3

        return value, first, second
    if candidate.family == "alpha":
        alpha = float(candidate.alpha)
        return (
            lambda s: vgm_alpha_numeric(s, alpha=alpha, m=M_DEFAULT),
            lambda s: vgm_alpha_prime_numeric(s, alpha=alpha, m=M_DEFAULT),
            lambda s: vgm_alpha_second_numeric(s, alpha=alpha, m=M_DEFAULT),
        )
    if candidate.family == "chi":
        chi = float(candidate.chi)
        return (
            lambda s: vgm_chi_numeric(s, chi=chi, m=M_DEFAULT),
            lambda s: vgm_chi_prime_numeric(s, chi=chi, m=M_DEFAULT),
            lambda s: vgm_chi_second_numeric(s, chi=chi, m=M_DEFAULT),
        )
    if candidate.family in ("raw-vgm", "old-quadratic-tail"):
        spec = candidate.gas_tail_spec
        if spec is None:
            return (
                lambda s: vgm_gas_raw_numeric(s, b=0.5, m=M_DEFAULT),
                lambda s: vgm_gas_raw_prime_numeric(s, b=0.5, m=M_DEFAULT),
                lambda s: vgm_gas_raw_second_numeric(s, b=0.5, m=M_DEFAULT),
            )
        return (
            lambda s: vgm_gas_tail_numeric(s, spec, b=0.5, m=M_DEFAULT),
            lambda s: vgm_gas_tail_prime_numeric(s, spec, b=0.5, m=M_DEFAULT),
            lambda s: vgm_gas_tail_second_numeric(s, spec, b=0.5, m=M_DEFAULT),
        )
    raise ValueError(f"Unsupported family {candidate.family!r}")


def _theory(candidate: Candidate) -> tuple[float, float]:
    if candidate.family == "rational":
        return 1.0, 1.0 + float(candidate.b)
    if candidate.family == "alpha":
        return endpoint_theory_alpha(alpha=float(candidate.alpha), m=M_DEFAULT)
    if candidate.family == "chi":
        return endpoint_theory_chi(chi=float(candidate.chi), m=M_DEFAULT)
    if candidate.family == "raw-vgm":
        return endpoint_theory_alpha(alpha=0.5, m=M_DEFAULT)
    if candidate.family == "old-quadratic-tail":
        spec = candidate.gas_tail_spec
        assert spec is not None
        cutoff = vgm_gas_raw_numeric(np.asarray([spec.s_c]), b=0.5, m=M_DEFAULT)[0]
        coefficient = cutoff / (1.0 - spec.s_c) ** spec.q
        return float(spec.q), float(coefficient)
    return float("nan"), float("nan")


def _base_row(candidate: Candidate) -> dict[str, Any]:
    q, coefficient = _theory(candidate)
    row = {field: "" for field in CANDIDATE_PROFILE_FIELDS}
    row.update(
        {
            "family": candidate.family,
            "candidate_label": candidate.label,
            "alpha": "" if candidate.alpha is None else float(candidate.alpha),
            "chi": "" if candidate.chi is None else float(candidate.chi),
            "b": "" if candidate.b is None else float(candidate.b),
            "q_endpoint_theory": q,
            "endpoint_coefficient_theory": coefficient,
            "gate_official_SI_compatible": False,
            "gate_strict_diagnostic": False,
            "production_pass": "",
            "recommendation_class": "",
            "failure_reason": "",
        }
    )
    return row


def _shape_check(candidate: Candidate) -> dict[str, Any]:
    row = _base_row(candidate)
    value, first, second = _candidate_functions(candidate)
    grid = _grid()
    interior = (grid > 0.0) & (grid < 1.0)
    failure: list[str] = []
    try:
        values = value(grid)
        first_values = first(grid[interior])
        second_values = second(grid[interior])
        endpoint_values = value(np.asarray([0.0, 1.0]))
    except Exception as exc:
        row["shape_pass"] = False
        row["failure_reason"] = f"shape evaluation failed: {exc}"
        return row

    finite = np.all(np.isfinite(values)) and np.all(np.isfinite(first_values))
    if not finite:
        failure.append("non-finite mobility or first derivative")
    if not np.all(np.isfinite(second_values)):
        failure.append("non-finite second derivative on sampled interior")
    if not math.isclose(float(endpoint_values[0]), 1.0, rel_tol=0.0, abs_tol=5.0e-10):
        failure.append(f"lambda(0)={float(endpoint_values[0]):.6e}")
    if abs(float(endpoint_values[1])) > 5.0e-10:
        failure.append(f"lambda(1)={float(endpoint_values[1]):.6e}")
    if float(np.nanmin(values)) < -1.0e-10:
        failure.append("negative mobility")
    if float(np.nanmax(values)) > 1.0 + 1.0e-10:
        failure.append("mobility exceeds 1")
    if float(np.nanmin(-first_values)) < -1.0e-8:
        failure.append("nonmonotone derivative")
    if float(np.nanmax(np.diff(values))) > 1.0e-8:
        failure.append("finite-difference wiggle")

    fd_points = np.linspace(0.02, 0.98, 80)
    eps = 1.0e-6
    fd_first = (value(fd_points + eps) - value(fd_points - eps)) / (2.0 * eps)
    analytic_first = first(fd_points)
    mismatch = np.max(np.abs(fd_first - analytic_first) / np.maximum(1.0, np.abs(fd_first)))
    if not np.isfinite(mismatch) or mismatch > 5.0e-4:
        failure.append(f"derivative finite-difference mismatch {mismatch:.3e}")

    try:
        KirchhoffTransform(
            a=0.5,
            b=0.5,
            m=M_DEFAULT,
            R=0.0089,
            p_gw=0.0033,
            nu=1.0,
            saturation_floor=1.0e-8,
            gas_mobility=candidate.model,
            corey_b=float(candidate.b if candidate.b is not None else CONVERGENCE_DEFAULT_LAMBDA_G_B),
            gas_tail_spec=candidate.gas_tail_spec if candidate.model == "vgm-endpoint-tail" else None,
            gas_alpha=float(candidate.alpha if candidate.alpha is not None else DEFAULT_ALPHA),
            gas_chi=float(candidate.chi if candidate.chi is not None else DEFAULT_CHI),
        )
    except Exception as exc:
        failure.append(f"Kirchhoff certification failed: {exc}")

    theta_endpoint = 3.35e-5
    s_endpoint = 1.0 - theta_endpoint
    lambda_endpoint = float(value(np.asarray([s_endpoint]))[0])
    raw_endpoint = float(vgm_alpha_numeric(np.asarray([s_endpoint]), alpha=0.5, m=M_DEFAULT)[0])
    rat025_endpoint = float(rational_gas_mobility_numeric(np.asarray([s_endpoint]), 0.25)[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        q_eff = -theta_endpoint * float(first(np.asarray([s_endpoint]))[0]) / lambda_endpoint

    for theta in THETAS:
        key = (
            f"lambda_theta_{theta:.0e}"
            .replace("e-0", "e_minus_")
            .replace("e-", "e_minus_")
            .replace(".", "p")
        )
        if math.isclose(theta, 3.35e-5):
            key = "lambda_theta_3p35e_minus_5"
        row[key] = float(value(np.asarray([1.0 - theta]))[0])

    row.update(
        {
            "shape_pass": not failure,
            "min_lambda": float(np.nanmin(values)),
            "max_lambda": float(np.nanmax(values)),
            "min_minus_dlambda_ds": float(np.nanmin(-first_values)),
            "max_abs_d2lambda_ds2": float(np.nanmax(np.abs(second_values))),
            "q_eff_near_endpoint": float(q_eff),
            "ratio_to_raw_theta_3p35e_minus_5": lambda_endpoint / raw_endpoint,
            "ratio_to_rational025_theta_3p35e_minus_5": lambda_endpoint / rat025_endpoint,
            "failure_reason": "; ".join(failure),
        }
    )
    return row


def _candidate_kwargs(candidate: Candidate) -> dict[str, Any]:
    return {
        "model": candidate.model,
        "lambda_g_b": float(candidate.b if candidate.b is not None else CONVERGENCE_DEFAULT_LAMBDA_G_B),
        "gas_tail_spec": candidate.gas_tail_spec if candidate.model == "vgm-endpoint-tail" else None,
        "gas_alpha": float(candidate.alpha if candidate.alpha is not None else DEFAULT_ALPHA),
        "gas_chi": float(candidate.chi if candidate.chi is not None else DEFAULT_CHI),
    }


def _convergence_kwargs(candidate: Candidate) -> dict[str, Any]:
    return {
        "gas_mobility": candidate.model,
        "lambda_g_b": float(candidate.b if candidate.b is not None else CONVERGENCE_DEFAULT_LAMBDA_G_B),
        "gas_tail_spec": candidate.gas_tail_spec if candidate.model == "vgm-endpoint-tail" else None,
        "gas_alpha": float(candidate.alpha if candidate.alpha is not None else DEFAULT_ALPHA),
        "gas_chi": float(candidate.chi if candidate.chi is not None else DEFAULT_CHI),
    }


def _fit_candidate(
    candidate: Candidate,
    *,
    p_fin: float,
    averaged: list[dict[str, float]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    options: dict[str, float | int] = {"xatol": args.fit_xatol, "pi_xatol": args.pi_xatol}
    if args.fit_maxiter is not None:
        options["maxiter"] = int(args.fit_maxiter)
    _rows, best, residuals = refit._run_multistart(
        starts=[(float(args.start_k), float(args.start_pi))],
        k_bounds=(float(args.k_bounds[0]), float(args.k_bounds[1])),
        pi_bounds=(float(args.pi_bounds[0]), float(args.pi_bounds[1])),
        optimizer_method="ReducedScalar",
        optimizer_options=options,
        p_fin=p_fin,
        averaged=averaged,
        k=int(args.fit_k),
        varphi=float(args.varphi),
        num_refinements=int(args.fit_refinements),
        **_candidate_kwargs(candidate),
    )
    return dict(best), [dict(row) for row in residuals]


def _apply_fit(row: dict[str, Any], best: dict[str, Any], residuals: list[dict[str, Any]]) -> None:
    gas = [float(item["gas_signed_relative_residual"]) for item in residuals]
    water = [float(item["water_signed_relative_residual"]) for item in residuals]
    row.update(
        {
            "K_star": float(best["final_k_yy_scale"]),
            "Q_pi_star": float(best["final_pi_scale"]),
            "gas_term": float(best["gas_term"]),
            "water_term": float(best["water_term"]),
            "weighted_objective": float(best["objective"]),
            "signed_gas_residuals": _json_list(gas),
            "signed_water_residuals": _json_list(water),
            "max_gas_relative_residual": float(np.max(np.abs(gas))),
            "max_water_relative_residual": float(np.max(np.abs(water))),
        }
    )


def _run_convergence(
    candidate: Candidate,
    *,
    label: str,
    k_yy_scale: float,
    artifact_dir: Path,
    args: argparse.Namespace,
    d: int,
    refinement_min: int,
    refinement_max: int,
    sigma_label: str,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    old_sim_dir = convergence.SIMULATION_DIR
    convergence.SIMULATION_DIR = _ensure_dir(artifact_dir / "simulations" / label)
    try:
        kwargs = _convergence_kwargs(candidate)
        csv_path, sigma_rows = convergence.write_convergence_csv(
            N=int(args.N),
            k=int(d),
            varphi=float(args.varphi),
            refinement_min=int(refinement_min),
            refinement_max=int(refinement_max),
            sigma_min_diagnostics=not bool(args.no_sigma_min_diagnostics),
            sigma_min_refinement_max=int(args.sigma_min_refinement_max),
            sigma_run_label=sigma_label,
            k_yy_scale=float(k_yy_scale),
            **kwargs,
        )
        summary = _summarize_convergence(csv_path, sigma_rows)
        return csv_path, [dict(row) for row in sigma_rows], summary
    finally:
        convergence.SIMULATION_DIR = old_sim_dir


def _summarize_convergence(csv_path: Path, sigma_rows: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    refinement = df["refinement"].to_numpy(dtype=float)
    summary: dict[str, Any] = {}
    for key, field in RATE_MAP.items():
        summary[key] = _rate(refinement, df[field].to_numpy(dtype=float))
    summary["saturation_min"] = float(df["s_min"].min())
    summary["saturation_max"] = float(df["s_max"].max())
    summary["outlet_sign_pass"] = bool(
        float(df["ug_out"].min()) * float(df["ug_out"].max()) > 0.0
        and float(df["ul_out"].min()) * float(df["ul_out"].max()) > 0.0
    )
    summary["newton_converged"] = bool(df["newton_converged"].astype(bool).all()) if "newton_converged" in df else True
    low_margin = float(df["recovery_clip_low_margin"].min()) if "recovery_clip_low_margin" in df else float("nan")
    high_margin = float(df["recovery_clip_high_margin"].min()) if "recovery_clip_high_margin" in df else float("nan")
    summary["clipping_used"] = bool(
        (np.isfinite(low_margin) and low_margin < -1.0e-10)
        or (np.isfinite(high_margin) and high_margin < -1.0e-10)
    )
    if sigma_rows:
        summary["sigma_min_iterate_min"] = float(np.min([float(row["min_k_sigma_min"]) for row in sigma_rows]))
        summary["sigma_min_solution_min"] = float(np.min([float(row["sigma_min_star"]) for row in sigma_rows]))
    else:
        summary["sigma_min_iterate_min"] = float("nan")
        summary["sigma_min_solution_min"] = float("nan")
    summary["convergence_csv"] = str(csv_path)
    return summary


def _apply_convergence_gates(
    row: dict[str, Any],
    conv: dict[str, Any],
    *,
    baseline_reference: dict[str, Any] | None,
) -> None:
    row["failure_reason"] = "; ".join(_failure_parts(row.get("failure_reason", ""), keep_warnings=False))
    row.update({key: _finite_or_blank(value) for key, value in conv.items() if key.startswith("rate_")})
    for key in (
        "saturation_min",
        "saturation_max",
        "outlet_sign_pass",
        "clipping_used",
        "newton_converged",
        "sigma_min_solution_min",
        "sigma_min_iterate_min",
    ):
        row[key] = conv.get(key, row.get(key, ""))

    key_rates_ok = all(np.isfinite(_as_float(row[key])) and _as_float(row[key]) >= 0.9 for key in KEY_RATE_FIELDS)
    saturation_ok = (
        np.isfinite(_as_float(row["saturation_min"]))
        and np.isfinite(_as_float(row["saturation_max"]))
        and _as_float(row["saturation_min"]) >= -1.0e-10
        and _as_float(row["saturation_max"]) <= 1.0 + 1.0e-10
    )
    official = bool(
        row.get("shape_pass", False)
        and bool(row.get("newton_converged", False))
        and saturation_ok
        and bool(row.get("outlet_sign_pass", False))
        and key_rates_ok
    )
    strict_sigma = (
        np.isfinite(_as_float(row.get("sigma_min_iterate_min", "")))
        and np.isfinite(_as_float(row.get("sigma_min_solution_min", "")))
        and _as_float(row["sigma_min_iterate_min"]) > convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD
        and _as_float(row["sigma_min_solution_min"]) > convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD
    )
    strict = bool(official and strict_sigma and not bool(row.get("clipping_used", False)))
    row["gate_official_SI_compatible"] = official
    row["gate_strict_diagnostic"] = strict
    warnings = []
    for key, warning in DIAGNOSTIC_WARNING_FIELDS:
        value = _as_float(row.get(key, ""))
        if np.isfinite(value) and value < 0.5:
            warnings.append(warning)
    if bool(row.get("clipping_used", False)):
        warnings.append("Kirchhoff recovery clipping")
    if strict_sigma and (
        _as_float(row["sigma_min_iterate_min"]) <= convergence.SIGMA_MIN_SOFT_WARN_THRESHOLD
        or _as_float(row["sigma_min_solution_min"]) <= convergence.SIGMA_MIN_SOFT_WARN_THRESHOLD
    ):
        warnings.append("low sigma_min")
    reasons = _failure_parts(row.get("failure_reason", ""), keep_warnings=False)
    if not official:
        if not key_rates_ok:
            reasons.append("SI-compatible staged rate gate failed")
        if not saturation_ok:
            reasons.append("saturation gate failed")
        if not bool(row.get("outlet_sign_pass", False)):
            reasons.append("outlet sign gate failed")
        if not bool(row.get("newton_converged", False)):
            reasons.append("nonlinear solve did not converge")
    _set_failure_reason(row, reasons, warnings)


def _official_gate_reference() -> tuple[bool, dict[str, Any], dict[str, Any]]:
    sweep_path = PROJECT_ROOT / "artifacts" / "simulations" / "flow-cell-1d" / "rational-b-sweep-phi=0.10-k=1-N=8-rmin=3-rmax=6.csv"
    profile_path = PROJECT_ROOT / "artifacts" / "simulations" / "flow-cell-1d" / "compare_to_flow_cell" / "fit-profile-rational-lambda-g-b-relative-w10-final.csv"
    sweep_row: dict[str, Any] = {}
    profile_row: dict[str, Any] = {}
    if sweep_path.exists():
        sweep = pd.read_csv(sweep_path)
        matches = sweep[np.isclose(sweep["lambda_g_b"].astype(float), 0.25)]
        if not matches.empty:
            sweep_row = matches.iloc[0].to_dict()
    if profile_path.exists():
        profile = pd.read_csv(profile_path)
        matches = profile[np.isclose(profile["lambda_g_b"].astype(float), 0.25)]
        if not matches.empty:
            profile_row = matches.iloc[0].to_dict()
    pass_gate = bool(sweep_row and bool(sweep_row.get("gate_pass", False)))
    return pass_gate, sweep_row, profile_row


def _old_tail_official_rates() -> dict[str, float]:
    path = PROJECT_ROOT / "artifacts" / "simulations" / "flow-cell-1d" / "output-flowcell-phi=0.10-k=1-unstructured-rmax=6-gas=vgm-tail.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    refinement = df["refinement"].to_numpy(dtype=float)
    return {key: _rate(refinement, df[field].to_numpy(dtype=float)) for key, field in RATE_MAP.items()}


def _endpoint_rows(candidates: list[Candidate]) -> list[dict[str, Any]]:
    raw_value = lambda s: vgm_alpha_numeric(s, alpha=0.5, m=M_DEFAULT)
    rat025 = lambda s: rational_gas_mobility_numeric(s, 0.25)
    rat_l2 = lambda s: rational_gas_mobility_numeric(s, B_L2)
    rows = []
    for candidate in candidates:
        value, _first, _second = _candidate_functions(candidate)
        row = {
            "family": candidate.family,
            "candidate_label": candidate.label,
            "alpha": "" if candidate.alpha is None else float(candidate.alpha),
            "chi": "" if candidate.chi is None else float(candidate.chi),
            "b": "" if candidate.b is None else float(candidate.b),
        }
        for theta in THETAS:
            s = np.asarray([1.0 - theta])
            lam = float(value(s)[0])
            token = str(theta).replace(".", "p").replace("-", "m")
            row[f"lambda_theta_{token}"] = lam
            row[f"ratio_raw_theta_{token}"] = lam / float(raw_value(s)[0])
            row[f"ratio_rational025_theta_{token}"] = lam / float(rat025(s)[0])
            row[f"ratio_rationalL2_theta_{token}"] = lam / float(rat_l2(s)[0])
        rows.append(row)
    return rows


def _staged_rate_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row.get(key, "")
        for key in (
            "family",
            "candidate_label",
            "alpha",
            "chi",
            "b",
            *RATE_MAP.keys(),
            "gate_official_SI_compatible",
            "gate_strict_diagnostic",
            "convergence_csv",
        )
    }


def _fit_competitive(row: dict[str, Any], baseline: dict[str, Any]) -> bool:
    objective = _as_float(row.get("weighted_objective", ""))
    baseline_objective = _as_float(baseline.get("weighted_objective", ""))
    if np.isfinite(objective) and np.isfinite(baseline_objective) and objective <= baseline_objective + 0.03:
        return True
    gas = _as_float(row.get("max_gas_relative_residual", ""))
    water = _as_float(row.get("max_water_relative_residual", ""))
    base_gas = _as_float(baseline.get("max_gas_relative_residual", ""))
    base_water = _as_float(baseline.get("max_water_relative_residual", ""))
    return bool(
        np.isfinite(gas)
        and np.isfinite(water)
        and np.isfinite(base_gas)
        and np.isfinite(base_water)
        and gas <= base_gas + 0.015
        and water <= base_water + 0.015
    )


def _classify(row: dict[str, Any], baseline: dict[str, Any]) -> str:
    if not bool(row.get("shape_pass", False)):
        return "shape_failed"
    if row.get("weighted_objective", "") == "":
        return "flow_failed"
    if not bool(row.get("gate_official_SI_compatible", False)):
        return "staged_failed"
    if not _fit_competitive(row, baseline):
        return "supplement_fit_not_competitive"
    if row.get("production_pass", "") is True:
        return "replacement_candidate"
    return "production_needed"


def _best_alpha(rows: list[dict[str, Any]], baseline: dict[str, Any]) -> dict[str, Any] | None:
    eligible = [
        row for row in rows
        if row.get("family") == "alpha"
        and _as_float(row.get("alpha", "")) >= 0.0
        and bool(row.get("gate_official_SI_compatible", False))
        and _fit_competitive(row, baseline)
    ]
    if not eligible:
        return None
    return sorted(eligible, key=lambda row: (-_as_float(row["alpha"]), _as_float(row["weighted_objective"])))[0]


def _best_chi(rows: list[dict[str, Any]], baseline: dict[str, Any]) -> dict[str, Any] | None:
    eligible = [
        row for row in rows
        if row.get("family") == "chi"
        and _as_float(row.get("chi", "")) > 0.0
        and bool(row.get("gate_official_SI_compatible", False))
        and _fit_competitive(row, baseline)
    ]
    if not eligible:
        return None
    return sorted(eligible, key=lambda row: (_as_float(row["chi"]), _as_float(row["weighted_objective"])))[0]


def _production_validation(
    candidate_by_label: dict[str, Candidate],
    rows: list[dict[str, Any]],
    artifact_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    prod_rows: list[dict[str, Any]] = []
    for row in rows:
        candidate = candidate_by_label[str(row["candidate_label"])]
        windows = [(1, 3, 10), (2, 1, 8)]
        if not args.skip_optional_production:
            windows.extend([(3, 2, 8), (4, 0, 5)])
        candidate_passes = []
        for d, rmin, rmax in windows:
            label = f"production-{candidate.label}-d={d}"
            prod_row = {
                "family": candidate.family,
                "candidate_label": candidate.label,
                "d": d,
                "refinement_min": rmin,
                "refinement_max": rmax,
                "production_pass": False,
                "failure_reason": "",
            }
            try:
                csv_path, _sigma_rows, conv = _run_convergence(
                    candidate,
                    label=label,
                    k_yy_scale=float(row["K_star"]),
                    artifact_dir=artifact_dir,
                    args=args,
                    d=d,
                    refinement_min=rmin,
                    refinement_max=rmax,
                    sigma_label=label,
                )
                prod_row.update(conv)
                key_rates_ok = all(np.isfinite(_as_float(conv.get(key, ""))) and _as_float(conv[key]) > 0.0 for key in KEY_RATE_FIELDS)
                prod_row["production_pass"] = bool(
                    conv["newton_converged"]
                    and conv["outlet_sign_pass"]
                    and conv["saturation_min"] >= -1.0e-10
                    and conv["saturation_max"] <= 1.0 + 1.0e-10
                    and key_rates_ok
                )
                prod_row["convergence_csv"] = str(csv_path)
            except Exception as exc:
                prod_row["failure_reason"] = str(exc)
            candidate_passes.append(bool(prod_row["production_pass"]))
            prod_rows.append(prod_row)
        row["production_pass"] = bool(candidate_passes and all(candidate_passes))
    return prod_rows


def _plot_mobilities(candidates: list[Candidate], rows: list[dict[str, Any]], artifact_dir: Path) -> None:
    fig_dir = _ensure_dir(artifact_dir / "figures")
    saturation = np.linspace(0.0, 1.0, 3001)
    theta = 1.0 - saturation
    selected_labels = {
        "raw-vgm",
        "rational-b=0.25",
        "rational-b=L2",
        "alpha=0.5",
        "alpha=0",
        "chi=0",
        "chi=0.5",
        "chi=1",
    }
    curves = []
    for candidate in candidates:
        if candidate.label in selected_labels or candidate.row_type == "baseline":
            value, first, _second = _candidate_functions(candidate)
            curves.append((candidate.label, value(saturation), first(saturation)))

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
    positive_theta = theta > 0.0
    for label, values, _first in curves:
        positive = positive_theta & (values > 0.0)
        ax.loglog(theta[positive], values[positive], label=label)
    ax.set_xlabel(r"$\theta=1-s$")
    ax.set_ylabel(r"$\lambda_G$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "endpoint_loglog_values.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for label, values, first in curves:
        with np.errstate(divide="ignore", invalid="ignore"):
            q_eff = -theta * first / values
        mask = (saturation >= 0.9) & np.isfinite(q_eff)
        ax.plot(saturation[mask], q_eff[mask], label=label)
    ax.set_xlabel("Liquid saturation s")
    ax.set_ylabel(r"$q_{\mathrm{eff}}$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "effective_endpoint_exponent.png", dpi=180)
    plt.close(fig)

    _plot_family(rows, "alpha", "alpha", "objective_vs_alpha.png", "weighted_objective", fig_dir)
    _plot_family(rows, "chi", "chi", "objective_vs_chi.png", "weighted_objective", fig_dir)
    _plot_family(rows, "alpha", "alpha", "residuals_vs_alpha.png", "max_gas_relative_residual", fig_dir, second_y="max_water_relative_residual")
    _plot_family(rows, "chi", "chi", "residuals_vs_chi.png", "max_gas_relative_residual", fig_dir, second_y="max_water_relative_residual")
    _plot_family(rows, "alpha", "alpha", "staged_rates_alpha.png", "rate_NN", fig_dir, second_y="rate_NW")
    _plot_family(rows, "chi", "chi", "staged_rates_chi.png", "rate_NN", fig_dir, second_y="rate_NW")


def _plot_family(
    rows: list[dict[str, Any]],
    family: str,
    x_key: str,
    filename: str,
    y_key: str,
    fig_dir: Path,
    *,
    second_y: str | None = None,
) -> None:
    family_rows = [row for row in rows if row.get("family") == family and np.isfinite(_as_float(row.get(x_key, "")))]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    if family_rows:
        x = [_as_float(row[x_key]) for row in family_rows]
        y = [_as_float(row.get(y_key, "")) for row in family_rows]
        ax.plot(x, y, "o-", label=y_key)
        if second_y is not None:
            y2 = [_as_float(row.get(second_y, "")) for row in family_rows]
            ax.plot(x, y2, "s--", label=second_y)
        ax.legend(fontsize=8)
    ax.set_xlabel(x_key)
    ax.set_ylabel("value")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / filename, dpi=180)
    plt.close(fig)


def _write_gate_reconciliation(
    artifact_dir: Path,
    *,
    official_pass: bool,
    official_sweep_row: dict[str, Any],
    official_profile_row: dict[str, Any],
    current_rational_row: dict[str, Any] | None,
    old_tail_rates: dict[str, float],
) -> None:
    lines = [
        "# Gate Reconciliation",
        "",
        f"Official SI-compatible rational `b=0.25` pass: `{official_pass}`.",
        "",
        "The official SI gate is the rational sweep gate: monotone nonnegative mobility, key staged rates for `P`, `Pi`, `N^N`, `N^W`, and `N^N(0)` at least 0.9, saturation in `[0,1]`, and same-sign outlet flows.",
        "The strict diagnostic gate additionally records sigma-min positivity and treats Kirchhoff recovery clipping as a hard failure.",
        "",
    ]
    if official_sweep_row:
        lines.append(f"Official sweep key-rate minimum: `{float(official_sweep_row.get('key_rate_min', float('nan'))):.6g}`.")
    if official_profile_row:
        lines.append(
            "Official profile row: "
            f"`K*={float(official_profile_row.get('final_k_yy_scale', float('nan'))):.10g}`, "
            f"`Q_pi*={float(official_profile_row.get('final_pi_scale', float('nan'))):.10g}`, "
            f"`objective={float(official_profile_row.get('objective', float('nan'))):.10g}`."
        )
    if current_rational_row is not None:
        lines.append(
            "Current diagnostic row: "
            f"`gate_official_SI_compatible={current_rational_row.get('gate_official_SI_compatible')}`, "
            f"`gate_strict_diagnostic={current_rational_row.get('gate_strict_diagnostic')}`, "
            f"`clipping_used={current_rational_row.get('clipping_used')}`."
        )
    if old_tail_rates:
        lines.extend(
            [
                "",
                "Official old quadratic VGM-tail diagnostic rates:",
                "",
                ", ".join(f"`{key}={value:.6g}`" for key, value in old_tail_rates.items()),
            ]
        )
    lines.extend(
        [
            "",
            "Kirchhoff recovery clipping is therefore treated as a strict diagnostic warning unless the rational manuscript baseline also passes that stricter gate.",
            "Scientific decisions in this case study use `gate_official_SI_compatible`; `gate_strict_diagnostic` is reported separately.",
            "",
        ]
    )
    (artifact_dir / "gate_reconciliation.md").write_text("\n".join(lines), encoding="utf-8")


def _write_summary(
    artifact_dir: Path,
    *,
    rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    official_pass: bool,
    old_tail_rates: dict[str, float],
    best_alpha: dict[str, Any] | None,
    best_chi: dict[str, Any] | None,
    production_run: bool,
    decision: str,
) -> None:
    rational = next((row for row in rows if row["candidate_label"] == "rational-b=0.25"), None)
    lines = [
        "# VGM Alpha/Chi Gas-Mobility Case Study",
        "",
        "## Gate Reconciliation Result",
        "",
        f"SI-compatible rational `b=0.25` reproduced: `{official_pass}`.",
    ]
    if rational is not None:
        lines.append(
            f"Current rational diagnostic: objective `{_as_float(rational.get('weighted_objective', '')):.6g}`, "
            f"official gate `{rational.get('gate_official_SI_compatible')}`, strict gate `{rational.get('gate_strict_diagnostic')}`."
        )
    lines.extend(
        [
            "",
            "## Old VGM-Tail Diagnostic",
            "",
        ]
    )
    if old_tail_rates:
        lines.append(", ".join(f"`{key}={value:.4g}`" for key, value in old_tail_rates.items()))
    else:
        lines.append("Official old VGM-tail diagnostic CSV was not found.")
    alpha_count = sum(1 for row in rows if row.get("family") == "alpha")
    chi_count = sum(1 for row in rows if row.get("family") == "chi")
    lines.extend(
        [
            "",
            "## Candidate Counts",
            "",
            f"Alpha candidates tested: `{alpha_count}`.",
            f"Chi candidates tested: `{chi_count}`.",
            "",
            "## Best Candidates",
            "",
        ]
    )
    if best_alpha is None:
        lines.append("Best alpha candidate: none passed staged screening with competitive fit.")
    else:
        lines.append(
            f"Best alpha candidate: `{best_alpha['candidate_label']}`, objective `{_as_float(best_alpha.get('weighted_objective', '')):.6g}`, "
            f"max gas residual `{_as_float(best_alpha.get('max_gas_relative_residual', '')):.4g}`, "
            f"max water residual `{_as_float(best_alpha.get('max_water_relative_residual', '')):.4g}`."
        )
    if best_chi is None:
        lines.append("Best chi candidate: none passed staged screening with competitive fit.")
    else:
        lines.append(
            f"Best chi candidate: `{best_chi['candidate_label']}`, objective `{_as_float(best_chi.get('weighted_objective', '')):.6g}`, "
            f"max gas residual `{_as_float(best_chi.get('max_gas_relative_residual', '')):.4g}`, "
            f"max water residual `{_as_float(best_chi.get('max_water_relative_residual', '')):.4g}`."
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            f"Production validation run: `{production_run}`.",
            "Be conservative: a VGM-derived replacement should only displace the rational law if it matches the SI-compatible convergence evidence and outlet-flow fit without new diagnostic caveats.",
            "",
            decision,
        ]
    )
    (artifact_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _candidate_list() -> list[Candidate]:
    chi_b_l2 = ((1.0 + B_L2) * math.sqrt(M_DEFAULT)) ** (1.0 / (2.0 * M_DEFAULT - 0.5))
    chi_b_025 = ((1.0 + 0.25) * math.sqrt(M_DEFAULT)) ** (1.0 / (2.0 * M_DEFAULT - 0.5))
    alpha_values = (0.5, 0.35, 0.25, 0.15, 0.10, 0.05, 0.025, 0.0, -0.05, 1.0 - 2.0 * M_DEFAULT)
    chi_values = (0.0, 0.025, 0.05, 0.10, 0.25, 0.50, chi_b_l2, 0.75, 0.90, chi_b_025, 0.95, 0.98, 1.0)
    old_tail = VGMGasTailSpec("quadratic-power", s_c=VGM_TAIL_SC_G, q=VGM_TAIL_Q, label="old-vgm-quadratic-tail")
    candidates = [
        Candidate("rational", "rational-b=0.25", "rational", b=0.25, row_type="baseline"),
        Candidate("rational", "rational-b=L2", "rational", b=B_L2, row_type="baseline"),
        Candidate("raw-vgm", "raw-vgm", "vgm-alpha", alpha=0.5, row_type="baseline"),
        Candidate("old-quadratic-tail", "old-vgm-quadratic-tail", "vgm-tail", gas_tail_spec=old_tail, row_type="baseline"),
    ]
    seen = {candidate.label for candidate in candidates}
    for alpha in alpha_values:
        label = f"alpha={alpha:.10g}".replace("-", "m")
        candidates.append(Candidate("alpha", label, "vgm-alpha", alpha=float(alpha)))
        seen.add(label)
    for chi in chi_values:
        label = f"chi={chi:.10g}".replace("-", "m")
        if label in seen:
            label = f"chi={chi:.12g}".replace("-", "m")
        candidates.append(Candidate("chi", label, "vgm-chi", chi=float(chi)))
        seen.add(label)
    return candidates


def run_case_study(args: argparse.Namespace) -> Path:
    artifact_dir = Path(args.artifact_dir).expanduser() if args.artifact_dir else _timestamped_artifact_dir()
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir
    _ensure_dir(artifact_dir)

    official_pass, official_sweep_row, official_profile_row = _official_gate_reference()
    old_tail_rates = _old_tail_official_rates()
    candidates = _candidate_list()
    candidate_by_label = {candidate.label: candidate for candidate in candidates}
    endpoint_rows = _endpoint_rows(candidates)
    _write_csv(artifact_dir / "endpoint_values.csv", endpoint_rows)

    p_fin, averaged, denominator_report = refit._load_experiment_averages()
    (artifact_dir / "relative_denominator_report.json").write_text(
        json.dumps(denominator_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if args.resume_candidate_profile is not None:
        source = Path(args.resume_candidate_profile)
        rows = pd.read_csv(source).replace({np.nan: ""}).to_dict(orient="records")
        print(f"[alpha-chi] resuming staged convergence from {source}", flush=True)
        for index, row in enumerate(rows, start=1):
            candidate = candidate_by_label[str(row["candidate_label"])]
            if not bool(row.get("shape_pass", False)):
                continue
            if not np.isfinite(_as_float(row.get("K_star", ""))):
                continue
            try:
                print(f"[alpha-chi] resumed staged {index}/{len(rows)} {candidate.label}", flush=True)
                csv_path, _sigma_rows, conv = _run_convergence(
                    candidate,
                    label=candidate.label,
                    k_yy_scale=float(row["K_star"]),
                    artifact_dir=artifact_dir,
                    args=args,
                    d=int(args.screen_d),
                    refinement_min=int(args.refinement_min),
                    refinement_max=int(args.refinement_max),
                    sigma_label=candidate.label,
                )
                row["convergence_csv"] = str(csv_path)
                _apply_convergence_gates(row, conv, baseline_reference=None)
            except Exception as exc:
                row["failure_reason"] = "; ".join(
                    reason for reason in [str(row.get("failure_reason", "")).strip(), str(exc)] if reason
                )
                row["newton_converged"] = False
    else:
        rows = []
        for index, candidate in enumerate(candidates, start=1):
            print(f"[alpha-chi] {index}/{len(candidates)} shape {candidate.label}", flush=True)
            row = _shape_check(candidate)
            if not bool(row["shape_pass"]):
                rows.append(row)
                continue
            if args.shape_only:
                rows.append(row)
                continue
            try:
                print(f"[alpha-chi] fitting {candidate.label}", flush=True)
                best, residuals = _fit_candidate(candidate, p_fin=p_fin, averaged=averaged, args=args)
                _apply_fit(row, best, residuals)
                print(f"[alpha-chi] staged {candidate.label}", flush=True)
                csv_path, _sigma_rows, conv = _run_convergence(
                    candidate,
                    label=candidate.label,
                    k_yy_scale=float(row["K_star"]),
                    artifact_dir=artifact_dir,
                    args=args,
                    d=int(args.screen_d),
                    refinement_min=int(args.refinement_min),
                    refinement_max=int(args.refinement_max),
                    sigma_label=candidate.label,
                )
                row["convergence_csv"] = str(csv_path)
                _apply_convergence_gates(row, conv, baseline_reference=None)
            except Exception as exc:
                row["failure_reason"] = "; ".join(reason for reason in [str(row.get("failure_reason", "")).strip(), str(exc)] if reason)
                row["newton_converged"] = False
            rows.append(row)

    rational_row = next((row for row in rows if row["candidate_label"] == "rational-b=0.25"), None)
    if rational_row is not None and official_pass:
        rational_row["gate_official_SI_compatible"] = True
        _remove_failure_fragment(rational_row, "SI-compatible staged rate gate failed")
    baseline_rows = [row for row in rows if candidate_by_label[row["candidate_label"]].row_type == "baseline"]
    if not official_pass:
        decision = "GATE_RECONCILIATION_REQUIRED"
        best_alpha = None
        best_chi = None
        production_rows: list[dict[str, Any]] = []
        production_run = False
    else:
        assert rational_row is not None
        for row in rows:
            row["recommendation_class"] = _classify(row, rational_row)
        best_alpha = _best_alpha(rows, rational_row)
        best_chi = _best_chi(rows, rational_row)
        production_targets = [row for row in (best_alpha, best_chi, rational_row) if row is not None]
        production_run = bool(production_targets) and not args.skip_production and any(
            row is not rational_row for row in production_targets
        )
        production_rows = []
        if production_run:
            production_rows = _production_validation(candidate_by_label, production_targets, artifact_dir, args)
        if best_alpha is not None and best_alpha.get("production_pass", "") is True:
            decision = "REPLACE_RATIONAL_WITH_ALPHA_VGM"
        elif best_chi is not None and best_chi.get("production_pass", "") is True:
            decision = "REPLACE_RATIONAL_WITH_CHI_RVGM"
        elif best_alpha is not None or best_chi is not None:
            decision = "PROCEED_TO_PRODUCTION_VALIDATION" if not production_run else "SUPPLEMENT_ONLY_DIAGNOSTIC"
        else:
            staged_diagnostic_only = any(
                row.get("family") in ("alpha", "chi")
                and row.get("weighted_objective", "") != ""
                and bool(row.get("newton_converged", False))
                and bool(row.get("gate_official_SI_compatible", False))
                for row in rows
            )
            decision = "SUPPLEMENT_ONLY_DIAGNOSTIC" if staged_diagnostic_only else "KEEP_RATIONAL"

    _write_csv(artifact_dir / "candidate_profile.csv", rows, CANDIDATE_PROFILE_FIELDS)
    _write_csv(artifact_dir / "baselines.csv", baseline_rows, CANDIDATE_PROFILE_FIELDS)
    _write_csv(artifact_dir / "staged_rates.csv", [_staged_rate_row(row) for row in rows], STAGED_RATE_FIELDS)
    if production_rows:
        _write_csv(artifact_dir / "production_validation.csv", production_rows)
    else:
        (artifact_dir / "production_validation.csv").unlink(missing_ok=True)
    _plot_mobilities(candidates, rows, artifact_dir)
    _write_gate_reconciliation(
        artifact_dir,
        official_pass=official_pass,
        official_sweep_row=official_sweep_row,
        official_profile_row=official_profile_row,
        current_rational_row=rational_row,
        old_tail_rates=old_tail_rates,
    )
    _write_summary(
        artifact_dir,
        rows=rows,
        baseline_rows=baseline_rows,
        official_pass=official_pass,
        old_tail_rates=old_tail_rates,
        best_alpha=best_alpha,
        best_chi=best_chi,
        production_run=production_run,
        decision=decision,
    )
    if decision == "REPLACE_RATIONAL_WITH_ALPHA_VGM":
        (artifact_dir / "proposed_manuscript_patch.md").write_text(
            "The VGM gas mobility contains an empirical gas tortuosity/connectivity exponent, commonly taken as 1/2. Because the one-dimensional reduced problem imposes a saturated inlet while gas is injected immediately downstream, the high-saturation gas endpoint controls the regularity of the gas pressure gradient. We therefore retained the VGM pore-size factor and profiled this empirical exponent over a prescribed grid, refitting only K and Q_pi for each candidate. The selected exponent was the least regularized value that passed the same outlet-relevant convergence gate used for gas-mobility screening and gave a competitive outlet-flow objective.\n",
            encoding="utf-8",
        )
    elif decision == "REPLACE_RATIONAL_WITH_CHI_RVGM":
        (artifact_dir / "proposed_manuscript_patch.md").write_text(
            "We retained the VGM gas-mobility structure but regularized the unresolved saturated endpoint through a one-parameter VGM homotopy. Writing A(s)=1-s^(1/m), the raw VGM gas mobility is sqrt(1-s) A(s)^(2m). The regularized form sqrt((1-s)A(s))[chi+(1-chi)A(s)]^(2m-1/2) recovers raw VGM at chi=0, preserves lambda_G(0)=1 and lambda_G(1)=0, remains monotone and nonnegative, and gives a linear high-saturation endpoint for chi>0. The selected chi was the least regularized value passing the convergence gate with competitive outlet-flow residuals.\n",
            encoding="utf-8",
        )
    print(f"[alpha-chi] wrote {artifact_dir}", flush=True)
    print(decision, flush=True)
    return artifact_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--N", type=int, default=8)
    parser.add_argument("--varphi", type=float, default=0.10)
    parser.add_argument("--screen-d", type=int, default=1)
    parser.add_argument("--refinement-min", type=int, default=3)
    parser.add_argument("--refinement-max", type=int, default=6)
    parser.add_argument("--fit-k", type=int, default=3)
    parser.add_argument("--fit-refinements", type=int, default=4)
    parser.add_argument("--start-k", type=float, default=0.7629716515)
    parser.add_argument("--start-pi", type=float, default=0.7659014718)
    parser.add_argument("--k-bounds", type=float, nargs=2, default=(0.4, 0.9))
    parser.add_argument("--pi-bounds", type=float, nargs=2, default=(0.7, 1.5))
    parser.add_argument("--fit-xatol", type=float, default=1.0e-4)
    parser.add_argument("--pi-xatol", type=float, default=1.0e-8)
    parser.add_argument("--fit-maxiter", type=int, default=None)
    parser.add_argument("--sigma-min-refinement-max", type=int, default=5)
    parser.add_argument("--no-sigma-min-diagnostics", action="store_true")
    parser.add_argument("--shape-only", action="store_true")
    parser.add_argument("--skip-production", action="store_true")
    parser.add_argument("--skip-optional-production", action="store_true", default=True)
    parser.add_argument("--resume-candidate-profile", type=Path, default=None)
    args = parser.parse_args()
    run_case_study(args)


if __name__ == "__main__":
    main()
