"""Screen finite-slope VGM gas endpoint tails for the 1D flow-cell model."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize_scalar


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
from flowcell_1d.vgm_gas_tail import (
    DEFAULT_VGM_GAS_B,
    DEFAULT_VGM_M,
    VGMGasTailSpec,
    certify_vgm_gas_tail_shape,
    l2_distance_to_rational,
    l2_distance_to_raw_vgm,
    rational_gas_mobility_numeric,
    raw_cut_data,
    vgm_gas_raw_numeric,
    vgm_gas_tail_numeric,
    vgm_gas_tail_prime_numeric,
    vgm_gas_tail_second_numeric,
)

import run_flow_cell_1d_convergence as convergence
import run_relative_bounded_refit as refit


DEFAULT_ARTIFACT_DIR = EXPLORATORY_ARTIFACTS_DIR / "vgm_tail_regularization"
ARTIFACT_DIR = DEFAULT_ARTIFACT_DIR
REPORT_PATH = DEFAULT_ARTIFACT_DIR / "staged_gate_summary.md"
B_L2_REFERENCE = -0.1509125767
SCREEN_FIELDS = (
    "tail_family",
    "candidate_label",
    "s_c",
    "eta",
    "g0",
    "b_L2",
    "shape_pass",
    "min_lambda",
    "min_minus_dlambda_ds",
    "max_abs_d2lambda_ds2_tail",
    "L2_distance_to_raw_VGM",
    "L2_distance_to_rational_b_L2",
    "K_star",
    "Q_pi_star",
    "gas_term",
    "water_term",
    "objective",
    "signed_gas_residuals",
    "signed_water_residuals",
    "saturation_min",
    "saturation_max",
    "outlet_sign_pass",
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
    "gate_pass",
    "notes_failure_reason",
    "convergence_csv",
)
PRODUCTION_FIELDS = (
    "candidate_label",
    "tail_family",
    "s_c",
    "eta",
    "g0",
    "d",
    "refinement_min",
    "refinement_max",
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
    "convergence_csv",
    "notes_failure_reason",
)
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
GATE_RATE_KEYS = ("rate_P", "rate_Pi", "rate_NN", "rate_NW", "rate_NN_inlet")
STAGED_GATE_FIELDS = (
    "candidate_id",
    "gas_mobility_name",
    "tail_family",
    "s_c",
    "eta",
    "g0",
    "b",
    "shape_pass",
    "flow_solve_pass",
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
    "staged_gate_pass",
    "failure_reason",
    "priority_tier",
    "L2_distance_to_raw_VGM",
    "convergence_csv",
)
STAGED_RATE_FIELDS = (
    "candidate_id",
    "row_type",
    "gas_mobility_name",
    "tail_family",
    "s_c",
    "eta",
    "g0",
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
    "convergence_csv",
)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _timestamped_artifact_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return EXPLORATORY_ARTIFACTS_DIR / f"vgm_tail_staged_gate_{stamp}"


def _configure_artifacts(args: argparse.Namespace) -> None:
    global ARTIFACT_DIR, REPORT_PATH
    if args.artifact_dir is not None:
        ARTIFACT_DIR = Path(args.artifact_dir).expanduser()
        if not ARTIFACT_DIR.is_absolute():
            ARTIFACT_DIR = PROJECT_ROOT / ARTIFACT_DIR
    elif args.timestamped_staged_gate:
        ARTIFACT_DIR = _timestamped_artifact_dir()
    else:
        ARTIFACT_DIR = DEFAULT_ARTIFACT_DIR
    REPORT_PATH = ARTIFACT_DIR / "staged_gate_summary.md"


def _json_list(values: list[float]) -> str:
    return json.dumps([float(value) for value in values], separators=(",", ":"))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]) -> None:
    _ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown_table(path: Path, rows: list[dict[str, Any]], fieldnames: tuple[str, ...]) -> None:
    _ensure_dir(path.parent)
    if not rows:
        path.write_text("_No rows._\n", encoding="utf-8")
        return
    compact_rows = [{key: row.get(key, "") for key in fieldnames} for row in rows]
    df = pd.DataFrame(compact_rows)
    try:
        text = df.to_markdown(index=False)
    except Exception:
        header = "| " + " | ".join(fieldnames) + " |"
        sep = "| " + " | ".join("---" for _ in fieldnames) + " |"
        lines = [header, sep]
        for row in compact_rows:
            lines.append("| " + " | ".join(str(row.get(key, "")) for key in fieldnames) + " |")
        text = "\n".join(lines)
    path.write_text(text + "\n", encoding="utf-8")


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        columns = [str(column) for column in df.columns]
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[column]) for column in df.columns) + " |")
        return "\n".join(lines)


def _rate(refinement: np.ndarray, values: np.ndarray) -> float:
    positive = np.isfinite(values) & (np.abs(values) > 0.0)
    if np.count_nonzero(positive) < 2:
        return float("nan")
    slope, _intercept = np.polyfit(refinement[positive], np.log2(np.abs(values[positive])), 1)
    return float(-slope)


def _empty_screen_row(
    *,
    label: str,
    family: str,
    b_l2: float,
    spec: VGMGasTailSpec | None = None,
    lambda_g_b: float | None = None,
) -> dict[str, Any]:
    row = {field: "" for field in SCREEN_FIELDS}
    row.update(
        {
            "tail_family": family,
            "candidate_label": label,
            "s_c": "" if spec is None else float(spec.s_c),
            "eta": "" if spec is None or spec.eta is None else float(spec.eta),
            "g0": "" if spec is None or spec.g0 is None else float(spec.g0),
            "b_L2": float(b_l2),
            "shape_pass": "",
            "gate_pass": False,
        }
    )
    if lambda_g_b is not None:
        saturation = np.linspace(0.0, 1.0, 20001)
        raw = vgm_gas_raw_numeric(saturation)
        rational = rational_gas_mobility_numeric(saturation, lambda_g_b)
        rational_l2 = rational_gas_mobility_numeric(saturation, b_l2)
        row["min_lambda"] = float(np.min(rational))
        row["min_minus_dlambda_ds"] = float(np.min((1.0 + lambda_g_b) / (1.0 + lambda_g_b * (1.0 - saturation)) ** 2))
        row["max_abs_d2lambda_ds2_tail"] = ""
        row["L2_distance_to_raw_VGM"] = float(np.sqrt(np.trapezoid((rational - raw) ** 2, saturation)))
        row["L2_distance_to_rational_b_L2"] = float(np.sqrt(np.trapezoid((rational - rational_l2) ** 2, saturation)))
        row["shape_pass"] = bool(row["min_lambda"] >= -1.0e-12 and row["min_minus_dlambda_ds"] >= -1.0e-12)
    return row


def compute_b_l2(*, m: float = DEFAULT_VGM_M) -> tuple[float, float]:
    def objective(b_value: float) -> float:
        if b_value <= -1.0:
            return float("inf")

        def integrand(saturation: float) -> float:
            raw = math.sqrt(1.0 - saturation) * (
                1.0 - saturation ** (1.0 / m)
            ) ** (2.0 * m)
            rational = (1.0 + b_value) * (1.0 - saturation) / (
                1.0 + b_value * (1.0 - saturation)
            )
            return (rational - raw) ** 2

        value, _err = quad(integrand, 0.0, 1.0, epsabs=1.0e-12, epsrel=1.0e-12, limit=200)
        return float(value)

    result = minimize_scalar(objective, method="bounded", bounds=(-0.95, 2.0), options={"xatol": 1.0e-12})
    return float(result.x), float(result.fun)


def candidate_specs(b_l2: float) -> list[VGMGasTailSpec]:
    specs: list[VGMGasTailSpec] = []
    seen: set[tuple[object, ...]] = set()
    s_c_values = (0.97, 0.98, 0.985, 0.99, 0.995, 0.9975)
    eta_values = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
    for s_c in s_c_values:
        data = raw_cut_data(VGMGasTailSpec("quadratic-power", s_c=s_c), b=0.5, m=0.59)
        g_chord = data["L_c"] / data["theta_c"]
        g_raw = data["D_c"]
        g_values = [
            0.5 * g_chord,
            g_chord,
            1.5 * g_chord,
            2.0 * g_chord,
            4.0 * g_chord,
            8.0 * g_chord,
            g_raw,
            1.0 + b_l2,
            1.25,
        ]
        unique_g_values = []
        for g0 in g_values:
            if g0 <= 0.0:
                continue
            key = round(float(g0), 14)
            if key not in unique_g_values:
                unique_g_values.append(key)
        for g0_key in unique_g_values:
            g0 = float(g0_key)
            for spec in (VGMGasTailSpec("one-piece-c2", s_c=s_c, g0=g0),):
                if spec.key() not in seen:
                    seen.add(spec.key())
                    specs.append(spec)
            for eta in eta_values:
                theta_l = eta * data["theta_c"]
                if g0 * theta_l > data["L_c"] + 1.0e-15:
                    continue
                spec = VGMGasTailSpec("linear-core-c2", s_c=s_c, eta=eta, g0=g0)
                if spec.key() not in seen:
                    seen.add(spec.key())
                    specs.append(spec)
    labels = [str(spec.label) for spec in specs]
    if len(labels) != len(set(labels)):
        raise RuntimeError("Generated VGM tail candidate labels are not unique")
    return specs


def _shape_row(spec: VGMGasTailSpec, *, b_l2: float) -> tuple[dict[str, Any], Any]:
    certificate = certify_vgm_gas_tail_shape(spec)
    row = _empty_screen_row(label=str(spec.label), family=spec.family, b_l2=b_l2, spec=spec)
    row.update(
        {
            "shape_pass": certificate.shape_pass,
            "min_lambda": certificate.min_lambda,
            "min_minus_dlambda_ds": certificate.min_minus_dlambda_ds,
            "max_abs_d2lambda_ds2_tail": certificate.max_abs_d2lambda_ds2_tail,
            "L2_distance_to_raw_VGM": l2_distance_to_raw_vgm(spec),
            "L2_distance_to_rational_b_L2": l2_distance_to_rational(spec, rational_b=b_l2),
            "notes_failure_reason": certificate.failure_reason,
        }
    )
    if certificate.shape_pass:
        try:
            KirchhoffTransform(
                a=0.5,
                b=0.5,
                m=0.59,
                R=0.0089,
                p_gw=0.0033,
                nu=1.0,
                saturation_floor=1.0e-8,
                gas_mobility="vgm-endpoint-tail",
                gas_tail_spec=spec,
            )
        except Exception as exc:
            row["shape_pass"] = False
            row["notes_failure_reason"] = f"Kirchhoff certification failed: {exc}"
    return row, certificate


def _fit_model(
    *,
    model: str,
    lambda_g_b: float,
    gas_tail_spec: VGMGasTailSpec | None,
    p_fin: float,
    averaged: list[dict[str, float]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    starts = [(float(args.start_k), float(args.start_pi))]
    options: dict[str, float | int] = {"xatol": float(args.fit_xatol), "pi_xatol": float(args.pi_xatol)}
    if args.fit_maxiter is not None:
        options["maxiter"] = int(args.fit_maxiter)
    rows, best, residuals = refit._run_multistart(
        model=model,
        starts=starts,
        k_bounds=(float(args.k_bounds[0]), float(args.k_bounds[1])),
        pi_bounds=(float(args.pi_bounds[0]), float(args.pi_bounds[1])),
        optimizer_method="ReducedScalar",
        optimizer_options=options,
        p_fin=p_fin,
        averaged=averaged,
        k=int(args.fit_k),
        varphi=float(args.varphi),
        num_refinements=int(args.fit_refinements),
        lambda_g_b=float(lambda_g_b),
        gas_tail_spec=gas_tail_spec,
    )
    return dict(best), [dict(row) for row in residuals]


def _summarize_convergence(
    csv_path: Path,
    sigma_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    refinement = df["refinement"].to_numpy(dtype=float)
    summary: dict[str, Any] = {}
    for out_key, field in RATE_MAP.items():
        summary[out_key] = _rate(refinement, df[field].to_numpy(dtype=float))
    summary["saturation_min"] = float(df["s_min"].min())
    summary["saturation_max"] = float(df["s_max"].max())
    summary["outlet_sign_pass"] = bool(
        float(df["ug_out"].min()) * float(df["ug_out"].max()) > 0.0
        and float(df["ul_out"].min()) * float(df["ul_out"].max()) > 0.0
    )
    if "newton_converged" in df:
        summary["newton_converged"] = bool(df["newton_converged"].astype(bool).all())
    else:
        summary["newton_converged"] = True
    for field in ("final_residual", "iteration_count", "adaptive_iteration_count"):
        if field in df:
            summary[field] = float(df[field].max())
    low_margin = (
        float(df["recovery_clip_low_margin"].min())
        if "recovery_clip_low_margin" in df
        else float("nan")
    )
    high_margin = (
        float(df["recovery_clip_high_margin"].min())
        if "recovery_clip_high_margin" in df
        else float("nan")
    )
    summary["recovery_clip_low_margin_min"] = low_margin
    summary["recovery_clip_high_margin_min"] = high_margin
    summary["clipping_used"] = bool(
        (np.isfinite(low_margin) and low_margin < -1.0e-10)
        or (np.isfinite(high_margin) and high_margin < -1.0e-10)
    )
    if sigma_rows:
        summary["sigma_min_iterate_min"] = float(
            np.min([float(row["min_k_sigma_min"]) for row in sigma_rows])
        )
        summary["sigma_min_solution_min"] = float(
            np.min([float(row["sigma_min_star"]) for row in sigma_rows])
        )
    else:
        summary["sigma_min_iterate_min"] = float("nan")
        summary["sigma_min_solution_min"] = float("nan")
    return summary


def _run_convergence(
    *,
    label: str,
    model: str,
    lambda_g_b: float,
    gas_tail_spec: VGMGasTailSpec | None,
    k_yy_scale: float,
    args: argparse.Namespace,
    d: int | None = None,
    refinement_min: int | None = None,
    refinement_max: int | None = None,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    d_value = int(args.screen_d if d is None else d)
    rmin = int(args.refinement_min if refinement_min is None else refinement_min)
    rmax = int(args.refinement_max if refinement_max is None else refinement_max)
    old_sim_dir = convergence.SIMULATION_DIR
    convergence.SIMULATION_DIR = _ensure_dir(ARTIFACT_DIR / "simulations" / label)
    try:
        csv_path, sigma_rows = convergence.write_convergence_csv(
            N=int(args.N),
            k=d_value,
            varphi=float(args.varphi),
            refinement_min=rmin,
            refinement_max=rmax,
            sigma_min_diagnostics=not bool(args.no_sigma_min_diagnostics),
            sigma_min_refinement_max=int(args.sigma_min_refinement_max),
            sigma_run_label=label,
            gas_mobility=model,
            lambda_g_b=float(lambda_g_b),
            gas_tail_spec=gas_tail_spec,
            k_yy_scale=float(k_yy_scale),
        )
        if sigma_rows:
            try:
                convergence.write_sigma_summary(
                    sigma_rows,
                    N=int(args.N),
                    varphi=float(args.varphi),
                    label=label,
                )
            except Exception as exc:
                print(f"[vgm-tail] sigma summary validation warning for {label}: {exc}", flush=True)
        summary = _summarize_convergence(csv_path, sigma_rows)
        return csv_path, [dict(row) for row in sigma_rows], summary
    finally:
        convergence.SIMULATION_DIR = old_sim_dir


def _apply_fit_to_row(row: dict[str, Any], best: dict[str, Any], residuals: list[dict[str, Any]]) -> None:
    gas_residuals = [float(item["gas_signed_relative_residual"]) for item in residuals]
    water_residuals = [float(item["water_signed_relative_residual"]) for item in residuals]
    row.update(
        {
            "K_star": float(best["final_k_yy_scale"]),
            "Q_pi_star": float(best["final_pi_scale"]),
            "gas_term": float(best["gas_term"]),
            "water_term": float(best["water_term"]),
            "objective": float(best["objective"]),
            "weighted_objective": float(best["objective"]),
            "signed_gas_residuals": _json_list(gas_residuals),
            "signed_water_residuals": _json_list(water_residuals),
            "max_gas_relative_residual": float(np.max(np.abs(gas_residuals))),
            "max_water_relative_residual": float(np.max(np.abs(water_residuals))),
        }
    )


def _apply_gate_to_row(row: dict[str, Any], conv: dict[str, Any], csv_path: Path) -> None:
    row.update(conv)
    row["convergence_csv"] = str(csv_path)
    row["flow_solve_pass"] = True
    row["newton_converged"] = bool(row.get("newton_converged", True))
    row["clipping_used"] = bool(row.get("clipping_used", False))
    rates_ok = all(
        np.isfinite(float(row[key])) and float(row[key]) >= 0.9
        for key in GATE_RATE_KEYS
    )
    saturation_ok = (
        np.isfinite(float(row["saturation_min"]))
        and np.isfinite(float(row["saturation_max"]))
        and float(row["saturation_min"]) >= -1.0e-10
        and float(row["saturation_max"]) <= 1.0 + 1.0e-10
    )
    sigma_ok = (
        np.isfinite(float(row["sigma_min_iterate_min"]))
        and np.isfinite(float(row["sigma_min_solution_min"]))
        and float(row["sigma_min_iterate_min"]) > convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD
        and float(row["sigma_min_solution_min"]) > convergence.SIGMA_MIN_HARD_FAIL_THRESHOLD
    )
    clipping_ok = not bool(row.get("clipping_used", False))
    newton_ok = bool(row.get("newton_converged", False))
    row["gate_pass"] = bool(
        row.get("shape_pass", False)
        and newton_ok
        and bool(row.get("outlet_sign_pass", False))
        and saturation_ok
        and sigma_ok
        and clipping_ok
        and rates_ok
    )
    if not row["gate_pass"]:
        reasons = [str(row.get("notes_failure_reason", "")).strip()]
        if not newton_ok:
            reasons.append("nonlinear solve did not converge on all staged levels")
        if not clipping_ok:
            reasons.append("Kirchhoff recovery clipping detected")
        if not rates_ok:
            reasons.append("staged rate gate failed")
        if not saturation_ok:
            reasons.append("saturation gate failed")
        if not sigma_ok:
            reasons.append("sigma-min gate failed")
        if not bool(row.get("outlet_sign_pass", False)):
            reasons.append("outlet sign gate failed")
        row["notes_failure_reason"] = "; ".join(reason for reason in reasons if reason)


def _selection_key(row: dict[str, Any]) -> tuple[float, float, float, float]:
    s_c = float(row["s_c"])
    eta = row.get("eta", "")
    theta_c = 1.0 - s_c
    core_width = theta_c if eta == "" else float(eta) * theta_c
    objective = row.get("objective", "")
    objective_value = float(objective) if objective not in ("", None) else float("inf")
    return (
        -s_c,
        core_width,
        float(row["L2_distance_to_raw_VGM"]),
        objective_value,
    )


def _as_float_or_nan(value: Any) -> float:
    if value in ("", None):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _finite_or_blank(value: Any) -> Any:
    number = _as_float_or_nan(value)
    return "" if not np.isfinite(number) else float(number)


def _row_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "pass"}
    return bool(value)


def _unique_g0_levels(rows: list[dict[str, Any]]) -> list[float]:
    values = sorted({round(float(row["g0"]), 14) for row in rows})
    return [float(value) for value in values]


def _low_mid_high(values: list[float]) -> list[float]:
    if not values:
        return []
    indices = [0, len(values) // 2, len(values) - 1]
    return [values[index] for index in dict.fromkeys(indices)]


def _best_row_for_level(
    rows: list[dict[str, Any]],
    *,
    s_c: float,
    family: str,
    g0: float,
) -> dict[str, Any] | None:
    matches = [
        row for row in rows
        if str(row.get("tail_family")) == family
        and math.isclose(float(row["s_c"]), s_c, rel_tol=0.0, abs_tol=5.0e-7)
        and math.isclose(float(row["g0"]), g0, rel_tol=0.0, abs_tol=5.0e-11)
    ]
    if not matches:
        return None
    return sorted(matches, key=_selection_key)[0]


def _prioritized_flow_candidates(
    shape_passing: list[dict[str, Any]],
    *,
    mode: str,
) -> list[dict[str, Any]]:
    if mode == "all":
        return sorted(shape_passing, key=_selection_key)
    if mode == "selection":
        return sorted(shape_passing, key=_selection_key)

    grouped: dict[tuple[float, str], list[dict[str, Any]]] = {}
    for row in shape_passing:
        key = (round(float(row["s_c"]), 7), str(row["tail_family"]))
        grouped.setdefault(key, []).append(row)

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(row: dict[str, Any] | None, tier: int) -> None:
        if row is None:
            return
        label = str(row["candidate_label"])
        if label in seen:
            return
        seen.add(label)
        row["priority_tier"] = tier
        selected.append(row)

    def add_max_g0(sc_values: tuple[float, ...], tier: int) -> None:
        for s_c in sc_values:
            for family in ("one-piece-c2", "linear-core-c2"):
                rows = grouped.get((round(s_c, 7), family), [])
                g0_values = _unique_g0_levels(rows)
                if g0_values:
                    add(
                        _best_row_for_level(rows, s_c=s_c, family=family, g0=max(g0_values)),
                        tier,
                    )

    add_max_g0((0.9975, 0.995), 1)

    for s_c in (0.9975, 0.995, 0.99):
        for family in ("one-piece-c2", "linear-core-c2"):
            rows = grouped.get((round(s_c, 7), family), [])
            for g0 in _low_mid_high(_unique_g0_levels(rows)):
                add(_best_row_for_level(rows, s_c=s_c, family=family, g0=g0), 2)

    add_max_g0((0.99, 0.985, 0.98), 3)
    add_max_g0(tuple(sorted({float(row["s_c"]) for row in shape_passing if float(row["s_c"]) <= 0.975}, reverse=True)), 4)
    return selected


def _stage_row(
    row: dict[str, Any],
    *,
    gas_mobility_name: str,
    candidate_id: str | None = None,
    b_value: float | None = None,
    row_type: str | None = None,
) -> dict[str, Any]:
    label = candidate_id or str(row.get("candidate_label", ""))
    staged = {
        "candidate_id": label,
        "row_type": row_type or "",
        "gas_mobility_name": gas_mobility_name,
        "tail_family": row.get("tail_family", ""),
        "s_c": row.get("s_c", ""),
        "eta": row.get("eta", ""),
        "g0": row.get("g0", ""),
        "b": "" if b_value is None else float(b_value),
        "shape_pass": _row_bool(row.get("shape_pass", False)),
        "flow_solve_pass": _row_bool(row.get("flow_solve_pass", False)),
        "K_star": _finite_or_blank(row.get("K_star", "")),
        "Q_pi_star": _finite_or_blank(row.get("Q_pi_star", "")),
        "gas_term": _finite_or_blank(row.get("gas_term", "")),
        "water_term": _finite_or_blank(row.get("water_term", "")),
        "weighted_objective": _finite_or_blank(row.get("weighted_objective", row.get("objective", ""))),
        "signed_gas_residuals": row.get("signed_gas_residuals", ""),
        "signed_water_residuals": row.get("signed_water_residuals", ""),
        "max_gas_relative_residual": _finite_or_blank(row.get("max_gas_relative_residual", "")),
        "max_water_relative_residual": _finite_or_blank(row.get("max_water_relative_residual", "")),
        "saturation_min": _finite_or_blank(row.get("saturation_min", "")),
        "saturation_max": _finite_or_blank(row.get("saturation_max", "")),
        "outlet_sign_pass": _row_bool(row.get("outlet_sign_pass", False)),
        "clipping_used": _row_bool(row.get("clipping_used", False)),
        "newton_converged": _row_bool(row.get("newton_converged", False)),
        "sigma_min_solution_min": _finite_or_blank(row.get("sigma_min_solution_min", "")),
        "sigma_min_iterate_min": _finite_or_blank(row.get("sigma_min_iterate_min", "")),
        "rate_P": _finite_or_blank(row.get("rate_P", "")),
        "rate_Pi": _finite_or_blank(row.get("rate_Pi", "")),
        "rate_VP": _finite_or_blank(row.get("rate_VP", "")),
        "rate_VPi": _finite_or_blank(row.get("rate_VPi", "")),
        "rate_NN": _finite_or_blank(row.get("rate_NN", "")),
        "rate_dNN": _finite_or_blank(row.get("rate_dNN", "")),
        "rate_NW": _finite_or_blank(row.get("rate_NW", "")),
        "rate_dNW": _finite_or_blank(row.get("rate_dNW", "")),
        "rate_NN_inlet": _finite_or_blank(row.get("rate_NN_inlet", "")),
        "staged_gate_pass": _row_bool(row.get("gate_pass", False)),
        "failure_reason": row.get("notes_failure_reason", ""),
        "priority_tier": row.get("priority_tier", ""),
        "L2_distance_to_raw_VGM": _finite_or_blank(row.get("L2_distance_to_raw_VGM", "")),
        "convergence_csv": row.get("convergence_csv", ""),
    }
    return staged


def _competitive_with_default(row: dict[str, Any], default_baseline: dict[str, Any] | None) -> bool:
    if default_baseline is None:
        return False
    objective = _as_float_or_nan(row.get("weighted_objective", row.get("objective", "")))
    baseline_objective = _as_float_or_nan(
        default_baseline.get("weighted_objective", default_baseline.get("objective", ""))
    )
    if np.isfinite(objective) and np.isfinite(baseline_objective):
        if objective <= baseline_objective + 0.03:
            return True
    gas = _as_float_or_nan(row.get("max_gas_relative_residual", ""))
    water = _as_float_or_nan(row.get("max_water_relative_residual", ""))
    base_gas = _as_float_or_nan(default_baseline.get("max_gas_relative_residual", ""))
    base_water = _as_float_or_nan(default_baseline.get("max_water_relative_residual", ""))
    return bool(
        np.isfinite(gas)
        and np.isfinite(water)
        and np.isfinite(base_gas)
        and np.isfinite(base_water)
        and gas <= base_gas + 0.015
        and water <= base_water + 0.015
    )


def _plot_mobilities(
    *,
    b_l2: float,
    best_spec: VGMGasTailSpec | None,
    old_tail_spec: VGMGasTailSpec,
    extra_specs: list[VGMGasTailSpec] | None = None,
) -> None:
    plot_dir = _ensure_dir(ARTIFACT_DIR / "plots")
    saturation = np.linspace(0.0, 1.0, 4001)
    theta = 1.0 - saturation
    curves = {
        "Raw VGM": vgm_gas_raw_numeric(saturation),
        "Old quadratic VGM tail": vgm_gas_tail_numeric(saturation, old_tail_spec),
        "Rational b=0.25": rational_gas_mobility_numeric(saturation, 0.25),
        f"Rational b={b_l2:.6f}": rational_gas_mobility_numeric(saturation, b_l2),
    }
    if best_spec is not None:
        curves["Best finite-slope VGM tail"] = vgm_gas_tail_numeric(saturation, best_spec)
    for index, spec in enumerate(extra_specs or [], start=1):
        label = f"Top VGM tail {index}: {spec.label}"
        if label not in curves:
            curves[label] = vgm_gas_tail_numeric(saturation, spec)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for label, values in curves.items():
        ax.plot(saturation, values, label=label)
    ax.set_xlabel("Liquid saturation s")
    ax.set_ylabel(r"$\lambda_G(s)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "mobility_full.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    mask = saturation >= 0.95
    for label, values in curves.items():
        ax.plot(saturation[mask], values[mask], label=label)
    ax.set_xlabel("Liquid saturation s")
    ax.set_ylabel(r"$\lambda_G(s)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "mobility_zoom_0p95_1.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    log_mask = theta > 0.0
    for label, values in curves.items():
        positive = log_mask & (values > 0.0)
        ax.loglog(theta[positive], values[positive], label=label)
    ax.set_xlabel(r"$\theta = 1-s$")
    ax.set_ylabel(r"$\lambda_G$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "mobility_endpoint_loglog.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    zoom = saturation >= 0.95
    derivative_curves = {
        "Old quadratic VGM tail": -vgm_gas_tail_prime_numeric(saturation, old_tail_spec),
        "Rational b=0.25": (1.0 + 0.25) / (1.0 + 0.25 * (1.0 - saturation)) ** 2,
        f"Rational b={b_l2:.6f}": (1.0 + b_l2) / (1.0 + b_l2 * (1.0 - saturation)) ** 2,
    }
    if best_spec is not None:
        derivative_curves["Best finite-slope VGM tail"] = -vgm_gas_tail_prime_numeric(
            saturation,
            best_spec,
        )
    for index, spec in enumerate(extra_specs or [], start=1):
        label = f"Top VGM tail {index}: {spec.label}"
        if label not in derivative_curves:
            derivative_curves[label] = -vgm_gas_tail_prime_numeric(saturation, spec)
    for label, values in derivative_curves.items():
        ax.plot(saturation[zoom], values[zoom], label=label)
    ax.set_xlabel("Liquid saturation s")
    ax.set_ylabel(r"$-d\lambda_G/ds$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "mobility_derivative_near_endpoint.png", dpi=180)
    plt.close(fig)


def _plot_winner_convergence(winner: dict[str, Any]) -> None:
    csv_value = winner.get("convergence_csv", "")
    if not csv_value:
        return
    csv_path = Path(str(csv_value))
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    plot_dir = _ensure_dir(ARTIFACT_DIR / "plots")
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for key, field in RATE_MAP.items():
        if key in GATE_RATE_KEYS or key in ("rate_VP", "rate_VPi"):
            ax.loglog(df["h-min"], df[field], "o-", label=key.removeprefix("rate_"))
    ax.invert_xaxis()
    ax.set_xlabel("h-min")
    ax.set_ylabel("Adjacent-level difference")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "winner_convergence.png", dpi=180)
    plt.close(fig)


def _plot_objective_vs_sc(candidate_rows: list[dict[str, Any]]) -> None:
    rows = [
        row for row in candidate_rows
        if np.isfinite(_as_float_or_nan(row.get("weighted_objective", row.get("objective", ""))))
        and np.isfinite(_as_float_or_nan(row.get("s_c", "")))
    ]
    plot_dir = _ensure_dir(ARTIFACT_DIR / "plots")
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    if rows:
        for family in ("one-piece-c2", "linear-core-c2"):
            family_rows = [row for row in rows if row.get("tail_family") == family]
            if not family_rows:
                continue
            ax.scatter(
                [float(row["s_c"]) for row in family_rows],
                [float(row.get("weighted_objective", row.get("objective"))) for row in family_rows],
                label=family,
                alpha=0.8,
            )
        ax.legend(fontsize=8)
    ax.set_xlabel(r"Tail cutoff $s_c$")
    ax.set_ylabel("Weighted outlet objective")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "objective_vs_sc.png", dpi=180)
    plt.close(fig)


def _plot_rate_summary(rows: list[dict[str, Any]]) -> None:
    plotted = [
        row for row in rows
        if any(np.isfinite(_as_float_or_nan(row.get(key, ""))) for key in GATE_RATE_KEYS)
    ]
    plot_dir = _ensure_dir(ARTIFACT_DIR / "plots")
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    keys = ["rate_P", "rate_Pi", "rate_NN", "rate_NW", "rate_NN_inlet"]
    labels = ["P", "Pi", "N^N", "N^W", "N^N(0)"]
    if plotted:
        x = np.arange(len(plotted))
        width = 0.14
        for offset, (key, label) in enumerate(zip(keys, labels)):
            values = [_as_float_or_nan(row.get(key, "")) for row in plotted]
            ax.bar(x + (offset - 2) * width, values, width=width, label=label)
        ax.axhline(0.9, color="black", linewidth=1.0, linestyle="--", label="hard gate")
        ax.set_xticks(x)
        ax.set_xticklabels([str(row.get("candidate_id", row.get("candidate_label", ""))) for row in plotted], rotation=60, ha="right", fontsize=7)
        ax.legend(fontsize=8, ncols=3)
    ax.set_ylabel("Adjacent-level fitted rate")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "rate_summary.png", dpi=180)
    plt.close(fig)


def _plot_outlet_comparison(
    *,
    p_fin: float,
    averaged: list[dict[str, float]],
    fits: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]],
) -> None:
    if not fits:
        return
    plot_dir = _ensure_dir(ARTIFACT_DIR / "plots")
    fig, ax = plt.subplots(nrows=2, figsize=(6.0, 5.0), sharex=True)
    p_w = [entry["Pw_psig_avg"] for entry in averaged]
    gas_exp = [entry["Vgas_exp"] * 60.0 for entry in averaged]
    water_exp = [entry["Vwater_exp"] for entry in averaged]
    ax[0].plot(p_w, gas_exp, "o", color="black", mfc="none", label="Triplicate means")
    ax[1].plot(p_w, water_exp, "o", color="black", mfc="none", label="Triplicate means")
    for label, (_fit, residuals) in fits.items():
        if not residuals:
            continue
        sorted_rows = sorted(residuals, key=lambda row: float(row["Pw_psig_avg"]))
        ax[0].plot(
            [float(row["Pw_psig_avg"]) for row in sorted_rows],
            [float(row["Q_g_model"]) * 60.0 for row in sorted_rows],
            "o-",
            label=label,
        )
        ax[1].plot(
            [float(row["Pw_psig_avg"]) for row in sorted_rows],
            [float(row["Q_L_model"]) for row in sorted_rows],
            "o-",
            label=label,
        )
    ax[1].set_xlabel("Water inlet pressure (psig)")
    ax[0].set_ylabel("Gas outlet flow (mol/min)")
    ax[1].set_ylabel("Water outlet flow (mol/min)")
    ax[0].grid(True, alpha=0.3)
    ax[1].grid(True, alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "outlet_flow_comparison.png", dpi=180)
    plt.close(fig)


def _production_rows_for_candidate(
    *,
    row: dict[str, Any],
    spec_by_label: dict[str, VGMGasTailSpec],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    label = str(row["candidate_label"])
    spec = spec_by_label[label]
    windows = [(1, 3, max(4, int(args.production_rmax_d1))), (2, 1, max(2, int(args.production_rmax_d2)))]
    rows: list[dict[str, Any]] = []
    for d, rmin, rmax in windows:
        prod_label = f"production-{label}-d={d}"
        prod_row: dict[str, Any] = {
            "candidate_label": label,
            "tail_family": row["tail_family"],
            "s_c": row["s_c"],
            "eta": row["eta"],
            "g0": row["g0"],
            "d": d,
            "refinement_min": rmin,
            "refinement_max": rmax,
            "notes_failure_reason": "",
        }
        try:
            csv_path, _sigma_rows, conv = _run_convergence(
                label=prod_label,
                model="vgm-endpoint-tail",
                lambda_g_b=CONVERGENCE_DEFAULT_LAMBDA_G_B,
                gas_tail_spec=spec,
                k_yy_scale=float(row["K_star"]),
                args=args,
                d=d,
                refinement_min=rmin,
                refinement_max=rmax,
            )
            prod_row.update(conv)
            prod_row["convergence_csv"] = str(csv_path)
        except Exception as exc:
            prod_row["notes_failure_reason"] = str(exc)
        rows.append(prod_row)
    return rows


def _recommendation_label(
    *,
    winner: dict[str, Any] | None,
    default_baseline: dict[str, Any] | None,
) -> str:
    if winner is None:
        return "STOP_KEEP_RATIONAL"
    if not _competitive_with_default(winner, default_baseline):
        return "SUPPLEMENT_ONLY_DIAGNOSTIC"
    s_c = _as_float_or_nan(winner.get("s_c", ""))
    if np.isfinite(s_c) and s_c >= 0.995:
        return "PROCEED_TO_PRODUCTION_VALIDATION"
    if np.isfinite(s_c) and s_c <= 0.98:
        return "SUPPLEMENT_ONLY_DIAGNOSTIC"
    return "SUPPLEMENT_ONLY_DIAGNOSTIC"


def _write_stage_summary(
    *,
    path: Path,
    b_l2: float,
    b_l2_objective: float,
    baseline_rows: list[dict[str, Any]],
    attempted_candidate_rows: list[dict[str, Any]],
    winner: dict[str, Any] | None,
    recommendation: str,
    previous_shape_count: int,
    previous_shape_pass_count: int,
    args: argparse.Namespace,
) -> None:
    baseline_success = sum(1 for row in baseline_rows if _row_bool(row.get("flow_solve_pass", False)))
    candidate_solve_success = sum(1 for row in attempted_candidate_rows if _row_bool(row.get("flow_solve_pass", False)))
    candidate_gate_pass = sum(1 for row in attempted_candidate_rows if _row_bool(row.get("staged_gate_pass", False)))
    lines = [
        "# VGM Tail Staged Flow Gate",
        "",
        "## Executive Summary",
        "",
        f"Previous shape-screen rows: {previous_shape_count}; shape-passing finite-slope rows: {previous_shape_pass_count}.",
        f"Computed b_L2 = {b_l2:.10f} with squared L2 objective {b_l2_objective:.6e}.",
        f"Baselines reproduced successfully: {baseline_success}/{len(baseline_rows)}.",
        f"Shape-passing VGM-tail candidates attempted: {len(attempted_candidate_rows)}.",
        f"Candidate staged flow solves succeeded: {candidate_solve_success}/{len(attempted_candidate_rows)}.",
        f"Candidates passing the hard staged gate: {candidate_gate_pass}.",
        "",
        "## Baselines",
        "",
    ]
    if baseline_rows:
        baseline_df = pd.DataFrame(baseline_rows)[
            [
                "candidate_id",
                "weighted_objective",
                "max_gas_relative_residual",
                "max_water_relative_residual",
                "rate_P",
                "rate_Pi",
                "rate_NN",
                "rate_NW",
                "rate_NN_inlet",
                "staged_gate_pass",
                "failure_reason",
            ]
        ]
        lines.append(_dataframe_to_markdown(baseline_df))
    else:
        lines.append("_No baseline rows completed._")
    lines.extend(["", "## Best Candidate", ""])
    if winner is None:
        lines.append("No finite-slope VGM endpoint-tail candidate passed the hard staged gate.")
    else:
        competitive = _competitive_with_default(
            winner,
            next((row for row in baseline_rows if row["candidate_id"] == "rational-b=0.25"), None),
        )
        lines.extend(
            [
                f"Best passing candidate: `{winner['candidate_id']}`.",
                f"Tail family: `{winner['tail_family']}`, s_c={winner['s_c']}, eta={winner['eta']}, g0={winner['g0']}.",
                f"Weighted objective: {winner['weighted_objective']}; competitive with rational b=0.25: {competitive}.",
            ]
        )
        s_c = _as_float_or_nan(winner.get("s_c", ""))
        if np.isfinite(s_c) and s_c >= 0.995:
            lines.append("This is a narrow endpoint correction pending production validation.")
        elif np.isfinite(s_c) and s_c <= 0.98:
            lines.append("This modifies enough of the high-saturation interval to be diagnostic rather than a clean endpoint-only replacement.")
        else:
            lines.append("This is less intrusive than a broad replacement, but not as narrow as the endpoint-only target.")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The staged gate is a screening step only; production validation remains disabled in this run.",
            "A finite-slope VGM tail should not replace rational b=0.25 unless a later production run confirms the result.",
            "",
            "## Run Configuration",
            "",
            "```json",
            json.dumps(vars(args), indent=2, sort_keys=True),
            "```",
            "",
            recommendation,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_failure_report(
    *,
    path: Path,
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> None:
    groups = {
        "nonlinear solve failed": [],
        "Kirchhoff recovery clipping detected": [],
        "saturation left [0,1]": [],
        "nonphysical outlet sign": [],
        "sigma-min diagnostic failed": [],
        "poor key staged rate": [],
        "objective too poor": [],
        "other": [],
    }
    for row in baseline_rows + candidate_rows:
        if _row_bool(row.get("staged_gate_pass", False)):
            continue
        reason = str(row.get("failure_reason", "") or "")
        label = str(row.get("candidate_id", ""))
        if not _row_bool(row.get("flow_solve_pass", False)):
            groups["nonlinear solve failed"].append(label)
        elif _row_bool(row.get("clipping_used", False)):
            groups["Kirchhoff recovery clipping detected"].append(label)
        elif (
            np.isfinite(_as_float_or_nan(row.get("saturation_min", "")))
            and (
                _as_float_or_nan(row.get("saturation_min", "")) < -1.0e-10
                or _as_float_or_nan(row.get("saturation_max", "")) > 1.0 + 1.0e-10
            )
        ):
            groups["saturation left [0,1]"].append(label)
        elif not _row_bool(row.get("outlet_sign_pass", False)):
            groups["nonphysical outlet sign"].append(label)
        elif "sigma" in reason:
            groups["sigma-min diagnostic failed"].append(label)
        elif "rate" in reason:
            groups["poor key staged rate"].append(label)
        elif "objective" in reason:
            groups["objective too poor"].append(label)
        else:
            groups["other"].append(f"{label}: {reason}".strip())

    lines = ["# Staged Gate Failure Modes", ""]
    for title, labels in groups.items():
        lines.extend([f"## {title}", ""])
        if labels:
            lines.extend(f"- {label}" for label in labels)
        else:
            lines.append("_None._")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _report_text(
    *,
    b_l2: float,
    b_l2_objective: float,
    screen_rows: list[dict[str, Any]],
    production_rows: list[dict[str, Any]],
    winner: dict[str, Any] | None,
    shape_count: int,
    flow_count: int,
    args: argparse.Namespace,
) -> str:
    baseline_rows = [
        row for row in screen_rows
        if str(row["candidate_label"]) in ("rational-b=0.25", "rational-b=L2", "old-vgm-quadratic-tail")
    ]
    passing = [row for row in screen_rows if str(row.get("tail_family")) in ("one-piece-c2", "linear-core-c2") and bool(row.get("gate_pass"))]
    if winner is None and flow_count == 0:
        conclusion = (
            "This run completed only the L2 projection, dense-grid shape checks, "
            "Kirchhoff certification, tables, and mobility plots. The staged flow "
            "gate was not executed, so it does not yet answer whether a finite-slope "
            "VGM endpoint tail converges."
        )
    elif winner is None:
        conclusion = (
            "No improved VGM endpoint-tail candidate has passed the staged gate in the "
            "completed run. Retain the rational law unless a resumed full run finds a "
            "passing finite-slope candidate."
        )
    else:
        conclusion = (
            f"The least-intrusive passing finite-slope VGM tail is `{winner['candidate_label']}` "
            f"with s_c={float(winner['s_c']):.6g}, eta={winner['eta']}, and "
            f"objective={float(winner['objective']):.6g}."
        )
    lines = [
        "# VGM Endpoint Tail Regularization Report",
        "",
        "## Executive Conclusion",
        "",
        conclusion,
        "",
        f"The L2-best rational control is b_L2 = {b_l2:.10f} "
        f"(squared L2 objective {b_l2_objective:.6e}); the target reference was "
        f"{B_L2_REFERENCE:.10f}.",
        "",
        "## Baseline Reproduction",
        "",
    ]
    if baseline_rows:
        baseline_df = pd.DataFrame(baseline_rows)[
            [
                "candidate_label",
                "K_star",
                "Q_pi_star",
                "gas_term",
                "water_term",
                "objective",
                "rate_P",
                "rate_Pi",
                "rate_NN",
                "rate_NW",
                "rate_NN_inlet",
                "gate_pass",
                "notes_failure_reason",
            ]
        ]
        lines.append(_dataframe_to_markdown(baseline_df))
    else:
        lines.append("_No baseline flow solves completed in this run._")
    lines.extend(
        [
            "",
            "## Tail Construction",
            "",
            "For `one-piece-c2`, the code uses theta = 1-s, theta_c = 1-s_c, "
            "x = theta/theta_c and a quintic p(x) satisfying p(0)=0, "
            "p'(0)=g0 theta_c, p''(0)=0, and matching raw VGM value, theta-derivative, "
            "and theta-second-derivative at x=1.",
            "",
            "For `linear-core-c2`, the code uses an exact endpoint core "
            "lambda_G = g0 theta for theta <= eta theta_c, then a C2 quintic "
            "transition to raw VGM at theta_c. This changes only the high-saturation "
            "endpoint interval s in (s_c, 1].",
            "",
            "## Screening Results",
            "",
            f"Generated {shape_count} finite-slope candidates. Flow solves were attempted for "
            f"{flow_count} shape-passing candidates in this run.",
            "",
            f"Finite-slope candidates passing the staged gate: {len(passing)}.",
            "",
            "Full tables are written to `scratch/exploratory-artifacts/vgm_tail_regularization/candidate_screening.csv` "
            "and `.md`.",
            "",
            "## Production Validation",
            "",
        ]
    )
    if production_rows:
        prod_df = pd.DataFrame(production_rows)
        lines.append(
            _dataframe_to_markdown(
                prod_df[
                    [
                        "candidate_label",
                        "d",
                        "refinement_min",
                        "refinement_max",
                        "rate_P",
                        "rate_Pi",
                        "rate_NN",
                        "rate_NW",
                        "rate_NN_inlet",
                        "sigma_min_solution_min",
                        "sigma_min_iterate_min",
                        "notes_failure_reason",
                    ]
                ]
            )
        )
    else:
        lines.append("_No production validation rows completed in this run._")
    recommendation = (
        "Retain the rational gas mobility in the manuscript until the finite-slope VGM "
        "tail has completed the staged and production gates."
        if winner is None
        else (
            "The finite-slope VGM tail is a viable manuscript replacement if the "
            "production rows above remain stable and its outlet objective is judged "
            "competitive with rational b=0.25 and b=b_L2."
        )
    )
    endpoint_comment = (
        "_No passing tail is available yet to classify endpoint intrusiveness._"
        if winner is None
        else (
            f"The selected tail starts at s_c={float(winner['s_c']):.6g}; the exact linear "
            f"endpoint core width is eta(1-s_c)={float(winner['eta']) * (1.0 - float(winner['s_c'])) if winner['eta'] != '' else 1.0 - float(winner['s_c']):.6e}. "
            "This is an endpoint correction if that interval remains narrow relative to "
            "the saturation range observed in the flow solves."
        )
    )
    lines.extend(
        [
            "",
            "## Manuscript Recommendation",
            "",
            recommendation,
            "",
            endpoint_comment,
            "",
            "## Suggested Manuscript Text",
            "",
            "Main text: We retain the van Genuchten-Mualem gas mobility away from the fully "
            "saturated inlet and use a C2 finite-slope endpoint regularization only in a "
            "narrow high-saturation interval, so that lambda_G(s) behaves linearly in "
            "1-s at the endpoint while preserving the VGM branch elsewhere.",
            "",
            "Supplementary Section S2: The endpoint-tail study screened a prespecified grid "
            "of C2 VGM gas regularizations. Each candidate was shape-certified on a dense "
            "saturation grid, passed through the Kirchhoff inverse-spline certification, "
            "then refit only in K* and Q_pi* before applying the same staged convergence "
            "gate used for the rational gas-mobility profile.",
            "",
            "Table caption: Screening results for endpoint-regularized VGM gas mobilities. "
            "Rows report shape certification, outlet-flow refits, saturation and outlet-sign "
            "diagnostics, Newton singular-value diagnostics, and adjacent-level staged "
            "convergence rates.",
            "",
            "## Run Configuration",
            "",
            "```json",
            json.dumps(vars(args), indent=2, sort_keys=True),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_study(args: argparse.Namespace) -> None:
    _configure_artifacts(args)
    _ensure_dir(ARTIFACT_DIR)
    b_l2, b_l2_objective = compute_b_l2()
    print(f"[vgm-tail] b_L2={b_l2:.12f} objective={b_l2_objective:.6e}", flush=True)

    previous_screening_path = DEFAULT_ARTIFACT_DIR / "candidate_screening.csv"
    previous_shape_count = 0
    previous_shape_pass_count = 0
    if previous_screening_path.exists():
        previous_df = pd.read_csv(previous_screening_path)
        finite_previous = previous_df[
            previous_df["tail_family"].isin(["one-piece-c2", "linear-core-c2"])
        ]
        previous_shape_count = int(len(finite_previous))
        previous_shape_pass_count = int(finite_previous["shape_pass"].fillna(False).astype(bool).sum())

    p_fin, averaged, denominator_report = refit._load_experiment_averages()
    (ARTIFACT_DIR / "relative_denominator_report.json").write_text(
        json.dumps(denominator_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    old_tail_spec = VGMGasTailSpec("quadratic-power", s_c=VGM_TAIL_SC_G, q=VGM_TAIL_Q, label="old-vgm-quadratic-tail")
    specs = candidate_specs(b_l2)
    screen_rows: list[dict[str, Any]] = []
    spec_by_label = {str(spec.label): spec for spec in specs}

    baselines = [
        ("rational-b=0.25", "rational", 0.25, None, "rational"),
        ("rational-b=L2", "rational", b_l2, None, "rational"),
        ("old-vgm-quadratic-tail", "vgm-tail", CONVERGENCE_DEFAULT_LAMBDA_G_B, old_tail_spec, "quadratic-power"),
    ]
    completed_fits: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    if not args.skip_baselines and not args.shape_only:
        for label, model, lambda_g_b, spec, family in baselines:
            row = _empty_screen_row(label=label, family=family, b_l2=b_l2, spec=spec, lambda_g_b=lambda_g_b if model == "rational" else None)
            row["gas_mobility_name"] = model
            row["b"] = float(lambda_g_b) if model == "rational" else ""
            if spec is not None:
                cert = certify_vgm_gas_tail_shape(spec, require_c2=False)
                row.update(
                    {
                        "shape_pass": bool(cert.min_lambda >= -1.0e-12 and cert.min_minus_dlambda_ds >= -1.0e-12),
                        "min_lambda": cert.min_lambda,
                        "min_minus_dlambda_ds": cert.min_minus_dlambda_ds,
                        "max_abs_d2lambda_ds2_tail": cert.max_abs_d2lambda_ds2_tail,
                        "L2_distance_to_raw_VGM": l2_distance_to_raw_vgm(spec),
                        "L2_distance_to_rational_b_L2": l2_distance_to_rational(spec, rational_b=b_l2),
                    }
                )
            try:
                best, residuals = _fit_model(
                    model=model,
                    lambda_g_b=lambda_g_b,
                    gas_tail_spec=None if model != "vgm-endpoint-tail" else spec,
                    p_fin=p_fin,
                    averaged=averaged,
                    args=args,
                )
                completed_fits[label] = (best, residuals)
                _apply_fit_to_row(row, best, residuals)
                csv_path, _sigma_rows, conv = _run_convergence(
                    label=label,
                    model=model,
                    lambda_g_b=lambda_g_b,
                    gas_tail_spec=None,
                    k_yy_scale=float(best["final_k_yy_scale"]),
                    args=args,
                )
                _apply_gate_to_row(row, conv, csv_path)
            except Exception as exc:
                row["flow_solve_pass"] = False
                row["newton_converged"] = False
                row["notes_failure_reason"] = str(exc)
            screen_rows.append(row)

    shape_rows: list[dict[str, Any]] = []
    for spec in specs:
        row, _certificate = _shape_row(spec, b_l2=b_l2)
        shape_rows.append(row)
    shape_passing = [row for row in shape_rows if bool(row["shape_pass"])]
    shape_passing.sort(key=_selection_key)
    flow_candidates = _prioritized_flow_candidates(
        shape_passing,
        mode=str(args.candidate_priority_mode),
    )
    if args.max_flow_candidates is not None:
        flow_candidates = flow_candidates[: int(args.max_flow_candidates)]

    solved_labels: set[str] = set()
    if not args.shape_only:
        for index, row in enumerate(flow_candidates, start=1):
            label = str(row["candidate_label"])
            spec = spec_by_label[label]
            row["gas_mobility_name"] = "vgm-endpoint-tail"
            row["b"] = ""
            print(f"[vgm-tail] flow candidate {index}/{len(flow_candidates)}: {label}", flush=True)
            try:
                best, residuals = _fit_model(
                    model="vgm-endpoint-tail",
                    lambda_g_b=CONVERGENCE_DEFAULT_LAMBDA_G_B,
                    gas_tail_spec=spec,
                    p_fin=p_fin,
                    averaged=averaged,
                    args=args,
                )
                completed_fits[label] = (best, residuals)
                _apply_fit_to_row(row, best, residuals)
                csv_path, _sigma_rows, conv = _run_convergence(
                    label=label,
                    model="vgm-endpoint-tail",
                    lambda_g_b=CONVERGENCE_DEFAULT_LAMBDA_G_B,
                    gas_tail_spec=spec,
                    k_yy_scale=float(best["final_k_yy_scale"]),
                    args=args,
                )
                _apply_gate_to_row(row, conv, csv_path)
                solved_labels.add(label)
            except Exception as exc:
                row["flow_solve_pass"] = False
                row["newton_converged"] = False
                row["notes_failure_reason"] = str(exc)

    screen_rows.extend(shape_rows)
    passing = [
        row for row in screen_rows
        if str(row.get("tail_family")) in ("one-piece-c2", "linear-core-c2") and bool(row.get("gate_pass"))
    ]
    passing.sort(key=_selection_key)
    winner = passing[0] if passing else None
    best_spec = spec_by_label[str(winner["candidate_label"])] if winner is not None else (
        spec_by_label[str(shape_passing[0]["candidate_label"])] if shape_passing else None
    )

    production_rows: list[dict[str, Any]] = []
    if winner is not None and not args.skip_production and not args.shape_only:
        for row in passing[:3]:
            production_rows.extend(
                _production_rows_for_candidate(row=row, spec_by_label=spec_by_label, args=args)
            )

    _write_csv(ARTIFACT_DIR / "candidate_screening.csv", screen_rows, SCREEN_FIELDS)
    _write_markdown_table(ARTIFACT_DIR / "candidate_screening.md", screen_rows, SCREEN_FIELDS)
    _write_csv(ARTIFACT_DIR / "production_validation.csv", production_rows, PRODUCTION_FIELDS)
    _write_markdown_table(ARTIFACT_DIR / "production_validation.md", production_rows, PRODUCTION_FIELDS)

    baseline_raw_rows = [
        row for row in screen_rows
        if str(row.get("candidate_label")) in {"rational-b=0.25", "rational-b=L2", "old-vgm-quadratic-tail"}
    ]
    attempted_raw_rows = list(flow_candidates) if not args.shape_only else []
    baseline_b_by_label = {
        "rational-b=0.25": 0.25,
        "rational-b=L2": b_l2,
        "old-vgm-quadratic-tail": None,
    }
    baseline_stage_rows = [
        _stage_row(
            row,
            gas_mobility_name=str(row.get("gas_mobility_name", "")),
            candidate_id=str(row.get("candidate_label", "")),
            b_value=baseline_b_by_label.get(str(row.get("candidate_label"))),
            row_type="baseline",
        )
        for row in baseline_raw_rows
    ]
    candidate_stage_rows = [
        _stage_row(
            row,
            gas_mobility_name="vgm-endpoint-tail",
            candidate_id=str(row.get("candidate_label", "")),
            b_value=None,
            row_type="candidate",
        )
        for row in attempted_raw_rows
    ]
    rates_rows = [
        {key: row.get(key, "") for key in STAGED_RATE_FIELDS}
        for row in baseline_stage_rows + candidate_stage_rows
    ]
    default_baseline = next(
        (row for row in baseline_stage_rows if row["candidate_id"] == "rational-b=0.25"),
        None,
    )
    winner_stage = (
        next((row for row in candidate_stage_rows if row["candidate_id"] == str(winner["candidate_label"])), None)
        if winner is not None
        else None
    )
    recommendation = _recommendation_label(
        winner=winner_stage,
        default_baseline=default_baseline,
    )

    _write_csv(ARTIFACT_DIR / "staged_gate_candidates.csv", candidate_stage_rows, STAGED_GATE_FIELDS)
    _write_csv(ARTIFACT_DIR / "staged_gate_baselines.csv", baseline_stage_rows, STAGED_GATE_FIELDS)
    _write_csv(ARTIFACT_DIR / "staged_gate_rates.csv", rates_rows, STAGED_RATE_FIELDS)
    _write_failure_report(
        path=ARTIFACT_DIR / "staged_gate_failures.md",
        baseline_rows=baseline_stage_rows,
        candidate_rows=candidate_stage_rows,
    )

    top_candidate_labels = [
        str(row["candidate_id"]) for row in sorted(
            [row for row in candidate_stage_rows if _row_bool(row.get("staged_gate_pass", False))],
            key=lambda row: (
                -_as_float_or_nan(row.get("s_c", "")),
                _as_float_or_nan(row.get("L2_distance_to_raw_VGM", "")),
            ),
        )[:3]
    ]
    if not top_candidate_labels:
        top_candidate_labels = [
            str(row["candidate_id"]) for row in sorted(
                [row for row in candidate_stage_rows if _row_bool(row.get("flow_solve_pass", False))],
                key=lambda row: _as_float_or_nan(row.get("weighted_objective", "")),
            )[:3]
        ]
    top_specs = [spec_by_label[label] for label in top_candidate_labels if label in spec_by_label]

    _plot_mobilities(
        b_l2=b_l2,
        best_spec=best_spec,
        old_tail_spec=old_tail_spec,
        extra_specs=top_specs,
    )
    if winner_stage is not None:
        _plot_winner_convergence(winner_stage)
    outlet_fits = {
        key: completed_fits[key]
        for key in ("rational-b=0.25", "rational-b=L2")
        if key in completed_fits
    }
    if winner is not None and str(winner["candidate_label"]) in solved_labels:
        winner_label = str(winner["candidate_label"])
        if winner_label in completed_fits:
            outlet_fits["best finite-slope VGM tail"] = completed_fits[winner_label]
    _plot_outlet_comparison(p_fin=p_fin, averaged=averaged, fits=outlet_fits)
    _plot_objective_vs_sc(candidate_stage_rows)
    _plot_rate_summary(baseline_stage_rows + candidate_stage_rows)

    _write_stage_summary(
        path=REPORT_PATH,
        b_l2=b_l2,
        b_l2_objective=b_l2_objective,
        baseline_rows=baseline_stage_rows,
        attempted_candidate_rows=candidate_stage_rows,
        winner=winner_stage,
        recommendation=recommendation,
        previous_shape_count=previous_shape_count or len(specs),
        previous_shape_pass_count=previous_shape_pass_count or len(shape_passing),
        args=args,
    )
    print(f"[vgm-tail] wrote {ARTIFACT_DIR / 'staged_gate_candidates.csv'}", flush=True)
    print(f"[vgm-tail] wrote {REPORT_PATH}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=8)
    parser.add_argument("--varphi", type=float, default=0.10)
    parser.add_argument("--screen-d", type=int, default=1)
    parser.add_argument("--refinement-min", type=int, default=3)
    parser.add_argument("--refinement-max", type=int, default=5)
    parser.add_argument("--sigma-min-refinement-max", type=int, default=5)
    parser.add_argument("--no-sigma-min-diagnostics", action="store_true")
    parser.add_argument("--fit-k", type=int, default=3)
    parser.add_argument("--fit-refinements", type=int, default=4)
    parser.add_argument("--fit-xatol", type=float, default=1.0e-4)
    parser.add_argument("--pi-xatol", type=float, default=1.0e-8)
    parser.add_argument("--fit-maxiter", type=int, default=None)
    parser.add_argument("--k-bounds", type=float, nargs=2, default=(0.4, 0.9))
    parser.add_argument("--pi-bounds", type=float, nargs=2, default=(0.7, 1.5))
    parser.add_argument("--start-k", type=float, default=0.7629716515)
    parser.add_argument("--start-pi", type=float, default=0.7659014718)
    parser.add_argument("--shape-only", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-production", action="store_true")
    parser.add_argument("--max-flow-candidates", type=int, default=None)
    parser.add_argument(
        "--candidate-priority-mode",
        choices=("all", "selection", "staged"),
        default="all",
        help="Candidate ordering/subset: all shape-passing rows, least-intrusive selection order, or staged priority tiers.",
    )
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--timestamped-staged-gate", action="store_true")
    parser.add_argument("--production-rmax-d1", type=int, default=6)
    parser.add_argument("--production-rmax-d2", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_study(args)


if __name__ == "__main__":
    main()
