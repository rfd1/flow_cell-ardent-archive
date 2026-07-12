"""Run the active 1D flow-cell convergence study used by the SI."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys
import warnings

import numpy as np
import pandas as pd
from dolfinx.fem import Function
from petsc4py import PETSc


PETSc.Sys.pushErrorHandler("python")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.error import error_H1_refined, error_L2_refined
from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d.kirchhoff_transform import (
    MANUSCRIPT_GAS_MOBILITY,
    MANUSCRIPT_RAW_VGM_B,
    MANUSCRIPT_RAW_VGM_CAP_S_C,
)
from flowcell_1d.legacy_1d_artifacts import (
    CONVERGENCE_CGW_GRADIENT_MODELS,
    CONVERGENCE_CAPILLARY_MODELS,
    CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    CONVERGENCE_DEFAULT_ERROR_MODE,
    CONVERGENCE_DEFAULT_FORMULATION,
    CONVERGENCE_DEFAULT_GAS_M,
    CONVERGENCE_DEFAULT_GAS_POWER,
    CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    CONVERGENCE_DEFAULT_LAMBDA_G_B,
    CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    CONVERGENCE_DEFAULT_LIQUID_POWER,
    CONVERGENCE_ERROR_MODES,
    CONVERGENCE_FORMULATIONS,
    CONVERGENCE_GAS_MOBILITIES,
    CONVERGENCE_KIRCHHOFF_INVERSE_SURROGATES,
    CONVERGENCE_LIQUID_MOBILITIES,
    convergence_csv_name,
    normalize_gas_mobility,
)
from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.vgm_gas_tail import VGMGasTailSpec
from flowcell_1d.vgm_gas_regularization import DEFAULT_ALPHA, DEFAULT_CHI


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
NUMERIC_FACTORIZATION_RETRY_JACOBIAN_SHIFT = 1.0e-12
SIGMA_MIN_DEFAULT_LABEL = "main"
SIGMA_MIN_REPRO_RTOL = 1.0e-8
SIGMA_MIN_REPRO_ATOL = 1.0e-10
SIGMA_MIN_HARD_FAIL_THRESHOLD = 10.0 * np.finfo(np.float64).eps
SIGMA_MIN_SOFT_WARN_THRESHOLD = 1.0e-13
MUMPS_WORKSPACE_ERROR_RE = re.compile(r"\bINFOG?\(1\)\s*=\s*-9\b")
MUMPS_NUMERIC_SINGULAR_ERROR_RE = re.compile(r"\bINFOG?\(1\)\s*=\s*-10\b")


def _is_mumps_workspace_failure(exc: PETSc.Error) -> bool:
    message = str(exc)
    return (
        "MUMPS" in message
        and (
            MUMPS_WORKSPACE_ERROR_RE.search(message) is not None
            or "workarray S is too small" in message
        )
    )


def _is_numeric_factorization_failure(exc: PETSc.Error) -> bool:
    message = str(exc)
    if _is_mumps_workspace_failure(exc):
        return False
    lower_message = message.lower()
    return (
        MUMPS_NUMERIC_SINGULAR_ERROR_RE.search(message) is not None
        or "numerically singular matrix" in lower_message
        or "zero pivot" in lower_message
    )


def _build_solver(
    *,
    refinement: int,
    N: int,
    k: int,
    varphi: float,
    jacobian_mass_shift: float = 0.0,
    sigma_min_diagnostics: bool = False,
    banach_certificate_diagnostics: bool = False,
    sigma_min_method: str = "auto",
    sigma_min_dense_max_dofs: int = 2048,
    sigma_min_dense_max_bytes: int = 256 * 1024**2,
    sigma_min_tol: float = 1.0e-10,
    sigma_min_max_it: int = 1000,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = MANUSCRIPT_GAS_MOBILITY,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = MANUSCRIPT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = MANUSCRIPT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    k_yy_scale: float = 1.0,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    enforce_trace_bounds: bool = False,
) -> FlowCell:
    params = Parameters()
    params.scale()
    if hasattr(params, "K_yy"):
        params.K_yy *= float(k_yy_scale)
    kwargs = dict(
        k=k,
        varphi=varphi,
        structured=False,
        sigma_min_diagnostics=sigma_min_diagnostics,
        banach_certificate_diagnostics=(
            banach_certificate_diagnostics and sigma_min_diagnostics
        ),
        sigma_min_method=sigma_min_method,
        sigma_min_dense_max_dofs=sigma_min_dense_max_dofs,
        sigma_min_dense_max_bytes=sigma_min_dense_max_bytes,
        sigma_min_tol=sigma_min_tol,
        sigma_min_max_it=sigma_min_max_it,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
        gas_mobility=gas_mobility,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        gas_power=gas_power,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        lambda_g_b=lambda_g_b,
        gas_alpha=gas_alpha,
        gas_chi=gas_chi,
        gas_m=gas_m,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
        cgw_gradient_model=cgw_gradient_model,
        enforce_trace_bounds=enforce_trace_bounds,
        **params.make_kwargs(),
    )
    if gas_tail_spec is not None:
        kwargs["gas_tail_spec"] = gas_tail_spec
    if jacobian_mass_shift > 0.0:
        kwargs["jacobian_mass_shift"] = jacobian_mass_shift
    solver = FlowCell(N=N, num_refinements=refinement, **kwargs)
    solver.assemble()
    return solver


def _solve_level(
    *,
    refinement: int,
    N: int,
    k: int,
    varphi: float,
    initial_guess: tuple | None = None,
    sigma_min_diagnostics: bool = False,
    banach_certificate_diagnostics: bool = False,
    sigma_min_method: str = "auto",
    sigma_min_dense_max_dofs: int = 2048,
    sigma_min_dense_max_bytes: int = 256 * 1024**2,
    sigma_min_tol: float = 1.0e-10,
    sigma_min_max_it: int = 1000,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = MANUSCRIPT_GAS_MOBILITY,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = MANUSCRIPT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = MANUSCRIPT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    k_yy_scale: float = 1.0,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    enforce_trace_bounds: bool = False,
) -> tuple[FlowCell, tuple]:
    gas_tail_label = "" if gas_tail_spec is None else str(gas_tail_spec.label)
    print(
        f"[convergence] solving k={k}, refinement={refinement}, "
        f"N={N}, varphi={varphi:0.2f}, "
        f"formulation={formulation}, psi={kirchhoff_inverse_surrogate}, "
        f"gas_mobility={gas_mobility}, "
        f"liquid_mobility={liquid_mobility}, "
        f"liquid_power={float(liquid_power):g}, gas_power={float(gas_power):g}, "
        f"raw_vgm_b={float(raw_vgm_b):g}, "
        f"raw_vgm_cap_s_c={float(raw_vgm_cap_s_c):g}, "
        f"lambda_g_b={lambda_g_b:g}, "
        f"gas_alpha={float(gas_alpha):g}, gas_chi={float(gas_chi):g}, "
        f"gas_m={float(gas_m):g}, capillary_model={capillary_model}, "
        f"capillary_bc_beta={float(capillary_bc_beta):g}, "
        f"gas_tail_label={gas_tail_label}, K_scale={float(k_yy_scale):g}, "
        f"cgw_gradient_model={cgw_gradient_model}, "
        f"enforce_trace_bounds={'yes' if enforce_trace_bounds else 'no'}, "
        f"warm_start={'yes' if initial_guess is not None else 'no'}",
        flush=True,
    )
    solver = _build_solver(
        refinement=refinement,
        N=N,
        k=k,
        varphi=varphi,
        sigma_min_diagnostics=sigma_min_diagnostics,
        banach_certificate_diagnostics=banach_certificate_diagnostics,
        sigma_min_method=sigma_min_method,
        sigma_min_dense_max_dofs=sigma_min_dense_max_dofs,
        sigma_min_dense_max_bytes=sigma_min_dense_max_bytes,
        sigma_min_tol=sigma_min_tol,
        sigma_min_max_it=sigma_min_max_it,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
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
        k_yy_scale=k_yy_scale,
        cgw_gradient_model=cgw_gradient_model,
        enforce_trace_bounds=enforce_trace_bounds,
    )
    try:
        solution = solver.solve_iteratively(initial_guess=initial_guess)
    except PETSc.Error as exc:
        if not _is_numeric_factorization_failure(exc):
            raise
        print(
            "[convergence] numeric factorization failed; retrying with "
            f"jacobian_mass_shift={NUMERIC_FACTORIZATION_RETRY_JACOBIAN_SHIFT:.1e}",
            flush=True,
        )
        solver = _build_solver(
            refinement=refinement,
            N=N,
            k=k,
            varphi=varphi,
            jacobian_mass_shift=NUMERIC_FACTORIZATION_RETRY_JACOBIAN_SHIFT,
            sigma_min_diagnostics=sigma_min_diagnostics,
            banach_certificate_diagnostics=banach_certificate_diagnostics,
            sigma_min_method=sigma_min_method,
            sigma_min_dense_max_dofs=sigma_min_dense_max_dofs,
            sigma_min_dense_max_bytes=sigma_min_dense_max_bytes,
            sigma_min_tol=sigma_min_tol,
            sigma_min_max_it=sigma_min_max_it,
            formulation=formulation,
            kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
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
            k_yy_scale=k_yy_scale,
            cgw_gradient_model=cgw_gradient_model,
            enforce_trace_bounds=enforce_trace_bounds,
        )
        solution = solver.solve_iteratively(initial_guess=initial_guess)
    return solver, solution


def sigma_trace_csv_name(*, varphi: float, k: int, N: int, refinement: int, label: str) -> str:
    return (
        f"sigma-min-trace-flowcell-phi={varphi:0.2f}-k={k}"
        f"-N={N}-ref={refinement}-label={label}.csv"
    )


def sigma_summary_csv_name(*, varphi: float, N: int, label: str) -> str:
    return f"sigma-min-summary-flowcell-phi={varphi:0.2f}-N={N}-label={label}.csv"


def sigma_reproducibility_csv_name(*, varphi: float, N: int, left_label: str, right_label: str) -> str:
    return (
        f"sigma-min-reproducibility-flowcell-phi={varphi:0.2f}-N={N}"
        f"-labels={left_label}-vs-{right_label}.csv"
    )


def _sigma_entries(solver: FlowCell) -> list[dict[str, object]]:
    return [dict(entry) for entry in getattr(solver, "linearized_sigma_min_results", [])]


def _finite_sigma_entries(solver: FlowCell) -> list[dict[str, object]]:
    entries = []
    for entry in _sigma_entries(solver):
        value = entry.get("linearized_sigma_min", float("nan"))
        try:
            sigma_value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(sigma_value):
            entries.append(entry)
    return entries


def _active_trace_values(solver: FlowCell, Theta) -> np.ndarray:
    if hasattr(solver, "_active_trace_values"):
        return np.asarray(solver._active_trace_values(Theta), dtype=float)
    theta_values = Theta.x.array if hasattr(Theta, "x") else Theta
    dofs = getattr(solver, "dofs_V_Theta", None)
    if dofs is None:
        return np.asarray(theta_values, dtype=float)
    return np.asarray(theta_values, dtype=float)[np.asarray(dofs, dtype=np.int64)]


def _active_trace_saturation_values(solver: FlowCell, Theta) -> np.ndarray:
    if hasattr(solver, "_active_trace_saturation_values"):
        return np.asarray(solver._active_trace_saturation_values(Theta), dtype=float)
    return np.asarray(
        solver._recover_trace_saturation_numeric(_active_trace_values(solver, Theta)),
        dtype=float,
    )


def _recovery_clip_margins(
    solver: FlowCell,
    P,
    Pi,
    Theta,
    saturation: np.ndarray,
    trace_saturation: np.ndarray,
) -> dict[str, float]:
    trace_values = _active_trace_values(solver, Theta)
    if getattr(solver, "formulation", None) == "pressure-saturation":
        bulk_low = float(np.min(Pi.x.array))
        bulk_high = float(np.min(1.0 - Pi.x.array))
        trace_low = float(np.min(trace_values))
        trace_high = float(np.min(1.0 - trace_values))
    elif hasattr(solver, "kirchhoff") and hasattr(solver, "P_atm"):
        transform_gap = Pi.x.array - P.x.array
        trace_transform_gap = trace_values - solver.P_atm.value
        phi_low = min(float(solver.kirchhoff.phi_floor), float(solver.kirchhoff.phi_top))
        phi_high = max(float(solver.kirchhoff.phi_floor), float(solver.kirchhoff.phi_top))
        bulk_low = float(np.min(transform_gap - phi_low))
        bulk_high = float(np.min(phi_high - transform_gap))
        trace_low = float(np.min(trace_transform_gap - phi_low))
        trace_high = float(np.min(phi_high - trace_transform_gap))
    else:
        bulk_low = float(np.min(saturation))
        bulk_high = float(np.min(1.0 - saturation))
        trace_low = float(np.min(trace_saturation))
        trace_high = float(np.min(1.0 - trace_saturation))
    return {
        "bulk_recovery_clip_low_margin": bulk_low,
        "bulk_recovery_clip_high_margin": bulk_high,
        "trace_recovery_clip_low_margin": trace_low,
        "trace_recovery_clip_high_margin": trace_high,
        "recovery_clip_low_margin": float(min(bulk_low, trace_low)),
        "recovery_clip_high_margin": float(min(bulk_high, trace_high)),
    }


def _write_sigma_trace(
    solver: FlowCell,
    *,
    N: int,
    k: int,
    varphi: float,
    refinement: int,
    label: str,
) -> Path | None:
    entries = _sigma_entries(solver)
    if not entries:
        return None
    rows = []
    for entry in entries:
        row = dict(entry)
        row.update(
            {
                "d": k,
                "k": k,
                "r": refinement,
                "refinement": refinement,
                "N": N,
                "varphi": varphi,
                "run_label": label,
            }
        )
        rows.append(row)
    output = SIMULATION_DIR / sigma_trace_csv_name(
        varphi=varphi,
        k=k,
        N=N,
        refinement=refinement,
        label=label,
    )
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output


def _sigma_summary_row(
    solver: FlowCell,
    *,
    N: int,
    k: int,
    varphi: float,
    refinement: int,
    label: str,
) -> dict[str, float | int | str | bool]:
    entries = _finite_sigma_entries(solver)
    if not entries:
        raise RuntimeError(f"Missing sigma-min trace for d={k}, r={refinement}, label={label}")
    values = np.array([float(entry["linearized_sigma_min"]) for entry in entries], dtype=float)
    thresholds = np.array(
        [
            float(entry.get("linearized_sigma_min_epsilon_threshold", np.nan))
            for entry in entries
        ],
        dtype=float,
    )
    star = getattr(solver, "linearized_sigma_min_star_result", None)
    if star is None or not np.isfinite(star.value):
        raise RuntimeError(f"Missing finite sigma_min_star for d={k}, r={refinement}, label={label}")
    methods = sorted(
        {
            str(entry.get("linearized_sigma_min_method", ""))
            for entry in entries
            if str(entry.get("linearized_sigma_min_method", ""))
        }
    )
    min_index = int(np.argmin(values))
    min_threshold = float(thresholds[min_index]) if thresholds.size else float("nan")
    star_payload = star.as_dict(prefix="linearized_sigma_min_star")
    row: dict[str, float | int | str | bool] = {
        "d": k,
        "k": k,
        "r": refinement,
        "refinement": refinement,
        "N": N,
        "varphi": varphi,
        "run_label": label,
        "h-min": float(solver.h),
        "newton_iterations": int(len(solver.iteration_history)),
        "min_k_sigma_min": float(values[min_index]),
        "sigma_min_star": float(star.value),
        "sigma_min_method": "+".join(methods),
        "min_k_epsilon_threshold": min_threshold,
        "sigma_min_star_epsilon_threshold": float(star.epsilon_threshold),
        "min_k_above_threshold": bool(values[min_index] > min_threshold),
        "sigma_min_star_above_threshold": bool(star.value > star.epsilon_threshold),
        "trace_count": int(len(entries)),
    }
    row.update(star_payload)
    row.update(_banach_summary_fields(entries))
    return row


def _banach_summary_fields(
    entries: list[dict[str, object]],
) -> dict[str, float | int | bool]:
    """Summarize the frozen-Picard certificate fields if they were recorded.

    Reports the converged-iterate (starred) values of sigma_min(A0), the
    perturbation norm ||A1 - A0||_2, the additive Weyl lower bound, and the
    multiplicative coupling diagnostics, plus the worst values over the
    recorded Newton iterates.  Returns an empty dict when the certificate was
    not captured.
    """
    certified = [e for e in entries if "banach_lower_bound" in e]
    if not certified:
        return {}

    def _float(entry: dict[str, object], key: str) -> float:
        try:
            return float(entry.get(key, float("nan")))
        except (TypeError, ValueError):
            return float("nan")

    star = certified[-1]
    sigma_a0 = np.array([_float(e, "sigma_min_A0") for e in certified])
    coupling = np.array(
        [_float(e, "picard_coupling_spectral_radius") for e in certified]
    )
    bind_flags = [bool(e.get("bound_binds", False)) for e in certified]
    fields: dict[str, float | int | bool] = {
        "sigma_min_A0_star": _float(star, "sigma_min_A0"),
        "perturbation_norm_star": _float(star, "perturbation_norm"),
        "banach_lower_bound_star": _float(star, "banach_lower_bound"),
        "bound_binds_star": bool(star.get("bound_binds", False)),
        "picard_coupling_norm_star": _float(star, "picard_coupling_norm"),
        "picard_coupling_spectral_radius_star": _float(
            star, "picard_coupling_spectral_radius"
        ),
        "bound_binds_count": int(sum(bind_flags)),
        "banach_trace_count": int(len(certified)),
    }
    finite_a0 = sigma_a0[np.isfinite(sigma_a0)]
    if finite_a0.size:
        fields["min_k_sigma_min_A0"] = float(np.min(finite_a0))
    finite_coupling = coupling[np.isfinite(coupling)]
    if finite_coupling.size:
        fields["max_k_picard_coupling_spectral_radius"] = float(
            np.max(finite_coupling)
        )
        fields["min_k_picard_coupling_spectral_radius"] = float(
            np.min(finite_coupling)
        )
    return fields


def _validate_sigma_summary_rows(rows: list[dict[str, float | int | str | bool]]) -> None:
    if not rows:
        return
    failures = []
    warnings_seen = []
    for row in rows:
        min_k = float(row["min_k_sigma_min"])
        star = float(row["sigma_min_star"])
        # The full mixed saddle-point matrix exhibits the empirical h^p
        # coefficient-norm scaling documented in tasks/sigma-min-diagnostics.md.
        # A Frobenius-scaled dense-conditioning threshold therefore asks the
        # wrong question here; the validator only hard-fails numerical
        # singularity, with a separate near-floor warning for visibility.
        if (
            not np.isfinite(min_k)
            or min_k <= SIGMA_MIN_HARD_FAIL_THRESHOLD
        ):
            failures.append(
                f"d={row['d']} r={row['r']} min_k={min_k:.6e} "
                f"hard_threshold={SIGMA_MIN_HARD_FAIL_THRESHOLD:.6e}"
            )
        if (
            not np.isfinite(star)
            or star <= SIGMA_MIN_HARD_FAIL_THRESHOLD
        ):
            failures.append(
                f"d={row['d']} r={row['r']} star={star:.6e} "
                f"hard_threshold={SIGMA_MIN_HARD_FAIL_THRESHOLD:.6e}"
            )
        if np.isfinite(min_k) and min_k <= SIGMA_MIN_SOFT_WARN_THRESHOLD:
            warnings_seen.append(
                f"d={row['d']} r={row['r']} min_k={min_k:.6e}"
            )
        if np.isfinite(star) and star <= SIGMA_MIN_SOFT_WARN_THRESHOLD:
            warnings_seen.append(
                f"d={row['d']} r={row['r']} star={star:.6e}"
            )
    if failures:
        raise RuntimeError(
            "Sigma-min positivity gate failed; stop before manuscript edits: "
            + "; ".join(failures)
        )
    if warnings_seen:
        warnings.warn(
            "Sigma-min values are positive but below the soft warning "
            f"threshold {SIGMA_MIN_SOFT_WARN_THRESHOLD:.1e}: "
            + "; ".join(warnings_seen),
            RuntimeWarning,
            stacklevel=2,
        )


def write_sigma_summary(
    rows: list[dict[str, float | int | str | bool]],
    *,
    N: int,
    varphi: float,
    label: str,
) -> Path | None:
    if not rows:
        return None
    _validate_sigma_summary_rows(rows)
    output = SIMULATION_DIR / sigma_summary_csv_name(varphi=varphi, N=N, label=label)
    fieldnames = sorted({key for row in rows for key in row})
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output


def compare_sigma_summaries(
    *,
    N: int,
    varphi: float,
    left_label: str,
    right_label: str,
    rtol: float = SIGMA_MIN_REPRO_RTOL,
    atol: float = SIGMA_MIN_REPRO_ATOL,
) -> tuple[Path, list[dict[str, float | int | str | bool]]]:
    left_path = SIMULATION_DIR / sigma_summary_csv_name(varphi=varphi, N=N, label=left_label)
    right_path = SIMULATION_DIR / sigma_summary_csv_name(varphi=varphi, N=N, label=right_label)
    left = pd.read_csv(left_path)
    right = pd.read_csv(right_path)
    key = ["d", "r"]
    merged = left.merge(right, on=key, suffixes=("_left", "_right"), validate="one_to_one")
    rows = []
    for _, row in merged.sort_values(key).iterrows():
        min_left = float(row["min_k_sigma_min_left"])
        min_right = float(row["min_k_sigma_min_right"])
        star_left = float(row["sigma_min_star_left"])
        star_right = float(row["sigma_min_star_right"])
        min_close = bool(np.isclose(min_left, min_right, rtol=rtol, atol=atol))
        star_close = bool(np.isclose(star_left, star_right, rtol=rtol, atol=atol))
        rows.append(
            {
                "d": int(row["d"]),
                "r": int(row["r"]),
                "left_label": left_label,
                "right_label": right_label,
                "min_k_sigma_min_left": min_left,
                "min_k_sigma_min_right": min_right,
                "sigma_min_star_left": star_left,
                "sigma_min_star_right": star_right,
                "min_k_abs_diff": abs(min_left - min_right),
                "sigma_min_star_abs_diff": abs(star_left - star_right),
                "min_k_close": min_close,
                "sigma_min_star_close": star_close,
            }
        )
    missing = 28 - len(rows)
    if missing:
        raise RuntimeError(
            f"Expected 28 matched sigma rows for reproducibility, found {len(rows)}"
        )
    if not all(row["min_k_close"] and row["sigma_min_star_close"] for row in rows):
        raise RuntimeError("Sigma-min reproducibility gate failed")
    output = SIMULATION_DIR / sigma_reproducibility_csv_name(
        varphi=varphi,
        N=N,
        left_label=left_label,
        right_label=right_label,
    )
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output


def build_convergence_rows(
    *,
    N: int,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    sigma_min_diagnostics: bool = False,
    banach_certificate_diagnostics: bool = False,
    sigma_min_refinement_max: int | None = None,
    sigma_min_method: str = "auto",
    sigma_min_dense_max_dofs: int = 2048,
    sigma_min_dense_max_bytes: int = 256 * 1024**2,
    sigma_min_tol: float = 1.0e-10,
    sigma_min_max_it: int = 1000,
    sigma_run_label: str = SIGMA_MIN_DEFAULT_LABEL,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = MANUSCRIPT_GAS_MOBILITY,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = MANUSCRIPT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = MANUSCRIPT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    k_yy_scale: float = 1.0,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    enforce_trace_bounds: bool = False,
) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | int | str | bool]]]:
    if error_mode not in CONVERGENCE_ERROR_MODES:
        raise ValueError(
            f"Unsupported convergence error mode {error_mode!r}; "
            f"expected one of {CONVERGENCE_ERROR_MODES}."
        )
    gas_mobility = normalize_gas_mobility(gas_mobility)
    level_results: list[tuple[int, FlowCell, tuple]] = []
    sigma_summary_rows: list[dict[str, float | int | str | bool]] = []
    previous_solution: tuple | None = None
    if sigma_min_refinement_max is None:
        sigma_min_refinement_max = refinement_max - 1
    for refinement in range(refinement_min, refinement_max + 1):
        record_sigma = sigma_min_diagnostics and refinement <= sigma_min_refinement_max
        solver, solution = _solve_level(
            refinement=refinement,
            N=N,
            k=k,
            varphi=varphi,
            initial_guess=previous_solution,
            sigma_min_diagnostics=record_sigma,
            banach_certificate_diagnostics=(
                banach_certificate_diagnostics and record_sigma
            ),
            sigma_min_method=sigma_min_method,
            sigma_min_dense_max_dofs=sigma_min_dense_max_dofs,
            sigma_min_dense_max_bytes=sigma_min_dense_max_bytes,
            sigma_min_tol=sigma_min_tol,
            sigma_min_max_it=sigma_min_max_it,
            formulation=formulation,
            kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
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
            k_yy_scale=k_yy_scale,
            cgw_gradient_model=cgw_gradient_model,
            enforce_trace_bounds=enforce_trace_bounds,
        )
        if record_sigma:
            _write_sigma_trace(
                solver,
                N=N,
                k=k,
                varphi=varphi,
                refinement=refinement,
                label=sigma_run_label,
            )
            sigma_summary_rows.append(
                _sigma_summary_row(
                    solver,
                    N=N,
                    k=k,
                    varphi=varphi,
                    refinement=refinement,
                    label=sigma_run_label,
                )
            )
        level_results.append((refinement, solver, solution))
        previous_solution = solution

    rows: list[dict[str, float | int | str]] = []
    for index, (refinement, solver, solution) in enumerate(level_results[:-1]):
        if error_mode == "adjacent-level":
            comparison_refinement, comparison_solver, comparison_solution = level_results[index + 1]
        else:
            comparison_refinement, comparison_solver, comparison_solution = level_results[-1]
        P_ref, Vp_ref, Ug_ref, Pi_ref, Vpi_ref, Ul_ref, _ = comparison_solution
        zero_ref = Function(comparison_solver.V_Ug)
        zero_ref.x.array[:] = 0.0
        P, Vp, Ug, Pi, Vpi, Ul, Theta = solution

        observables = solver.outlet_observables(solution)
        comparison_observables = comparison_solver.outlet_observables(comparison_solution)
        if hasattr(solver, "solver_diagnostics"):
            diagnostics = solver.solver_diagnostics(solution)
        else:
            diagnostics = {
                "snes_reason": 1,
                "final_residual": np.nan,
                "iteration_count": len(getattr(solver, "iteration_history", [])),
                "adaptive_iteration_count": len(getattr(solver, "adaptive_iteration_history", [])),
            }
        saturation = solver._recover_saturation_numeric(P.x.array, Pi.x.array)
        trace_saturation_active = _active_trace_saturation_values(solver, Theta)
        trace_saturation_full_legacy = solver._recover_trace_saturation_numeric(Theta.x.array)
        clip_margins = _recovery_clip_margins(
            solver,
            P,
            Pi,
            Theta,
            saturation,
            trace_saturation_active,
        )

        rows.append(
            {
                "refinement": refinement,
                "comparison_refinement": comparison_refinement,
                "error_mode": error_mode,
                "gas_mobility": gas_mobility,
                "liquid_mobility": liquid_mobility,
                "liquid_power": float(liquid_power),
                "gas_power": float(gas_power),
                "raw_vgm_b": float(raw_vgm_b),
                "raw_vgm_cap_s_c": float(raw_vgm_cap_s_c),
                "kirchhoff_inverse_surrogate": kirchhoff_inverse_surrogate,
                "lambda_g_b": float(lambda_g_b),
                "gas_alpha": float(gas_alpha),
                "gas_chi": float(gas_chi),
                "gas_m": float(gas_m),
                "capillary_model": capillary_model,
                "capillary_bc_beta": float(capillary_bc_beta),
                "gas_tail_label": "" if gas_tail_spec is None else str(gas_tail_spec.label),
                "k_yy_scale": float(k_yy_scale),
                "h-min": float(solver.h),
                "P": float(error_L2_refined(P, P_ref)),
                "Vp": float(error_L2_refined(Vp, Vp_ref)),
                "Ug": float(error_L2_refined(Ug, Ug_ref)),
                "dUg": float(error_H1_refined(Ug, Ug_ref)),
                "Pi": float(error_L2_refined(Pi, Pi_ref)),
                "Vpi": float(error_L2_refined(Vpi, Vpi_ref)),
                "Ul": float(error_L2_refined(Ul, Ul_ref)),
                "dUl": float(error_H1_refined(Ul, Ul_ref)),
                "Nv": int(Ul.function_space.dofmap.index_map.size_global),
                "newton_converged": bool(int(diagnostics.get("snes_reason") or 0) > 0),
                "snes_reason": int(diagnostics.get("snes_reason") or 0),
                "final_residual": float(diagnostics.get("final_residual") or np.nan),
                "iteration_count": int(diagnostics.get("iteration_count") or 0),
                "adaptive_iteration_count": int(diagnostics.get("adaptive_iteration_count") or 0),
                "ug_out": float(observables.ug_out),
                "ul_out": float(observables.ul_out),
                "NN_out": float(observables.nn_out),
                "NW_out": float(observables.nw_out),
                "s_out": float(observables.s_out),
                "s_min": float(np.min(saturation)),
                "s_max": float(np.max(saturation)),
                "s_trace": float(np.mean(trace_saturation_active)),
                "s_trace_active_min": float(np.min(trace_saturation_active)),
                "s_trace_active_max": float(np.max(trace_saturation_active)),
                "s_trace_active_mean": float(np.mean(trace_saturation_active)),
                "s_trace_full_mean_legacy": float(np.mean(trace_saturation_full_legacy)),
                **clip_margins,
                "E_MBG": float(observables.eg_mixed),
                "E_MBL": float(observables.el_mixed),
                "E_Ugbot": float(observables.eg_mixed_bot),
                "E_NN_out": abs(float(observables.nn_out) - float(comparison_observables.nn_out)),
                "E_NW_out": abs(float(observables.nw_out) - float(comparison_observables.nw_out)),
                "Ul_norm": float(error_H1_refined(Ul, zero_ref)),
                "pressure_gap_min": float(diagnostics.get("pressure_gap_min", np.nan)),
                "trace_gas_mobility_min": float(
                    diagnostics.get("trace_gas_mobility_min", np.nan)
                ),
                "frozen_trace_ratio_max": float(
                    diagnostics.get("frozen_trace_ratio_max", np.nan)
                ),
                "gas_weight_min": float(diagnostics.get("gas_weight_min", np.nan)),
                "water_weight_min": float(diagnostics.get("water_weight_min", np.nan)),
                "gas_weight_min_dense": float(diagnostics.get("gas_weight_min_dense", np.nan)),
                "water_weight_min_dense": float(diagnostics.get("water_weight_min_dense", np.nan)),
                "humid_balance_defect": float(diagnostics.get("humid_balance_defect", np.nan)),
                "dry_nitrogen_balance_defect": float(
                    diagnostics.get("dry_nitrogen_balance_defect", np.nan)
                ),
                "dry_nitrogen_balance_defect_relative": float(
                    diagnostics.get("dry_nitrogen_balance_defect_relative", np.nan)
                ),
            }
        )

    return rows, sigma_summary_rows


def write_convergence_csv(
    *,
    N: int,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    sigma_min_diagnostics: bool = False,
    banach_certificate_diagnostics: bool = False,
    sigma_min_refinement_max: int | None = None,
    sigma_min_method: str = "auto",
    sigma_min_dense_max_dofs: int = 2048,
    sigma_min_dense_max_bytes: int = 256 * 1024**2,
    sigma_min_tol: float = 1.0e-10,
    sigma_min_max_it: int = 1000,
    sigma_run_label: str = SIGMA_MIN_DEFAULT_LABEL,
    formulation: str = CONVERGENCE_DEFAULT_FORMULATION,
    kirchhoff_inverse_surrogate: str = CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
    gas_mobility: str = MANUSCRIPT_GAS_MOBILITY,
    liquid_mobility: str = CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
    liquid_power: float = CONVERGENCE_DEFAULT_LIQUID_POWER,
    gas_power: float = CONVERGENCE_DEFAULT_GAS_POWER,
    raw_vgm_b: float = MANUSCRIPT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = MANUSCRIPT_RAW_VGM_CAP_S_C,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    gas_tail_spec: VGMGasTailSpec | None = None,
    gas_alpha: float = DEFAULT_ALPHA,
    gas_chi: float = DEFAULT_CHI,
    gas_m: float = CONVERGENCE_DEFAULT_GAS_M,
    capillary_model: str = CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
    capillary_bc_beta: float = CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
    k_yy_scale: float = 1.0,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    enforce_trace_bounds: bool = False,
) -> tuple[Path, list[dict[str, float | int | str | bool]]]:
    rows, sigma_summary_rows = build_convergence_rows(
        N=N,
        k=k,
        varphi=varphi,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
        sigma_min_diagnostics=sigma_min_diagnostics,
        banach_certificate_diagnostics=banach_certificate_diagnostics,
        sigma_min_refinement_max=sigma_min_refinement_max,
        sigma_min_method=sigma_min_method,
        sigma_min_dense_max_dofs=sigma_min_dense_max_dofs,
        sigma_min_dense_max_bytes=sigma_min_dense_max_bytes,
        sigma_min_tol=sigma_min_tol,
        sigma_min_max_it=sigma_min_max_it,
        sigma_run_label=sigma_run_label,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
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
        k_yy_scale=k_yy_scale,
        cgw_gradient_model=cgw_gradient_model,
        enforce_trace_bounds=enforce_trace_bounds,
    )
    output_path = SIMULATION_DIR / convergence_csv_name(
        varphi=varphi,
        k=k,
        N=N,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
        formulation=formulation,
        kirchhoff_inverse_surrogate=kirchhoff_inverse_surrogate,
        gas_mobility=gas_mobility,
        liquid_mobility=liquid_mobility,
        liquid_power=liquid_power,
        gas_power=gas_power,
        raw_vgm_b=raw_vgm_b,
        raw_vgm_cap_s_c=raw_vgm_cap_s_c,
        lambda_g_b=lambda_g_b,
        gas_m=gas_m,
        capillary_model=capillary_model,
        capillary_bc_beta=capillary_bc_beta,
        cgw_gradient_model=cgw_gradient_model,
    )
    fieldnames = [
        "refinement",
        "comparison_refinement",
        "error_mode",
        "gas_mobility",
        "liquid_mobility",
        "liquid_power",
        "gas_power",
        "raw_vgm_b",
        "raw_vgm_cap_s_c",
        "kirchhoff_inverse_surrogate",
        "lambda_g_b",
        "gas_alpha",
        "gas_chi",
        "gas_m",
        "capillary_model",
        "capillary_bc_beta",
        "gas_tail_label",
        "k_yy_scale",
        "h-min",
        "P",
        "Vp",
        "Ug",
        "dUg",
        "Pi",
        "Vpi",
        "Ul",
        "dUl",
        "Nv",
        "newton_converged",
        "snes_reason",
        "final_residual",
        "iteration_count",
        "adaptive_iteration_count",
        "ug_out",
        "ul_out",
        "NN_out",
        "NW_out",
        "s_out",
        "s_min",
        "s_max",
        "s_trace",
        "s_trace_active_min",
        "s_trace_active_max",
        "s_trace_active_mean",
        "s_trace_full_mean_legacy",
        "bulk_recovery_clip_low_margin",
        "bulk_recovery_clip_high_margin",
        "trace_recovery_clip_low_margin",
        "trace_recovery_clip_high_margin",
        "recovery_clip_low_margin",
        "recovery_clip_high_margin",
        "E_MBG",
        "E_MBL",
        "E_Ugbot",
        "E_NN_out",
        "E_NW_out",
        "Ul_norm",
        "pressure_gap_min",
        "trace_gas_mobility_min",
        "frozen_trace_ratio_max",
        "gas_weight_min",
        "water_weight_min",
        "gas_weight_min_dense",
        "water_weight_min_dense",
        "humid_balance_defect",
        "dry_nitrogen_balance_defect",
        "dry_nitrogen_balance_defect_relative",
    ]
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output_path, sigma_summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=8, help="Base unstructured-mesh resolution.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated polynomial degrees.")
    parser.add_argument(
        "--refinement-min",
        type=int,
        default=3,
        help="Smallest refinement level retained in the CSV output.",
    )
    parser.add_argument(
        "--refinement-max",
        type=int,
        default=10,
        help="Finest refinement level solved; manuscript plots retain rows up to refinement_max - 1.",
    )
    parser.add_argument(
        "--error-mode",
        default=CONVERGENCE_DEFAULT_ERROR_MODE,
        choices=CONVERGENCE_ERROR_MODES,
        help="How each plotted refinement row is compared: adjacent-level for manuscript self-convergence, or fixed-reference for diagnostics.",
    )
    parser.add_argument(
        "--sigma-min-diagnostics",
        action="store_true",
        help="Record smallest-singular-value diagnostics for convergence-study Newton linearizations.",
    )
    parser.add_argument(
        "--banach-certificate",
        action="store_true",
        help=(
            "Also assemble the frozen Picard matrix A0 at every recorded "
            "Newton iterate and record sigma_min(A0), ||A1 - A0||_2, the "
            "Weyl lower bound, and the multiplicative coupling diagnostics. "
            "Requires --sigma-min-diagnostics."
        ),
    )
    parser.add_argument(
        "--sigma-min-refinement-max",
        type=int,
        default=None,
        help="Largest refinement level for sigma diagnostics; defaults to refinement_max - 1.",
    )
    parser.add_argument(
        "--sigma-min-method",
        default="auto",
        choices=(
            "auto",
            "dense_svd",
            "slepc_shift_invert_lanczos",
            "sparse_lu_normal_shift_invert_lanczos",
            "svds_lanczos_smallest",
        ),
        help="Smallest-singular-value method.",
    )
    parser.add_argument("--sigma-min-dense-max-dofs", type=int, default=2048)
    parser.add_argument("--sigma-min-dense-max-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--sigma-min-tol", type=float, default=1.0e-10)
    parser.add_argument("--sigma-min-max-it", type=int, default=1000)
    parser.add_argument("--sigma-run-label", default=SIGMA_MIN_DEFAULT_LABEL)
    parser.add_argument(
        "--compare-sigma-run-labels",
        default="",
        help="Optional comma-separated pair of existing sigma run labels to compare for reproducibility.",
    )
    parser.add_argument(
        "--formulation",
        default=CONVERGENCE_DEFAULT_FORMULATION,
        choices=CONVERGENCE_FORMULATIONS,
        help="Variational formulation: kirchhoff (P,Pi) or pressure-saturation (P,s).",
    )
    parser.add_argument(
        "--kirchhoff-inverse-surrogate",
        default=CONVERGENCE_DEFAULT_KIRCHHOFF_INVERSE_SURROGATE,
        choices=CONVERGENCE_KIRCHHOFF_INVERSE_SURROGATES,
        help=(
            "Kirchhoff inverse convention. The manuscript implementation "
            "uses the dense-table inverse with analytic tangent by default; "
            "c2-spline is retained for explicit comparisons."
        ),
    )
    parser.add_argument(
        "--gas-mobility",
        default=MANUSCRIPT_GAS_MOBILITY,
        choices=CONVERGENCE_GAS_MOBILITIES,
        help=(
            "Gas relative-mobility model: rational, corey (backward-compatible "
            "alias), power-law, raw-vgm, vgm, or VGM-derived variants."
        ),
    )
    parser.add_argument(
        "--liquid-mobility",
        default=CONVERGENCE_DEFAULT_LIQUID_MOBILITY,
        choices=CONVERGENCE_LIQUID_MOBILITIES,
        help="Liquid relative-mobility model: VGM/Mualem or power-law.",
    )
    parser.add_argument(
        "--liquid-power",
        type=float,
        default=CONVERGENCE_DEFAULT_LIQUID_POWER,
        help="Exponent n_L for --liquid-mobility=power-law.",
    )
    parser.add_argument(
        "--gas-power",
        type=float,
        default=CONVERGENCE_DEFAULT_GAS_POWER,
        help="Exponent n_G for --gas-mobility=power-law.",
    )
    parser.add_argument(
        "--raw-vgm-b",
        type=float,
        default=MANUSCRIPT_RAW_VGM_B,
        help="Raw VGM nonwetting connectivity exponent; used when --gas-mobility=raw-vgm.",
    )
    parser.add_argument(
        "--raw-vgm-cap-s-c",
        type=float,
        default=MANUSCRIPT_RAW_VGM_CAP_S_C,
        help="Dry-end C2 cap splice saturation; used when --gas-mobility=capped-raw-vgm.",
    )
    parser.add_argument(
        "--lambda-g-b",
        type=float,
        default=CONVERGENCE_DEFAULT_LAMBDA_G_B,
        help="Rational gas-mobility curvature parameter; used when --gas-mobility=rational.",
    )
    parser.add_argument(
        "--gas-alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Alpha parameter for --gas-mobility=vgm-alpha.",
    )
    parser.add_argument(
        "--gas-chi",
        type=float,
        default=DEFAULT_CHI,
        help="Chi parameter for --gas-mobility=vgm-chi.",
    )
    parser.add_argument(
        "--gas-m",
        type=float,
        default=CONVERGENCE_DEFAULT_GAS_M,
        help="Separate gas-shape VGM m parameter for VGM-derived gas mobility variants.",
    )
    parser.add_argument(
        "--capillary-model",
        default=CONVERGENCE_DEFAULT_CAPILLARY_MODEL,
        choices=CONVERGENCE_CAPILLARY_MODELS,
        help="Capillary pressure model used to build D=-lambda_L p_c'.",
    )
    parser.add_argument(
        "--capillary-bc-beta",
        type=float,
        default=CONVERGENCE_DEFAULT_CAPILLARY_BC_BETA,
        help="Curvature beta for --capillary-model=shifted-brooks-corey.",
    )
    parser.add_argument(
        "--cgw-gradient-model",
        default=CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
        choices=CONVERGENCE_CGW_GRADIENT_MODELS,
        help="Gas-water mole-fraction-gradient model: full or neglected.",
    )
    parser.add_argument(
        "--enforce-trace-bounds",
        action="store_true",
        help="Apply fraction-to-boundary admissibility checks to the active top trace DOFs.",
    )
    args = parser.parse_args()

    if args.compare_sigma_run_labels:
        labels = tuple(label.strip() for label in args.compare_sigma_run_labels.split(",") if label.strip())
        if len(labels) != 2:
            raise ValueError("--compare-sigma-run-labels expects exactly two comma-separated labels")
        output = compare_sigma_summaries(
            N=args.N,
            varphi=args.varphi,
            left_label=labels[0],
            right_label=labels[1],
        )
        print(f"[convergence] wrote {output}", flush=True)
        return

    ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())
    all_sigma_rows: list[dict[str, float | int | str | bool]] = []
    for k in ks:
        print(
            f"[convergence] starting polynomial degree k={k} "
            f"with error_mode={args.error_mode}",
            flush=True,
        )
        output_path, sigma_rows = write_convergence_csv(
            N=args.N,
            k=k,
            varphi=args.varphi,
            refinement_min=args.refinement_min,
            refinement_max=args.refinement_max,
            error_mode=args.error_mode,
            sigma_min_diagnostics=args.sigma_min_diagnostics,
            banach_certificate_diagnostics=args.banach_certificate,
            sigma_min_refinement_max=args.sigma_min_refinement_max,
            sigma_min_method=args.sigma_min_method,
            sigma_min_dense_max_dofs=args.sigma_min_dense_max_dofs,
            sigma_min_dense_max_bytes=args.sigma_min_dense_max_bytes,
            sigma_min_tol=args.sigma_min_tol,
            sigma_min_max_it=args.sigma_min_max_it,
            sigma_run_label=args.sigma_run_label,
            formulation=args.formulation,
            kirchhoff_inverse_surrogate=args.kirchhoff_inverse_surrogate,
            gas_mobility=args.gas_mobility,
            liquid_mobility=args.liquid_mobility,
            liquid_power=args.liquid_power,
            gas_power=args.gas_power,
            raw_vgm_b=args.raw_vgm_b,
            raw_vgm_cap_s_c=args.raw_vgm_cap_s_c,
            lambda_g_b=args.lambda_g_b,
            gas_alpha=args.gas_alpha,
            gas_chi=args.gas_chi,
            gas_m=args.gas_m,
            capillary_model=args.capillary_model,
            capillary_bc_beta=args.capillary_bc_beta,
            cgw_gradient_model=args.cgw_gradient_model,
            enforce_trace_bounds=args.enforce_trace_bounds,
        )
        all_sigma_rows.extend(sigma_rows)
        print(f"[convergence] wrote {output_path}", flush=True)
    if args.sigma_min_diagnostics:
        summary_path = write_sigma_summary(
            all_sigma_rows,
            N=args.N,
            varphi=args.varphi,
            label=args.sigma_run_label,
        )
        print(f"[convergence] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
