#!/usr/bin/env python3
"""Run memo manufactured-solution convergence studies and write CSV outputs.

The manufactured workflow exposes dense, sparse-direct, and reference-backend
iterative linear solves through explicit CLI flags. Sparse direct remains the
checked manuscript-facing direct path here; when the reference backend is asked
for a sparse manufactured solve, dense fallback stays opt-in and is controlled
by ``--no-dense-fallback`` so fallback behavior is visible in the artifacts.
The staged multiphenicsx manufactured helper remains direct-only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.memo_backend.manufactured import (
    ManufacturedConvergenceStudy,
    run_manufactured_convergence_study,
    run_nonlinear_manufactured_convergence_study,
)
from flowcell.memo_flow_cell import build_iterative_fieldsplit_petsc_options, iterative_fieldsplit_preset_names
from flowcell.paths import MESH_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir


_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")
DEFAULT_IMPLEMENTATION_BACKEND = "multiphenicsx"
DEFAULT_LINEAR_BACKEND = "dense"
DEFAULT_ITERATIVE_PRECONDITIONER_PRESET = "default"
DEFAULT_SOLVER_POLICY = "auto"
EXACT_NEWTON_NU_ONLY_POLICY = "exact-newton-nu-only"
DEFAULT_EXACT_NEWTON_NU_ONLY = 1.0e-3
# Gate 1 locks these manuscript-facing sidecar names; keep the manifest and
# smoke tests aligned with any future changes here.
DIAGNOSTICS_SUFFIX = "-diagnostics.csv"
ITERATION_HISTORY_SUFFIX = "-iteration-history.csv"
FIELD_ERRORS_SUFFIX = "-field-errors.csv"
RATES_SUFFIX = "-rates.csv"
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
MESH_DIR = ensure_dir(MESH_ARTIFACTS_DIR)


def _safe_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "."} else "_" for ch in value)


def _runtime_suffix(
    *,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None = None,
    iterative_w_pc_type: str | None = None,
    factor_solver_type: str | None = None,
) -> str:
    parts: list[str] = []
    if implementation_backend != DEFAULT_IMPLEMENTATION_BACKEND:
        parts.append(f"impl={_safe_token(implementation_backend)}")
    if linear_backend == "iterative":
        options = build_iterative_fieldsplit_petsc_options(
            preset=iterative_preconditioner_preset,
            q_pc_type=iterative_q_pc_type,
            w_pc_type=iterative_w_pc_type,
            factor_solver_type=factor_solver_type,
        )
        parts.append(f"pc0={_safe_token(str(options['fieldsplit_0_pc_type']))}")
        parts.append(f"pc1={_safe_token(str(options['fieldsplit_1_pc_type']))}")
    if factor_solver_type is not None:
        parts.append(f"factor={_safe_token(factor_solver_type)}")
    return "" if not parts else "-" + "-".join(parts)


def _runtime_metadata(
    *,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None = None,
    iterative_w_pc_type: str | None = None,
    factor_solver_type: str | None = None,
) -> dict[str, str | None]:
    q_pc_type = None
    w_pc_type = None
    if linear_backend == "iterative":
        options = build_iterative_fieldsplit_petsc_options(
            preset=iterative_preconditioner_preset,
            q_pc_type=iterative_q_pc_type,
            w_pc_type=iterative_w_pc_type,
            factor_solver_type=factor_solver_type,
        )
        q_pc_type = str(options["fieldsplit_0_pc_type"])
        w_pc_type = str(options["fieldsplit_1_pc_type"])
    return {
        "implementation_backend_requested": implementation_backend,
        "linear_backend_requested": linear_backend,
        "iterative_preconditioner_preset": iterative_preconditioner_preset if linear_backend == "iterative" else None,
        "iterative_fieldsplit_0_pc_type_requested": q_pc_type,
        "iterative_fieldsplit_1_pc_type_requested": w_pc_type,
        "pc_factor_mat_solver_type_requested": factor_solver_type,
    }


def _petsc_options(
    *,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
) -> dict[str, str]:
    if linear_backend == "iterative":
        return build_iterative_fieldsplit_petsc_options(
            preset=iterative_preconditioner_preset,
            q_pc_type=iterative_q_pc_type,
            w_pc_type=iterative_w_pc_type,
            factor_solver_type=factor_solver_type,
        )
    options: dict[str, str] = {}
    if factor_solver_type is not None:
        options["pc_factor_mat_solver_type"] = factor_solver_type
    return options


def _resolved_nu_fixed(*, policy: str, nu_fixed: float | None) -> float | None:
    if policy != EXACT_NEWTON_NU_ONLY_POLICY:
        return None
    return DEFAULT_EXACT_NEWTON_NU_ONLY if nu_fixed is None else float(nu_fixed)


def _solver_policy_kwargs(
    *,
    policy: str,
    nu_fixed: float | None,
) -> dict[str, str | float | None]:
    if policy == DEFAULT_SOLVER_POLICY:
        return {
            "parameter_update": "auto",
            "theta_fixed": None,
            "mu_fixed": None,
            "nu_fixed": None,
        }
    if policy == EXACT_NEWTON_NU_ONLY_POLICY:
        return {
            "parameter_update": "fixed",
            "theta_fixed": 1.0,
            "mu_fixed": 0.0,
            "nu_fixed": _resolved_nu_fixed(policy=policy, nu_fixed=nu_fixed),
        }
    raise ValueError(f"Unknown solver policy {policy!r}")


def _solver_policy_suffix(*, policy: str, nu_fixed: float | None) -> str:
    if policy == DEFAULT_SOLVER_POLICY:
        return "-policy=auto"
    if policy == EXACT_NEWTON_NU_ONLY_POLICY:
        resolved_nu = _resolved_nu_fixed(policy=policy, nu_fixed=nu_fixed)
        assert resolved_nu is not None
        return f"-policy={policy}-nu={resolved_nu:.0e}"
    raise ValueError(f"Unknown solver policy {policy!r}")


def _artifact_path(*, base: Path, suffix: str) -> Path:
    return base.with_name(f"{base.name}{suffix}")


def _output_base(
    *,
    kind: str,
    varphi: float,
    k: int,
    policy: str,
    nu_fixed: float | None,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> Path:
    fallback_tag = "allow-dense-fallback" if allow_dense_fallback else "no-dense-fallback"
    policy_suffix = _solver_policy_suffix(policy=policy, nu_fixed=nu_fixed)
    runtime_suffix = _runtime_suffix(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    return ensure_dir(SIMULATION_DIR) / (
        f"output-memo-manufactured-{kind}-phi={varphi:0.2f}"
        f"-k={k}{policy_suffix}-linear={linear_backend}-{fallback_tag}{runtime_suffix}"
    )


def _default_mesh_output_dir(*, kind: str, varphi: float, k: int, policy: str, nu_fixed: float | None) -> Path:
    policy_suffix = _solver_policy_suffix(policy=policy, nu_fixed=nu_fixed).lstrip("-")
    return ensure_dir(MESH_DIR / "memo-manufactured" / kind) / (
        f"phi={varphi:0.2f}-k={k}-{policy_suffix}"
    )


def _policy_metadata(
    *,
    policy: str,
) -> dict[str, str]:
    return {
        "policy_name": policy,
        "solver_policy_requested": policy,
    }


def _level_control_metadata(
    level,
    *,
    kind: str,
) -> dict[str, float | str | None]:
    final_iteration = level.solver.iteration_history[-1] if level.solver.iteration_history else {}
    requested = getattr(level.solver, "latest_requested_parameters", None)
    applied = getattr(level.solver, "latest_parameters", None)
    theta_requested = final_iteration.get("theta_requested")
    if theta_requested is None and requested is not None:
        theta_requested = float(requested.theta)
    mu_requested = final_iteration.get("mu_requested")
    if mu_requested is None:
        if requested is not None:
            mu_requested = float(requested.mu)
        elif applied is not None:
            mu_requested = float(applied.mu)
    nu_requested = final_iteration.get("nu_requested")
    if nu_requested is None:
        if requested is not None:
            nu_requested = float(requested.nu)
        elif applied is not None:
            nu_requested = float(applied.nu)
    theta_applied = final_iteration.get("theta")
    if theta_applied is None and applied is not None:
        theta_applied = float(applied.theta)
    mu_applied = final_iteration.get("mu")
    if mu_applied is None and applied is not None:
        mu_applied = float(applied.mu)
    nu_applied = final_iteration.get("nu")
    if nu_applied is None and applied is not None:
        nu_applied = float(applied.nu)
    return {
        "parameter_update_requested": str(level.solver.parameter_update),
        "parameter_update_applied": "fixed" if kind == "frozen" else str(level.solver.parameter_update),
        "theta_requested": theta_requested,
        "mu_requested": mu_requested,
        "nu_requested": nu_requested,
        "theta_applied": theta_applied,
        "mu_applied": mu_applied,
        "nu_applied": nu_applied,
    }


def _field_error_rows(
    *,
    study: ManufacturedConvergenceStudy,
    kind: str,
    N: int,
    k: int,
    d: int,
    varphi: float,
    policy: str,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
    rate_fit_count: int,
) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    runtime_metadata = _runtime_metadata(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    policy_metadata = _policy_metadata(policy=policy)
    for level in study.levels:
        row: dict[str, float | int | str | bool | None] = {
            **runtime_metadata,
            **policy_metadata,
            **_level_control_metadata(level, kind=kind),
            "benchmark": kind,
            "N": N,
            "k": k,
            "d": d,
            "varphi": varphi,
            "refinement": level.refinement,
            "h": level.h,
            "rate_fit_count": rate_fit_count,
            "allow_dense_fallback": allow_dense_fallback,
        }
        for field in _FIELDS:
            row[field] = level.errors[field]
        rows.append(row)
    return rows


def _diagnostic_rows(
    *,
    study: ManufacturedConvergenceStudy,
    kind: str,
    N: int,
    k: int,
    d: int,
    varphi: float,
    policy: str,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
    rate_fit_count: int,
) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    runtime_metadata = _runtime_metadata(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    policy_metadata = _policy_metadata(policy=policy)
    for level in study.levels:
        final_linearization = "frozen_linearized"
        if level.solver.iteration_history:
            final_linearization = str(level.solver.iteration_history[-1].get("linearization", final_linearization))
        rows.append(
            {
                **runtime_metadata,
                **policy_metadata,
                **_level_control_metadata(level, kind=kind),
                "benchmark": kind,
                "N": N,
                "k": k,
                "d": d,
                "varphi": varphi,
                "refinement": level.refinement,
                "h": level.h,
                "rate_fit_count": rate_fit_count,
                "allow_dense_fallback": allow_dense_fallback,
                "residual_norm": level.residual_norm,
                "num_iterations": len(level.solver.iteration_history),
                "final_linearization": final_linearization,
                "linear_backend_used": level.linear_solve_diagnostics.get("linear_backend_used"),
                "linear_factor_solver_used": level.linear_solve_diagnostics.get("linear_factor_solver_used"),
                "linear_ksp_reason_name": level.linear_solve_diagnostics.get("linear_ksp_reason_name"),
                "linear_ksp_iterations": level.linear_solve_diagnostics.get("linear_ksp_iterations"),
                "linear_iterative_strategy": level.linear_solve_diagnostics.get("linear_iterative_strategy"),
                "linear_fieldsplit_layout": level.linear_solve_diagnostics.get("linear_fieldsplit_layout"),
                "linear_preconditioner_diagonal_shift": level.linear_solve_diagnostics.get(
                    "linear_preconditioner_diagonal_shift"
                ),
                "linear_solve_retry_used": level.linear_solve_diagnostics.get("linear_solve_retry_used"),
                "wall_clock_seconds": level.linear_solve_diagnostics.get("wall_clock_seconds"),
                "resident_memory_mb": level.linear_solve_diagnostics.get("resident_memory_mb"),
                "resident_memory_delta_mb": level.linear_solve_diagnostics.get("resident_memory_delta_mb"),
                "memory_peak_proxy_mb": level.linear_solve_diagnostics.get("memory_peak_proxy_mb"),
                "manufactured_source_scale": level.linear_solve_diagnostics.get("manufactured_source_scale"),
                "manufactured_stage_count": level.linear_solve_diagnostics.get("manufactured_stage_count"),
            }
        )
    return rows


def _iteration_rows(
    *,
    study: ManufacturedConvergenceStudy,
    kind: str,
    N: int,
    k: int,
    d: int,
    varphi: float,
    policy: str,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    runtime_metadata = _runtime_metadata(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    policy_metadata = _policy_metadata(policy=policy)
    for level in study.levels:
        if level.solver.iteration_history:
            for entry in level.solver.iteration_history:
                rows.append(
                    {
                        **runtime_metadata,
                        **policy_metadata,
                        "benchmark": kind,
                        "N": N,
                        "k": k,
                        "d": d,
                        "varphi": varphi,
                        "refinement": level.refinement,
                        "h": level.h,
                        "allow_dense_fallback": allow_dense_fallback,
                        "iteration": entry.get("iteration"),
                        "linearization": entry.get("linearization"),
                        "parameter_update_requested": str(level.solver.parameter_update),
                        "parameter_update_applied": str(level.solver.parameter_update),
                        "theta_requested": entry.get("theta_requested"),
                        "mu_requested": entry.get("mu_requested", entry.get("mu")),
                        "nu_requested": entry.get("nu_requested", entry.get("nu")),
                        "theta_applied": entry.get("theta"),
                        "mu_applied": entry.get("mu"),
                        "nu_applied": entry.get("nu"),
                        "alpha": entry.get("alpha"),
                        "fnorm_before": entry.get("fnorm_before"),
                        "fnorm_after": entry.get("fnorm_after"),
                        "step_norm": entry.get("step_norm"),
                        "rejections": entry.get("rejections"),
                        "armijo_satisfied": entry.get("armijo_satisfied"),
                        "residual_converged": entry.get("residual_converged"),
                        "step_converged": entry.get("step_converged"),
                        "stop_reason": entry.get("stop_reason"),
                        "linear_backend_used": entry.get("linear_backend_used"),
                        "linear_factor_solver_used": entry.get("linear_factor_solver_used"),
                        "linear_ksp_reason_name": entry.get("linear_ksp_reason_name"),
                        "linear_ksp_iterations": entry.get("linear_ksp_iterations"),
                        "linear_iterative_strategy": entry.get("linear_iterative_strategy"),
                        "linear_fieldsplit_layout": entry.get("linear_fieldsplit_layout"),
                        "linear_preconditioner_diagonal_shift": entry.get("linear_preconditioner_diagonal_shift"),
                        "linear_solve_retry_used": entry.get("linear_solve_retry_used"),
                        "manufactured_source_scale": entry.get("manufactured_source_scale"),
                        "stage_kind": None,
                    }
                )
            continue
        control_metadata = _level_control_metadata(level, kind=kind)
        rows.append(
            {
                **runtime_metadata,
                **policy_metadata,
                "benchmark": kind,
                "N": N,
                "k": k,
                "d": d,
                "varphi": varphi,
                "refinement": level.refinement,
                "h": level.h,
                "allow_dense_fallback": allow_dense_fallback,
                "iteration": 0,
                "linearization": "frozen_linearized",
                "parameter_update_requested": control_metadata["parameter_update_requested"],
                "parameter_update_applied": control_metadata["parameter_update_applied"],
                "theta_requested": control_metadata["theta_requested"],
                "mu_requested": control_metadata["mu_requested"],
                "nu_requested": control_metadata["nu_requested"],
                "theta_applied": control_metadata["theta_applied"],
                "mu_applied": control_metadata["mu_applied"],
                "nu_applied": control_metadata["nu_applied"],
                "alpha": None,
                "fnorm_before": level.residual_norm,
                "fnorm_after": level.residual_norm,
                "step_norm": None,
                "rejections": 0,
                "armijo_satisfied": True,
                "residual_converged": True,
                "step_converged": True,
                "stop_reason": "linear_solve",
                "linear_backend_used": level.linear_solve_diagnostics.get("linear_backend_used"),
                "linear_factor_solver_used": level.linear_solve_diagnostics.get("linear_factor_solver_used"),
                "linear_ksp_reason_name": level.linear_solve_diagnostics.get("linear_ksp_reason_name"),
                "linear_ksp_iterations": level.linear_solve_diagnostics.get("linear_ksp_iterations"),
                "linear_iterative_strategy": level.linear_solve_diagnostics.get("linear_iterative_strategy"),
                "linear_fieldsplit_layout": level.linear_solve_diagnostics.get("linear_fieldsplit_layout"),
                "linear_preconditioner_diagonal_shift": level.linear_solve_diagnostics.get(
                    "linear_preconditioner_diagonal_shift"
                ),
                "linear_solve_retry_used": level.linear_solve_diagnostics.get("linear_solve_retry_used"),
                "manufactured_source_scale": None,
                "stage_kind": "frozen_linearized",
            }
        )
    return rows


def _rate_rows(
    *,
    study: ManufacturedConvergenceStudy,
    kind: str,
    N: int,
    k: int,
    d: int,
    varphi: float,
    policy: str,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
    rate_fit_count: int,
) -> list[dict[str, float | int | str | bool]]:
    rows: list[dict[str, float | int | str | bool]] = []
    runtime_metadata = _runtime_metadata(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    policy_metadata = _policy_metadata(policy=policy)
    for field in _FIELDS:
        rows.append(
            {
                **runtime_metadata,
                **policy_metadata,
                "benchmark": kind,
                "field": field,
                "N": N,
                "k": k,
                "d": d,
                "varphi": varphi,
                "num_levels": len(study.levels),
                "rate_fit_count": rate_fit_count,
                "allow_dense_fallback": allow_dense_fallback,
                "h_min": float(study.h.min()),
                "h_max": float(study.h.max()),
                "slope": study.slopes[field],
                "slope_error": study.slope_errors[field],
                "coarsest_error": float(study.errors[field][0]),
                "finest_error": float(study.errors[field][-1]),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, float | int | str | bool | None]]) -> Path:
    if not rows:
        raise ValueError(f"No rows available for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_sidecars(
    *,
    base: Path,
    diagnostics_rows: list[dict[str, float | int | str | bool | None]],
    iteration_rows: list[dict[str, float | int | str | bool | None]],
    field_error_rows: list[dict[str, float | int | str | bool | None]],
) -> tuple[Path, Path, Path]:
    diagnostics_csv = _write_csv(_artifact_path(base=base, suffix=DIAGNOSTICS_SUFFIX), diagnostics_rows)
    iteration_history_csv = _write_csv(_artifact_path(base=base, suffix=ITERATION_HISTORY_SUFFIX), iteration_rows)
    field_errors_csv = _write_csv(_artifact_path(base=base, suffix=FIELD_ERRORS_SUFFIX), field_error_rows)
    return diagnostics_csv, iteration_history_csv, field_errors_csv


def write_manufactured_convergence_csv(
    *,
    kind: str,
    N: int,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    rate_fit_count: int,
    implementation_backend: str = DEFAULT_IMPLEMENTATION_BACKEND,
    linear_backend: str = DEFAULT_LINEAR_BACKEND,
    iterative_preconditioner_preset: str = DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    policy: str = DEFAULT_SOLVER_POLICY,
    nu_fixed: float | None = None,
    allow_dense_fallback: bool = True,
    residual_tol: float = 1.0e-10,
    max_it: int = 40,
    mesh_output_dir: Path | None = None,
) -> tuple[Path, Path]:
    d = max(k - 1, 0)
    resolved_mesh_output_dir = mesh_output_dir
    if resolved_mesh_output_dir is None:
        resolved_mesh_output_dir = _default_mesh_output_dir(
            kind=kind,
            varphi=varphi,
            k=k,
            policy=policy,
            nu_fixed=nu_fixed,
        )
    policy_kwargs = _solver_policy_kwargs(policy=policy, nu_fixed=nu_fixed)

    kwargs = {
        "N": N,
        "d": d,
        "varphi": varphi,
        "refinements": range(refinement_min, refinement_max + 1),
        "rate_fit_count": rate_fit_count,
        "implementation_backend": implementation_backend,
        "linear_solver_backend": linear_backend,
        "petsc_options": _petsc_options(
            linear_backend=linear_backend,
            iterative_preconditioner_preset=iterative_preconditioner_preset,
            iterative_q_pc_type=iterative_q_pc_type,
            iterative_w_pc_type=iterative_w_pc_type,
            factor_solver_type=factor_solver_type,
        ),
        "allow_dense_fallback": allow_dense_fallback,
        "mesh_output_dir": resolved_mesh_output_dir,
        **policy_kwargs,
    }
    if kind == "frozen":
        study = run_manufactured_convergence_study(**kwargs)
    elif kind == "nonlinear":
        study = run_nonlinear_manufactured_convergence_study(
            **kwargs,
            residual_tol=residual_tol,
            max_it=max_it,
        )
    else:
        raise ValueError(f"Unknown benchmark kind {kind!r}")

    base = _output_base(
        kind=kind,
        varphi=varphi,
        k=k,
        policy=policy,
        nu_fixed=nu_fixed,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
    )
    field_error_rows = _field_error_rows(
        study=study,
        kind=kind,
        N=N,
        k=k,
        d=d,
        varphi=varphi,
        policy=policy,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
        rate_fit_count=rate_fit_count,
    )
    diagnostics_rows = _diagnostic_rows(
        study=study,
        kind=kind,
        N=N,
        k=k,
        d=d,
        varphi=varphi,
        policy=policy,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
        rate_fit_count=rate_fit_count,
    )
    iteration_rows = _iteration_rows(
        study=study,
        kind=kind,
        N=N,
        k=k,
        d=d,
        varphi=varphi,
        policy=policy,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
    )
    rate_rows = _rate_rows(
        study=study,
        kind=kind,
        N=N,
        k=k,
        d=d,
        varphi=varphi,
        policy=policy,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
        rate_fit_count=rate_fit_count,
    )
    level_csv = _write_csv(base.with_name(f"{base.name}.csv"), field_error_rows)
    rate_csv = _write_csv(_artifact_path(base=base, suffix=RATES_SUFFIX), rate_rows)
    _write_sidecars(
        base=base,
        diagnostics_rows=diagnostics_rows,
        iteration_rows=iteration_rows,
        field_error_rows=field_error_rows,
    )
    return level_csv, rate_csv


def run_and_write(
    *,
    kind: str,
    N: int,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    rate_fit_count: int,
    implementation_backend: str = DEFAULT_IMPLEMENTATION_BACKEND,
    linear_backend: str = DEFAULT_LINEAR_BACKEND,
    iterative_preconditioner_preset: str = DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    policy: str = DEFAULT_SOLVER_POLICY,
    nu_fixed: float | None = None,
    allow_dense_fallback: bool = True,
    residual_tol: float = 1.0e-10,
    max_it: int = 40,
    mesh_output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Backward-compatible alias kept while the script interface settles."""

    return write_manufactured_convergence_csv(
        kind=kind,
        N=N,
        k=k,
        varphi=varphi,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        rate_fit_count=rate_fit_count,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        policy=policy,
        nu_fixed=nu_fixed,
        allow_dense_fallback=allow_dense_fallback,
        residual_tol=residual_tol,
        max_it=max_it,
        mesh_output_dir=mesh_output_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kind",
        choices=("frozen", "nonlinear", "both"),
        default="frozen",
        help="Which manufactured benchmark to run.",
    )
    parser.add_argument(
        "--N",
        type=int,
        default=1,
        help="Shared 1D Y-mesh parameter: N active-layer intervals before uniform refinement.",
    )
    parser.add_argument(
        "--ks",
        default="1",
        help="Comma-separated manuscript k-values; backend degree is d=k-1. Example: --ks 1,2,3.",
    )
    parser.add_argument("--varphi", type=float, default=0.1, help="Active-width fraction.")
    parser.add_argument("--refinement-min", type=int, default=0, help="Minimum refinement level.")
    parser.add_argument("--refinement-max", type=int, default=3, help="Maximum refinement level.")
    parser.add_argument("--rate-fit-count", type=int, default=3, help="How many finest levels to use for slope fits.")
    parser.add_argument(
        "--solver-policy",
        choices=(DEFAULT_SOLVER_POLICY, EXACT_NEWTON_NU_ONLY_POLICY),
        default=DEFAULT_SOLVER_POLICY,
        help=(
            "Frozen/nonlinear manufactured control policy. "
            "'auto' resolves the theory-guided controls at the manufactured background state; "
            "'exact-newton-nu-only' freezes theta=1, mu=0, and a user-selected nu."
        ),
    )
    parser.add_argument(
        "--nu-fixed",
        type=float,
        default=DEFAULT_EXACT_NEWTON_NU_ONLY,
        help=(
            "Outlet regularization used by --solver-policy=exact-newton-nu-only. "
            "Ignored by the default auto policy."
        ),
    )
    parser.add_argument(
        "--implementation-backend",
        choices=("reference", "multiphenicsx"),
        default=DEFAULT_IMPLEMENTATION_BACKEND,
        help="Manufactured-study implementation backend.",
    )
    parser.add_argument(
        "--linear-backend",
        choices=("dense", "sparse", "iterative"),
        default=DEFAULT_LINEAR_BACKEND,
        help="Linear solver backend for the manufactured study.",
    )
    parser.add_argument(
        "--iterative-pc-preset",
        choices=iterative_fieldsplit_preset_names(),
        default=DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
        help="Named iterative fieldsplit preconditioner preset used when --linear-backend=iterative.",
    )
    parser.add_argument(
        "--iterative-q-pc-type",
        default=None,
        help="Optional PETSc PC type override for the q block when --linear-backend=iterative.",
    )
    parser.add_argument(
        "--iterative-w-pc-type",
        default=None,
        help="Optional PETSc PC type override for the w block when --linear-backend=iterative.",
    )
    parser.add_argument(
        "--factor-solver-type",
        default=None,
        help="Optional PETSc factor solver override, used for sparse direct solves and iterative retry factorization.",
    )
    parser.add_argument(
        "--no-dense-fallback",
        action="store_true",
        help="Disable dense fallback when using sparse manufactured solves.",
    )
    parser.add_argument(
        "--residual-tol",
        type=float,
        default=1.0e-10,
        help="Nonlinear residual tolerance for the nonlinear manufactured helper.",
    )
    parser.add_argument(
        "--max-it",
        type=int,
        default=40,
        help="Maximum nonlinear iterations for the nonlinear manufactured helper.",
    )
    parser.add_argument(
        "--mesh-output-dir",
        type=Path,
        default=None,
        help="Optional mesh output directory. By default the script uses artifacts/meshes/memo-manufactured/<kind>/.",
    )
    args = parser.parse_args()

    kinds = ("frozen", "nonlinear") if args.kind == "both" else (args.kind,)
    allow_dense_fallback = not args.no_dense_fallback
    ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())
    for kind in kinds:
        for k in ks:
            mesh_output_dir = args.mesh_output_dir
            if mesh_output_dir is not None and args.kind == "both":
                mesh_output_dir = mesh_output_dir / kind
            level_csv, rate_csv = run_and_write(
                kind=kind,
                N=args.N,
                k=k,
                varphi=args.varphi,
                refinement_min=args.refinement_min,
                refinement_max=args.refinement_max,
                rate_fit_count=args.rate_fit_count,
                implementation_backend=args.implementation_backend,
                linear_backend=args.linear_backend,
                iterative_preconditioner_preset=args.iterative_pc_preset,
                iterative_q_pc_type=args.iterative_q_pc_type,
                iterative_w_pc_type=args.iterative_w_pc_type,
                factor_solver_type=args.factor_solver_type,
                policy=args.solver_policy,
                nu_fixed=args.nu_fixed,
                allow_dense_fallback=allow_dense_fallback,
                residual_tol=args.residual_tol,
                max_it=args.max_it,
                mesh_output_dir=mesh_output_dir,
            )
            print(f"Wrote {level_csv}")
            print(f"Wrote {rate_csv}")
            base = level_csv.with_suffix("")
            print(f"Wrote {_artifact_path(base=base, suffix=DIAGNOSTICS_SUFFIX)}")
            print(f"Wrote {_artifact_path(base=base, suffix=ITERATION_HISTORY_SUFFIX)}")
            print(f"Wrote {_artifact_path(base=base, suffix=FIELD_ERRORS_SUFFIX)}")


if __name__ == "__main__":
    main()
