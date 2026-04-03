#!/usr/bin/env python3
"""Run memo manufactured-solution convergence studies and write CSV outputs."""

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


def _output_base(
    *,
    kind: str,
    varphi: float,
    k: int,
    implementation_backend: str,
    linear_backend: str,
    iterative_preconditioner_preset: str,
    iterative_q_pc_type: str | None,
    iterative_w_pc_type: str | None,
    factor_solver_type: str | None,
    allow_dense_fallback: bool,
) -> Path:
    fallback_tag = "allow-dense-fallback" if allow_dense_fallback else "no-dense-fallback"
    runtime_suffix = _runtime_suffix(
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
    )
    return ensure_dir(SIMULATION_ARTIFACTS_DIR) / (
        f"output-memo-manufactured-{kind}-phi={varphi:0.2f}"
        f"-k={k}-linear={linear_backend}-{fallback_tag}{runtime_suffix}"
    )


def _default_mesh_output_dir(*, kind: str, varphi: float, k: int) -> Path:
    return ensure_dir(MESH_ARTIFACTS_DIR / "memo-manufactured" / kind) / (
        f"phi={varphi:0.2f}-k={k}"
    )


def _level_rows(
    *,
    study: ManufacturedConvergenceStudy,
    kind: str,
    N: int,
    k: int,
    d: int,
    varphi: float,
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
    for level in study.levels:
        final_linearization = ""
        if level.solver.iteration_history:
            final_linearization = str(level.solver.iteration_history[-1].get("linearization", ""))
        row: dict[str, float | int | str | bool | None] = {
            **runtime_metadata,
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
        }
        for field in _FIELDS:
            row[field] = level.errors[field]
        rows.append(row)
    return rows


def _rate_rows(
    *,
    study: ManufacturedConvergenceStudy,
    kind: str,
    N: int,
    k: int,
    d: int,
    varphi: float,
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
    for field in _FIELDS:
        rows.append(
            {
                **runtime_metadata,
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
    allow_dense_fallback: bool = True,
    residual_tol: float = 1.0e-10,
    max_it: int = 40,
    mesh_output_dir: Path | None = None,
) -> tuple[Path, Path]:
    d = max(k - 1, 0)
    resolved_mesh_output_dir = mesh_output_dir
    if resolved_mesh_output_dir is None:
        resolved_mesh_output_dir = _default_mesh_output_dir(kind=kind, varphi=varphi, k=k)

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
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
    )
    level_rows = _level_rows(
        study=study,
        kind=kind,
        N=N,
        k=k,
        d=d,
        varphi=varphi,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
        rate_fit_count=rate_fit_count,
    )
    rate_rows = _rate_rows(
        study=study,
        kind=kind,
        N=N,
        k=k,
        d=d,
        varphi=varphi,
        implementation_backend=implementation_backend,
        linear_backend=linear_backend,
        iterative_preconditioner_preset=iterative_preconditioner_preset,
        iterative_q_pc_type=iterative_q_pc_type,
        iterative_w_pc_type=iterative_w_pc_type,
        factor_solver_type=factor_solver_type,
        allow_dense_fallback=allow_dense_fallback,
        rate_fit_count=rate_fit_count,
    )
    level_csv = _write_csv(base.with_name(f"{base.name}.csv"), level_rows)
    rate_csv = _write_csv(base.with_name(f"{base.name}-rates.csv"), rate_rows)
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
                allow_dense_fallback=allow_dense_fallback,
                residual_tol=args.residual_tol,
                max_it=args.max_it,
                mesh_output_dir=mesh_output_dir,
            )
            print(f"Wrote {level_csv}")
            print(f"Wrote {rate_csv}")


if __name__ == "__main__":
    main()
