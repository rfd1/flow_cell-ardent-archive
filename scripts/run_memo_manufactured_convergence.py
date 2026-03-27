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
from flowcell.paths import MESH_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir


_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")


def _normalized_linearization_label(label: object) -> object:
    if label == "gateaux_fallback":
        return "full_newton"
    if label == "memo":
        return "memo_fallback"
    return label


def _output_base(
    *,
    kind: str,
    varphi: float,
    k: int,
    linear_backend: str,
    allow_dense_fallback: bool,
) -> Path:
    fallback_tag = "allow-dense-fallback" if allow_dense_fallback else "no-dense-fallback"
    return ensure_dir(SIMULATION_ARTIFACTS_DIR) / (
        f"output-memo-manufactured-{kind}-phi={varphi:0.2f}"
        f"-k={k}-linear={linear_backend}-{fallback_tag}"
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
    linear_backend: str,
    allow_dense_fallback: bool,
    rate_fit_count: int,
) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    for level in study.levels:
        final_linearization = ""
        if level.solver.iteration_history:
            final_linearization = str(
                _normalized_linearization_label(level.solver.iteration_history[-1].get("linearization", ""))
            )
        row: dict[str, float | int | str | bool | None] = {
            "benchmark": kind,
            "N": N,
            "k": k,
            "d": d,
            "varphi": varphi,
            "refinement": level.refinement,
            "h": level.h,
            "rate_fit_count": rate_fit_count,
            "linear_backend_requested": linear_backend,
            "allow_dense_fallback": allow_dense_fallback,
            "residual_norm": level.residual_norm,
            "num_iterations": len(level.solver.iteration_history),
            "final_linearization": final_linearization,
            "linear_backend_used": level.linear_solve_diagnostics.get("linear_backend_used"),
            "linear_factor_solver_used": level.linear_solve_diagnostics.get("linear_factor_solver_used"),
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
    linear_backend: str,
    allow_dense_fallback: bool,
    rate_fit_count: int,
) -> list[dict[str, float | int | str | bool]]:
    rows: list[dict[str, float | int | str | bool]] = []
    for field in _FIELDS:
        rows.append(
            {
                "benchmark": kind,
                "field": field,
                "N": N,
                "k": k,
                "d": d,
                "varphi": varphi,
                "num_levels": len(study.levels),
                "rate_fit_count": rate_fit_count,
                "linear_backend_requested": linear_backend,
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
    linear_backend: str,
    allow_dense_fallback: bool,
    residual_tol: float,
    max_it: int,
    mesh_output_dir: Path | None,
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
        "linear_solver_backend": linear_backend,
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
        linear_backend=linear_backend,
        allow_dense_fallback=allow_dense_fallback,
    )
    level_rows = _level_rows(
        study=study,
        kind=kind,
        N=N,
        k=k,
        d=d,
        varphi=varphi,
        linear_backend=linear_backend,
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
        linear_backend=linear_backend,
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
    linear_backend: str,
    allow_dense_fallback: bool,
    residual_tol: float,
    max_it: int,
    mesh_output_dir: Path | None,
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
        linear_backend=linear_backend,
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
    parser.add_argument("--k", type=int, default=1, help="Manuscript polynomial index; backend degree is d=k-1.")
    parser.add_argument("--varphi", type=float, default=0.1, help="Active-width fraction.")
    parser.add_argument("--refinement-min", type=int, default=0, help="Minimum refinement level.")
    parser.add_argument("--refinement-max", type=int, default=3, help="Maximum refinement level.")
    parser.add_argument("--rate-fit-count", type=int, default=3, help="How many finest levels to use for slope fits.")
    parser.add_argument(
        "--linear-backend",
        choices=("dense", "sparse", "iterative"),
        default="dense",
        help="Linear solver backend for the manufactured study.",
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
    for kind in kinds:
        mesh_output_dir = args.mesh_output_dir
        if mesh_output_dir is not None and args.kind == "both":
            mesh_output_dir = mesh_output_dir / kind
        level_csv, rate_csv = run_and_write(
            kind=kind,
            N=args.N,
            k=args.k,
            varphi=args.varphi,
            refinement_min=args.refinement_min,
            refinement_max=args.refinement_max,
            rate_fit_count=args.rate_fit_count,
            linear_backend=args.linear_backend,
            allow_dense_fallback=allow_dense_fallback,
            residual_tol=args.residual_tol,
            max_it=args.max_it,
            mesh_output_dir=mesh_output_dir,
        )
        print(f"Wrote {level_csv}")
        print(f"Wrote {rate_csv}")


if __name__ == "__main__":
    main()
