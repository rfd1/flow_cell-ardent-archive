"""Run the active 1D flow-cell convergence study used by flow-cell-1D.tex."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from dolfinx.fem import Function
from petsc4py import PETSc


PETSc.Sys.pushErrorHandler("python")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.error import error_H1_refined, error_L2_refined
from flowcell.flow_cell import FlowCell, Parameters
from flowcell.legacy_1d_artifacts import (
    CONVERGENCE_DEFAULT_ERROR_MODE,
    CONVERGENCE_ERROR_MODES,
    convergence_csv_name,
)
from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
NUMERIC_FACTORIZATION_RETRY_JACOBIAN_SHIFT = 1.0e-12


def _is_numeric_factorization_failure(exc: PETSc.Error) -> bool:
    message = str(exc)
    return (
        "MUMPS error in numerical factorization" in message
        or "MatFactorNumeric_MUMPS()" in message
        or ("PCSetUp_LU()" in message and "error code 76" in message)
    )


def _build_solver(
    *,
    refinement: int,
    N: int,
    k: int,
    varphi: float,
    jacobian_mass_shift: float = 0.0,
) -> FlowCell:
    params = Parameters()
    params.scale()
    kwargs = dict(k=k, varphi=varphi, structured=False, **params.make_kwargs())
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
) -> tuple[FlowCell, tuple]:
    print(
        f"[convergence] solving k={k}, refinement={refinement}, "
        f"N={N}, varphi={varphi:0.2f}, "
        f"warm_start={'yes' if initial_guess is not None else 'no'}",
        flush=True,
    )
    solver = _build_solver(
        refinement=refinement,
        N=N,
        k=k,
        varphi=varphi,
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
        )
        solution = solver.solve_iteratively(initial_guess=initial_guess)
    return solver, solution


def build_convergence_rows(
    *,
    N: int,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
) -> list[dict[str, float | int | str]]:
    if error_mode not in CONVERGENCE_ERROR_MODES:
        raise ValueError(
            f"Unsupported convergence error mode {error_mode!r}; "
            f"expected one of {CONVERGENCE_ERROR_MODES}."
        )
    level_results: list[tuple[int, FlowCell, tuple]] = []
    previous_solution: tuple | None = None
    for refinement in range(refinement_min, refinement_max + 1):
        solver, solution = _solve_level(
            refinement=refinement,
            N=N,
            k=k,
            varphi=varphi,
            initial_guess=previous_solution,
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
        P, Vp, Ug, Pi, Vpi, Ul, _ = solution

        solver.get_mass_balance_error_mixed(Ul, Ug, P)

        rows.append(
            {
                "refinement": refinement,
                "comparison_refinement": comparison_refinement,
                "error_mode": error_mode,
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
                "E_MBG": float(solver.Eg_mixed),
                "E_MBL": float(solver.El_mixed),
                "E_Ugbot": float(solver.Eg_mixed_bot),
                "Ul_norm": float(error_H1_refined(Ul, zero_ref)),
            }
        )

    return rows


def write_convergence_csv(
    *,
    N: int,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
) -> Path:
    rows = build_convergence_rows(
        N=N,
        k=k,
        varphi=varphi,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
    )
    output_path = SIMULATION_DIR / convergence_csv_name(
        varphi=varphi,
        k=k,
        N=N,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        error_mode=error_mode,
    )
    fieldnames = [
        "refinement",
        "comparison_refinement",
        "error_mode",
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
        "E_MBG",
        "E_MBL",
        "E_Ugbot",
        "Ul_norm",
    ]
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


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
    args = parser.parse_args()

    ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())
    for k in ks:
        print(
            f"[convergence] starting polynomial degree k={k} "
            f"with error_mode={args.error_mode}",
            flush=True,
        )
        output_path = write_convergence_csv(
            N=args.N,
            k=k,
            varphi=args.varphi,
            refinement_min=args.refinement_min,
            refinement_max=args.refinement_max,
            error_mode=args.error_mode,
        )
        print(f"[convergence] wrote {output_path}", flush=True)


if __name__ == "__main__":
    main()
