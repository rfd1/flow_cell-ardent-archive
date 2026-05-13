"""Run targeted Picard and Newton-ablation sweeps for the hand-assembled 1D PETSc solver."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from flowcell_1d.flow_cell_petsc import FlowCellPETSc1D, NONLINEAR_METHODS, Parameters  # noqa: E402
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir  # noqa: E402


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)


def _parse_csv_floats(value: str) -> tuple[float, ...]:
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def _parse_csv_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _dense_jacobian_gb(num_dofs: int) -> float:
    return float(num_dofs * num_dofs * np.dtype(float).itemsize) / 1.0e9


def _make_solver(
    *,
    N: int,
    k: int,
    varphi: float,
    structured: bool,
    num_refinements: int,
    nonlinear_method: str,
    lambda_g_b: float,
    boundary_stabilization_delta: float,
    sigma_min_diagnostics: bool,
    sigma_min_max_dofs: int,
    picard_max_it: int,
    max_dense_gb: float,
    kwargs: dict,
) -> FlowCellPETSc1D:
    solver = FlowCellPETSc1D(
        N=N,
        k=k,
        varphi=varphi,
        structured=structured,
        num_refinements=num_refinements,
        nonlinear_method=nonlinear_method,
        lambda_g_b=lambda_g_b,
        boundary_stabilization_delta=boundary_stabilization_delta,
        sigma_min_diagnostics=sigma_min_diagnostics,
        sigma_min_max_dofs=sigma_min_max_dofs,
        picard_max_it=picard_max_it,
        **kwargs,
    )
    dense_gb = _dense_jacobian_gb(solver.num_dofs)
    if dense_gb > max_dense_gb:
        raise RuntimeError(
            f"Dense matrix would be {dense_gb:.2f} GB for k={k}, ref={num_refinements}"
        )
    return solver


def _pack_solution(solver: FlowCellPETSc1D, solution: tuple) -> np.ndarray:
    P, Vg, Ug, s, Vs, Ul, T = solution
    x = np.zeros(solver.num_dofs, dtype=float)
    x[solver.layout.P] = P
    x[solver.layout.Vg] = Vg
    x[solver.layout.Ug] = Ug
    x[solver.layout.s] = s
    x[solver.layout.Vs] = Vs
    x[solver.layout.Ul] = Ul
    x[solver.layout.T] = np.array([T], dtype=float)
    return x


def _average_duplicate_nodes(coords: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(coords)
    sorted_coords = coords[order]
    sorted_values = values[order]
    unique, inverse = np.unique(sorted_coords, return_inverse=True)
    sums = np.zeros_like(unique, dtype=float)
    counts = np.zeros_like(unique, dtype=float)
    np.add.at(sums, inverse, sorted_values)
    np.add.at(counts, inverse, 1.0)
    return unique, sums / counts


def _interp_field(source_coords: np.ndarray, values: np.ndarray, target_coords: np.ndarray) -> np.ndarray:
    coords, averaged = _average_duplicate_nodes(source_coords, values)
    return np.interp(target_coords, coords, averaged)


def _transfer_solution(
    source_solver: FlowCellPETSc1D,
    source_x: np.ndarray,
    target_solver: FlowCellPETSc1D,
) -> np.ndarray:
    P, Vg, Ug, s, Vs, Ul, T = source_solver._split(source_x)
    x = np.zeros(target_solver.num_dofs, dtype=float)
    x[target_solver.layout.P] = _interp_field(source_solver.dg_coords, P, target_solver.dg_coords)
    x[target_solver.layout.Vg] = _interp_field(source_solver.cg_coords, Vg, target_solver.cg_coords)
    x[target_solver.layout.Ug] = _interp_field(source_solver.cg_coords, Ug, target_solver.cg_coords)
    x[target_solver.layout.s] = _interp_field(source_solver.dg_coords, s, target_solver.dg_coords)
    x[target_solver.layout.Vs] = _interp_field(source_solver.dg_coords, Vs, target_solver.dg_coords)
    x[target_solver.layout.Ul] = _interp_field(source_solver.cg_coords, Ul, target_solver.cg_coords)
    x[target_solver.layout.T] = T
    x[target_solver.layout.P] = np.maximum(
        x[target_solver.layout.P],
        target_solver.P_gw + 10.0 * target_solver.pressure_floor,
    )
    x[target_solver.layout.s] = np.clip(
        x[target_solver.layout.s],
        10.0 * target_solver.saturation_floor,
        1.0 - 10.0 * target_solver.saturation_floor,
    )
    x[target_solver.layout.T] = np.clip(
        x[target_solver.layout.T],
        10.0 * target_solver.saturation_floor,
        1.0 - 10.0 * target_solver.saturation_floor,
    )
    return x


def _clipped_default_guess(
    solver: FlowCellPETSc1D,
    *,
    saturation_min: float,
    saturation_max: float,
) -> np.ndarray:
    x = solver._make_initial_guess()
    x[solver.layout.s] = np.clip(x[solver.layout.s], saturation_min, saturation_max)
    x[solver.layout.T] = np.clip(x[solver.layout.T], saturation_min, saturation_max)
    scg = np.clip(0.99 - 0.3 * solver.cg_coords, saturation_min, saturation_max)
    Pcg = solver.P_w - solver.cg_coords * (solver.P_w - solver.P_atm)
    Vg0 = np.full_like(solver.cg_coords, solver.P_w - solver.P_atm)
    lambda_g = solver._get_lmgbar(scg)
    lambda_l, diffusion = solver._get_lmlbar_and_D(scg)
    x[solver.layout.Vg] = Vg0
    x[solver.layout.Ug] = solver.K_yy * Pcg * lambda_g * Vg0
    x[solver.layout.Ul] = solver.v * solver.K_yy * (lambda_l * Vg0 + diffusion * x[solver.layout.Vs].mean())
    return x


def _initial_guess(
    *,
    strategy: str,
    target_solver: FlowCellPETSc1D,
    fine_method: str,
    N: int,
    k: int,
    varphi: float,
    structured: bool,
    ref: int,
    lambda_g_b: float,
    boundary_stabilization_delta: float,
    sigma_min_diagnostics: bool,
    sigma_min_max_dofs: int,
    picard_max_it: int,
    max_dense_gb: float,
    kwargs: dict,
    clipped_saturation_min: float,
    clipped_saturation_max: float,
    coarse_ref: int,
) -> tuple[np.ndarray | None, str]:
    if strategy == "default":
        return None, "none"
    if strategy == "clipped":
        return (
            _clipped_default_guess(
                target_solver,
                saturation_min=clipped_saturation_min,
                saturation_max=clipped_saturation_max,
            ),
            "none",
        )
    if strategy not in {"coarse-picard", "coarse-newton"}:
        raise ValueError(f"Unknown initial guess strategy {strategy!r}")

    seed_method = fine_method if strategy == "coarse-picard" else "newton"
    seed_solver = _make_solver(
        N=N,
        k=k,
        varphi=varphi,
        structured=structured,
        num_refinements=coarse_ref,
        nonlinear_method=seed_method,
        lambda_g_b=lambda_g_b,
        boundary_stabilization_delta=boundary_stabilization_delta,
        sigma_min_diagnostics=sigma_min_diagnostics,
        sigma_min_max_dofs=sigma_min_max_dofs,
        picard_max_it=picard_max_it,
        max_dense_gb=max_dense_gb,
        kwargs=kwargs,
    )
    seed_solution = seed_solver.solve_iteratively()
    seed_x = _pack_solution(seed_solver, seed_solution)
    return _transfer_solution(seed_solver, seed_x, target_solver), seed_method


def _last(row_source: list[dict], key: str) -> float:
    if not row_source:
        return float("nan")
    value = row_source[-1].get(key, float("nan"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _last_history_residual(solver: FlowCellPETSc1D) -> float:
    if solver.iteration_history:
        final = solver.iteration_history[-1]
        if "fnorm_after" in final:
            return float(final["fnorm_after"])
        if "fnorm" in final:
            return float(final["fnorm"])
    return float("nan")


def _history_sigma_values(solver: FlowCellPETSc1D) -> list[float]:
    values = []
    for row in solver.iteration_history:
        value = row.get("linearized_sigma_min", float("nan"))
        try:
            sigma_min = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(sigma_min):
            values.append(sigma_min)
    return values


def _result_row(
    *,
    solver: FlowCellPETSc1D,
    N: int,
    k: int,
    varphi: float,
    ref: int,
    nonlinear_method: str,
    lambda_g_b: float,
    initial_guess: str,
    seed_method: str,
    status: str,
    error: str,
    initial_residual: float,
) -> dict:
    last_history = solver.iteration_history[-1] if solver.iteration_history else {}
    margins = solver._state_margins(solver.solution_array()) if solver._solution_vec is not None else {}
    sigma_values = _history_sigma_values(solver)
    return {
        "N": N,
        "k": k,
        "varphi": varphi,
        "ref": ref,
        "nonlinear_method": nonlinear_method,
        "lambda_g_b": lambda_g_b,
        "initial_guess": initial_guess,
        "seed_method": seed_method,
        "status": status,
        "error": error,
        "initial_residual": initial_residual,
        "final_residual": _last_history_residual(solver),
        "iteration_count": len(solver.iteration_history),
        "trial_count": len(solver.adaptive_iteration_history),
        "accepted": last_history.get("accepted", ""),
        "stop_reason": last_history.get("stop_reason", ""),
        "last_alpha": _last(solver.iteration_history, "alpha"),
        "last_residual_contraction": _last(solver.iteration_history, "residual_contraction"),
        "last_rejections": _last(solver.iteration_history, "rejections"),
        "linearized_sigma_min_final": sigma_values[-1] if sigma_values else float("nan"),
        "linearized_sigma_min_min": min(sigma_values) if sigma_values else float("nan"),
        "ug_out": solver.Ug_out,
        "ul_out": solver.Ul_out,
        "s_out": solver.s_out,
        "eg_mixed": solver.Eg_mixed,
        "el_mixed": solver.El_mixed,
        "eg_mixed_bot": solver.Eg_mixed_bot,
        **margins,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=8)
    parser.add_argument("--varphi", type=float, default=0.1)
    parser.add_argument("--ks", default="1")
    parser.add_argument("--ref", type=int, default=6)
    parser.add_argument("--coarse-ref", type=int, default=3)
    parser.add_argument(
        "--methods",
        default="picard-state,picard-defect",
        help=(
            "Comma-separated nonlinear methods. Choices include frozen Picard "
            f"variants and Newton ablations: {', '.join(NONLINEAR_METHODS)}."
        ),
    )
    parser.add_argument("--lambda-g-bs", default="-0.9,-0.5,-0.1,0.0")
    parser.add_argument("--initial-guesses", default="default,clipped,coarse-picard,coarse-newton")
    parser.add_argument("--boundary-stabilization-delta", type=float, default=1.0e-4)
    parser.add_argument(
        "--no-sigma-min-diagnostics",
        action="store_true",
        help="Disable smallest-singular-value diagnostics for dense linearized matrices.",
    )
    parser.add_argument(
        "--sigma-min-max-dofs",
        type=int,
        default=768,
        help="Only compute sigma-min diagnostics when the dense system has at most this many DOFs.",
    )
    parser.add_argument("--picard-max-it", type=int, default=50)
    parser.add_argument("--clipped-saturation-min", type=float, default=0.70)
    parser.add_argument("--clipped-saturation-max", type=float, default=0.95)
    parser.add_argument("--max-dense-gb", type=float, default=1.0)
    parser.add_argument("--structured", action="store_true")
    parser.add_argument("--label", default="stage3")
    args = parser.parse_args()

    params = Parameters()
    params.scale()
    kwargs = params.make_kwargs()
    rows = []
    methods = _parse_csv_strings(args.methods)
    unknown_methods = sorted(set(methods) - set(NONLINEAR_METHODS))
    if unknown_methods:
        raise ValueError(f"Unknown nonlinear methods: {', '.join(unknown_methods)}")

    for k in _parse_csv_ints(args.ks):
        for lambda_g_b in _parse_csv_floats(args.lambda_g_bs):
            for method in methods:
                for strategy in _parse_csv_strings(args.initial_guesses):
                    solver = _make_solver(
                        N=args.N,
                        k=k,
                        varphi=args.varphi,
                        structured=args.structured,
                        num_refinements=args.ref,
                        nonlinear_method=method,
                        lambda_g_b=lambda_g_b,
                        boundary_stabilization_delta=args.boundary_stabilization_delta,
                        sigma_min_diagnostics=not args.no_sigma_min_diagnostics,
                        sigma_min_max_dofs=args.sigma_min_max_dofs,
                        picard_max_it=args.picard_max_it,
                        max_dense_gb=args.max_dense_gb,
                        kwargs=kwargs,
                    )
                    seed_method = "none"
                    initial_residual = float("nan")
                    try:
                        guess, seed_method = _initial_guess(
                            strategy=strategy,
                            target_solver=solver,
                            fine_method=method,
                            N=args.N,
                            k=k,
                            varphi=args.varphi,
                            structured=args.structured,
                            ref=args.ref,
                            lambda_g_b=lambda_g_b,
                            boundary_stabilization_delta=args.boundary_stabilization_delta,
                            sigma_min_diagnostics=not args.no_sigma_min_diagnostics,
                            sigma_min_max_dofs=args.sigma_min_max_dofs,
                            picard_max_it=args.picard_max_it,
                            max_dense_gb=args.max_dense_gb,
                            kwargs=kwargs,
                            clipped_saturation_min=args.clipped_saturation_min,
                            clipped_saturation_max=args.clipped_saturation_max,
                            coarse_ref=args.coarse_ref,
                        )
                        initial_x = solver._make_initial_guess() if guess is None else guess
                        initial_residual = float(np.linalg.norm(solver.residual_array(initial_x)))
                        solver.solve_iteratively(initial_guess=guess)
                        status = "success"
                        error = ""
                    except Exception as exc:
                        status = "failure"
                        error = str(exc)
                    rows.append(
                        _result_row(
                            solver=solver,
                            N=args.N,
                            k=k,
                            varphi=args.varphi,
                            ref=args.ref,
                            nonlinear_method=method,
                            lambda_g_b=lambda_g_b,
                            initial_guess=strategy,
                            seed_method=seed_method,
                            status=status,
                            error=error,
                            initial_residual=initial_residual,
                        )
                    )
                    print(
                        f"k={k} ref={args.ref} method={method} lambda_g_b={lambda_g_b:g} "
                        f"guess={strategy} status={status} final={rows[-1]['final_residual']}",
                        flush=True,
                    )

    output = (
        SIMULATION_DIR
        / (
            f"flowcell-petsc-picard-sweep-{args.label}-N={args.N}"
            f"-varphi={args.varphi:3.2f}-ref={args.ref}.csv"
        )
    )
    fieldnames = sorted({key for row in rows for key in row})
    with open(output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
