"""Run convergence studies for the lightweight PETSc 1D solver."""

import argparse
import os
import subprocess
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import matplotlib.pyplot as plt
import numpy as np

from flowcell._legacy import warn_legacy_script
from flowcell.flow_cell_petsc import FlowCellPETSc1D, Parameters, _lagrange_basis
from flowcell.plot_convergence import compute_rate_and_plot
from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir


warn_legacy_script(
    name="scripts/run_flow_cell_petsc_convergence.py",
    replacement=(
        "scripts/run_memo_manufactured_convergence.py or "
        "scripts/run_flow_cell_unstructured_convergence.py"
    ),
    detail="This script targets the archived 1D PETSc solver rather than the active memo path.",
)


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)
BOUNDARY_STABILIZATION_DELTA = float(
    os.environ.get("FLOW_CELL_BOUNDARY_STABILIZATION_DELTA", "1.0e-4")
)


def _parse_ks(value: str) -> tuple[int, ...]:
    return tuple(int(k.strip()) for k in value.split(",") if k.strip())


def _reference_nodes(continuous: bool, degree: int) -> np.ndarray:
    if continuous:
        return np.linspace(0.0, 1.0, degree + 1)
    if degree == 0:
        return np.array([0.5], dtype=float)
    return np.linspace(0.0, 1.0, degree + 1)


def _dense_jacobian_gb(num_dofs: int) -> float:
    return float(num_dofs * num_dofs * np.dtype(float).itemsize) / 1.0e9


def _coarse_cell_for_interval(vertices: np.ndarray, left: float, right: float) -> int:
    midpoint = 0.5 * (left + right)
    cell = int(np.searchsorted(vertices, midpoint, side="right") - 1)
    return max(0, min(cell, len(vertices) - 2))


def _evaluate_on_cell(
    solver: FlowCellPETSc1D,
    values: np.ndarray,
    cell: int,
    xi: np.ndarray,
    *,
    continuous: bool,
) -> tuple[np.ndarray, np.ndarray]:
    xi = np.asarray(xi, dtype=float)
    if continuous:
        dofs = solver._cg_element_dofs(cell)
        degree = solver.k
    else:
        dofs = solver._dg_element_dofs(cell)
        degree = solver.p

    basis = _lagrange_basis(_reference_nodes(continuous, degree), xi)
    local_values = values[dofs]
    field_values = basis.values @ local_values
    field_derivatives = basis.derivatives @ local_values / solver.element_lengths[cell]
    return field_values, field_derivatives


def _evaluate_fine_on_cell(
    solver: FlowCellPETSc1D,
    values: np.ndarray,
    cell: int,
    *,
    continuous: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if continuous:
        dofs = solver._cg_element_dofs(cell)
        basis = solver.cg_basis
    else:
        dofs = solver._dg_element_dofs(cell)
        basis = solver.dg_basis
    local_values = values[dofs]
    field_values = basis.values @ local_values
    field_derivatives = basis.derivatives @ local_values / solver.element_lengths[cell]
    return field_values, field_derivatives


def error_l2_refined_petsc(
    coarse_solver: FlowCellPETSc1D,
    coarse_values: np.ndarray,
    fine_solver: FlowCellPETSc1D,
    fine_values: np.ndarray,
    *,
    continuous: bool,
) -> float:
    error_sq = 0.0
    for fine_cell in range(fine_solver.num_elements):
        left = fine_solver.vertices[fine_cell]
        right = fine_solver.vertices[fine_cell + 1]
        x_phys = left + (right - left) * fine_solver.quad_x
        coarse_cell = _coarse_cell_for_interval(coarse_solver.vertices, left, right)
        coarse_left = coarse_solver.vertices[coarse_cell]
        coarse_xi = (x_phys - coarse_left) / coarse_solver.element_lengths[coarse_cell]

        coarse_eval, _ = _evaluate_on_cell(
            coarse_solver,
            coarse_values,
            coarse_cell,
            coarse_xi,
            continuous=continuous,
        )
        fine_eval, _ = _evaluate_fine_on_cell(
            fine_solver,
            fine_values,
            fine_cell,
            continuous=continuous,
        )
        error_sq += (right - left) * np.sum(
            fine_solver.quad_w * (coarse_eval - fine_eval) ** 2
        )
    return float(np.sqrt(error_sq))


def error_h1_refined_petsc(
    coarse_solver: FlowCellPETSc1D,
    coarse_values: np.ndarray,
    fine_solver: FlowCellPETSc1D,
    fine_values: np.ndarray,
) -> float:
    error_sq = 0.0
    for fine_cell in range(fine_solver.num_elements):
        left = fine_solver.vertices[fine_cell]
        right = fine_solver.vertices[fine_cell + 1]
        x_phys = left + (right - left) * fine_solver.quad_x
        coarse_cell = _coarse_cell_for_interval(coarse_solver.vertices, left, right)
        coarse_left = coarse_solver.vertices[coarse_cell]
        coarse_xi = (x_phys - coarse_left) / coarse_solver.element_lengths[coarse_cell]

        _, coarse_derivative = _evaluate_on_cell(
            coarse_solver,
            coarse_values,
            coarse_cell,
            coarse_xi,
            continuous=True,
        )
        _, fine_derivative = _evaluate_fine_on_cell(
            fine_solver,
            fine_values,
            fine_cell,
            continuous=True,
        )
        error_sq += (right - left) * np.sum(
            fine_solver.quad_w * (coarse_derivative - fine_derivative) ** 2
        )
    return float(np.sqrt(error_sq))


def h1_seminorm_petsc(solver: FlowCellPETSc1D, values: np.ndarray) -> float:
    seminorm_sq = 0.0
    for cell in range(solver.num_elements):
        field_values, field_derivatives = _evaluate_fine_on_cell(
            solver,
            values,
            cell,
            continuous=True,
        )
        del field_values
        seminorm_sq += solver.element_lengths[cell] * np.sum(
            solver.quad_w * field_derivatives ** 2
        )
    return float(np.sqrt(seminorm_sq))


def plot_solution_arrays(
    solver: FlowCellPETSc1D,
    P: np.ndarray,
    Vg: np.ndarray,
    Ug: np.ndarray,
    s: np.ndarray,
    Vs: np.ndarray,
    Ul: np.ndarray,
    *,
    prefix: str = "solution-petsc",
) -> None:
    field_specs = [
        (solver.dg_coords, P, "Pressure"),
        (solver.cg_coords, Vg, "Gas Gradient"),
        (solver.cg_coords, Ug, "Gas Velocity"),
        (solver.dg_coords, s, "Saturation"),
        (solver.dg_coords, Vs, "Saturation Gradient"),
        (solver.cg_coords, Ul, "Liquid Velocity"),
    ]
    for coords, values, name in field_specs:
        order = np.argsort(coords)
        fig, ax = plt.subplots(figsize=(5.0, 5.0))
        ax.plot(coords[order], values[order], "-")
        ax.grid()
        fig.suptitle(name)
        fig.savefig(FIGURE_DIR / f"{prefix}-{name}.png", dpi=300)
        plt.close(fig)

    order = np.argsort(solver.dg_coords)
    coords = solver.dg_coords[order]
    s_sorted = s[order]

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.plot(coords, 1.0 - s_sorted, "o--", label="Saturation asymptotics")
    ax.set_xlim(0.0, 0.1)
    ax.grid()
    fig.suptitle("Saturation asymptotics")
    fig.savefig(FIGURE_DIR / f"{prefix}-saturation-asymptotics.png")
    plt.close(fig)

    oms = 1.0 - s_sorted
    b = -0.1
    lmg = (1.0 + b) * oms / (1.0 + b * oms)
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.plot(coords, lmg, "o--", label="Liquid Mobility Gas")
    ax.set_xlim(0.0, 0.1)
    ax.grid()
    fig.suptitle("Liquid Mobility Gas")
    fig.savefig(FIGURE_DIR / f"{prefix}-liquid-mobility-gas.png")
    plt.close(fig)


def _make_solver(
    *,
    N: int,
    k: int,
    varphi: float,
    structured: bool,
    num_refinements: int,
    boundary_stabilization_delta: float,
    velocity_h1_regularization_epsilon: float,
    jacobian_mass_shift: float,
    max_dense_gb: float,
    kwargs: dict,
) -> FlowCellPETSc1D:
    solver = FlowCellPETSc1D(
        N=N,
        k=k,
        varphi=varphi,
        structured=structured,
        num_refinements=num_refinements,
        boundary_stabilization_delta=boundary_stabilization_delta,
        velocity_h1_regularization_epsilon=velocity_h1_regularization_epsilon,
        jacobian_mass_shift=jacobian_mass_shift,
        **kwargs,
    )
    dense_gb = _dense_jacobian_gb(solver.num_dofs)
    if dense_gb > max_dense_gb:
        raise RuntimeError(
            "Requested PETSc convergence run is too large for the current dense "
            f"Jacobian implementation: about {dense_gb:.2f} GB at "
            f"k={k}, num_refinements={num_refinements}. "
            "Lower --num-refinements-max, lower --N, or switch the hand solver "
            "to sparse assembly first."
        )
    return solver


def make_errors_unstructured(
    *,
    N: int,
    k: int,
    varphi: float,
    structured: bool,
    num_refinements_min: int,
    num_refinements_max: int,
    boundary_stabilization_delta: float,
    velocity_h1_regularization_epsilon: float,
    jacobian_mass_shift: float,
    max_dense_gb: float,
    kwargs: dict,
):
    refined_solver = _make_solver(
        N=N,
        k=k,
        varphi=varphi,
        structured=structured,
        num_refinements=num_refinements_max,
        boundary_stabilization_delta=boundary_stabilization_delta,
        velocity_h1_regularization_epsilon=velocity_h1_regularization_epsilon,
        jacobian_mass_shift=jacobian_mass_shift,
        max_dense_gb=max_dense_gb,
        kwargs=kwargs,
    )
    refined_solver.print_dimensionless_parameters()
    P_r, Vg_r, Ug_r, s_r, Vs_r, Ul_r, T_r = refined_solver.solve_iteratively()
    plot_solution_arrays(refined_solver, P_r, Vg_r, Ug_r, s_r, Vs_r, Ul_r)

    num_rows = num_refinements_max - num_refinements_min
    E_P = np.zeros(num_rows, dtype=float)
    E_Ug = E_P.copy()
    E_Ul = E_P.copy()
    Ul_norm = E_P.copy()
    E_Vg = E_P.copy()
    E_Vs = E_P.copy()
    E_dUg = E_P.copy()
    E_dUl = E_P.copy()
    E_s = E_P.copy()
    E_MBG = E_P.copy()
    E_MBL = E_P.copy()
    E_Ugbot = E_P.copy()
    hs = E_P.copy()
    num_nodes = E_P.copy()
    refinements = E_P.copy()

    for i in range(num_refinements_min, num_refinements_max):
        solver = _make_solver(
            N=N,
            k=k,
            varphi=varphi,
            structured=structured,
            num_refinements=i,
            boundary_stabilization_delta=boundary_stabilization_delta,
            velocity_h1_regularization_epsilon=velocity_h1_regularization_epsilon,
            jacobian_mass_shift=jacobian_mass_shift,
            max_dense_gb=max_dense_gb,
            kwargs=kwargs,
        )
        P, Vg, Ug, s, Vs, Ul, T = solver.solve_iteratively()
        row = i - num_refinements_min
        observables = solver.outlet_observables()

        E_MBG[row] = observables.eg_mixed
        E_MBL[row] = observables.el_mixed
        E_Ugbot[row] = observables.eg_mixed_bot

        E_P[row] = error_l2_refined_petsc(solver, P, refined_solver, P_r, continuous=False)
        E_Vg[row] = error_l2_refined_petsc(solver, Vg, refined_solver, Vg_r, continuous=True)
        E_Ug[row] = error_l2_refined_petsc(solver, Ug, refined_solver, Ug_r, continuous=True)
        E_dUg[row] = error_h1_refined_petsc(solver, Ug, refined_solver, Ug_r)
        E_s[row] = error_l2_refined_petsc(solver, s, refined_solver, s_r, continuous=False)
        E_Vs[row] = error_l2_refined_petsc(solver, Vs, refined_solver, Vs_r, continuous=False)
        E_Ul[row] = error_l2_refined_petsc(solver, Ul, refined_solver, Ul_r, continuous=True)
        E_dUl[row] = error_h1_refined_petsc(solver, Ul, refined_solver, Ul_r)
        hs[row] = solver.h
        num_nodes[row] = solver.n_cg
        refinements[row] = i
        Ul_norm[row] = h1_seminorm_petsc(solver, Ul)

    return (
        E_P,
        E_Vg,
        E_Ug,
        E_dUg,
        E_s,
        E_Vs,
        E_Ul,
        E_dUl,
        hs,
        num_nodes,
        E_MBG,
        E_MBL,
        E_Ugbot,
        Ul_norm,
        refinements,
    )


def run_degree(
    *,
    N: int,
    k: int,
    varphi: float,
    structured: bool,
    num_refinements_min: int,
    num_refinements_max: int,
    boundary_stabilization_delta: float,
    velocity_h1_regularization_epsilon: float,
    jacobian_mass_shift: float,
    max_dense_gb: float,
    kwargs: dict,
) -> None:
    (
        E_P,
        E_Vg,
        E_Ug,
        E_dUg,
        E_s,
        E_Vs,
        E_Ul,
        E_dUl,
        hs,
        num_nodes,
        E_MBG,
        E_MBL,
        E_Ugbot,
        Ul_norm,
        refinements,
    ) = make_errors_unstructured(
        N=N,
        k=k,
        varphi=varphi,
        structured=structured,
        num_refinements_min=num_refinements_min,
        num_refinements_max=num_refinements_max,
        boundary_stabilization_delta=boundary_stabilization_delta,
        velocity_h1_regularization_epsilon=velocity_h1_regularization_epsilon,
        jacobian_mass_shift=jacobian_mass_shift,
        max_dense_gb=max_dense_gb,
        kwargs=kwargs,
    )

    output_file = SIMULATION_DIR / f"output-flowcell-petsc-phi={varphi:3.2f}-k={k}-unstructured.csv"
    with open(output_file, "w") as f:
        f.write("refinement,h-min,P,Vg,Ug,dUg,s,Vs,Ul,dUl,Nv,E_MBG,E_MBL,E_Ugbot,Ul_norm\n")
        for i in range(len(hs)):
            f.write(
                "%i,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e\n"
                % (
                    int(refinements[i]),
                    hs[i],
                    E_P[i],
                    E_Vg[i],
                    E_Ug[i],
                    E_dUg[i],
                    E_s[i],
                    E_Vs[i],
                    E_Ul[i],
                    E_dUl[i],
                    num_nodes[i],
                    E_MBG[i],
                    E_MBL[i],
                    E_Ugbot[i],
                    Ul_norm[i],
                )
            )

    for err, name in [
        (E_P, "P"),
        (E_Vg, "Vg"),
        (E_Ug, "Ug"),
        (E_dUg, "dUg"),
        (E_s, "s"),
        (E_Vs, "Vs"),
        (E_Ul, "Ul"),
        (E_dUl, "dUl"),
    ]:
        fig, ax = plt.subplots()
        slope, error = compute_rate_and_plot(num_nodes, err, ax=ax)
        print(f"PETSc slope of {name} for k={k} is {slope}, error is {error}")
        ax.grid()
        ax.set_xlabel("$h:=1/N$")
        ax.set_ylabel("Error")
        fig.subplots_adjust(left=0.18)
        filename = (
            f"convergence-flow-cell-petsc-varphi{varphi:3.2f}-k={k}-{name}.png"
        )
        fig.savefig(FIGURE_DIR / filename, dpi=300, transparent=True)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the 1D hand-assembled PETSc flow-cell convergence sweep and "
            "write CSV/plot outputs analogous to tests/test_flow_cell.py."
        )
    )
    parser.add_argument("--N", type=int, default=8, help="Base mesh parameter.")
    parser.add_argument("--varphi", type=float, default=0.1, help="Active-layer fraction.")
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated polynomial degrees.")
    parser.add_argument(
        "--num-refinements-min",
        type=int,
        default=1,
        help="First refinement level included in the error sweep.",
    )
    parser.add_argument(
        "--num-refinements-max",
        type=int,
        default=4,
        help="Finest refinement level used as the reference solution.",
    )
    parser.add_argument(
        "--boundary-stabilization-delta",
        type=float,
        default=BOUNDARY_STABILIZATION_DELTA,
        help="Boundary stabilization parameter delta_h.",
    )
    parser.add_argument(
        "--velocity-h1-regularization-epsilon",
        type=float,
        default=0.0,
        help="Jacobian-only H1 regularization strength on the Vg block.",
    )
    parser.add_argument(
        "--jacobian-mass-shift",
        type=float,
        default=0.0,
        help="Jacobian-only Q-block mass shift used as a globalization aid.",
    )
    parser.add_argument(
        "--max-dense-gb",
        type=float,
        default=2.0,
        help="Refuse runs whose dense Jacobian would exceed this estimate.",
    )
    parser.add_argument(
        "--structured",
        action="store_true",
        help="Use the structured 1D mesh instead of the gmsh-style unstructured mesh.",
    )
    parser.add_argument(
        "--skip-manuscript-plots",
        action="store_true",
        help="Only write the CSV files and per-variable plots; do not build the combined 2x2 manuscript panels.",
    )
    args = parser.parse_args()

    if args.num_refinements_max <= args.num_refinements_min:
        raise ValueError("--num-refinements-max must be greater than --num-refinements-min")

    params = Parameters()
    params.scale()
    kwargs = params.make_kwargs()
    ks = _parse_ks(args.ks)

    print("Testing iterative PETSc convergence...............")
    print(f"boundary_stabilization_delta = {args.boundary_stabilization_delta:.5e}")
    print(
        "velocity_h1_regularization_epsilon = "
        f"{args.velocity_h1_regularization_epsilon:.5e}"
    )
    print(f"jacobian_mass_shift = {args.jacobian_mass_shift:.5e}")
    for k in ks:
        run_degree(
            N=args.N,
            k=k,
            varphi=args.varphi,
            structured=args.structured,
            num_refinements_min=args.num_refinements_min,
            num_refinements_max=args.num_refinements_max,
            boundary_stabilization_delta=args.boundary_stabilization_delta,
            velocity_h1_regularization_epsilon=args.velocity_h1_regularization_epsilon,
            jacobian_mass_shift=args.jacobian_mass_shift,
            max_dense_gb=args.max_dense_gb,
            kwargs=kwargs,
        )

    if args.skip_manuscript_plots:
        return

    subprocess.run(
        [
            sys.executable,
            os.path.join(PROJECT_ROOT, "scripts", "plot_flowcell.py"),
            "--file-template",
            f"output-flowcell-petsc-phi={args.varphi:3.2f}-k={{k}}-unstructured.csv",
            "--output-template",
            f"convergence-flow-cell-petsc-varphi{args.varphi:3.2f}-k={{k}}-all.png",
            "--ks",
            args.ks,
        ],
        check=True,
        cwd=PROJECT_ROOT,
    )


if __name__ == "__main__":
    main()
