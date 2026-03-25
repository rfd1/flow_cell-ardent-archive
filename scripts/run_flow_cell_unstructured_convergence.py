"""Run the active memo-only unstructured convergence study."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from dataclasses import dataclass

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.memo_flow_cell import (
    MemoFlowCell,
    MemoIterationControls,
    MemoParameters,
    MemoState,
)
from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
ensure_dir(FIGURE_ARTIFACTS_DIR)
THEORY_GUIDED_SIGMA_THETA = 0.9
THEORY_GUIDED_RHO = 0.5
THEORY_GUIDED_THETA_INITIAL = 0.0
THEORY_GUIDED_THETA_INCREMENT = 0.2
THEORY_GUIDED_MU_MIN = 0.0
THEORY_GUIDED_NU_MIN = 1.0e-10
THEORY_GUIDED_MIN_ALPHA = 2.0 ** -16


@dataclass
class SolvedLevel:
    refinement: int
    solver: MemoFlowCell
    state: MemoState


def convergence_refinement_window(k: int) -> tuple[int, int]:
    if k >= 4:
        return 1, 4
    if k >= 3:
        return 1, 5
    return 0, 4


def _make_solver(
    *,
    N: int,
    k: int,
    refinement: int,
    varphi: float,
    params: MemoParameters,
) -> MemoFlowCell:
    controls = _controls(
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        max_it=40,
    )
    return MemoFlowCell(
        N=N,
        d=max(k - 1, 0),
        varphi=varphi,
        num_refinements=refinement,
        controls=controls,
        **params.make_kwargs(),
    )


def _controls(*, residual_tol: float, step_tol: float, max_it: int) -> MemoIterationControls:
    return MemoIterationControls(
        parameter_update="auto",
        sigma_theta=THEORY_GUIDED_SIGMA_THETA,
        rho=THEORY_GUIDED_RHO,
        theta_initial=THEORY_GUIDED_THETA_INITIAL,
        theta_increment=THEORY_GUIDED_THETA_INCREMENT,
        mu_min=THEORY_GUIDED_MU_MIN,
        nu_min=THEORY_GUIDED_NU_MIN,
        min_alpha=THEORY_GUIDED_MIN_ALPHA,
        residual_tol=residual_tol,
        step_tol=step_tol,
        max_it=max_it,
    )


def _transfer_to_reference(
    coarse_solver: MemoFlowCell,
    coarse_state: MemoState,
    fine_solver: MemoFlowCell,
) -> MemoState:
    return fine_solver.validation_backend.transfer_state_exact_from(
        coarse_solver.validation_backend,
        coarse_state,
    )


def _q_block_norm(ref_solver, field_name: str, diff: np.ndarray) -> float:
    q_layout = ref_solver.q_layout
    layout = {
        "P": q_layout.P,
        "S": q_layout.S,
        "V_G": q_layout.V_G,
        "V_S": q_layout.V_S,
        "T": q_layout.T,
    }[field_name]
    mass = ref_solver.M_q[layout, layout]
    return float(np.sqrt(max(diff @ mass @ diff, 0.0)))


def _w_block_norm(ref_solver, field_name: str, diff: np.ndarray) -> float:
    w_layout = ref_solver.w_layout
    layout = {
        "U_G": w_layout.U_G,
        "U_L": w_layout.U_L,
    }[field_name]
    mass = ref_solver.M_w[layout, layout]
    return float(np.sqrt(max(diff @ mass @ diff, 0.0)))


def _field_errors(
    coarse_solver: MemoFlowCell,
    coarse_state: MemoState,
    fine_solver: MemoFlowCell,
    fine_state: MemoState,
) -> dict[str, float]:
    transferred = _transfer_to_reference(coarse_solver, coarse_state, fine_solver)
    ref_solver = fine_solver.validation_backend
    errors = {}
    for field_name in ("P", "S", "V_G", "V_S", "T"):
        diff = getattr(transferred, field_name) - getattr(fine_state, field_name)
        errors[field_name] = _q_block_norm(ref_solver, field_name, diff)
    for field_name in ("U_G", "U_L"):
        diff = getattr(transferred, field_name) - getattr(fine_state, field_name)
        errors[field_name] = _w_block_norm(ref_solver, field_name, diff)
    return errors


def solve_levels(
    *,
    N: int,
    k: int,
    varphi: float,
    num_refinements_min: int,
    num_refinements_max: int,
) -> list[SolvedLevel]:
    params = MemoParameters()
    params.scale()
    solved_levels: list[SolvedLevel] = []

    for refinement in range(num_refinements_min, num_refinements_max + 1):
        print(f"Solving memo convergence level k={k}, refinement={refinement}")
        solver = _make_solver(
            N=N,
            k=k,
            refinement=refinement,
            varphi=varphi,
            params=params,
        )
        solver.assemble()
        if refinement == num_refinements_min:
            solver.print_dimensionless_parameters()
        state = solver.solve()
        solved_levels.append(SolvedLevel(refinement=refinement, solver=solver, state=state))

    return solved_levels


def write_convergence_csv(
    *,
    N: int,
    k: int,
    varphi: float,
    num_refinements_min: int | None = None,
    num_refinements_max: int | None = None,
) -> str:
    if num_refinements_min is None or num_refinements_max is None:
        num_refinements_min, num_refinements_max = convergence_refinement_window(k)
    solved_levels = solve_levels(
        N=N,
        k=k,
        varphi=varphi,
        num_refinements_min=num_refinements_min,
        num_refinements_max=num_refinements_max,
    )
    reference = solved_levels[-1]
    rows: list[dict[str, float | int]] = []

    for solved in solved_levels[:-1]:
        observables = solved.solver.outlet_observables(solved.state)
        errors = _field_errors(solved.solver, solved.state, reference.solver, reference.state)
        rows.append(
            {
                "refinement": solved.refinement,
                "h-min": solved.solver.h,
                "P": errors["P"],
                "s": errors["S"],
                "Vg": errors["V_G"],
                "Vs": errors["V_S"],
                "Ug": errors["U_G"],
                "Ul": errors["U_L"],
                "T": errors["T"],
                "Nv": solved.solver.num_dofs,
                "E_MBG": observables.eg_mixed,
                "E_MBL": observables.el_mixed,
                "E_Ugbot": observables.eg_mixed_bot,
            }
        )

    file_name = SIMULATION_DIR / f"output-flowcell-phi={varphi:0.2f}-k={k}-unstructured.csv"
    header = ["refinement", "h-min", "P", "Vg", "Ug", "s", "Vs", "Ul", "T", "Nv", "E_MBG", "E_MBL", "E_Ugbot"]
    with file_name.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return str(file_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=4, help="Base unstructured mesh resolution.")
    parser.add_argument("--varphi", type=float, default=0.1, help="Active-width fraction.")
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated manuscript k-values; memo degree is d=k-1.")
    parser.add_argument(
        "--refinement-min",
        type=int,
        default=None,
        help="Optional lower bound for the refinement window.",
    )
    parser.add_argument(
        "--refinement-max",
        type=int,
        default=None,
        help="Optional upper bound for the refinement window.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Only write the convergence CSVs.",
    )
    args = parser.parse_args()

    ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())
    for k in ks:
        csv_file = write_convergence_csv(
            N=args.N,
            k=k,
            varphi=args.varphi,
            num_refinements_min=args.refinement_min,
            num_refinements_max=args.refinement_max,
        )
        print(f"Wrote {csv_file}")
    if not args.skip_plots:
        from plot_flowcell import build_manuscript_plots

        build_manuscript_plots(
            file_template=f"output-flowcell-phi={args.varphi:0.2f}-k={{k}}-unstructured.csv",
            ks=ks,
        )


if __name__ == "__main__":
    main()
