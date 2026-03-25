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


@dataclass(frozen=True)
class FieldErrorMetric:
    """One normed error quantity and the matching reference norm.

    The convergence study uses the finest computed level as a proxy reference,
    not a manufactured exact solution. Every reported value therefore needs two
    pieces of context:

    - ``absolute``: the coarse-to-fine difference measured in the appropriate
      block mass norm;
    - ``reference``: the norm of the finest-level reference field in that same
      metric.

    The relative value is derived from those two numbers. We keep the absolute
    norm as the primary quantity because it is the one used in the manuscript
    plots, while the relative quantity helps diagnose whether a visually large
    absolute error is simply tracking a very large reference field.
    """

    absolute: float
    reference: float

    @property
    def relative(self) -> float:
        if self.reference <= 0.0:
            return 0.0 if self.absolute == 0.0 else np.inf
        return self.absolute / self.reference


@dataclass(frozen=True)
class FieldErrorReport:
    """Structured coarse-to-fine error report for one convergence pair.

    This object is intentionally more explicit than the older ``dict[str, float]``
    return value because the convergence study has become a debugging tool, not
    just a plotting helper.

    Definitions used here:

    - Let ``q_h`` denote the primary memo unknowns
      ``(P_h, S_h, V_{G,h}, V_{S,h}, T_h)``.
    - Let ``w_h`` denote the reconstructed secondary unknowns
      ``(U_{G,h}, U_{L,h})``.
    - Let ``q_H -> q_h`` mean exact transfer of the coarse state onto the fine
      mesh using the backend's transfer operator.
    - Let ``||.||_{M_X}`` be the block mass norm for the corresponding field.

    Then every field error is of the form

    ``|| X_H->h - X_h ||_{M_X}``

    where ``X`` is one field of either ``q_h`` or ``w_h``.

    Important interpretation notes:

    - These are *reference-level* errors, not exact-solution errors.
    - ``U_G`` and ``U_L`` are reconstructed quantities, so poor rates there can
      come from the transfer, the primary-field error, or the reconstruction
      map itself.
    - This report is the canonical implementation of the convergence-study
      error definition and should be treated as a first-class analysis object.
    """

    q_fields: dict[str, FieldErrorMetric]
    w_fields: dict[str, FieldErrorMetric]
    q_total: FieldErrorMetric
    w_total: FieldErrorMetric

    def absolute_errors(self) -> dict[str, float]:
        result = {name: metric.absolute for name, metric in self.q_fields.items()}
        result.update({name: metric.absolute for name, metric in self.w_fields.items()})
        return result

    def flatten(self) -> dict[str, float]:
        flat: dict[str, float] = {
            "q_total_abs": self.q_total.absolute,
            "q_total_ref": self.q_total.reference,
            "q_total_rel": self.q_total.relative,
            "w_total_abs": self.w_total.absolute,
            "w_total_ref": self.w_total.reference,
            "w_total_rel": self.w_total.relative,
        }
        for name, metric in self.q_fields.items():
            flat[f"{name}_abs"] = metric.absolute
            flat[f"{name}_ref"] = metric.reference
            flat[f"{name}_rel"] = metric.relative
        for name, metric in self.w_fields.items():
            flat[f"{name}_abs"] = metric.absolute
            flat[f"{name}_ref"] = metric.reference
            flat[f"{name}_rel"] = metric.relative
        return flat


def _convergence_output_base(*, varphi: float, k: int) -> Path:
    return SIMULATION_DIR / f"output-flowcell-phi={varphi:0.2f}-k={k}-unstructured"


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
        termination_criterion="residual_and_step",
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


def _q_block_reference_norm(ref_solver, field_name: str, values: np.ndarray) -> float:
    return _q_block_norm(ref_solver, field_name, values)


def _w_block_norm(ref_solver, field_name: str, diff: np.ndarray) -> float:
    w_layout = ref_solver.w_layout
    layout = {
        "U_G": w_layout.U_G,
        "U_L": w_layout.U_L,
    }[field_name]
    mass = ref_solver.M_w[layout, layout]
    return float(np.sqrt(max(diff @ mass @ diff, 0.0)))


def _w_block_reference_norm(ref_solver, field_name: str, values: np.ndarray) -> float:
    return _w_block_norm(ref_solver, field_name, values)


def _field_errors(
    coarse_solver: MemoFlowCell,
    coarse_state: MemoState,
    fine_solver: MemoFlowCell,
    fine_state: MemoState,
) -> FieldErrorReport:
    """Compute the canonical coarse-to-fine error report for one study pair.

    The convergence study does *not* compare against a manufactured exact
    solution. Instead, it solves a sequence of meshes and uses the finest
    available level as a proxy reference. This helper performs three steps:

    1. Transfer the coarse state onto the fine mesh using the backend's exact
       transfer operator.
    2. Measure blockwise differences in the primary ``q`` fields
       ``(P, S, V_G, V_S, T)`` using the corresponding block of ``M_q``.
    3. Measure blockwise differences in the reconstructed ``w`` fields
       ``(U_G, U_L)`` using the corresponding block of ``M_w``.

    Because the velocity-like fields ``U_G`` and ``U_L`` are reconstructed from
    ``q`` rather than solved as primary unknowns, they deserve special scrutiny
    when rates look suspicious. This helper intentionally reports their errors
    separately from the primary-field errors so we can distinguish:

    - primary-field transfer / discretization issues in ``q``; from
    - postprocessing / reconstruction issues in ``w``.

    Returns:
        ``FieldErrorReport`` with absolute and relative metrics for each field,
        plus aggregate ``q`` and ``w`` norms.
    """

    transferred = _transfer_to_reference(coarse_solver, coarse_state, fine_solver)
    ref_solver = fine_solver.validation_backend
    q_fields: dict[str, FieldErrorMetric] = {}
    for field_name in ("P", "S", "V_G", "V_S", "T"):
        transferred_values = getattr(transferred, field_name)
        fine_values = getattr(fine_state, field_name)
        diff = transferred_values - fine_values
        q_fields[field_name] = FieldErrorMetric(
            absolute=_q_block_norm(ref_solver, field_name, diff),
            reference=_q_block_reference_norm(ref_solver, field_name, fine_values),
        )

    w_fields: dict[str, FieldErrorMetric] = {}
    for field_name in ("U_G", "U_L"):
        transferred_values = getattr(transferred, field_name)
        fine_values = getattr(fine_state, field_name)
        diff = transferred_values - fine_values
        w_fields[field_name] = FieldErrorMetric(
            absolute=_w_block_norm(ref_solver, field_name, diff),
            reference=_w_block_reference_norm(ref_solver, field_name, fine_values),
        )

    q_diff = ref_solver.vector_from_state(transferred)[ref_solver.q_layout.P.start : ref_solver.q_layout.T.stop] - ref_solver.vector_from_state(fine_state)[ref_solver.q_layout.P.start : ref_solver.q_layout.T.stop]
    q_ref = ref_solver.vector_from_state(fine_state)[ref_solver.q_layout.P.start : ref_solver.q_layout.T.stop]
    w_diff = np.concatenate([transferred.U_G, transferred.U_L]) - np.concatenate([fine_state.U_G, fine_state.U_L])
    w_ref = np.concatenate([fine_state.U_G, fine_state.U_L])
    q_mass = ref_solver.M_q
    w_mass = ref_solver.M_w

    return FieldErrorReport(
        q_fields=q_fields,
        w_fields=w_fields,
        q_total=FieldErrorMetric(
            absolute=float(np.sqrt(max(q_diff @ q_mass @ q_diff, 0.0))),
            reference=float(np.sqrt(max(q_ref @ q_mass @ q_ref, 0.0))),
        ),
        w_total=FieldErrorMetric(
            absolute=float(np.sqrt(max(w_diff @ w_mass @ w_diff, 0.0))),
            reference=float(np.sqrt(max(w_ref @ w_mass @ w_ref, 0.0))),
        ),
    )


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


def _diagnostic_summary_rows(solved_levels: list[SolvedLevel]) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    for solved in solved_levels:
        diagnostics = solved.solver.solver_diagnostics(solved.state)
        final = solved.solver.iteration_history[-1] if solved.solver.iteration_history else {}
        if isinstance(diagnostics, dict):
            controls = diagnostics["controls"]
            observables = diagnostics["outlet_observables"]
            final_residual = diagnostics["final_residual"]
            fallback_to_full_newton = diagnostics["fallback_to_full_newton"]
            fallback_to_memo = diagnostics.get("fallback_to_memo", False)
            termination_reason = diagnostics.get("termination_reason")
        else:
            controls = diagnostics.controls
            observables = diagnostics.outlet_observables
            final_residual = diagnostics.final_residual
            fallback_to_full_newton = diagnostics.fallback_to_full_newton
            fallback_to_memo = diagnostics.fallback_to_memo
            termination_reason = final.get("stop_reason")
        rows.append(
            {
                "refinement": solved.refinement,
                "h-min": solved.solver.h,
                "Nv": solved.solver.num_dofs,
                "iteration_count": len(solved.solver.iteration_history),
                "adaptive_iteration_count": len(solved.solver.adaptive_iteration_history),
                "final_residual": final_residual,
                "termination_criterion": final.get("termination_criterion"),
                "termination_reason": termination_reason,
                "fallback_to_full_newton": fallback_to_full_newton,
                "fallback_to_memo": fallback_to_memo,
                "theta": controls.theta,
                "theta_requested": final.get("theta_requested", controls.theta),
                "mu": controls.mu,
                "nu": controls.nu,
                "final_linearization": final.get("linearization"),
                "final_linear_backend_used": final.get("linear_backend_used"),
                "final_linear_factor_solver_used": final.get("linear_factor_solver_used"),
                "final_linear_ksp_reason_name": final.get("linear_ksp_reason_name"),
                "final_linear_solve_retry_used": final.get("linear_solve_retry_used"),
                "final_alpha": final.get("alpha"),
                "final_rejections": final.get("rejections"),
                "final_step_norm": final.get("step_norm"),
                "residual_converged": final.get("residual_converged"),
                "step_converged": final.get("step_converged"),
                "ug_out": observables.ug_out,
                "ul_out": observables.ul_out,
                "s_out": observables.s_out,
                "eg_mixed": observables.eg_mixed,
                "el_mixed": observables.el_mixed,
                "eg_mixed_bot": observables.eg_mixed_bot,
            }
        )
    return rows


def _diagnostic_iteration_rows(solved_levels: list[SolvedLevel]) -> list[dict[str, float | int | str | bool | None]]:
    rows: list[dict[str, float | int | str | bool | None]] = []
    for solved in solved_levels:
        for entry in solved.solver.iteration_history:
            rows.append(
                {
                    "refinement": solved.refinement,
                    "h-min": solved.solver.h,
                    "Nv": solved.solver.num_dofs,
                    "iteration": entry.get("iteration"),
                    "linearization": entry.get("linearization"),
                    "theta": entry.get("theta"),
                    "theta_requested": entry.get("theta_requested"),
                    "mu": entry.get("mu"),
                    "nu": entry.get("nu"),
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
                    "linear_solve_retry_used": entry.get("linear_solve_retry_used"),
                }
            )
    return rows


def _field_error_rows(
    *,
    reference: SolvedLevel,
    reports: list[tuple[SolvedLevel, FieldErrorReport]],
) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for solved, report in reports:
        row: dict[str, float | int] = {
            "refinement": solved.refinement,
            "h-min": solved.solver.h,
            "Nv": solved.solver.num_dofs,
            "reference_refinement": reference.refinement,
            "reference_h-min": reference.solver.h,
            "reference_Nv": reference.solver.num_dofs,
        }
        row.update(report.flatten())
        rows.append(row)
    return rows


def _write_diagnostics_sidecars(
    *,
    base_path: Path,
    solved_levels: list[SolvedLevel],
) -> tuple[str, str]:
    summary_file = base_path.with_name(f"{base_path.name}-diagnostics.csv")
    iteration_file = base_path.with_name(f"{base_path.name}-iterations.csv")

    summary_rows = _diagnostic_summary_rows(solved_levels)
    iteration_rows = _diagnostic_iteration_rows(solved_levels)

    summary_header = [
        "refinement",
        "h-min",
        "Nv",
        "iteration_count",
        "adaptive_iteration_count",
        "final_residual",
        "termination_criterion",
        "termination_reason",
        "fallback_to_full_newton",
        "fallback_to_memo",
        "theta",
        "theta_requested",
        "mu",
        "nu",
        "final_linearization",
        "final_linear_backend_used",
        "final_linear_factor_solver_used",
        "final_linear_ksp_reason_name",
        "final_linear_solve_retry_used",
        "final_alpha",
        "final_rejections",
        "final_step_norm",
        "residual_converged",
        "step_converged",
        "ug_out",
        "ul_out",
        "s_out",
        "eg_mixed",
        "el_mixed",
        "eg_mixed_bot",
    ]
    with summary_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_header)
        writer.writeheader()
        writer.writerows(summary_rows)

    iteration_header = [
        "refinement",
        "h-min",
        "Nv",
        "iteration",
        "linearization",
        "theta",
        "theta_requested",
        "mu",
        "nu",
        "alpha",
        "fnorm_before",
        "fnorm_after",
        "step_norm",
        "rejections",
        "armijo_satisfied",
        "residual_converged",
        "step_converged",
        "stop_reason",
        "linear_backend_used",
        "linear_factor_solver_used",
        "linear_ksp_reason_name",
        "linear_solve_retry_used",
    ]
    with iteration_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=iteration_header)
        writer.writeheader()
        writer.writerows(iteration_rows)

    return str(summary_file), str(iteration_file)


def _write_field_error_sidecar(
    *,
    base_path: Path,
    reference: SolvedLevel,
    reports: list[tuple[SolvedLevel, FieldErrorReport]],
) -> str:
    file_name = base_path.with_name(f"{base_path.name}-field-errors.csv")
    rows = _field_error_rows(reference=reference, reports=reports)
    header = [
        "refinement",
        "h-min",
        "Nv",
        "reference_refinement",
        "reference_h-min",
        "reference_Nv",
        "q_total_abs",
        "q_total_ref",
        "q_total_rel",
        "w_total_abs",
        "w_total_ref",
        "w_total_rel",
        "P_abs",
        "P_ref",
        "P_rel",
        "S_abs",
        "S_ref",
        "S_rel",
        "V_G_abs",
        "V_G_ref",
        "V_G_rel",
        "V_S_abs",
        "V_S_ref",
        "V_S_rel",
        "T_abs",
        "T_ref",
        "T_rel",
        "U_G_abs",
        "U_G_ref",
        "U_G_rel",
        "U_L_abs",
        "U_L_ref",
        "U_L_rel",
    ]
    with file_name.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return str(file_name)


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
    error_reports: list[tuple[SolvedLevel, FieldErrorReport]] = []

    for solved in solved_levels[:-1]:
        observables = solved.solver.outlet_observables(solved.state)
        report = _field_errors(solved.solver, solved.state, reference.solver, reference.state)
        error_reports.append((solved, report))
        errors = report.absolute_errors()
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

    base_path = _convergence_output_base(varphi=varphi, k=k)
    file_name = base_path.with_name(f"{base_path.name}.csv")
    header = ["refinement", "h-min", "P", "Vg", "Ug", "s", "Vs", "Ul", "T", "Nv", "E_MBG", "E_MBL", "E_Ugbot"]
    with file_name.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    _write_diagnostics_sidecars(base_path=base_path, solved_levels=solved_levels)
    _write_field_error_sidecar(base_path=base_path, reference=reference, reports=error_reports)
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
        print(f"Wrote {Path(csv_file).with_name(Path(csv_file).stem + '-diagnostics.csv')}")
        print(f"Wrote {Path(csv_file).with_name(Path(csv_file).stem + '-iterations.csv')}")
        print(f"Wrote {Path(csv_file).with_name(Path(csv_file).stem + '-field-errors.csv')}")
    if not args.skip_plots:
        from plot_flowcell import build_manuscript_plots

        build_manuscript_plots(
            file_template=f"output-flowcell-phi={args.varphi:0.2f}-k={{k}}-unstructured.csv",
            ks=ks,
        )


if __name__ == "__main__":
    main()
