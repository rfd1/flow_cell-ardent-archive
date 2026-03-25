"""Debug velocity-dominated convergence behavior for one coarse/fine pair.

This script is a focused companion to
``scripts/run_flow_cell_unstructured_convergence.py``.  The main convergence
runner is intentionally optimized for manuscript-style CSV output, while this
script is optimized for diagnosis when the reported rates look suspicious,
especially on the velocity side.

The core question it helps answer is:

    Are poor ``V_G``, ``U_G``, and ``U_L`` rates coming from
    1. the primary-field transfer/error definition,
    2. the fine-mesh mixed equations satisfied by the transferred state, or
    3. amplification introduced by reconstructing ``w_h = (U_G, U_L)``
       from the primary unknowns ``q_h``?

For a chosen coarse/fine pair, the script reports:

- the canonical field error report used by the convergence study;
- raw fine-mesh mixed residual diagnostics for
  ``q_H -> q_h`` and for the solved fine state;
- simple amplification ratios showing how much larger the reconstructed
  ``w``-error is than the primary ``q``-error;
- solver diagnostics for both levels so we can tell whether either level
  relied on the Newton/Gateaux fallback path.

The output is written as a JSON artifact under ``artifacts/simulations/`` so it
can be inspected from the IDE without re-running the solve.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import run_flow_cell_unstructured_convergence as convergence

from flowcell.memo_backend.assembly import assemble_nonlinear_q_vector, local_coeffs, scatter_vector
from flowcell.memo_backend.solve import _barycentric_coordinates, find_cell
from flowcell.memo_flow_cell import MemoParameters, MemoState


@dataclass(frozen=True)
class MixedResidualReport:
    """Fine-mesh residual diagnostics for one explicit state.

    The fine solver's mixed system can be written as two coupled blocks:

    ``F_q(q, w) = 0`` and ``F_w(q) = 0``.

    Here we evaluate those blocks on a supplied state *on the fine mesh*:

    - ``q_residual`` is ``assemble_nonlinear_q_vector(q) + B^T w``;
    - ``constraint_residual`` is ``ell - B q``.

    The first block is reported in the natural ``q``-block mass norms, while
    the second block is reported in plain Euclidean norms because it lives in
    the algebraic mixed-constraint rows rather than directly in a primal field
    mass space.
    """

    q_residual_l2: float
    q_residual_mass: float
    q_block_mass: dict[str, float]
    constraint_l2: float
    constraint_U_G_l2: float
    constraint_U_L_l2: float
    w_state_l2: float
    U_G_state_mass: float
    U_L_state_mass: float

    def as_dict(self) -> dict[str, float | dict[str, float]]:
        return {
            "q_residual_l2": self.q_residual_l2,
            "q_residual_mass": self.q_residual_mass,
            "q_block_mass": dict(self.q_block_mass),
            "constraint_l2": self.constraint_l2,
            "constraint_U_G_l2": self.constraint_U_G_l2,
            "constraint_U_L_l2": self.constraint_U_L_l2,
            "w_state_l2": self.w_state_l2,
            "U_G_state_mass": self.U_G_state_mass,
            "U_L_state_mass": self.U_L_state_mass,
        }


def _metric_payload(metric) -> dict[str, float]:
    return {
        "absolute": float(metric.absolute),
        "reference": float(metric.reference),
        "relative": float(metric.relative),
    }


def _field_error_payload(report: convergence.FieldErrorReport) -> dict[str, object]:
    return {
        "q_total": _metric_payload(report.q_total),
        "w_total": _metric_payload(report.w_total),
        "q_fields": {name: _metric_payload(metric) for name, metric in report.q_fields.items()},
        "w_fields": {name: _metric_payload(metric) for name, metric in report.w_fields.items()},
    }


def _full_q_norm(solver, values: np.ndarray) -> float:
    return float(np.sqrt(max(values @ solver.M_q @ values, 0.0)))


def _full_w_norm(solver, values: np.ndarray) -> float:
    return float(np.sqrt(max(values @ solver.M_w @ values, 0.0)))


def _w_vector(state: MemoState) -> np.ndarray:
    return np.concatenate([state.U_G, state.U_L])


def _evaluate_rt_wall_field(solver, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
    cell = find_cell(solver, point)
    vertices = solver.mesh.coordinates[solver.mesh.cells[cell]]
    bary = _barycentric_coordinates(vertices, point)
    xi = np.array([bary[1], bary[2]], dtype=float)
    ref_val = solver.rt_element.tabulate(0, xi.reshape(1, 2))[0, 0]
    data = solver.cell_data[cell]
    coeff_loc = local_coeffs(solver, coeffs, solver.rt_wall_dofs[cell], transform=data.rt_transform)
    phys_basis = np.einsum(
        "ab,ib->ia",
        np.column_stack([vertices[1] - vertices[0], vertices[2] - vertices[0]]) / data.detJ,
        ref_val,
    )
    return phys_basis.T @ coeff_loc


def _transfer_wall_rt_field(target_solver, source_solver, coeffs: np.ndarray) -> np.ndarray:
    transferred = np.zeros(target_solver.num_rt_wall_dofs, dtype=float)
    for cell, data in enumerate(target_solver.cell_data):
        rt_points = np.array(
            [
                data.vertices[0] * (1.0 - xi - eta) + data.vertices[1] * xi + data.vertices[2] * eta
                for xi, eta in target_solver.rt_element.points
            ],
            dtype=float,
        )
        values_ref = []
        J = np.column_stack([data.vertices[1] - data.vertices[0], data.vertices[2] - data.vertices[0]])
        for pt in rt_points:
            value_phys = _evaluate_rt_wall_field(source_solver, coeffs, pt)
            values_ref.append(data.detJ * np.linalg.inv(J) @ value_phys)
        values_ref = np.asarray(values_ref, dtype=float).reshape(-1)
        local_rt = target_solver.rt_interp @ values_ref
        transformed = np.linalg.solve(data.rt_transform, local_rt)
        scatter_vector(
            transferred,
            target_solver.rt_wall_dofs[cell],
            transformed,
        )
    return transferred


def _mixed_residual_report(fine_solver, state: MemoState) -> MixedResidualReport:
    backend = fine_solver.validation_backend
    q = backend.vector_from_state(state)
    w = _w_vector(state)
    nonlinear_q = assemble_nonlinear_q_vector(backend, q)
    q_residual = nonlinear_q + backend.B.T @ w
    constraint_residual = backend.ell - backend.B @ q

    q_block_mass = {}
    for field_name in ("P", "S", "V_G", "V_S", "T"):
        layout = getattr(backend.q_layout, field_name)
        block = q_residual[layout]
        q_block_mass[field_name] = convergence._q_block_norm(backend, field_name, block)

    return MixedResidualReport(
        q_residual_l2=float(np.linalg.norm(q_residual)),
        q_residual_mass=_full_q_norm(backend, q_residual),
        q_block_mass=q_block_mass,
        constraint_l2=float(np.linalg.norm(constraint_residual)),
        constraint_U_G_l2=float(np.linalg.norm(constraint_residual[backend.w_layout.U_G])),
        constraint_U_L_l2=float(np.linalg.norm(constraint_residual[backend.w_layout.U_L])),
        w_state_l2=float(np.linalg.norm(w)),
        U_G_state_mass=convergence._w_block_reference_norm(backend, "U_G", state.U_G),
        U_L_state_mass=convergence._w_block_reference_norm(backend, "U_L", state.U_L),
    )


def _solver_summary(level: convergence.SolvedLevel) -> dict[str, object]:
    diagnostics = level.solver.solver_diagnostics(level.state)
    final = level.solver.iteration_history[-1] if level.solver.iteration_history else {}
    return {
        "refinement": int(level.refinement),
        "h_min": float(level.solver.h),
        "num_dofs": int(level.solver.num_dofs),
        "iteration_count": len(level.solver.iteration_history),
        "adaptive_iteration_count": len(level.solver.adaptive_iteration_history),
        "final_residual": float(diagnostics.final_residual),
        "fallback_to_full_newton": bool(diagnostics.fallback_to_full_newton),
        "theta": float(diagnostics.controls.theta),
        "mu": float(diagnostics.controls.mu),
        "nu": float(diagnostics.controls.nu),
        "final_linearization": final.get("linearization"),
        "final_linear_backend_used": final.get("linear_backend_used"),
        "final_linear_factor_solver_used": final.get("linear_factor_solver_used"),
        "final_linear_ksp_reason_name": final.get("linear_ksp_reason_name"),
        "final_alpha": final.get("alpha"),
        "final_rejections": final.get("rejections"),
    }


def _amplification_payload(report: convergence.FieldErrorReport) -> dict[str, float]:
    q_abs = max(report.q_total.absolute, 1.0e-30)
    q_rel = max(report.q_total.relative, 1.0e-30)
    vg_abs = max(report.q_fields["V_G"].absolute, 1.0e-30)
    vs_abs = max(report.q_fields["V_S"].absolute, 1.0e-30)
    vg_rel = max(report.q_fields["V_G"].relative, 1.0e-30)
    vs_rel = max(report.q_fields["V_S"].relative, 1.0e-30)
    return {
        "w_over_q_absolute": float(report.w_total.absolute / q_abs),
        "w_over_q_relative": float(report.w_total.relative / q_rel),
        "U_G_over_V_G_absolute": float(report.w_fields["U_G"].absolute / vg_abs),
        "U_G_over_V_G_relative": float(report.w_fields["U_G"].relative / vg_rel),
        "U_L_over_V_S_absolute": float(report.w_fields["U_L"].absolute / vs_abs),
        "U_L_over_V_S_relative": float(report.w_fields["U_L"].relative / vs_rel),
    }


def _w_field_error_payload(
    fine_solver,
    candidate_state: MemoState,
    fine_state: MemoState,
) -> dict[str, dict[str, float]]:
    backend = fine_solver.validation_backend
    payload: dict[str, dict[str, float]] = {}
    for field_name in ("U_G", "U_L"):
        candidate = getattr(candidate_state, field_name)
        reference = getattr(fine_state, field_name)
        diff = candidate - reference
        payload[field_name] = _metric_payload(
            convergence.FieldErrorMetric(
                absolute=convergence._w_block_norm(backend, field_name, diff),
                reference=convergence._w_block_reference_norm(backend, field_name, reference),
            )
        )
    return payload


def _state_difference_payload(
    fine_solver,
    left: MemoState,
    right: MemoState,
) -> dict[str, dict[str, float]]:
    backend = fine_solver.validation_backend
    payload: dict[str, dict[str, float]] = {}
    for field_name in ("U_G", "U_L"):
        left_values = getattr(left, field_name)
        right_values = getattr(right, field_name)
        diff = left_values - right_values
        payload[field_name] = {
            "absolute": convergence._w_block_norm(backend, field_name, diff),
            "left_norm": convergence._w_block_reference_norm(backend, field_name, left_values),
            "right_norm": convergence._w_block_reference_norm(backend, field_name, right_values),
        }
    return payload


def _solve_level(*, N: int, k: int, refinement: int, varphi: float, params: MemoParameters) -> convergence.SolvedLevel:
    solver = convergence._make_solver(
        N=N,
        k=k,
        refinement=refinement,
        varphi=varphi,
        params=params,
    )
    solver.assemble()
    state = solver.solve()
    return convergence.SolvedLevel(refinement=refinement, solver=solver, state=state)


def build_velocity_debug_report(
    *,
    N: int,
    k: int,
    coarse_refinement: int,
    fine_refinement: int,
    varphi: float,
) -> dict[str, object]:
    if fine_refinement <= coarse_refinement:
        raise ValueError("fine_refinement must be strictly larger than coarse_refinement")

    params = MemoParameters()
    params.scale()
    coarse = _solve_level(N=N, k=k, refinement=coarse_refinement, varphi=varphi, params=params)
    fine = _solve_level(N=N, k=k, refinement=fine_refinement, varphi=varphi, params=params)
    transferred = convergence._transfer_to_reference(coarse.solver, coarse.state, fine.solver)
    transferred_q = fine.solver.validation_backend.vector_from_state(transferred)
    direct_U_G = _transfer_wall_rt_field(
        fine.solver.validation_backend,
        coarse.solver.validation_backend,
        coarse.state.U_G,
    )
    direct_U_L = _transfer_wall_rt_field(
        fine.solver.validation_backend,
        coarse.solver.validation_backend,
        coarse.state.U_L,
    )
    transferred_with_direct_w = fine.solver.validation_backend.state_from_q_vector(
        transferred_q,
        U_G=direct_U_G,
        U_L=direct_U_L,
    )
    report = convergence._field_errors(coarse.solver, coarse.state, fine.solver, fine.state)

    return {
        "metadata": {
            "N": int(N),
            "k": int(k),
            "d": int(max(k - 1, 0)),
            "varphi": float(varphi),
            "coarse_refinement": int(coarse_refinement),
            "fine_refinement": int(fine_refinement),
        },
        "coarse_solver": _solver_summary(coarse),
        "fine_solver": _solver_summary(fine),
        "field_errors": _field_error_payload(report),
        "amplification": _amplification_payload(report),
        "w_transfer_comparison": {
            "direct_transfer_vs_fine": _w_field_error_payload(fine.solver, transferred_with_direct_w, fine.state),
            "reconstructed_transfer_vs_fine": _w_field_error_payload(fine.solver, transferred, fine.state),
            "reconstructed_vs_direct_transfer": _state_difference_payload(
                fine.solver,
                transferred,
                transferred_with_direct_w,
            ),
        },
        "fine_mesh_state_residuals": {
            "transferred_state": _mixed_residual_report(fine.solver, transferred).as_dict(),
            "transferred_state_with_direct_w": _mixed_residual_report(fine.solver, transferred_with_direct_w).as_dict(),
            "fine_state": _mixed_residual_report(fine.solver, fine.state).as_dict(),
        },
    }


def _default_output_path(*, k: int, varphi: float, coarse_refinement: int, fine_refinement: int) -> Path:
    base = convergence._convergence_output_base(varphi=varphi, k=k)
    return base.with_name(f"{base.name}-velocity-debug-r{coarse_refinement}-to-r{fine_refinement}.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=4, help="Base unstructured mesh resolution.")
    parser.add_argument("--k", type=int, default=1, help="Manuscript k-value; memo degree is d=k-1.")
    parser.add_argument("--varphi", type=float, default=0.1, help="Active-width fraction.")
    parser.add_argument("--coarse-refinement", type=int, default=1, help="Coarse refinement level.")
    parser.add_argument("--fine-refinement", type=int, default=2, help="Fine refinement level.")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    report = build_velocity_debug_report(
        N=args.N,
        k=args.k,
        coarse_refinement=args.coarse_refinement,
        fine_refinement=args.fine_refinement,
        varphi=args.varphi,
    )
    output_path = Path(args.output) if args.output else _default_output_path(
        k=args.k,
        varphi=args.varphi,
        coarse_refinement=args.coarse_refinement,
        fine_refinement=args.fine_refinement,
    )
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    field_errors = report["field_errors"]
    amplification = report["amplification"]
    print(f"Wrote {output_path}")
    print(
        "Relative field errors:",
        {
            "V_G": field_errors["q_fields"]["V_G"]["relative"],
            "V_S": field_errors["q_fields"]["V_S"]["relative"],
            "U_G": field_errors["w_fields"]["U_G"]["relative"],
            "U_L": field_errors["w_fields"]["U_L"]["relative"],
            "q_total": field_errors["q_total"]["relative"],
            "w_total": field_errors["w_total"]["relative"],
        },
    )
    print("Amplification:", amplification)


if __name__ == "__main__":
    main()
