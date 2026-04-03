"""Iteration control, admissibility, transfer, and outer solves."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.tri as mtri
import numpy as np

from flowcell.memo_backend.assembly import (
    assemble_forced_nonlinear_q_residual,
    assemble_gateaux_matrix,
    assemble_gateaux_matrix_fd,
    assemble_nonlinear_q_vector,
    assemble_saddle_system,
    assemble_saddle_system_dense,
    local_coeffs,
    reconstruct_w,
    reconstruct_w_from_nonlinear_q,
    scatter_vector,
    solve_linear_system,
    split_q,
)
from flowcell.memo_backend.constitutive import F_g, F_l, compute_parameter_estimates, lambda_l_and_s
from flowcell.memo_backend.model import IterationParameters, MemoState, ParameterEstimates
from flowcell.solver_diagnostics import IterationControls, OutletObservables

_MU_MARGIN_EPS = 1.0e-12


def _iteration_context_diagnostics(solver) -> dict[str, float]:
    source_scale = getattr(solver, "memo_manufactured_source_scale", None)
    if source_scale is None:
        return {}
    return {"manufactured_source_scale": float(source_scale)}


@dataclass(frozen=True)
class _LinearizedStepResult:
    accepted: bool
    q_new: np.ndarray | None
    alpha: float | None
    new_residual: float | None
    rejection: int
    armijo_satisfied: bool
    solution: np.ndarray
    delta_q: np.ndarray
    linear_w: np.ndarray
    params: IterationParameters
    linearization: str
    parameter_diagnostics: dict[str, float | bool]
    linear_solve_diagnostics: dict[str, float | int | str | bool | None]


def _barycentric_coordinates(vertices: np.ndarray, point: np.ndarray) -> np.ndarray:
    A = np.column_stack((vertices[1] - vertices[0], vertices[2] - vertices[0]))
    rhs = point - vertices[0]
    xi_eta = np.linalg.solve(A, rhs)
    return np.array([1.0 - xi_eta[0] - xi_eta[1], xi_eta[0], xi_eta[1]], dtype=float)


def _barycentric_coordinates_from_affine_maps(
    origins: np.ndarray,
    invJ: np.ndarray,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    xi_eta = np.einsum("pab,pb->pa", invJ, points - origins, optimize=True)
    bary = np.empty((len(points), 3), dtype=float)
    bary[:, 1:] = xi_eta
    bary[:, 0] = 1.0 - xi_eta[:, 0] - xi_eta[:, 1]
    return bary, xi_eta


def _triangle_reference_points(vertices: np.ndarray, reference_points: np.ndarray) -> np.ndarray:
    xi = reference_points[:, 0]
    eta = reference_points[:, 1]
    return (
        (1.0 - xi - eta)[:, None] * vertices[0]
        + xi[:, None] * vertices[1]
        + eta[:, None] * vertices[2]
    )


def _transfer_plan_key(target_solver, source_solver) -> tuple[int, int, int]:
    return id(source_solver), source_solver.num_dofs, target_solver.num_dofs


def _ensure_trifinder(solver) -> None:
    if solver._trifinder is not None:
        return
    solver._triangulation = mtri.Triangulation(
        solver.mesh.coordinates[:, 0],
        solver.mesh.coordinates[:, 1],
        solver.mesh.cells,
    )
    solver._trifinder = solver._triangulation.get_trifinder()


def _locate_outlet_edge(source_solver, x_coord: float) -> tuple[int, float]:
    for edge_index, edge in enumerate(source_solver.mesh.outlet_edges):
        v0, v1 = source_solver.mesh.coordinates[source_solver.mesh.edges[edge]]
        xmin = min(v0[0], v1[0]) - 1.0e-10
        xmax = max(v0[0], v1[0]) + 1.0e-10
        if xmin <= x_coord <= xmax:
            t = (x_coord - v0[0]) / (v1[0] - v0[0]) if abs(v1[0] - v0[0]) > 1.0e-14 else 0.0
            return edge_index, float(t)
    raise ValueError(f"x={x_coord} is not on the outlet")


def _locate_points_in_source_mesh(source_solver, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tol = 1.0e-10
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, 3), dtype=float),
            np.empty((0, 2), dtype=float),
        )

    _ensure_trifinder(source_solver)
    source_cells = np.asarray(source_solver._trifinder(points[:, 0], points[:, 1]), dtype=np.int32)
    bary = np.empty((len(points), 3), dtype=float)
    xi_eta = np.empty((len(points), 2), dtype=float)

    resolved_mask = source_cells >= 0
    fallback_mask = ~resolved_mask
    if np.any(resolved_mask):
        direct_cells = source_cells[resolved_mask]
        direct_bary, direct_xi_eta = _barycentric_coordinates_from_affine_maps(
            source_solver._cell_origins[direct_cells],
            source_solver._cell_invJ[direct_cells],
            points[resolved_mask],
        )
        bary[resolved_mask] = direct_bary
        xi_eta[resolved_mask] = direct_xi_eta
        accepted_mask = np.all(direct_bary > tol, axis=1)
        resolved_indices = np.flatnonzero(resolved_mask)
        fallback_mask[resolved_indices[~accepted_mask]] = True

    for point_index in np.flatnonzero(fallback_mask):
        resolved = None
        if source_cells[point_index] >= 0:
            resolved = _resolve_point_via_local_adjacency(
                source_solver,
                points[point_index],
                int(source_cells[point_index]),
                bary[point_index],
                tol,
            )
        if resolved is None:
            source_cell = find_cell(source_solver, points[point_index])
            source_vertices = source_solver.mesh.coordinates[source_solver.mesh.cells[source_cell]]
            point_bary = _barycentric_coordinates(source_vertices, points[point_index])
        else:
            source_cell, point_bary = resolved
        source_cells[point_index] = source_cell
        bary[point_index] = point_bary
        xi_eta[point_index] = point_bary[1:]

    return source_cells, bary, xi_eta


def _boundary_candidate_cells(
    solver,
    point: np.ndarray,
    source_cell: int,
    bary: np.ndarray,
    tol: float,
) -> np.ndarray:
    candidate_cells: set[int] = {int(source_cell)}
    near_zero = np.abs(bary) <= tol
    zero_count = int(np.count_nonzero(near_zero))
    if zero_count >= 2:
        vertex_local = int(np.argmax(bary))
        vertex_id = int(solver.mesh.cells[source_cell][vertex_local])
        candidate_cells.update(int(cell) for cell in solver._vertex_to_cells[vertex_id])
    elif zero_count == 1:
        local_edge = int(np.flatnonzero(near_zero)[0])
        edge_id = int(solver.mesh.cell_edges[source_cell, local_edge])
        candidate_cells.update(int(cell) for cell in solver._edge_to_cells[edge_id])
    return np.asarray(sorted(candidate_cells), dtype=np.int32)


def _resolve_point_via_local_adjacency(
    solver,
    point: np.ndarray,
    source_cell: int,
    bary: np.ndarray,
    tol: float,
) -> tuple[int, np.ndarray] | None:
    for candidate_cell in _boundary_candidate_cells(solver, point, source_cell, bary, tol):
        candidate_vertices = solver.mesh.coordinates[solver.mesh.cells[candidate_cell]]
        candidate_bary = _barycentric_coordinates(candidate_vertices, point)
        if np.all(candidate_bary >= -tol):
            return int(candidate_cell), candidate_bary
    return None


def _build_scalar_value_plan(
    source_solver,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_cells, _, xi_eta = _locate_points_in_source_mesh(source_solver, points)
    scalar_source_dofs = np.empty((len(points), source_solver.scalar_dim), dtype=np.int32)
    vector_source_dofs = np.empty((len(points), source_solver.vector_dim), dtype=np.int32)
    scalar_basis = np.empty((len(points), source_solver.scalar_dim), dtype=float)
    for source_cell in np.unique(source_cells):
        mask = source_cells == source_cell
        scalar_basis[mask] = source_solver.scalar_element.tabulate(0, xi_eta[mask])[0, :, :, 0]
        scalar_source_dofs[mask] = source_solver.scalar_cell_dofs[source_cell]
        vector_source_dofs[mask] = source_solver.vector_cell_dofs[source_cell]
    return scalar_source_dofs, vector_source_dofs, scalar_basis


def _build_rt_physical_value_plan(
    source_solver,
    points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    source_cells, _, xi_eta = _locate_points_in_source_mesh(source_solver, points)
    rt_source_dofs = np.empty((len(points), source_solver.rt_dim), dtype=np.int32)
    rt_eval_matrices = np.empty((len(points), 2, source_solver.rt_dim), dtype=float)
    for source_cell in np.unique(source_cells):
        mask = source_cells == source_cell
        source_data = source_solver.cell_data[source_cell]
        ref_val = source_solver.rt_element.tabulate(0, xi_eta[mask])[0]
        phys_basis = np.einsum(
            "ab,pib->pia",
            source_solver._cell_rt_pullbacks[source_cell],
            ref_val,
            optimize=True,
        )
        rt_eval_matrices[mask] = np.einsum(
            "pai,ij->paj",
            np.swapaxes(phys_basis, 1, 2),
            source_data.rt_transform,
            optimize=True,
        )
        rt_source_dofs[mask] = source_solver.rt_full_dofs[source_cell]
    return rt_source_dofs, rt_eval_matrices


def _build_transfer_plan(target_solver, source_solver) -> dict[str, list[dict[str, np.ndarray]]]:
    cell_plans: list[dict[str, np.ndarray]] = []
    for data in target_solver.cell_data:
        physical_points = _triangle_reference_points(data.vertices, target_solver.scalar_element.points)
        scalar_source_dofs, vector_source_dofs, scalar_basis = _build_scalar_value_plan(
            source_solver,
            physical_points,
        )

        rt_projection_points = _triangle_reference_points(data.vertices, target_solver.volume_points)
        rt_projection_source_dofs, rt_projection_eval_matrices = _build_rt_physical_value_plan(
            source_solver,
            rt_projection_points,
        )

        cell_plans.append(
            {
                "scalar_source_dofs": scalar_source_dofs,
                "vector_source_dofs": vector_source_dofs,
                "scalar_basis": scalar_basis,
                "rt_projection_source_dofs": rt_projection_source_dofs,
                "rt_projection_eval_matrices": rt_projection_eval_matrices,
            }
        )

    edge_plans: list[dict[str, np.ndarray]] = []
    for edge in target_solver.mesh.outlet_edges:
        v0, v1 = target_solver.mesh.coordinates[target_solver.mesh.edges[edge]]
        x_points = v0[0] + (v1[0] - v0[0]) * target_solver.trace_element.points[:, 0]
        source_trace_dofs = np.empty((len(x_points), source_solver.trace_dim), dtype=np.int32)
        trace_basis = np.empty((len(x_points), source_solver.trace_dim), dtype=float)
        for point_index, x_coord in enumerate(x_points):
            source_edge_index, t = _locate_outlet_edge(source_solver, float(x_coord))
            source_trace_dofs[point_index] = source_solver.trace_edge_dofs[source_edge_index]
            trace_basis[point_index] = source_solver.trace_element.tabulate(
                0,
                np.array([[t]], dtype=float),
            )[0, 0, :, 0]
        edge_plans.append(
            {
                "source_trace_dofs": source_trace_dofs,
                "trace_basis": trace_basis,
            }
        )

    return {"cell_plans": cell_plans, "edge_plans": edge_plans}


def _get_transfer_plan(target_solver, source_solver) -> dict[str, list[dict[str, np.ndarray]]]:
    cache = getattr(target_solver, "_transfer_plan_cache", None)
    if cache is None:
        cache = {}
        target_solver._transfer_plan_cache = cache
    key = _transfer_plan_key(target_solver, source_solver)
    plan = cache.get(key)
    if plan is None:
        plan = _build_transfer_plan(target_solver, source_solver)
        cache[key] = plan
    return plan


def _evaluate_scalar_transfer_values(
    coeffs: np.ndarray,
    source_dofs: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    return np.sum(coeffs[source_dofs] * basis, axis=1)


def _evaluate_vector_dg_transfer_values(
    coeffs: np.ndarray,
    source_dofs: np.ndarray,
    basis: np.ndarray,
    source_scalar_dim: int,
) -> np.ndarray:
    gathered = coeffs[source_dofs]
    return np.column_stack(
        [
            np.sum(gathered[:, :source_scalar_dim] * basis, axis=1),
            np.sum(gathered[:, source_scalar_dim:] * basis, axis=1),
        ]
    )


def _evaluate_rt_transfer_values(
    coeffs: np.ndarray,
    source_dofs: np.ndarray,
    eval_matrices: np.ndarray,
) -> np.ndarray:
    return np.einsum("pij,pj->pi", eval_matrices, coeffs[source_dofs], optimize=True)


def _project_rt_transfer_from_values(
    solver,
    q: np.ndarray,
    source_coeffs: np.ndarray,
    projection_source_dofs: list[np.ndarray],
    projection_eval_matrices: list[np.ndarray],
) -> None:
    load = np.zeros(solver.q_layout.V_G.stop - solver.q_layout.V_G.start, dtype=float)
    for cell, data in enumerate(solver.cell_data):
        values_phys = _evaluate_rt_transfer_values(
            source_coeffs,
            projection_source_dofs[cell],
            projection_eval_matrices[cell],
        )
        local_load = np.zeros(solver.rt_dim, dtype=float)
        for q_idx, weight in enumerate(data.volume_weights):
            local_load += weight * (data.rt_values[q_idx] @ values_phys[q_idx])
        scatter_vector(
            load,
            solver.rt_full_dofs[cell],
            local_load,
            transform=data.rt_transform,
        )
    mass = solver.M_q[solver.q_layout.V_G, solver.q_layout.V_G]
    q[solver.q_layout.V_G] = np.linalg.solve(mass, load)


def w_vector_from_state(solver, state: MemoState) -> np.ndarray:
    w = np.zeros(solver.num_w_dofs, dtype=float)
    w[solver.w_layout.U_G] = state.U_G
    w[solver.w_layout.U_L] = state.U_L
    return w


def vector_from_state(solver, state: MemoState) -> np.ndarray:
    q = np.zeros(solver.num_q_dofs, dtype=float)
    q[solver.q_layout.P] = state.P
    q[solver.q_layout.S] = state.S
    q[solver.q_layout.V_G] = state.V_G
    q[solver.q_layout.V_S] = state.V_S
    q[solver.q_layout.T] = state.T
    return q


def state_from_q_vector(
    solver,
    q: np.ndarray,
    *,
    U_G: np.ndarray | None = None,
    U_L: np.ndarray | None = None,
) -> MemoState:
    P, S, V_G, V_S, T = split_q(solver, q)
    if U_G is None or U_L is None:
        reconstructed = reconstruct_w(solver, q)
        U_G = reconstructed[solver.w_layout.U_G]
        U_L = reconstructed[solver.w_layout.U_L]
    return MemoState(
        P=P.copy(),
        S=S.copy(),
        V_G=V_G.copy(),
        V_S=V_S.copy(),
        T=T.copy(),
        U_G=np.asarray(U_G, dtype=float).copy(),
        U_L=np.asarray(U_L, dtype=float).copy(),
    )


def _set_current_state_from_q(solver, q: np.ndarray) -> MemoState:
    state = state_from_q_vector(solver, q)
    solver.current_q = q.copy()
    solver.current_w = w_vector_from_state(solver, state)
    return state


def residual_array(solver, q: np.ndarray | None = None) -> np.ndarray:
    if q is None:
        if solver.current_q is None:
            raise RuntimeError("No current solution available")
        q = solver.current_q
    return _residual_array_from_q(solver, q, include_source=True)


def _residual_array_from_q(solver, q: np.ndarray, *, include_source: bool) -> np.ndarray:
    q_residual = (
        assemble_forced_nonlinear_q_residual(solver, q)
        if include_source
        else assemble_nonlinear_q_vector(solver, q)
    )
    w = reconstruct_w_from_nonlinear_q(solver, q_residual)
    reduced_q = q_residual + solver.B.T @ w
    reduced_w = solver.ell - solver.B @ q
    return np.concatenate([reduced_q, reduced_w])


def solution_array(solver) -> np.ndarray:
    if solver.current_q is None:
        raise RuntimeError("Call solve() first")
    return solver.current_q.copy()


def q_norm(solver, q: np.ndarray) -> float:
    return float(np.sqrt(max(q @ solver.M_q @ q, 0.0)))


def _termination_flags(
    solver,
    *,
    residual_norm: float,
    step_norm: float,
    state_norm: float,
) -> tuple[bool, bool]:
    residual_converged = residual_norm < solver.residual_tol
    step_converged = step_norm <= solver.step_tol * state_norm
    return residual_converged, step_converged


def _termination_status(
    solver,
    *,
    residual_norm: float,
    step_norm: float,
    state_norm: float,
) -> tuple[bool, str | None, bool, bool]:
    residual_converged, step_converged = _termination_flags(
        solver,
        residual_norm=residual_norm,
        step_norm=step_norm,
        state_norm=state_norm,
    )
    criterion = solver.termination_criterion
    if criterion == "residual_only":
        should_stop = residual_converged
        reason = "residual" if residual_converged else None
    elif criterion == "residual_and_step":
        should_stop = residual_converged and step_converged
        reason = "residual_and_step" if should_stop else None
    else:
        should_stop = residual_converged or step_converged
        if residual_converged and step_converged:
            reason = "residual_and_step"
        elif residual_converged:
            reason = "residual"
        elif step_converged:
            reason = "step"
        else:
            reason = None
    return should_stop, reason, residual_converged, step_converged


def fraction_to_boundary_scale(solver, q: np.ndarray, dq: np.ndarray) -> float:
    alpha = 1.0
    for slc, lower, upper in (
        (solver.q_layout.P, solver.P_gw + solver.pressure_floor, None),
        (solver.q_layout.S, solver.saturation_floor, 1.0 - solver.saturation_floor),
        (solver.q_layout.T, solver.saturation_floor, 1.0 - solver.saturation_floor),
    ):
        current = q[slc]
        step = dq[slc]
        if lower is not None:
            mask = step < 0.0
            if np.any(mask):
                alpha = min(alpha, float(np.min(0.99 * (current[mask] - lower) / (-step[mask]))))
        if upper is not None:
            mask = step > 0.0
            if np.any(mask):
                alpha = min(alpha, float(np.min(0.99 * (upper - current[mask]) / step[mask])))
    return max(0.0, min(1.0, alpha))


def outlet_coupling_min(solver, q: np.ndarray) -> float:
    _, _, V_G, _, T = split_q(solver, q)
    min_value = np.inf
    for cell, data in enumerate(solver.cell_data):
        V_G_loc = local_coeffs(solver, V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)
        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            rt_trace = data.outlet_rt_traces[int(global_edge)]
            trace_basis = data.outlet_trace_basis[int(global_edge)]
            T_loc = T[solver.trace_local_dofs(int(global_edge))]
            for q_idx in range(len(trace_basis)):
                T_q = float(trace_basis[q_idx] @ T_loc)
                lambda_l_q = float(lambda_l_and_s(solver, T_q)[0])
                value = solver.K_L[1, 1] * lambda_l_q * float(rt_trace[q_idx] @ V_G_loc)
                min_value = min(min_value, value)
    return float(min_value)


def state_margins(solver, q: np.ndarray) -> dict[str, float]:
    return {
        "pressure_gap_min": float(np.min(q[solver.q_layout.P] - solver.P_gw)),
        "saturation_min": float(np.min(q[solver.q_layout.S])),
        "saturation_max_margin": float(np.min(1.0 - q[solver.q_layout.S])),
        "trace_min": float(np.min(q[solver.q_layout.T])) if solver.space_dimensions["T"] else np.inf,
        "trace_max_margin": float(np.min(1.0 - q[solver.q_layout.T])) if solver.space_dimensions["T"] else np.inf,
        "outlet_coupling_min": outlet_coupling_min(solver, q) if solver.space_dimensions["T"] else np.inf,
    }


def state_is_admissible(solver, q: np.ndarray) -> bool:
    margins = state_margins(solver, q)
    return (
        margins["pressure_gap_min"] > solver.pressure_floor
        and margins["saturation_min"] > solver.saturation_floor
        and margins["saturation_max_margin"] > solver.saturation_floor
        and margins["trace_min"] > solver.saturation_floor
        and margins["trace_max_margin"] > solver.saturation_floor
        and margins["outlet_coupling_min"] >= -1.0e-10
    )


def _parameter_update_diagnostics(
    estimates: ParameterEstimates,
    *,
    theta: float,
    mu: float,
    nu: float | None,
    rho: float,
    sigma_theta: float,
    theta_previous: float,
    theta_increment: float,
    mu_margin_eps: float = _MU_MARGIN_EPS,
) -> dict[str, float | bool | None]:
    c_lgamma_sq = float(estimates.C_LGamma * estimates.C_LGamma)
    default_liquid_margin = float(estimates.gamma_S - estimates.eta_T * c_lgamma_sq)
    effective_eta_t = max(float(estimates.eta_T) - float(mu), 0.0)
    effective_liquid_margin = float(estimates.gamma_S - effective_eta_t * c_lgamma_sq)
    theta_bound_g = np.inf
    theta_bound_s = np.inf
    if estimates.B_G > 0.0:
        theta_bound_g = float(sigma_theta * estimates.gamma_G / estimates.B_G)
    if estimates.B_S > 0.0:
        theta_bound_s = float(sigma_theta * effective_liquid_margin / estimates.B_S)
    theta_bar = float(max(0.0, min(1.0, theta_bound_g, theta_bound_s)))
    theta_increment_cap = float(min(theta_previous + theta_increment, 1.0))
    m_s_theta = float(effective_liquid_margin - theta * estimates.B_S)
    full_newton_liquid_margin = float(effective_liquid_margin - estimates.B_S)
    mu_activated = bool(mu > mu_margin_eps)
    mu_saturated = bool(estimates.eta_T > 0.0 and mu >= float(estimates.eta_T) - mu_margin_eps)
    delta_g = float(estimates.gamma_G - theta * estimates.B_G)
    delta_tilde_s_nu: float | None = None
    delta_trace_penalty: float | None = None
    if nu is not None:
        delta_trace_penalty = float((1.0 - float(rho)) * float(nu))
        if float(nu) > mu_margin_eps and float(rho) > mu_margin_eps:
            delta_tilde_s_nu = float(
                effective_liquid_margin
                - theta * estimates.B_S
                - (float(estimates.M_Gamma) ** 2) * c_lgamma_sq / (4.0 * float(rho) * float(nu))
            )
    theorem_hypotheses_satisfied = bool(
        delta_tilde_s_nu is not None
        and delta_trace_penalty is not None
        and delta_g > 0.0
        and delta_tilde_s_nu > 0.0
        and delta_trace_penalty > 0.0
    )
    return {
        "default_liquid_margin": default_liquid_margin,
        "effective_liquid_margin": effective_liquid_margin,
        "effective_eta_T": effective_eta_t,
        "theta_bound_g": float(theta_bound_g),
        "theta_bound_s": float(theta_bound_s),
        "theta_bar": theta_bar,
        "theta_increment_cap": theta_increment_cap,
        "m_S_theta": m_s_theta,
        "m_S_theta_safe": float(max(m_s_theta, mu_margin_eps)),
        "full_newton_liquid_margin": full_newton_liquid_margin,
        "full_newton_liquid_margin_safe": float(max(full_newton_liquid_margin, mu_margin_eps)),
        "mu_activated": mu_activated,
        "mu_saturated": mu_saturated,
        "delta_G": delta_g,
        "delta_tilde_S_nu": delta_tilde_s_nu,
        "delta_trace_penalty": delta_trace_penalty,
        "theorem_hypotheses_satisfied": theorem_hypotheses_satisfied,
    }


def _theory_guided_parameter_update(
    estimates: ParameterEstimates,
    *,
    sigma_theta: float,
    rho: float,
    theta_previous: float,
    theta_increment: float,
    mu_min: float,
    nu_min: float,
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
    mu_margin_eps: float = _MU_MARGIN_EPS,
) -> tuple[IterationParameters, dict[str, float | bool]]:
    c_lgamma_sq = float(estimates.C_LGamma * estimates.C_LGamma)
    default_liquid_margin = float(estimates.gamma_S - estimates.eta_T * c_lgamma_sq)
    auto_mu = 0.0
    if default_liquid_margin <= 0.0 and c_lgamma_sq > 0.0:
        auto_mu = min(
            float(estimates.eta_T),
            max(
                0.0,
                float(estimates.eta_T) - (float(estimates.gamma_S) - mu_margin_eps) / c_lgamma_sq,
            ),
        )
    mu = max(float(mu_min), auto_mu)
    if mu_fixed is not None:
        mu = float(mu_fixed)
    diagnostics = _parameter_update_diagnostics(
        estimates,
        theta=0.0,
        mu=mu,
        nu=None,
        rho=rho,
        sigma_theta=sigma_theta,
        theta_previous=theta_previous,
        theta_increment=theta_increment,
        mu_margin_eps=mu_margin_eps,
    )
    theta_bar = float(diagnostics["theta_bar"])
    theta = min(theta_bar, float(diagnostics["theta_increment_cap"]))
    if theta_fixed is not None:
        theta = float(theta_fixed)
    full_newton_liquid_margin = float(diagnostics["full_newton_liquid_margin"])
    nu_targets_full_newton = full_newton_liquid_margin > mu_margin_eps
    if nu_targets_full_newton:
        nu_sizing_theta = 1.0
        nu_margin = float(diagnostics["full_newton_liquid_margin_safe"])
    else:
        # If the first-attempt full Newton margin is already nonpositive, sizing
        # nu against that vanishing denominator makes the regularization
        # astronomically large and stalls the safeguarded solve. In that regime
        # fall back to the requested memo theta and its admissible liquid margin.
        nu_sizing_theta = float(theta)
        nu_margin = float(diagnostics["m_S_theta_safe"])
    rho_safe = max(float(rho), mu_margin_eps)
    nu = max(
        float(nu_min),
        (nu_sizing_theta * estimates.M_Gamma) ** 2 * c_lgamma_sq / (4.0 * rho_safe * nu_margin),
    )
    if nu_fixed is not None:
        nu = float(nu_fixed)
    params = IterationParameters(theta=float(theta), mu=float(mu), nu=float(nu))
    diagnostics = _parameter_update_diagnostics(
        estimates,
        theta=params.theta,
        mu=params.mu,
        nu=params.nu,
        rho=rho,
        sigma_theta=sigma_theta,
        theta_previous=theta_previous,
        theta_increment=theta_increment,
        mu_margin_eps=mu_margin_eps,
    )
    diagnostics["nu_sizing_theta"] = float(nu_sizing_theta)
    diagnostics["nu_targets_full_newton"] = bool(nu_targets_full_newton)
    return params, diagnostics


def select_iteration_parameters(
    solver,
    q: np.ndarray,
    *,
    theta_previous: float,
) -> IterationParameters:
    estimates = compute_parameter_estimates(solver, q)
    solver.latest_estimates = estimates
    if callable(solver.parameter_update):
        payload = solver.parameter_update(solver, q, estimates, theta_previous)
        params = IterationParameters(
            theta=float(payload["theta"]),
            mu=float(payload["mu"]),
            nu=float(payload["nu"]),
        )
        solver.latest_parameter_diagnostics = _parameter_update_diagnostics(
            estimates,
            theta=params.theta,
            mu=params.mu,
            nu=params.nu,
            rho=solver.rho,
            sigma_theta=solver.sigma_theta,
            theta_previous=theta_previous,
            theta_increment=solver.theta_increment,
        )
        solver.latest_requested_parameters = params
        solver.latest_parameters = params
        return params

    if solver.parameter_update == "fixed":
        params = IterationParameters(
            theta=solver.theta_fixed if solver.theta_fixed is not None else theta_previous,
            mu=solver.mu_fixed if solver.mu_fixed is not None else solver.mu_min,
            nu=solver.nu_fixed if solver.nu_fixed is not None else solver.nu_min,
        )
        solver.latest_parameter_diagnostics = _parameter_update_diagnostics(
            estimates,
            theta=params.theta,
            mu=params.mu,
            nu=params.nu,
            rho=solver.rho,
            sigma_theta=solver.sigma_theta,
            theta_previous=theta_previous,
            theta_increment=solver.theta_increment,
        )
        solver.latest_requested_parameters = params
        solver.latest_parameters = params
        return params

    params, diagnostics = _theory_guided_parameter_update(
        estimates,
        sigma_theta=solver.sigma_theta,
        rho=solver.rho,
        theta_previous=theta_previous,
        theta_increment=solver.theta_increment,
        mu_min=solver.mu_min,
        nu_min=solver.nu_min,
        theta_fixed=solver.theta_fixed,
        mu_fixed=solver.mu_fixed,
        nu_fixed=solver.nu_fixed,
    )
    solver.latest_parameter_diagnostics = diagnostics
    solver.latest_requested_parameters = params
    solver.latest_parameters = params
    return params


def _full_newton_parameters(requested: IterationParameters) -> IterationParameters:
    return IterationParameters(theta=1.0, mu=float(requested.mu), nu=float(requested.nu))

def _project_rt_field_from_constant_physical_vector(
    solver,
    q: np.ndarray,
    vector: np.ndarray,
) -> None:
    vector = np.asarray(vector, dtype=float)
    load = np.zeros(solver.q_layout.V_G.stop - solver.q_layout.V_G.start, dtype=float)
    for cell, data in enumerate(solver.cell_data):
        local_load = np.zeros(solver.rt_dim, dtype=float)
        for q_idx, weight in enumerate(data.volume_weights):
            local_load += weight * (data.rt_values[q_idx] @ vector)
        scatter_vector(
            load,
            solver.rt_full_dofs[cell],
            local_load,
            transform=data.rt_transform,
        )
    mass = solver.M_q[solver.q_layout.V_G, solver.q_layout.V_G]
    q[solver.q_layout.V_G] = np.linalg.solve(mass, load)


def make_initial_state(solver) -> MemoState:
    q = np.zeros(solver.num_q_dofs, dtype=float)
    for cell, data in enumerate(solver.cell_data):
        nodal_points = solver.scalar_element.points
        physical_points = np.array(
            [
                data.vertices[0] * (1.0 - xi - eta) + data.vertices[1] * xi + data.vertices[2] * eta
                for xi, eta in nodal_points
            ],
            dtype=float,
        )
        P_values = solver.P_in - physical_points[:, 1] * (solver.P_in - solver.P_out)
        S_values = np.clip(
            1.0 - solver.delta_s - 0.3 * physical_points[:, 1],
            solver.saturation_floor,
            1.0 - solver.saturation_floor,
        )
        q[solver.q_layout.P.start + solver.scalar_cell_dofs[cell]] = P_values
        q[solver.q_layout.S.start + solver.s_cell_dofs[cell]] = S_values
        q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell][: solver.scalar_dim]] = 0.0
        q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell][solver.scalar_dim :]] = 0.3

    for edge_index, edge in enumerate(solver.mesh.outlet_edges):
        edge_vertices = solver.mesh.coordinates[solver.mesh.edges[edge]]
        y = edge_vertices[0, 1]
        T_values = np.clip(
            1.0 - solver.delta_s - 0.3 * y,
            solver.saturation_floor,
            1.0 - solver.saturation_floor,
        )
        q[solver.q_layout.T.start + solver.trace_edge_dofs[edge_index]] = T_values

    _project_rt_field_from_constant_physical_vector(
        solver,
        q,
        np.array([0.0, solver.P_in - solver.P_out], dtype=float),
    )
    return state_from_q_vector(solver, q)


def find_cell(solver, point: np.ndarray) -> int:
    tol = 1.0e-10
    _ensure_trifinder(solver)
    cell = int(solver._trifinder(float(point[0]), float(point[1])))
    if cell >= 0:
        bary = _barycentric_coordinates(solver.mesh.coordinates[solver.mesh.cells[cell]], point)
        if np.all(bary > tol):
            return cell
        resolved = _resolve_point_via_local_adjacency(solver, point, cell, bary, tol)
        if resolved is not None:
            return resolved[0]

    for cell, vertices in enumerate(solver.mesh.cells):
        bary = _barycentric_coordinates(solver.mesh.coordinates[vertices], point)
        if np.all(bary >= -tol):
            return cell
    raise ValueError(f"Point {point} is not inside the mesh")


def evaluate_scalar_field(solver, coeffs: np.ndarray, point: np.ndarray) -> float:
    cell = find_cell(solver, point)
    vertices = solver.mesh.coordinates[solver.mesh.cells[cell]]
    bary = _barycentric_coordinates(vertices, point)
    xi = np.array([bary[1], bary[2]], dtype=float)
    tab = solver.scalar_element.tabulate(0, xi.reshape(1, 2))[0, 0, :, 0]
    return float(tab @ coeffs[solver.scalar_cell_dofs[cell]])


def evaluate_vector_dg_field(solver, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
    cell = find_cell(solver, point)
    vertices = solver.mesh.coordinates[solver.mesh.cells[cell]]
    bary = _barycentric_coordinates(vertices, point)
    xi = np.array([bary[1], bary[2]], dtype=float)
    tab = solver.scalar_element.tabulate(0, xi.reshape(1, 2))[0, 0, :, 0]
    local = coeffs[solver.vector_cell_dofs[cell]]
    return np.array(
        [
            float(tab @ local[: solver.scalar_dim]),
            float(tab @ local[solver.scalar_dim :]),
        ],
        dtype=float,
    )


def evaluate_rt_field(solver, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
    cell = find_cell(solver, point)
    vertices = solver.mesh.coordinates[solver.mesh.cells[cell]]
    bary = _barycentric_coordinates(vertices, point)
    xi = np.array([bary[1], bary[2]], dtype=float)
    ref_val = solver.rt_element.tabulate(0, xi.reshape(1, 2))[0, 0]
    data = solver.cell_data[cell]
    coeff_loc = local_coeffs(solver, coeffs, solver.rt_full_dofs[cell], transform=data.rt_transform)
    phys_basis = np.einsum(
        "ab,ib->ia",
        np.column_stack([vertices[1] - vertices[0], vertices[2] - vertices[0]]) / data.detJ,
        ref_val,
    )
    return phys_basis.T @ coeff_loc


def evaluate_wall_rt_field(solver, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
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


def evaluate_trace_field(solver, coeffs: np.ndarray, x_coord: float) -> float:
    for edge_index, edge in enumerate(solver.mesh.outlet_edges):
        v0, v1 = solver.mesh.coordinates[solver.mesh.edges[edge]]
        xmin = min(v0[0], v1[0]) - 1.0e-10
        xmax = max(v0[0], v1[0]) + 1.0e-10
        if xmin <= x_coord <= xmax:
            t = (x_coord - v0[0]) / (v1[0] - v0[0]) if abs(v1[0] - v0[0]) > 1.0e-14 else 0.0
            basis = solver.trace_element.tabulate(0, np.array([[t]], dtype=float))[0, 0, :, 0]
            return float(basis @ coeffs[solver.trace_edge_dofs[edge_index]])
    raise ValueError(f"x={x_coord} is not on the outlet")


def transfer_wall_rt_field(target_solver, source_solver, coeffs: np.ndarray) -> np.ndarray:
    transferred = np.zeros(target_solver.num_rt_wall_dofs, dtype=float)
    for cell, data in enumerate(target_solver.cell_data):
        rt_points = _triangle_reference_points(data.vertices, target_solver.rt_element.points)
        values_ref = []
        J = np.column_stack([data.vertices[1] - data.vertices[0], data.vertices[2] - data.vertices[0]])
        target_pullback = data.detJ * np.linalg.inv(J)
        for point in rt_points:
            value_phys = evaluate_wall_rt_field(source_solver, coeffs, point)
            values_ref.append(target_pullback @ value_phys)
        values_ref = np.asarray(values_ref, dtype=float).reshape(-1)
        local_rt = target_solver.rt_interp @ values_ref
        transformed = np.linalg.solve(data.rt_transform, local_rt)
        scatter_vector(transferred, target_solver.rt_wall_dofs[cell], transformed)
    return transferred


def _transfer_state_from_pointwise(solver, source_solver, source_state: MemoState) -> MemoState:
    q = np.zeros(solver.num_q_dofs, dtype=float)
    projection_source_dofs: list[np.ndarray] = []
    projection_eval_matrices: list[np.ndarray] = []
    for cell, data in enumerate(solver.cell_data):
        physical_points = np.array(
            [
                data.vertices[0] * (1.0 - xi - eta) + data.vertices[1] * xi + data.vertices[2] * eta
                for xi, eta in solver.scalar_element.points
            ],
            dtype=float,
        )
        P_vals = np.array([source_solver.evaluate_scalar_field(source_state.P, pt) for pt in physical_points])
        S_vals = np.array([source_solver.evaluate_scalar_field(source_state.S, pt) for pt in physical_points])
        V_S_vals = np.array([source_solver.evaluate_vector_dg_field(source_state.V_S, pt) for pt in physical_points])
        q[solver.q_layout.P.start + solver.scalar_cell_dofs[cell]] = P_vals
        q[solver.q_layout.S.start + solver.s_cell_dofs[cell]] = S_vals
        q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell][: solver.scalar_dim]] = V_S_vals[:, 0]
        q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell][solver.scalar_dim :]] = V_S_vals[:, 1]

        rt_projection_points = _triangle_reference_points(
            data.vertices,
            solver.volume_points,
        )
        source_dofs, eval_matrices = _build_rt_physical_value_plan(
            source_solver,
            rt_projection_points,
        )
        projection_source_dofs.append(source_dofs)
        projection_eval_matrices.append(eval_matrices)

    _project_rt_transfer_from_values(
        solver,
        q,
        source_state.V_G,
        projection_source_dofs,
        projection_eval_matrices,
    )

    for edge_index, edge in enumerate(solver.mesh.outlet_edges):
        v0, v1 = solver.mesh.coordinates[solver.mesh.edges[edge]]
        x_points = v0[0] + (v1[0] - v0[0]) * solver.trace_element.points[:, 0]
        T_vals = np.array([source_solver.evaluate_trace_field(source_state.T, x) for x in x_points], dtype=float)
        q[solver.q_layout.T.start + solver.trace_edge_dofs[edge_index]] = T_vals
    U_G = transfer_wall_rt_field(solver, source_solver, source_state.U_G)
    U_L = transfer_wall_rt_field(solver, source_solver, source_state.U_L)
    return state_from_q_vector(solver, q, U_G=U_G, U_L=U_L)


def transfer_state_exact_from(solver, source_solver, source_state: MemoState) -> MemoState:
    plan = _get_transfer_plan(solver, source_solver)
    q = np.zeros(solver.num_q_dofs, dtype=float)

    for cell, cell_plan in enumerate(plan["cell_plans"]):
        P_vals = _evaluate_scalar_transfer_values(
            source_state.P,
            cell_plan["scalar_source_dofs"],
            cell_plan["scalar_basis"],
        )
        S_vals = _evaluate_scalar_transfer_values(
            source_state.S,
            cell_plan["scalar_source_dofs"],
            cell_plan["scalar_basis"],
        )
        V_S_vals = _evaluate_vector_dg_transfer_values(
            source_state.V_S,
            cell_plan["vector_source_dofs"],
            cell_plan["scalar_basis"],
            source_solver.scalar_dim,
        )

        q[solver.q_layout.P.start + solver.scalar_cell_dofs[cell]] = P_vals
        q[solver.q_layout.S.start + solver.s_cell_dofs[cell]] = S_vals
        q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell][: solver.scalar_dim]] = V_S_vals[:, 0]
        q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell][solver.scalar_dim :]] = V_S_vals[:, 1]

    _project_rt_transfer_from_values(
        solver,
        q,
        source_state.V_G,
        [cell_plan["rt_projection_source_dofs"] for cell_plan in plan["cell_plans"]],
        [cell_plan["rt_projection_eval_matrices"] for cell_plan in plan["cell_plans"]],
    )

    for edge_index, edge_plan in enumerate(plan["edge_plans"]):
        T_vals = _evaluate_scalar_transfer_values(
            source_state.T,
            edge_plan["source_trace_dofs"],
            edge_plan["trace_basis"],
        )
        q[solver.q_layout.T.start + solver.trace_edge_dofs[edge_index]] = T_vals

    U_G = transfer_wall_rt_field(solver, source_solver, source_state.U_G)
    U_L = transfer_wall_rt_field(solver, source_solver, source_state.U_L)
    return state_from_q_vector(solver, q, U_G=U_G, U_L=U_L)


def transfer_state_from(solver, source_solver, source_state: MemoState) -> MemoState:
    return transfer_state_exact_from(solver, source_solver, source_state)


def compute_dimensionless_outlet_velocities(solver, U_G: np.ndarray, U_L: np.ndarray) -> None:
    solver.Ug_out = float(solver.outlet_flux_vector @ U_G)
    solver.Ul_out = float(solver.outlet_flux_vector_l @ U_L)


def compute_s_out(solver, T: np.ndarray) -> None:
    solver.s_out = float(solver.outlet_trace_integral @ T)


def current_iteration_controls(solver) -> IterationControls:
    if solver.latest_parameters is not None:
        return IterationControls(
            theta=float(solver.latest_parameters.theta),
            mu=float(solver.latest_parameters.mu),
            nu=float(solver.latest_parameters.nu),
        )
    return IterationControls(theta=1.0, mu=float(solver.mu_min), nu=float(solver.nu_min))


def get_mass_balance_error_mixed(solver, state: MemoState) -> None:
    gas_entering = 0.0
    liquid_source = 0.0
    for cell, data in enumerate(solver.cell_data):
        P_loc = state.P[solver.scalar_cell_dofs[cell]]
        if not solver.mesh.active_cells[cell]:
            continue
        for q_idx, weight in enumerate(data.volume_weights):
            P_q = float(data.scalar_values[q_idx] @ P_loc)
            F_g_q, _ = F_g(solver, P_q)
            F_l_q, _ = F_l(solver, P_q)
            gas_entering += weight * F_g_q
            liquid_source += weight * F_l_q
    bottom_flux = float(solver.bottom_flux_vector @ state.U_L)
    gas_bottom_flux = float(solver.bottom_flux_vector @ state.U_G)
    solver.Eg_mixed = (solver.Ug_out - gas_entering) / gas_entering if abs(gas_entering) > 0.0 else np.nan
    solver.El_mixed = (
        (solver.Ul_out - bottom_flux + liquid_source) / solver.Ul_out if abs(solver.Ul_out) > 0.0 else np.nan
    )
    solver.Eg_mixed_bot = gas_bottom_flux / gas_entering if abs(gas_entering) > 0.0 else np.nan


def outlet_observables(solver, state: MemoState | None = None) -> OutletObservables:
    if state is None:
        if solver.current_q is None:
            raise RuntimeError("Call solve() before requesting outlet observables")
        if solver.current_w is None:
            state = state_from_q_vector(solver, solver.current_q)
        else:
            state = state_from_q_vector(
                solver,
                solver.current_q,
                U_G=solver.current_w[solver.w_layout.U_G],
                U_L=solver.current_w[solver.w_layout.U_L],
            )
    compute_dimensionless_outlet_velocities(solver, state.U_G, state.U_L)
    compute_s_out(solver, state.T)
    get_mass_balance_error_mixed(solver, state)
    return OutletObservables(
        ug_out=float(solver.Ug_out),
        ul_out=float(solver.Ul_out),
        s_out=float(solver.s_out),
        eg_mixed=float(solver.Eg_mixed),
        el_mixed=float(solver.El_mixed),
        eg_mixed_bot=float(solver.Eg_mixed_bot),
    )


def solver_diagnostics(solver, state: MemoState | None = None) -> dict[str, float | int | str | bool | None]:
    observables = outlet_observables(solver, state=state)
    controls = current_iteration_controls(solver)
    requested = getattr(solver, "latest_requested_parameters", None)
    theta_requested = controls.theta if requested is None else float(requested.theta)
    termination_reason = None
    if solver.iteration_history:
        theta_requested = float(solver.iteration_history[-1].get("theta_requested", theta_requested))
        termination_reason = solver.iteration_history[-1].get("stop_reason")
    final_residual = np.nan
    if solver.current_q is not None:
        final_residual = float(np.linalg.norm(residual_array(solver)))
    used_full_newton = any(
        entry.get("linearization") in {"full_newton", "gateaux_fallback"}
        for entry in solver.iteration_history
    )
    used_memo_fallback = any(
        entry.get("linearization") in {"memo_fallback", "memo"}
        for entry in solver.iteration_history
    )
    diagnostics = {
        "backend": "memo_reference_petsc2d",
        "implementation_backend": getattr(solver, "memo_implementation_backend", "reference"),
        "theta": controls.theta,
        "theta_requested": theta_requested,
        "mu": controls.mu,
        "nu": controls.nu,
        "iteration_count": len(solver.iteration_history),
        "adaptive_iteration_count": len(solver.adaptive_iteration_history),
        "final_residual": final_residual,
        "termination_criterion": solver.termination_criterion,
        "termination_reason": termination_reason,
        "snes_reason": None,
        "used_full_newton": used_full_newton,
        "used_memo_fallback": used_memo_fallback,
        "fallback_to_full_newton": used_full_newton,
        "fallback_to_memo": used_memo_fallback,
        **observables.as_dict(),
    }
    if solver.latest_parameter_diagnostics:
        diagnostics.update(solver.latest_parameter_diagnostics)
    if solver.latest_linear_solve_diagnostics:
        diagnostics.update(solver.latest_linear_solve_diagnostics)
    source_scale = getattr(solver, "memo_manufactured_source_scale", None)
    if source_scale is not None:
        diagnostics["manufactured_source_scale"] = float(source_scale)
    stage_history = getattr(solver, "memo_manufactured_stage_history", None)
    if stage_history is not None:
        diagnostics["manufactured_stage_count"] = len(stage_history)
    return diagnostics


def backtracking_search(
    solver,
    q: np.ndarray,
    delta_q: np.ndarray,
    residual_norm: float,
    *,
    iteration: int,
    params: IterationParameters,
    linearization: str,
    parameter_diagnostics: dict[str, float | bool] | None = None,
) -> tuple[bool, np.ndarray | None, float | None, float | None, int, bool]:
    alpha = fraction_to_boundary_scale(solver, q, delta_q)
    rejection = 0
    best_q: np.ndarray | None = None
    best_alpha: float | None = None
    best_residual = residual_norm
    best_rejection = 0

    while alpha >= solver.min_alpha:
        q_trial = q + alpha * delta_q
        trial_residual = float(np.linalg.norm(residual_array(solver, q_trial)))
        admissible = state_is_admissible(solver, q_trial)
        decreased = admissible and trial_residual < best_residual - 1.0e-14 * max(1.0, residual_norm)
        armijo_ok = admissible and trial_residual <= (1.0 - solver.armijo * alpha) * residual_norm
        if decreased:
            best_q = q_trial
            best_alpha = alpha
            best_residual = trial_residual
            best_rejection = rejection
        if armijo_ok:
            return True, q_trial, alpha, trial_residual, rejection, True
        solver.adaptive_iteration_history.append(
            {
                "iteration": iteration,
                "rejection": rejection,
                "alpha": alpha,
                "accepted": False,
                "admissible": admissible,
                "residual": trial_residual,
                "theta": params.theta,
                "mu": params.mu,
                "nu": params.nu,
                "linearization": linearization,
                "armijo_satisfied": False,
                **_iteration_context_diagnostics(solver),
                **(parameter_diagnostics or {}),
            }
        )
        alpha *= solver.line_search_beta
        rejection += 1

    if best_q is not None and best_alpha is not None:
        return True, best_q, best_alpha, best_residual, best_rejection, False
    return False, None, None, None, rejection, False


def _assemble_gateaux_fallback_system(solver, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gateaux_q = assemble_gateaux_matrix(solver, q)
    rhs_q = -assemble_nonlinear_q_vector(solver, q)
    rhs_w = solver.ell - solver.B @ q
    saddle = np.zeros((solver.num_dofs, solver.num_dofs), dtype=float)
    saddle[: solver.num_q_dofs, : solver.num_q_dofs] = gateaux_q
    saddle[: solver.num_q_dofs, solver.num_q_dofs :] = solver.B.T
    saddle[solver.num_q_dofs :, : solver.num_q_dofs] = solver.B
    rhs = np.concatenate([rhs_q, rhs_w])
    return saddle, rhs


def _dense_saddle_factory_for_current_implementation(solver, q: np.ndarray, params: IterationParameters):
    linear_backend = getattr(solver, "memo_linear_solver_backend", "dense")
    if linear_backend not in ("sparse", "iterative"):
        return None
    if not bool(getattr(solver, "memo_allow_dense_fallback", True)):
        return None

    def _assemble_dense_saddle() -> np.ndarray:
        requested_implementation = getattr(solver, "memo_requested_implementation_backend", "reference")
        if requested_implementation == "reference":
            return assemble_saddle_system_dense(solver, q, params)[0]

        original_linear_backend = linear_backend
        try:
            solver.memo_linear_solver_backend = "dense"
            dense_saddle, _ = assemble_saddle_system(solver, q, params)
        finally:
            solver.memo_linear_solver_backend = original_linear_backend

        if not isinstance(dense_saddle, np.ndarray):
            raise RuntimeError(
                "Implementation-aware dense fallback did not return a dense matrix "
                f"for backend {requested_implementation!r}."
            )
        return dense_saddle

    return _assemble_dense_saddle


def _attempt_linearized_step(
    solver,
    q: np.ndarray,
    residual_norm: float,
    *,
    iteration: int,
    params: IterationParameters,
    linearization: str,
    parameter_diagnostics: dict[str, float | bool] | None = None,
) -> _LinearizedStepResult:
    saddle, rhs = assemble_saddle_system(solver, q, params)
    solution = solve_linear_system(
        solver,
        saddle,
        rhs,
        dense_fallback_factory=_dense_saddle_factory_for_current_implementation(solver, q.copy(), params),
    )
    linear_solve_diagnostics = dict(solver.latest_linear_solve_diagnostics or {})
    delta_q = solution[: solver.num_q_dofs]
    linear_w = solution[solver.num_q_dofs :]
    accepted, q_new, alpha, new_residual, rejection, armijo_satisfied = backtracking_search(
        solver,
        q,
        delta_q,
        residual_norm,
        iteration=iteration,
        params=params,
        linearization=linearization,
        parameter_diagnostics=parameter_diagnostics,
    )
    return _LinearizedStepResult(
        accepted=accepted,
        q_new=q_new,
        alpha=alpha,
        new_residual=new_residual,
        rejection=rejection,
        armijo_satisfied=armijo_satisfied,
        solution=solution,
        delta_q=delta_q,
        linear_w=linear_w,
        params=params,
        linearization=linearization,
        parameter_diagnostics=dict(parameter_diagnostics or {}),
        linear_solve_diagnostics=linear_solve_diagnostics,
    )


def _solve_current_implementation(solver, initial_guess: MemoState | None = None) -> MemoState:
    _validate_live_implementation_backend(solver)
    solver.assemble()
    q = vector_from_state(solver, initial_guess) if initial_guess is not None else vector_from_state(solver, make_initial_state(solver))
    if not state_is_admissible(solver, q):
        raise RuntimeError("Initial guess is not admissible for the memo iteration")

    solver.iteration_history = []
    solver.adaptive_iteration_history = []
    solver.latest_parameter_diagnostics = None
    solver.latest_linear_solve_diagnostics = None
    theta_previous = solver.theta_initial
    _set_current_state_from_q(solver, q)
    residual_norm = float(np.linalg.norm(residual_array(solver, q)))
    if residual_norm < solver.residual_tol:
        state = _set_current_state_from_q(solver, q)
        compute_dimensionless_outlet_velocities(solver, state.U_G, state.U_L)
        compute_s_out(solver, state.T)
        get_mass_balance_error_mixed(solver, state)
        return state

    for iteration in range(solver.max_it):
        requested_params = select_iteration_parameters(solver, q, theta_previous=theta_previous)
        requested_parameter_diagnostics = dict(solver.latest_parameter_diagnostics or {})
        full_newton_params = _full_newton_parameters(requested_params)
        full_newton_parameter_diagnostics = _parameter_update_diagnostics(
            solver.latest_estimates,
            theta=full_newton_params.theta,
            mu=full_newton_params.mu,
            nu=full_newton_params.nu,
            rho=solver.rho,
            sigma_theta=solver.sigma_theta,
            theta_previous=theta_previous,
            theta_increment=solver.theta_increment,
        )
        full_newton_step = _attempt_linearized_step(
            solver,
            q,
            residual_norm,
            iteration=iteration,
            params=full_newton_params,
            linearization="full_newton",
            parameter_diagnostics=full_newton_parameter_diagnostics,
        )
        accepted = full_newton_step.accepted
        q_new = full_newton_step.q_new
        alpha = full_newton_step.alpha
        new_residual = full_newton_step.new_residual
        rejection = full_newton_step.rejection
        armijo_satisfied = full_newton_step.armijo_satisfied
        used_params = full_newton_params
        used_solution = full_newton_step.solution
        used_delta_q = full_newton_step.delta_q
        used_linear_w = full_newton_step.linear_w
        linearization_used = "full_newton"
        used_parameter_diagnostics = dict(full_newton_parameter_diagnostics)
        used_linear_solve_diagnostics = dict(full_newton_step.linear_solve_diagnostics)
        if not accepted and requested_params.theta < 1.0:
            fallback_step = _attempt_linearized_step(
                solver,
                q,
                residual_norm,
                iteration=iteration,
                params=requested_params,
                linearization="memo_fallback",
                parameter_diagnostics=requested_parameter_diagnostics,
            )
            accepted = fallback_step.accepted
            q_new = fallback_step.q_new
            alpha = fallback_step.alpha
            new_residual = fallback_step.new_residual
            rejection = fallback_step.rejection
            armijo_satisfied = fallback_step.armijo_satisfied
            if accepted:
                used_params = requested_params
                used_solution = fallback_step.solution
                used_delta_q = fallback_step.delta_q
                used_linear_w = fallback_step.linear_w
                linearization_used = "memo_fallback"
                used_parameter_diagnostics = requested_parameter_diagnostics
                used_linear_solve_diagnostics = dict(fallback_step.linear_solve_diagnostics)
        if not accepted:
            raise RuntimeError("Backtracking line search failed to find an admissible decreasing step")

        assert q_new is not None
        assert alpha is not None
        assert new_residual is not None
        step_norm = q_norm(solver, alpha * used_delta_q)
        state_norm = max(q_norm(solver, q), 1.0)
        step_threshold = solver.step_tol * state_norm
        should_stop, stop_reason, residual_converged, step_converged = _termination_status(
            solver,
            residual_norm=new_residual,
            step_norm=step_norm,
            state_norm=state_norm,
        )
        solver.latest_requested_parameters = requested_params
        solver.latest_parameters = used_params
        solver.latest_parameter_diagnostics = dict(used_parameter_diagnostics)
        margins = state_margins(solver, q_new)
        solver.iteration_history.append(
            {
                "iteration": iteration,
                "theta": used_params.theta,
                "theta_requested": requested_params.theta,
                "mu": used_params.mu,
                "nu": used_params.nu,
                "alpha": alpha,
                "fnorm_before": residual_norm,
                "fnorm_after": new_residual,
                "step_norm": step_norm,
                "state_norm": state_norm,
                "step_threshold": step_threshold,
                "residual_converged": residual_converged,
                "step_converged": step_converged,
                "termination_criterion": solver.termination_criterion,
                "stop_reason": stop_reason,
                "rejections": rejection,
                "linear_step_norm": float(np.linalg.norm(used_solution)),
                "linear_w_norm": float(np.linalg.norm(used_linear_w)),
                "armijo_satisfied": armijo_satisfied,
                "linearization": linearization_used,
                **_iteration_context_diagnostics(solver),
                **used_parameter_diagnostics,
                **used_linear_solve_diagnostics,
                **margins,
            }
        )
        solver.adaptive_iteration_history.append(
            {
                "iteration": iteration,
                "rejection": rejection,
                "alpha": alpha,
                "accepted": True,
                "admissible": True,
                "residual": new_residual,
                "theta": used_params.theta,
                "mu": used_params.mu,
                "nu": used_params.nu,
                "linearization": linearization_used,
                "armijo_satisfied": armijo_satisfied,
                **_iteration_context_diagnostics(solver),
                **used_parameter_diagnostics,
                **used_linear_solve_diagnostics,
            }
        )
        q = q_new
        _set_current_state_from_q(solver, q)
        residual_norm = new_residual
        theta_previous = requested_params.theta
        if should_stop:
            break
    else:
        raise RuntimeError("Memo outer iteration did not converge within the iteration limit")

    state = _set_current_state_from_q(solver, q)
    compute_dimensionless_outlet_velocities(solver, state.U_G, state.U_L)
    compute_s_out(solver, state.T)
    get_mass_balance_error_mixed(solver, state)
    return state


def _validate_live_implementation_backend(solver) -> None:
    requested_implementation = getattr(solver, "memo_requested_implementation_backend", "reference")
    if requested_implementation == "reference":
        return

    if requested_implementation == "multiphenicsx":
        return

    raise NotImplementedError(
        "FLOWCELL_MEMO_IMPLEMENTATION_BACKEND="
        f"{requested_implementation} is not yet supported for live memo solves."
    )


def solve(solver, initial_guess: MemoState | None = None) -> MemoState:
    return _solve_current_implementation(solver, initial_guess=initial_guess)


__all__ = [
    "assemble_gateaux_matrix",
    "assemble_gateaux_matrix_fd",
    "backtracking_search",
    "current_iteration_controls",
    "evaluate_rt_field",
    "evaluate_wall_rt_field",
    "evaluate_scalar_field",
    "evaluate_trace_field",
    "evaluate_vector_dg_field",
    "make_initial_state",
    "outlet_observables",
    "residual_array",
    "select_iteration_parameters",
    "solution_array",
    "solve",
    "solver_diagnostics",
    "state_from_q_vector",
    "state_is_admissible",
    "state_margins",
    "_theory_guided_parameter_update",
    "transfer_state_exact_from",
    "transfer_state_from",
    "transfer_wall_rt_field",
    "vector_from_state",
    "w_vector_from_state",
]
