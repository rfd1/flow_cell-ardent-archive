"""Internal manufactured benchmark for the frozen memo linearization."""

from __future__ import annotations

from dataclasses import dataclass

import basix
import numpy as np
from petsc4py import PETSc

from flowcell.flow_cell_2d_petsc import FlowCellPETSc2D
from flowcell.memo_backend.assembly import (
    assemble_saddle_system,
    assemble_saddle_system_dense,
    local_coeffs,
    solve_linear_system,
)
from flowcell.memo_backend.constitutive import F_g, F_l, lambda_g, lambda_l_and_s
from flowcell.memo_backend.model import IterationParameters, MemoParameters, MemoState
from flowcell.memo_backend.runtime import available_sparse_factor_solvers
from flowcell.memo_backend.solve import state_from_q_vector
from flowcell.plot_convergence import compute_rate_and_plot


_P_BAR = 0.30
_S_BAR = 0.60
_FROZEN_PARAMS = IterationParameters(theta=1.0, mu=0.0, nu=0.0)


@dataclass(frozen=True)
class ManufacturedLevelResult:
    """One manufactured benchmark solve on one mesh level."""

    refinement: int
    h: float
    solver: FlowCellPETSc2D
    state: MemoState
    q: np.ndarray
    delta_q: np.ndarray
    w: np.ndarray
    rhs: np.ndarray
    residual_norm: float
    linear_solve_diagnostics: dict[str, float | int | str | bool | None]
    errors: dict[str, float]


@dataclass(frozen=True)
class ManufacturedConvergenceStudy:
    """Manufactured benchmark results across several refinement levels."""

    levels: tuple[ManufacturedLevelResult, ...]
    errors: dict[str, np.ndarray]
    slopes: dict[str, float]
    slope_errors: dict[str, float]

    @property
    def h(self) -> np.ndarray:
        return np.asarray([level.h for level in self.levels], dtype=float)


@dataclass(frozen=True)
class _FrozenLinearizedExactSolution:
    """Continuous exact fields used by the frozen manufactured benchmark."""

    K_G: np.ndarray
    K_L: np.ndarray
    P_bar: float
    S_bar: float
    lambda_g_bar: float
    lambda_l_bar: float
    lambda_s_bar: float
    F_g_bar: float
    F_l_bar: float
    F_g_prime_bar: float
    F_l_prime_bar: float

    @property
    def gas_scale(self) -> float:
        return float(self.P_bar * self.lambda_g_bar)

    @staticmethod
    def _g(x: np.ndarray) -> np.ndarray:
        return x * x * (1.0 - x) * (1.0 - x)

    @staticmethod
    def _g_prime(x: np.ndarray) -> np.ndarray:
        return 2.0 * x - 6.0 * x * x + 4.0 * x * x * x

    @staticmethod
    def _g_double_prime(x: np.ndarray) -> np.ndarray:
        return 2.0 - 12.0 * x + 12.0 * x * x

    @staticmethod
    def _h(y: np.ndarray) -> np.ndarray:
        return y * (1.0 - y)

    @staticmethod
    def _h_prime(y: np.ndarray) -> np.ndarray:
        return 1.0 - 2.0 * y

    @staticmethod
    def _h_double_prime(y: np.ndarray) -> np.ndarray:
        return -2.0 * np.ones_like(y)

    @staticmethod
    def _sigma(y: np.ndarray) -> np.ndarray:
        return y * y * (3.0 - 2.0 * y)

    @staticmethod
    def _sigma_prime(y: np.ndarray) -> np.ndarray:
        return 6.0 * y * (1.0 - y)

    @staticmethod
    def _sigma_double_prime(y: np.ndarray) -> np.ndarray:
        return 6.0 - 12.0 * y

    @staticmethod
    def _matrix_hessian_contraction(
        K: np.ndarray,
        xx: np.ndarray,
        xy: np.ndarray,
        yy: np.ndarray,
    ) -> np.ndarray:
        return K[0, 0] * xx + (K[0, 1] + K[1, 0]) * xy + K[1, 1] * yy

    def _split_points(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points, dtype=float)
        return pts[:, 0], pts[:, 1]

    def P(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        return self.P_bar + self._g(x) * self._h(y)

    def P_fluctuation(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        return self._g(x) * self._h(y)

    def S(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        return self.S_bar + self._g(x) * self._sigma(y)

    def S_fluctuation(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        return self._g(x) * self._sigma(y)

    def T(self, x_coord: np.ndarray) -> np.ndarray:
        x = np.asarray(x_coord, dtype=float)
        return self.S_bar + self._g(x)

    def T_fluctuation(self, x_coord: np.ndarray) -> np.ndarray:
        x = np.asarray(x_coord, dtype=float)
        return self._g(x)

    def grad_P(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        return np.column_stack(
            [
                self._g_prime(x) * self._h(y),
                self._g(x) * self._h_prime(y),
            ]
        )

    def grad_S(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        return np.column_stack(
            [
                self._g_prime(x) * self._sigma(y),
                self._g(x) * self._sigma_prime(y),
            ]
        )

    def V_G(self, points: np.ndarray) -> np.ndarray:
        return -self.grad_P(points)

    def V_S(self, points: np.ndarray) -> np.ndarray:
        return -self.grad_S(points)

    def U_G(self, points: np.ndarray) -> np.ndarray:
        return self.gas_scale * (self.V_G(points) @ self.K_G.T)

    def U_L(self, points: np.ndarray) -> np.ndarray:
        combined = self.lambda_l_bar * self.V_G(points) + self.lambda_s_bar * self.V_S(points)
        return combined @ self.K_L.T

    def div_U_G(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        p_xx = self._g_double_prime(x) * self._h(y)
        p_xy = self._g_prime(x) * self._h_prime(y)
        p_yy = self._g(x) * self._h_double_prime(y)
        return -self.gas_scale * self._matrix_hessian_contraction(self.K_G, p_xx, p_xy, p_yy)

    def div_U_L(self, points: np.ndarray) -> np.ndarray:
        x, y = self._split_points(points)
        p_xx = self._g_double_prime(x) * self._h(y)
        p_xy = self._g_prime(x) * self._h_prime(y)
        p_yy = self._g(x) * self._h_double_prime(y)
        s_xx = self._g_double_prime(x) * self._sigma(y)
        s_xy = self._g_prime(x) * self._sigma_prime(y)
        s_yy = self._g(x) * self._sigma_double_prime(y)
        p_part = self.lambda_l_bar * self._matrix_hessian_contraction(self.K_L, p_xx, p_xy, p_yy)
        s_part = self.lambda_s_bar * self._matrix_hessian_contraction(self.K_L, s_xx, s_xy, s_yy)
        return -(p_part + s_part)

    def f_G(self, points: np.ndarray, *, active: bool) -> np.ndarray:
        values = self.div_U_G(points)
        if active:
            values = values - (self.F_g_bar + self.F_g_prime_bar * self.P_fluctuation(points))
        return values

    def f_L(self, points: np.ndarray, *, active: bool) -> np.ndarray:
        values = self.div_U_L(points)
        if active:
            values = values + (self.F_l_bar + self.F_l_prime_bar * self.P_fluctuation(points))
        return values


def _benchmark_kwargs() -> dict[str, float | np.ndarray]:
    params = MemoParameters(delta_s=1.0 - _S_BAR)
    params.scale()
    kwargs = params.make_kwargs()
    kwargs["P_in"] = _P_BAR
    kwargs["P_out"] = _P_BAR
    return kwargs


def _make_solver(
    *,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    linear_solver_backend: str = "dense",
    mesh_output_dir=None,
) -> FlowCellPETSc2D:
    solver = FlowCellPETSc2D(
        N=N,
        d=d,
        varphi=varphi,
        structured=False,
        num_refinements=refinement,
        mesh_output_dir=mesh_output_dir,
        **_benchmark_kwargs(),
    )
    if linear_solver_backend == "dense":
        solver.memo_linear_solver_backend = "dense"
        solver.memo_factor_solver_type = None
        solver.memo_sparse_factor_solver_candidates = ()
    elif linear_solver_backend == "sparse":
        sparse_candidates = available_sparse_factor_solvers()
        if not sparse_candidates:
            raise RuntimeError(
                "Sparse manufactured benchmark requested, but no supported PETSc "
                "factor solver is available."
            )
        solver.memo_linear_solver_backend = "sparse"
        solver.memo_factor_solver_type = sparse_candidates[0]
        solver.memo_sparse_factor_solver_candidates = sparse_candidates
    else:
        raise ValueError(
            "linear_solver_backend must be 'dense' or 'sparse', "
            f"got {linear_solver_backend!r}"
        )
    return solver


def _background_q(solver: FlowCellPETSc2D) -> np.ndarray:
    q = np.zeros(solver.num_q_dofs, dtype=float)
    q[solver.q_layout.P] = _P_BAR
    q[solver.q_layout.S] = _S_BAR
    q[solver.q_layout.T] = _S_BAR
    return q


def _exact_solution(solver: FlowCellPETSc2D) -> _FrozenLinearizedExactSolution:
    lambda_l_bar, lambda_s_bar = lambda_l_and_s(solver, _S_BAR)
    F_g_bar, F_g_prime_bar = F_g(solver, _P_BAR)
    F_l_bar, F_l_prime_bar = F_l(solver, _P_BAR)
    return _FrozenLinearizedExactSolution(
        K_G=np.asarray(solver.K_G, dtype=float),
        K_L=np.asarray(solver.K_L, dtype=float),
        P_bar=_P_BAR,
        S_bar=_S_BAR,
        lambda_g_bar=float(lambda_g(solver, _S_BAR)),
        lambda_l_bar=float(lambda_l_bar),
        lambda_s_bar=float(lambda_s_bar),
        F_g_bar=float(F_g_bar),
        F_l_bar=float(F_l_bar),
        F_g_prime_bar=float(F_g_prime_bar),
        F_l_prime_bar=float(F_l_prime_bar),
    )


def _reference_triangle_points(vertices: np.ndarray, reference_points: np.ndarray) -> np.ndarray:
    xi = reference_points[:, 0]
    eta = reference_points[:, 1]
    return (
        (1.0 - xi - eta)[:, None] * vertices[0]
        + xi[:, None] * vertices[1]
        + eta[:, None] * vertices[2]
    )


def _high_order_volume_quadrature(d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    degree = max(16, 2 * d + 8)
    points, weights = basix.make_quadrature(basix.CellType.triangle, degree)
    scalar_values = basix.create_element(
        basix.ElementFamily.P,
        basix.CellType.triangle,
        d,
        lagrange_variant=basix.LagrangeVariant.equispaced,
        discontinuous=True,
    ).tabulate(0, points)[0, :, :, 0]
    rt_values = basix.create_element(
        basix.ElementFamily.RT,
        basix.CellType.triangle,
        d + 1,
    ).tabulate(0, points)[0]
    return points, weights, scalar_values, rt_values


def _high_order_trace_quadrature(d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    degree = max(16, 2 * d + 8)
    points, weights = basix.make_quadrature(basix.CellType.interval, degree)
    trace_values = basix.create_element(
        basix.ElementFamily.P,
        basix.CellType.interval,
        d,
        lagrange_variant=basix.LagrangeVariant.equispaced,
        discontinuous=True,
    ).tabulate(0, points)[0, :, :, 0]
    return points, weights, trace_values


def _assemble_manufactured_q_rhs(solver: FlowCellPETSc2D, exact: _FrozenLinearizedExactSolution) -> np.ndarray:
    volume_points_ref, weights_ref, scalar_values, _ = _high_order_volume_quadrature(solver.d)
    rhs = np.zeros(solver.num_q_dofs, dtype=float)

    for cell, data in enumerate(solver.cell_data):
        points = _reference_triangle_points(data.vertices, volume_points_ref)
        weights = abs(data.detJ) * weights_ref
        local_P = np.zeros(solver.scalar_dim, dtype=float)
        local_S = np.zeros(solver.scalar_dim, dtype=float)
        f_g = exact.f_G(points, active=bool(solver.mesh.active_cells[cell]))
        f_l = exact.f_L(points, active=bool(solver.mesh.active_cells[cell]))
        for q_idx, weight in enumerate(weights):
            phi = scalar_values[q_idx]
            local_P += weight * f_g[q_idx] * phi
            local_S += weight * f_l[q_idx] * phi
        rhs[solver.q_layout.P.start + solver.scalar_cell_dofs[cell]] += local_P
        rhs[solver.q_layout.S.start + solver.s_cell_dofs[cell]] += local_S

    return rhs


def _assemble_manufactured_saddle_system(
    solver: FlowCellPETSc2D,
    exact: _FrozenLinearizedExactSolution,
) -> tuple[np.ndarray | PETSc.Mat, np.ndarray, np.ndarray]:
    q_bar = _background_q(solver)
    saddle, _ = assemble_saddle_system(solver, q_bar, _FROZEN_PARAMS)
    rhs_q = _assemble_manufactured_q_rhs(solver, exact)
    rhs_w = np.zeros(solver.num_w_dofs, dtype=float)
    rhs = np.concatenate([rhs_q, rhs_w])
    return saddle, rhs, q_bar


def _compute_errors(
    solver: FlowCellPETSc2D,
    q: np.ndarray,
    w: np.ndarray,
    exact: _FrozenLinearizedExactSolution,
) -> dict[str, float]:
    volume_points_ref, volume_weights_ref, scalar_values, rt_values_ref = _high_order_volume_quadrature(solver.d)
    trace_points_ref, trace_weights_ref, trace_values = _high_order_trace_quadrature(solver.d)

    errors = {name: 0.0 for name in ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")}

    for cell, data in enumerate(solver.cell_data):
        points = _reference_triangle_points(data.vertices, volume_points_ref)
        weights = abs(data.detJ) * volume_weights_ref
        rt_values = np.einsum("ab,qib->qia", solver._cell_rt_pullbacks[cell], rt_values_ref, optimize=True)

        P_loc = q[solver.q_layout.P.start + solver.scalar_cell_dofs[cell]]
        S_loc = q[solver.q_layout.S.start + solver.s_cell_dofs[cell]]
        V_G_loc = local_coeffs(solver, q[solver.q_layout.V_G], solver.rt_full_dofs[cell], transform=data.rt_transform)
        V_S_loc = q[solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]]
        U_G_loc = local_coeffs(solver, w[solver.w_layout.U_G], solver.rt_wall_dofs[cell], transform=data.rt_transform)
        U_L_loc = local_coeffs(solver, w[solver.w_layout.U_L], solver.rt_wall_dofs[cell], transform=data.rt_transform)

        P_h = scalar_values @ P_loc
        S_h = scalar_values @ S_loc
        V_S_h = np.column_stack(
            [
                scalar_values @ V_S_loc[: solver.scalar_dim],
                scalar_values @ V_S_loc[solver.scalar_dim :],
            ]
        )
        V_G_h = np.einsum("qia,i->qa", rt_values, V_G_loc, optimize=True)
        U_G_h = np.einsum("qia,i->qa", rt_values, U_G_loc, optimize=True)
        U_L_h = np.einsum("qia,i->qa", rt_values, U_L_loc, optimize=True)

        P_exact = exact.P(points)
        S_exact = exact.S(points)
        V_G_exact = exact.V_G(points)
        V_S_exact = exact.V_S(points)
        U_G_exact = exact.U_G(points)
        U_L_exact = exact.U_L(points)

        errors["P"] += float(np.sum(weights * (P_h - P_exact) ** 2))
        errors["S"] += float(np.sum(weights * (S_h - S_exact) ** 2))
        errors["V_G"] += float(np.sum(weights * np.sum((V_G_h - V_G_exact) ** 2, axis=1)))
        errors["V_S"] += float(np.sum(weights * np.sum((V_S_h - V_S_exact) ** 2, axis=1)))
        errors["U_G"] += float(np.sum(weights * np.sum((U_G_h - U_G_exact) ** 2, axis=1)))
        errors["U_L"] += float(np.sum(weights * np.sum((U_L_h - U_L_exact) ** 2, axis=1)))

    for edge_index, edge in enumerate(solver.mesh.outlet_edges):
        vertices = solver.mesh.coordinates[solver.mesh.edges[edge]]
        x_coords = vertices[0, 0] + (vertices[1, 0] - vertices[0, 0]) * trace_points_ref[:, 0]
        edge_length = float(np.linalg.norm(vertices[1] - vertices[0]))
        weights = edge_length * trace_weights_ref
        T_loc = q[solver.q_layout.T.start + solver.trace_edge_dofs[edge_index]]
        T_h = trace_values @ T_loc
        T_exact = exact.T(x_coords)
        errors["T"] += float(np.sum(weights * (T_h - T_exact) ** 2))

    return {name: float(np.sqrt(value)) for name, value in errors.items()}


def _algebraic_residual_norm(saddle: np.ndarray | PETSc.Mat, solution: np.ndarray, rhs: np.ndarray) -> float:
    if not isinstance(saddle, PETSc.Mat):
        return float(np.linalg.norm(saddle @ solution - rhs))

    x = saddle.createVecRight()
    y = saddle.createVecLeft()
    try:
        x.getArray(readonly=False)[:] = solution
        saddle.mult(x, y)
        return float(np.linalg.norm(y.getArray(readonly=True) - rhs))
    finally:
        x.destroy()
        y.destroy()


def solve_manufactured_level(
    *,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    mesh_output_dir=None,
) -> ManufacturedLevelResult:
    solver = _make_solver(
        N=N,
        d=d,
        varphi=varphi,
        refinement=refinement,
        linear_solver_backend=linear_solver_backend,
        mesh_output_dir=mesh_output_dir,
    )
    exact = _exact_solution(solver)
    saddle, rhs, q_bar = _assemble_manufactured_saddle_system(solver, exact)
    dense_fallback_factory = None
    if allow_dense_fallback and isinstance(saddle, PETSc.Mat):
        dense_fallback_factory = lambda: assemble_saddle_system_dense(solver, q_bar, _FROZEN_PARAMS)[0]
    solution = solve_linear_system(solver, saddle, rhs, dense_fallback_factory=dense_fallback_factory)
    # The linear system is solved for the fluctuation q - q_bar, but the
    # returned state/errors use the lifted total field.
    delta_q = solution[: solver.num_q_dofs].copy()
    w = solution[solver.num_q_dofs :].copy()
    q_total = delta_q + q_bar
    state = state_from_q_vector(
        solver,
        q_total,
        U_G=w[solver.w_layout.U_G],
        U_L=w[solver.w_layout.U_L],
    )
    residual_norm = _algebraic_residual_norm(saddle, solution, rhs)
    errors = _compute_errors(solver, q_total, w, exact)
    return ManufacturedLevelResult(
        refinement=refinement,
        h=float(solver.mesh.h),
        solver=solver,
        state=state,
        q=q_total,
        delta_q=delta_q,
        w=w,
        rhs=rhs,
        residual_norm=residual_norm,
        linear_solve_diagnostics=dict(solver.latest_linear_solve_diagnostics or {}),
        errors=errors,
    )


def run_manufactured_convergence_study(
    *,
    N: int,
    d: int,
    varphi: float,
    refinements: range | tuple[int, ...] | list[int],
    rate_fit_count: int = 3,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    mesh_output_dir=None,
) -> ManufacturedConvergenceStudy:
    level_results = tuple(
        solve_manufactured_level(
            N=N,
            d=d,
            varphi=varphi,
            refinement=int(refinement),
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
            mesh_output_dir=mesh_output_dir,
        )
        for refinement in refinements
    )
    h = np.asarray([level.h for level in level_results], dtype=float)
    errors = {
        name: np.asarray([level.errors[name] for level in level_results], dtype=float)
        for name in ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")
    }
    tail_start = max(0, len(level_results) - int(rate_fit_count))
    slopes: dict[str, float] = {}
    slope_errors: dict[str, float] = {}
    for name, values in errors.items():
        slope, slope_error = compute_rate_and_plot(h[tail_start:], values[tail_start:])
        slopes[name] = float(slope)
        slope_errors[name] = float(slope_error)
    return ManufacturedConvergenceStudy(
        levels=level_results,
        errors=errors,
        slopes=slopes,
        slope_errors=slope_errors,
    )
