"""Internal manufactured benchmarks for the memo backend."""

from __future__ import annotations

from dataclasses import dataclass, replace

import basix
import numpy as np
from petsc4py import PETSc

from flowcell_2d.flow_cell_2d_petsc import FlowCellPETSc2D
from flowcell_2d.memo_backend.assembly import (
    assemble_nonlinear_q_vector,
    assemble_saddle_system,
    assemble_saddle_system_dense,
    local_coeffs,
    scatter_vector,
    solve_linear_system,
)
from flowcell_2d.memo_backend.constitutive import (
    F_g,
    F_l,
    compute_localized_parameter_estimates,
    compute_parameter_estimates,
    lambda_g,
    lambda_l_and_s,
)
from flowcell_2d.memo_backend.model import IterationParameters, MemoParameters, MemoState
from flowcell_2d.memo_backend.runtime import available_sparse_factor_solvers, resolve_implementation_backend
from flowcell_2d.memo_backend.stability import StabilityCertificate, compute_discrete_stability_certificate
from flowcell_2d.memo_backend.solve import (
    _parameter_update_diagnostics,
    residual_array,
    select_iteration_parameters,
    solve as solve_nonlinear,
    state_from_q_vector,
    state_is_admissible,
)
from flowcell_2d.performance import measure_call
from flowcell_2d.plot_convergence import compute_rate_and_plot


_P_BAR = 0.30
_S_BAR = 0.60
_NONLINEAR_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")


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
class _ManufacturedStageSnapshot:
    current_q: np.ndarray | None
    current_w: np.ndarray | None
    source_vector: np.ndarray | None
    source_scale: float | None


def _return_like(argument: np.ndarray | float, value: np.ndarray | float) -> np.ndarray | float:
    array = np.asarray(value, dtype=float)
    if np.isscalar(argument):
        return float(array)
    return array


def _return_pair_like(
    argument: np.ndarray | float,
    first: np.ndarray | float,
    second: np.ndarray | float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    return _return_like(argument, first), _return_like(argument, second)


@dataclass(frozen=True)
class _PolynomialManufacturedFields:
    """Shared polynomial exact fields used by the manufactured benchmarks."""

    K_G: np.ndarray
    K_L: np.ndarray
    P_bar: float
    S_bar: float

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

    def hessian_P(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y = self._split_points(points)
        return (
            self._g_double_prime(x) * self._h(y),
            self._g_prime(x) * self._h_prime(y),
            self._g(x) * self._h_double_prime(y),
        )

    def hessian_S(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y = self._split_points(points)
        return (
            self._g_double_prime(x) * self._sigma(y),
            self._g_prime(x) * self._sigma_prime(y),
            self._g(x) * self._sigma_double_prime(y),
        )

    def V_G(self, points: np.ndarray) -> np.ndarray:
        return -self.grad_P(points)

    def V_S(self, points: np.ndarray) -> np.ndarray:
        return -self.grad_S(points)


@dataclass(frozen=True)
class _FrozenLinearizedExactSolution(_PolynomialManufacturedFields):
    """Continuous exact fields used by the frozen manufactured benchmark."""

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

    def U_G(self, points: np.ndarray) -> np.ndarray:
        return self.gas_scale * (self.V_G(points) @ self.K_G.T)

    def U_L(self, points: np.ndarray) -> np.ndarray:
        combined = self.lambda_l_bar * self.V_G(points) + self.lambda_s_bar * self.V_S(points)
        return combined @ self.K_L.T

    def div_U_G(self, points: np.ndarray) -> np.ndarray:
        p_xx, p_xy, p_yy = self.hessian_P(points)
        return -self.gas_scale * self._matrix_hessian_contraction(self.K_G, p_xx, p_xy, p_yy)

    def div_U_L(self, points: np.ndarray) -> np.ndarray:
        p_xx, p_xy, p_yy = self.hessian_P(points)
        s_xx, s_xy, s_yy = self.hessian_S(points)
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


@dataclass(frozen=True)
class _ReducedNonlinearExactSolution(_PolynomialManufacturedFields):
    """Continuous exact fields for the primary mild nonlinear benchmark."""

    def lambda_g_value(self, saturation: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(saturation, dtype=float)
        result = 1.0 - values
        return _return_like(saturation, result)

    def lambda_g_prime_value(self, saturation: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(saturation, dtype=float)
        result = -np.ones_like(values)
        return _return_like(saturation, result)

    def lambda_l_value(self, saturation: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(saturation, dtype=float)
        result = values
        return _return_like(saturation, result)

    def lambda_l_prime_value(self, saturation: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(saturation, dtype=float)
        result = np.ones_like(values)
        return _return_like(saturation, result)

    def lambda_s_value(self, saturation: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(saturation, dtype=float)
        result = np.ones_like(values)
        return _return_like(saturation, result)

    def lambda_s_prime_value(self, saturation: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(saturation, dtype=float)
        result = np.zeros_like(values)
        return _return_like(saturation, result)

    def lambda_l_and_s_value(
        self,
        saturation: np.ndarray | float,
    ) -> tuple[np.ndarray | float, np.ndarray | float]:
        return self.lambda_l_value(saturation), self.lambda_s_value(saturation)

    def lambda_l_and_s_prime_value(
        self,
        saturation: np.ndarray | float,
    ) -> tuple[np.ndarray | float, np.ndarray | float]:
        return self.lambda_l_prime_value(saturation), self.lambda_s_prime_value(saturation)

    def F_g_value(self, pressure: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(pressure, dtype=float)
        result = values
        return _return_like(pressure, result)

    def F_g_prime_value(self, pressure: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(pressure, dtype=float)
        result = np.ones_like(values)
        return _return_like(pressure, result)

    def F_l_value(self, pressure: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(pressure, dtype=float)
        result = 0.1 * values
        return _return_like(pressure, result)

    def F_l_prime_value(self, pressure: np.ndarray | float) -> np.ndarray | float:
        values = np.asarray(pressure, dtype=float)
        result = 0.1 * np.ones_like(values)
        return _return_like(pressure, result)

    def F_g_pair(self, pressure: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        return _return_pair_like(pressure, self.F_g_value(pressure), self.F_g_prime_value(pressure))

    def F_l_pair(self, pressure: np.ndarray | float) -> tuple[np.ndarray | float, np.ndarray | float]:
        return _return_pair_like(pressure, self.F_l_value(pressure), self.F_l_prime_value(pressure))

    def constitutive_overrides(self) -> dict[str, object]:
        return {
            "lambda_g": self.lambda_g_value,
            "lambda_g_prime": self.lambda_g_prime_value,
            "lambda_l_and_s": self.lambda_l_and_s_value,
            "lambda_l_and_s_prime": self.lambda_l_and_s_prime_value,
            "F_g": self.F_g_pair,
            "F_l": self.F_l_pair,
        }

    def U_G(self, points: np.ndarray) -> np.ndarray:
        pressure = self.P(points)
        saturation = self.S(points)
        coeff = np.asarray(self.lambda_g_value(saturation), dtype=float) * pressure
        return coeff[:, None] * (self.V_G(points) @ self.K_G.T)

    def U_L(self, points: np.ndarray) -> np.ndarray:
        saturation = self.S(points)
        lambda_l = np.asarray(self.lambda_l_value(saturation), dtype=float)
        lambda_s = np.asarray(self.lambda_s_value(saturation), dtype=float)
        combined = lambda_l[:, None] * self.V_G(points) + lambda_s[:, None] * self.V_S(points)
        return combined @ self.K_L.T

    def div_U_G(self, points: np.ndarray) -> np.ndarray:
        pressure = self.P(points)
        saturation = self.S(points)
        grad_p = self.grad_P(points)
        grad_s = self.grad_S(points)
        kg_grad_p = grad_p @ self.K_G.T
        lambda_g = np.asarray(self.lambda_g_value(saturation), dtype=float)
        lambda_g_prime = np.asarray(self.lambda_g_prime_value(saturation), dtype=float)
        coeff = pressure * lambda_g
        grad_coeff = lambda_g[:, None] * grad_p + (pressure * lambda_g_prime)[:, None] * grad_s
        p_xx, p_xy, p_yy = self.hessian_P(points)
        hessian_term = self._matrix_hessian_contraction(self.K_G, p_xx, p_xy, p_yy)
        return -(np.sum(kg_grad_p * grad_coeff, axis=1) + coeff * hessian_term)

    def div_U_L(self, points: np.ndarray) -> np.ndarray:
        saturation = self.S(points)
        grad_p = self.grad_P(points)
        grad_s = self.grad_S(points)
        kl_grad_p = grad_p @ self.K_L.T
        kl_grad_s = grad_s @ self.K_L.T
        lambda_l = np.asarray(self.lambda_l_value(saturation), dtype=float)
        lambda_l_prime = np.asarray(self.lambda_l_prime_value(saturation), dtype=float)
        lambda_s = np.asarray(self.lambda_s_value(saturation), dtype=float)
        lambda_s_prime = np.asarray(self.lambda_s_prime_value(saturation), dtype=float)
        p_xx, p_xy, p_yy = self.hessian_P(points)
        s_xx, s_xy, s_yy = self.hessian_S(points)
        p_hessian = self._matrix_hessian_contraction(self.K_L, p_xx, p_xy, p_yy)
        s_hessian = self._matrix_hessian_contraction(self.K_L, s_xx, s_xy, s_yy)
        mixed_term = lambda_l_prime * np.sum(kl_grad_p * grad_s, axis=1)
        saturation_term = lambda_s_prime * np.sum(kl_grad_s * grad_s, axis=1)
        return -(mixed_term + lambda_l * p_hessian + saturation_term + lambda_s * s_hessian)

    def f_G(self, points: np.ndarray, *, active: bool) -> np.ndarray:
        del active
        pressure = self.P(points)
        return self.div_U_G(points) - np.asarray(self.F_g_value(pressure), dtype=float)

    def f_L(self, points: np.ndarray, *, active: bool) -> np.ndarray:
        del active
        pressure = self.P(points)
        return self.div_U_L(points) + np.asarray(self.F_l_value(pressure), dtype=float)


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
    petsc_options: dict[str, object] | None = None,
    mesh_output_dir=None,
) -> FlowCellPETSc2D:
    solver = FlowCellPETSc2D(
        N=N,
        d=d,
        varphi=varphi,
        structured=False,
        num_refinements=refinement,
        petsc_options=petsc_options,
        mesh_output_dir=mesh_output_dir,
        **_benchmark_kwargs(),
    )
    solver.memo_requested_implementation_backend = "reference"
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
    elif linear_solver_backend == "iterative":
        solver.memo_linear_solver_backend = "iterative"
        solver.memo_factor_solver_type = None
        solver.memo_sparse_factor_solver_candidates = ()
    else:
        raise ValueError(
            "linear_solver_backend must be 'dense', 'sparse', or 'iterative', "
            f"got {linear_solver_backend!r}"
        )
    solver.memo_allow_dense_fallback = True
    return solver


def _background_q(solver: FlowCellPETSc2D) -> np.ndarray:
    q = np.zeros(solver.num_q_dofs, dtype=float)
    q[solver.q_layout.P] = _P_BAR
    q[solver.q_layout.S] = _S_BAR
    q[solver.q_layout.T] = _S_BAR
    return q


def _resolved_fixed_iteration_parameters(
    solver: FlowCellPETSc2D,
    *,
    theta_fixed: float | None,
    mu_fixed: float | None,
    nu_fixed: float | None,
) -> IterationParameters:
    return IterationParameters(
        theta=float(1.0 if theta_fixed is None else theta_fixed),
        mu=float(solver.mu_min if mu_fixed is None else mu_fixed),
        nu=float(solver.nu_min if nu_fixed is None else nu_fixed),
    )


def _store_resolved_iteration_parameters(
    solver: FlowCellPETSc2D,
    *,
    params: IterationParameters,
    diagnostics: dict[str, float | bool] | None = None,
) -> IterationParameters:
    solver.latest_requested_parameters = params
    solver.latest_parameters = params
    solver.latest_parameter_diagnostics = None if diagnostics is None else dict(diagnostics)
    return params


def _resolve_frozen_iteration_parameters(
    solver: FlowCellPETSc2D,
    *,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> IterationParameters:
    if parameter_update == "auto":
        solver.parameter_update = "auto"
        solver.theta_fixed = None
        solver.mu_fixed = None
        solver.nu_fixed = None
        q_bar = _background_q(solver)
        params = select_iteration_parameters(solver, q_bar, theta_previous=solver.theta_initial)
        diagnostics = dict(solver.latest_parameter_diagnostics or {})
        return _store_resolved_iteration_parameters(solver, params=params, diagnostics=diagnostics)
    if parameter_update == "fixed":
        solver.parameter_update = "fixed"
        params = _resolved_fixed_iteration_parameters(
            solver,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        solver.theta_fixed = float(params.theta)
        solver.mu_fixed = float(params.mu)
        solver.nu_fixed = float(params.nu)
        q_bar = _background_q(solver)
        estimates = compute_parameter_estimates(solver, q_bar)
        solver.latest_estimates = estimates
        diagnostics = _parameter_update_diagnostics(
            estimates,
            theta=params.theta,
            mu=params.mu,
            nu=params.nu,
            rho=solver.rho,
            sigma_theta=solver.sigma_theta,
            theta_previous=solver.theta_initial,
            theta_increment=solver.theta_increment,
        )
        return _store_resolved_iteration_parameters(solver, params=params, diagnostics=diagnostics)
    raise ValueError(f"Unsupported manufactured parameter_update {parameter_update!r}")


def _frozen_exact_solution(solver: FlowCellPETSc2D) -> _FrozenLinearizedExactSolution:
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


def _nonlinear_exact_solution(solver: FlowCellPETSc2D) -> _ReducedNonlinearExactSolution:
    return _ReducedNonlinearExactSolution(
        K_G=np.asarray(solver.K_G, dtype=float),
        K_L=np.asarray(solver.K_L, dtype=float),
        P_bar=_P_BAR,
        S_bar=_S_BAR,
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


def _assemble_manufactured_q_rhs(solver: FlowCellPETSc2D, exact) -> np.ndarray:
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
    params: IterationParameters,
) -> tuple[np.ndarray | PETSc.Mat, np.ndarray, np.ndarray]:
    q_bar = _background_q(solver)
    saddle, _ = assemble_saddle_system(solver, q_bar, params)
    rhs_q = _assemble_manufactured_q_rhs(solver, exact)
    rhs_w = np.zeros(solver.num_w_dofs, dtype=float)
    rhs = np.concatenate([rhs_q, rhs_w])
    return saddle, rhs, q_bar


def compute_manufactured_level_stability_certificate(
    level: ManufacturedLevelResult,
    *,
    kind: str,
) -> StabilityCertificate:
    solver = level.solver
    params = getattr(solver, "latest_parameters", None)
    if params is None:
        raise RuntimeError("Manufactured stability certificate requires resolved iteration parameters")
    if kind == "frozen":
        q_linearization = _background_q(solver)
    else:
        q_linearization = np.asarray(level.q, dtype=float).copy()
    localized = compute_localized_parameter_estimates(solver, q_linearization)
    certificate = compute_discrete_stability_certificate(
        solver,
        q_linearization,
        params,
        localized_estimates=localized,
    )
    solver.latest_localized_estimates = localized
    solver.latest_stability_certificate_summary = certificate.summary_dict(prefix="stability_")
    return certificate


def _project_exact_q(solver: FlowCellPETSc2D, exact: _PolynomialManufacturedFields) -> np.ndarray:
    q = np.zeros(solver.num_q_dofs, dtype=float)
    volume_points_ref, weights_ref, scalar_values, rt_values_ref = _high_order_volume_quadrature(solver.d)
    trace_points_ref, trace_weights_ref, trace_values = _high_order_trace_quadrature(solver.d)

    load_P = np.zeros(solver.q_layout.P.stop - solver.q_layout.P.start, dtype=float)
    load_S = np.zeros(solver.q_layout.S.stop - solver.q_layout.S.start, dtype=float)
    load_VG = np.zeros(solver.q_layout.V_G.stop - solver.q_layout.V_G.start, dtype=float)
    load_VS = np.zeros(solver.q_layout.V_S.stop - solver.q_layout.V_S.start, dtype=float)
    load_T = np.zeros(solver.q_layout.T.stop - solver.q_layout.T.start, dtype=float)

    for cell, data in enumerate(solver.cell_data):
        points = _reference_triangle_points(data.vertices, volume_points_ref)
        weights = abs(data.detJ) * weights_ref
        rt_values = np.einsum("ab,qib->qia", solver._cell_rt_pullbacks[cell], rt_values_ref, optimize=True)
        P_exact = exact.P(points)
        S_exact = exact.S(points)
        V_G_exact = exact.V_G(points)
        V_S_exact = exact.V_S(points)

        local_P = np.zeros(solver.scalar_dim, dtype=float)
        local_S = np.zeros(solver.scalar_dim, dtype=float)
        local_VG = np.zeros(solver.rt_dim, dtype=float)
        local_VS = np.zeros(solver.vector_dim, dtype=float)
        for q_idx, weight in enumerate(weights):
            phi = scalar_values[q_idx]
            local_P += weight * P_exact[q_idx] * phi
            local_S += weight * S_exact[q_idx] * phi
            local_VG += weight * (V_G_exact[q_idx] @ rt_values[q_idx].T)
            local_VS[: solver.scalar_dim] += weight * V_S_exact[q_idx, 0] * phi
            local_VS[solver.scalar_dim :] += weight * V_S_exact[q_idx, 1] * phi

        load_P[solver.scalar_cell_dofs[cell]] += local_P
        load_S[solver.s_cell_dofs[cell]] += local_S
        scatter_vector(load_VG, solver.rt_full_dofs[cell], local_VG, transform=data.rt_transform)
        load_VS[solver.vector_cell_dofs[cell]] += local_VS

    for edge_index, edge in enumerate(solver.mesh.outlet_edges):
        vertices = solver.mesh.coordinates[solver.mesh.edges[edge]]
        x_coords = vertices[0, 0] + (vertices[1, 0] - vertices[0, 0]) * trace_points_ref[:, 0]
        edge_length = float(np.linalg.norm(vertices[1] - vertices[0]))
        weights = edge_length * trace_weights_ref
        T_exact = exact.T(x_coords)
        local_T = np.zeros(solver.trace_dim, dtype=float)
        for q_idx, weight in enumerate(weights):
            local_T += weight * T_exact[q_idx] * trace_values[q_idx]
        load_T[solver.trace_edge_dofs[edge_index]] += local_T

    q[solver.q_layout.P] = np.linalg.solve(solver.M_q[solver.q_layout.P, solver.q_layout.P], load_P)
    q[solver.q_layout.S] = np.linalg.solve(solver.M_q[solver.q_layout.S, solver.q_layout.S], load_S)
    q[solver.q_layout.V_G] = np.linalg.solve(solver.M_q[solver.q_layout.V_G, solver.q_layout.V_G], load_VG)
    q[solver.q_layout.V_S] = np.linalg.solve(solver.M_q[solver.q_layout.V_S, solver.q_layout.V_S], load_VS)
    if solver.space_dimensions["T"]:
        q[solver.q_layout.T] = np.linalg.solve(solver.M_q[solver.q_layout.T, solver.q_layout.T], load_T)
    return q


def _project_exact_initial_state(
    solver: FlowCellPETSc2D,
    exact: _PolynomialManufacturedFields,
) -> tuple[MemoState, np.ndarray]:
    q = _project_exact_q(solver, exact)
    return _q_only_state(solver, q), q


def _admissible_q_blend(
    solver: FlowCellPETSc2D,
    q: np.ndarray,
    *,
    background_q: np.ndarray,
    min_scale: float = 2.0 ** -20,
) -> np.ndarray:
    if state_is_admissible(solver, q):
        return q.copy()

    candidate = q.copy()
    candidate[solver.q_layout.V_G] = background_q[solver.q_layout.V_G]
    if state_is_admissible(solver, candidate):
        return candidate

    scale = 1.0
    while scale >= min_scale:
        candidate = background_q + scale * (q - background_q)
        if state_is_admissible(solver, candidate):
            return candidate
        scale *= 0.5
    return background_q.copy()


def _q_only_state(solver: FlowCellPETSc2D, q: np.ndarray) -> MemoState:
    return MemoState(
        P=q[solver.q_layout.P].copy(),
        S=q[solver.q_layout.S].copy(),
        V_G=q[solver.q_layout.V_G].copy(),
        V_S=q[solver.q_layout.V_S].copy(),
        T=q[solver.q_layout.T].copy(),
        U_G=np.zeros(solver.w_layout.U_G.stop - solver.w_layout.U_G.start, dtype=float),
        U_L=np.zeros(solver.w_layout.U_L.stop - solver.w_layout.U_L.start, dtype=float),
    )


def _copy_optional_array(values: np.ndarray | None) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray(values, dtype=float).copy()


def _snapshot_nonlinear_manufactured_stage(solver: FlowCellPETSc2D) -> _ManufacturedStageSnapshot:
    return _ManufacturedStageSnapshot(
        current_q=_copy_optional_array(getattr(solver, "current_q", None)),
        current_w=_copy_optional_array(getattr(solver, "current_w", None)),
        source_vector=_copy_optional_array(getattr(solver, "memo_q_source_vector", None)),
        source_scale=getattr(solver, "memo_manufactured_source_scale", None),
    )


def _restore_nonlinear_manufactured_stage(
    solver: FlowCellPETSc2D,
    snapshot: _ManufacturedStageSnapshot,
) -> None:
    solver.current_q = _copy_optional_array(snapshot.current_q)
    solver.current_w = _copy_optional_array(snapshot.current_w)
    solver.memo_q_source_vector = _copy_optional_array(snapshot.source_vector)
    solver.memo_manufactured_source_scale = snapshot.source_scale


def _set_nonlinear_manufactured_current_state(
    solver: FlowCellPETSc2D,
    q: np.ndarray,
) -> MemoState:
    state = state_from_q_vector(solver, q)
    solver.current_q = np.asarray(q, dtype=float).copy()
    solver.current_w = np.zeros(solver.num_w_dofs, dtype=float)
    solver.current_w[solver.w_layout.U_G] = state.U_G
    solver.current_w[solver.w_layout.U_L] = state.U_L
    return state


def _configure_nonlinear_manufactured_solver(
    solver: FlowCellPETSc2D,
    exact: _ReducedNonlinearExactSolution,
    *,
    allow_dense_fallback: bool,
    residual_tol: float,
    max_it: int,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> np.ndarray:
    solver.mesh.active_cells[:] = True
    solver.memo_ufl_constitutive_family = "reduced_nonlinear_manufactured"
    solver.memo_constitutive_overrides = exact.constitutive_overrides()
    solver.memo_kernel_backend = "python"
    solver.memo_native_kernels = None
    solver.memo_allow_dense_fallback = allow_dense_fallback
    solver.parameter_update = parameter_update
    if parameter_update == "auto":
        solver.theta_fixed = None
        solver.mu_fixed = None
        solver.nu_fixed = None
    elif parameter_update == "fixed":
        params = _resolved_fixed_iteration_parameters(
            solver,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        solver.theta_fixed = float(params.theta)
        solver.mu_fixed = float(params.mu)
        solver.nu_fixed = float(params.nu)
    else:
        raise ValueError(f"Unsupported manufactured parameter_update {parameter_update!r}")
    solver.termination_criterion = "residual_only"
    solver.residual_tol = float(residual_tol)
    solver.max_it = int(max_it)
    solver.line_search_beta = 0.25
    solver.armijo = 0.0
    solver.min_alpha = min(float(solver.min_alpha), 2.0 ** -20)
    solver.memo_q_source_vector = _assemble_manufactured_q_rhs(solver, exact)
    solver.memo_manufactured_source_scale = 1.0
    solver.memo_manufactured_stage_history = []
    return np.asarray(solver.memo_q_source_vector, dtype=float).copy()


def _record_nonlinear_manufactured_stage(
    solver: FlowCellPETSc2D,
    *,
    source_scale: float,
    stage_kind: str,
    initial_residual: float,
    exception: str | None = None,
) -> dict[str, object]:
    history = getattr(solver, "memo_manufactured_stage_history", None)
    if history is None:
        history = []
        solver.memo_manufactured_stage_history = history

    final_residual = np.nan
    if solver.current_q is not None:
        final_residual = float(np.linalg.norm(residual_array(solver)))

    last_iteration = solver.iteration_history[-1] if solver.iteration_history else {}
    residual_converged = bool(last_iteration.get("residual_converged", final_residual < float(solver.residual_tol)))
    step_converged = bool(last_iteration.get("step_converged", False))
    stop_reason = last_iteration.get("stop_reason")
    if exception is not None:
        residual_converged = False
        stop_reason = "exception"
    elif stop_reason is None:
        if residual_converged and step_converged:
            stop_reason = "residual_and_step"
        elif residual_converged:
            stop_reason = "residual"
        elif step_converged:
            stop_reason = "step"

    summary = {
        "source_scale": float(source_scale),
        "stage_kind": stage_kind,
        "stop_reason": stop_reason,
        "residual_converged": residual_converged,
        "step_converged": step_converged,
        "initial_residual": float(initial_residual),
        "final_residual": final_residual,
        "residual_decreased": final_residual
        < float(initial_residual) - 1.0e-12 * max(1.0, float(initial_residual)),
        "iteration_count": len(solver.iteration_history),
        "adaptive_iteration_count": len(solver.adaptive_iteration_history),
        "linearization": last_iteration.get("linearization"),
        "accepted": bool(residual_converged and exception is None),
        "accepted_stop_reason": stop_reason if residual_converged and exception is None else None,
        "exception": exception,
    }
    history.append(summary)
    return summary


def _attempt_nonlinear_manufactured_stage(
    solver: FlowCellPETSc2D,
    *,
    initial_guess: MemoState,
    source_q: np.ndarray,
    source_scale: float,
    stage_kind: str,
    termination_criterion: str | None = None,
) -> tuple[MemoState | None, dict[str, object]]:
    snapshot = _snapshot_nonlinear_manufactured_stage(solver)
    original_termination = solver.termination_criterion
    initial_q = solver.vector_from_state(initial_guess)
    solver.memo_q_source_vector = np.asarray(source_q, dtype=float).copy()
    initial_residual = float(np.linalg.norm(residual_array(solver, initial_q)))
    solver.memo_manufactured_source_scale = float(source_scale)
    if termination_criterion is not None:
        solver.termination_criterion = str(termination_criterion)
    try:
        state = solve_nonlinear(solver, initial_guess=initial_guess)
    except RuntimeError as exc:
        summary = _record_nonlinear_manufactured_stage(
            solver,
            source_scale=source_scale,
            stage_kind=stage_kind,
            initial_residual=initial_residual,
            exception=str(exc),
        )
        _restore_nonlinear_manufactured_stage(solver, snapshot)
        return None, summary
    finally:
        solver.termination_criterion = original_termination
    summary = _record_nonlinear_manufactured_stage(
        solver,
        source_scale=source_scale,
        stage_kind=stage_kind,
        initial_residual=initial_residual,
    )
    if not bool(summary["accepted"]):
        _restore_nonlinear_manufactured_stage(solver, snapshot)
        return None, summary
    return state, summary


def _blended_manufactured_rhs(
    seed_rhs_q: np.ndarray,
    full_rhs_q: np.ndarray,
    source_scale: float,
) -> np.ndarray:
    scale = float(source_scale)
    return (1.0 - scale) * np.asarray(seed_rhs_q, dtype=float) + scale * np.asarray(full_rhs_q, dtype=float)


def _solve_with_manufactured_continuation(
    solver: FlowCellPETSc2D,
    *,
    initial_q: np.ndarray,
    initial_source_q: np.ndarray,
    rhs_at_scale,
    initial_scale: float = 0.0,
    initial_step: float = 1.0e-3,
    max_step: float = 0.05,
    min_step: float = 1.0e-8,
) -> MemoState:
    tol = 1.0e-12
    full_criterion = str(solver.termination_criterion)
    current_scale = float(initial_scale)
    current_state = _set_nonlinear_manufactured_current_state(solver, np.asarray(initial_q, dtype=float))
    current_state, _ = _attempt_nonlinear_manufactured_stage(
        solver,
        initial_guess=current_state,
        source_q=np.asarray(initial_source_q, dtype=float),
        source_scale=current_scale,
        stage_kind="continuation_seed",
        termination_criterion=full_criterion,
    )
    if current_state is None:
        raise RuntimeError(
            "Nonlinear manufactured continuation failed to converge at the initial source scale."
        )

    current_q = solver.vector_from_state(current_state).copy()
    previous_scale: float | None = None
    previous_q: np.ndarray | None = None
    step = float(initial_step)

    while current_scale < 1.0 - tol:
        target_scale = min(1.0, current_scale + step)
        target_rhs_q = np.asarray(rhs_at_scale(target_scale), dtype=float).copy()
        stage_initial = current_state
        if previous_q is not None and previous_scale is not None and current_scale > previous_scale + 1.0e-14:
            predictor_weight = (target_scale - current_scale) / (current_scale - previous_scale)
            predicted_q = current_q + predictor_weight * (current_q - previous_q)
            stage_initial_q = _admissible_q_blend(
                solver,
                predicted_q,
                background_q=current_q,
            )
            stage_initial = _q_only_state(solver, stage_initial_q)

        trial_state, _ = _attempt_nonlinear_manufactured_stage(
            solver,
            initial_guess=stage_initial,
            source_q=target_rhs_q,
            source_scale=target_scale,
            stage_kind="continuation",
            termination_criterion=full_criterion,
        )
        if trial_state is None:
            step *= 0.5
            if step < float(min_step):
                raise RuntimeError(
                    "Nonlinear manufactured continuation stalled before reaching the full source scale."
                )
            continue

        previous_scale = float(current_scale)
        previous_q = current_q.copy()
        current_state = trial_state
        current_q = solver.vector_from_state(current_state).copy()
        current_scale = target_scale
        step = min(float(max_step), 1.5 * step)

    solver.memo_q_source_vector = np.asarray(rhs_at_scale(1.0), dtype=float).copy()
    solver.memo_manufactured_source_scale = 1.0
    return current_state


def _solve_with_source_continuation(
    solver: FlowCellPETSc2D,
    *,
    full_rhs_q: np.ndarray,
    initial_state: MemoState,
    initial_step: float = 1.0e-3,
    max_step: float = 0.05,
    min_step: float = 1.0e-8,
) -> MemoState:
    return _solve_with_manufactured_continuation(
        solver,
        initial_q=solver.vector_from_state(initial_state),
        initial_source_q=np.zeros_like(full_rhs_q),
        rhs_at_scale=lambda scale: float(scale) * np.asarray(full_rhs_q, dtype=float),
        initial_scale=0.0,
        initial_step=initial_step,
        max_step=max_step,
        min_step=min_step,
    )


def _solve_with_anchored_residual_continuation(
    solver: FlowCellPETSc2D,
    *,
    full_rhs_q: np.ndarray,
    seed_q: np.ndarray,
    initial_step: float = 1.0e-3,
    max_step: float = 0.05,
    min_step: float = 1.0e-8,
) -> MemoState:
    seed_q = np.asarray(seed_q, dtype=float).copy()
    seed_rhs_q = assemble_nonlinear_q_vector(solver, seed_q)
    return _solve_with_manufactured_continuation(
        solver,
        initial_q=seed_q,
        initial_source_q=seed_rhs_q,
        rhs_at_scale=lambda scale: _blended_manufactured_rhs(seed_rhs_q, full_rhs_q, float(scale)),
        initial_scale=0.0,
        initial_step=initial_step,
        max_step=max_step,
        min_step=min_step,
    )


def _compute_errors(
    solver: FlowCellPETSc2D,
    q: np.ndarray,
    w: np.ndarray,
    exact: _PolynomialManufacturedFields,
) -> dict[str, float]:
    volume_points_ref, volume_weights_ref, scalar_values, rt_values_ref = _high_order_volume_quadrature(solver.d)
    trace_points_ref, trace_weights_ref, trace_values = _high_order_trace_quadrature(solver.d)

    errors = {name: 0.0 for name in _NONLINEAR_FIELDS}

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


def _build_convergence_study(
    level_results: tuple[ManufacturedLevelResult, ...],
    *,
    rate_fit_count: int,
) -> ManufacturedConvergenceStudy:
    h = np.asarray([level.h for level in level_results], dtype=float)
    errors = {
        name: np.asarray([level.errors[name] for level in level_results], dtype=float)
        for name in _NONLINEAR_FIELDS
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


def _solve_manufactured_level_reference(
    *,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    petsc_options: dict[str, object] | None = None,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedLevelResult:
    def _solve() -> ManufacturedLevelResult:
        solver = _make_solver(
            N=N,
            d=d,
            varphi=varphi,
            refinement=refinement,
            linear_solver_backend=linear_solver_backend,
            petsc_options=petsc_options,
            mesh_output_dir=mesh_output_dir,
        )
        frozen_params = _resolve_frozen_iteration_parameters(
            solver,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        exact = _frozen_exact_solution(solver)
        saddle, rhs, q_bar = _assemble_manufactured_saddle_system(solver, exact, frozen_params)
        dense_fallback_factory = None
        if allow_dense_fallback and isinstance(saddle, PETSc.Mat):
            dense_fallback_factory = lambda: assemble_saddle_system_dense(solver, q_bar, frozen_params)[0]
        solution = solve_linear_system(solver, saddle, rhs, dense_fallback_factory=dense_fallback_factory)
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

    level, performance = measure_call(_solve)
    linear_diagnostics = dict(level.linear_solve_diagnostics)
    linear_diagnostics.update(performance.as_dict())
    level.solver.latest_linear_solve_diagnostics = dict(linear_diagnostics)
    return replace(level, linear_solve_diagnostics=linear_diagnostics)


def solve_manufactured_level(
    *,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    implementation_backend: str | None = None,
    petsc_options: dict[str, object] | None = None,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedLevelResult:
    implementation_backend = resolve_implementation_backend(implementation_backend)
    if implementation_backend == "multiphenicsx":
        if linear_solver_backend == "iterative":
            raise NotImplementedError(
                "The staged multiphenicsx manufactured backend currently supports only "
                "direct dense/sparse solves; iterative manufactured coverage remains reference-only."
            )
        from flowcell_2d.memo_backend.experimental_multiphenicsx import solve_manufactured_level_multiphenicsx

        return solve_manufactured_level_multiphenicsx(
            N=N,
            d=d,
            varphi=varphi,
            refinement=refinement,
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
            mesh_output_dir=mesh_output_dir,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )

    return _solve_manufactured_level_reference(
        N=N,
        d=d,
        varphi=varphi,
        refinement=refinement,
        linear_solver_backend=linear_solver_backend,
        allow_dense_fallback=allow_dense_fallback,
        petsc_options=petsc_options,
        mesh_output_dir=mesh_output_dir,
        parameter_update=parameter_update,
        theta_fixed=theta_fixed,
        mu_fixed=mu_fixed,
        nu_fixed=nu_fixed,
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
    implementation_backend: str | None = None,
    petsc_options: dict[str, object] | None = None,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedConvergenceStudy:
    implementation_backend = resolve_implementation_backend(implementation_backend)
    if implementation_backend == "multiphenicsx":
        if linear_solver_backend == "iterative":
            raise NotImplementedError(
                "The staged multiphenicsx manufactured backend currently supports only "
                "direct dense/sparse solves; iterative manufactured coverage remains reference-only."
            )
        from flowcell_2d.memo_backend.experimental_multiphenicsx import run_manufactured_convergence_study_multiphenicsx

        return run_manufactured_convergence_study_multiphenicsx(
            N=N,
            d=d,
            varphi=varphi,
            refinements=refinements,
            rate_fit_count=rate_fit_count,
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
            mesh_output_dir=mesh_output_dir,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )

    level_results = tuple(
        _solve_manufactured_level_reference(
            N=N,
            d=d,
            varphi=varphi,
            refinement=int(refinement),
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
            petsc_options=petsc_options,
            mesh_output_dir=mesh_output_dir,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        for refinement in refinements
    )
    return _build_convergence_study(level_results, rate_fit_count=rate_fit_count)


def _validate_nonlinear_manufactured_backend(
    implementation_backend: str,
    *,
    linear_solver_backend: str,
) -> None:
    if implementation_backend == "multiphenicsx" and linear_solver_backend == "iterative":
        raise NotImplementedError(
            "The staged multiphenicsx nonlinear manufactured backend currently supports only "
            "direct dense/sparse solves; iterative nonlinear manufactured coverage remains reference-only."
        )


def _solve_nonlinear_manufactured_level_current_implementation(
    *,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    implementation_backend: str | None = None,
    petsc_options: dict[str, object] | None = None,
    residual_tol: float = 1.0e-10,
    max_it: int = 40,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedLevelResult:
    implementation_backend = resolve_implementation_backend(implementation_backend)
    _validate_nonlinear_manufactured_backend(
        implementation_backend,
        linear_solver_backend=linear_solver_backend,
    )

    def _solve() -> ManufacturedLevelResult:
        frozen_seed = solve_manufactured_level(
            N=N,
            d=d,
            varphi=varphi,
            refinement=refinement,
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
            implementation_backend=implementation_backend,
            petsc_options=petsc_options,
            mesh_output_dir=mesh_output_dir,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        solver = _make_solver(
            N=N,
            d=d,
            varphi=varphi,
            refinement=refinement,
            linear_solver_backend=linear_solver_backend,
            petsc_options=petsc_options,
            mesh_output_dir=mesh_output_dir,
        )
        exact = _nonlinear_exact_solution(solver)
        rhs_q = _configure_nonlinear_manufactured_solver(
            solver,
            exact,
            allow_dense_fallback=allow_dense_fallback,
            residual_tol=residual_tol,
            max_it=max_it,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        _, exact_initial_q = _project_exact_initial_state(solver, exact)
        background_q = _background_q(solver)
        seed_q = _admissible_q_blend(
            solver,
            exact_initial_q,
            background_q=background_q,
        )
        initial_state = _q_only_state(solver, seed_q)
        frozen_initial_state = solver.transfer_state_exact_from(frozen_seed.solver, frozen_seed.state)
        state = None
        if state_is_admissible(solver, solver.vector_from_state(frozen_initial_state)):
            state, _ = _attempt_nonlinear_manufactured_stage(
                solver,
                initial_guess=frozen_initial_state,
                source_q=rhs_q,
                source_scale=1.0,
                stage_kind="frozen_transferred",
            )
        if state is None and state_is_admissible(solver, seed_q):
            state, _ = _attempt_nonlinear_manufactured_stage(
                solver,
                initial_guess=initial_state,
                source_q=rhs_q,
                source_scale=1.0,
                stage_kind="exact_projection_blend",
            )
        if state is None:
            state = _solve_with_anchored_residual_continuation(
                solver,
                full_rhs_q=rhs_q,
                seed_q=seed_q,
            )
        q = solver.current_q.copy()
        w = solver.current_w.copy()
        errors = _compute_errors(solver, q, w, exact)
        rhs_w = np.zeros(solver.num_w_dofs, dtype=float)
        return ManufacturedLevelResult(
            refinement=refinement,
            h=float(solver.mesh.h),
            solver=solver,
            state=state,
            q=q.copy(),
            delta_q=q - exact_initial_q,
            w=w.copy(),
            rhs=np.concatenate([rhs_q, rhs_w]),
            residual_norm=float(np.linalg.norm(residual_array(solver, q))),
            linear_solve_diagnostics=dict(solver.latest_linear_solve_diagnostics or {}),
            errors=errors,
        )

    level, performance = measure_call(_solve)
    linear_diagnostics = dict(level.linear_solve_diagnostics)
    linear_diagnostics.update(performance.as_dict())
    level.solver.latest_linear_solve_diagnostics = dict(linear_diagnostics)
    return replace(level, linear_solve_diagnostics=linear_diagnostics)


def solve_nonlinear_manufactured_level(
    *,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    implementation_backend: str | None = None,
    petsc_options: dict[str, object] | None = None,
    residual_tol: float = 1.0e-10,
    max_it: int = 40,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedLevelResult:
    implementation_backend = resolve_implementation_backend(implementation_backend)
    if implementation_backend != "reference":
        raise NotImplementedError(
            "Nonlinear manufactured solves are currently deferred for the staged "
            "multiphenicsx backend while continuation work is parked."
        )

    return _solve_nonlinear_manufactured_level_current_implementation(
        N=N,
        d=d,
        varphi=varphi,
        refinement=refinement,
        linear_solver_backend=linear_solver_backend,
        allow_dense_fallback=allow_dense_fallback,
        implementation_backend=implementation_backend,
        petsc_options=petsc_options,
        residual_tol=residual_tol,
        max_it=max_it,
        mesh_output_dir=mesh_output_dir,
        parameter_update=parameter_update,
        theta_fixed=theta_fixed,
        mu_fixed=mu_fixed,
        nu_fixed=nu_fixed,
    )


def run_nonlinear_manufactured_convergence_study(
    *,
    N: int,
    d: int,
    varphi: float,
    refinements: range | tuple[int, ...] | list[int],
    rate_fit_count: int = 3,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    implementation_backend: str | None = None,
    petsc_options: dict[str, object] | None = None,
    residual_tol: float = 1.0e-10,
    max_it: int = 40,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedConvergenceStudy:
    implementation_backend = resolve_implementation_backend(implementation_backend)
    if implementation_backend != "reference":
        raise NotImplementedError(
            "Nonlinear manufactured convergence studies are currently deferred for the staged "
            "multiphenicsx backend while continuation work is parked."
        )

    level_results = tuple(
        _solve_nonlinear_manufactured_level_current_implementation(
            N=N,
            d=d,
            varphi=varphi,
            refinement=int(refinement),
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
            implementation_backend=implementation_backend,
            petsc_options=petsc_options,
            residual_tol=residual_tol,
            max_it=max_it,
            mesh_output_dir=mesh_output_dir,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        for refinement in refinements
    )
    return _build_convergence_study(level_results, rate_fit_count=rate_fit_count)


__all__ = [
    "compute_manufactured_level_stability_certificate",
    "ManufacturedConvergenceStudy",
    "ManufacturedLevelResult",
    "run_manufactured_convergence_study",
    "run_nonlinear_manufactured_convergence_study",
    "solve_manufactured_level",
    "solve_nonlinear_manufactured_level",
]
