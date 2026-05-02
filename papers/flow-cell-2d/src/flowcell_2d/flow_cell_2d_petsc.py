r"""Internal memo-faithful 2D reference solver.

This module is the closest code-level transcription of the 2D formulation in
the memo. The heavy lifting now lives in :mod:`flowcell_2d.memo_backend`, so this
file stays focused on the discrete objects and the public validation surface.

The unknowns are stored in memo order

.. math::

   q_h = (P_h, S_h, V_{G,h}, V_{S,h}, T_h) \in Q_h,
   \qquad
   w_h = (U_{G,h}, U_{L,h}) \in W_h.

The discrete spaces are

.. math::

   W_h = RT_d^{\mathrm{wall}} \times RT_d^{\mathrm{wall}},
   \qquad
   Q_h = X_d \times X_d \times RT_d \times [X_d]^2 \times M_d(\Gamma_{\mathrm{out}}).

At iterate :math:`q_h^n`, the code evaluates the requested frozen linearization

.. math::

   a_{\theta,\mu,\nu}^n
   =
   a_L^n + \theta^n a_N^n
   + \mu^n (T_h, \hat T_h)_{\Gamma_{\mathrm{out}}}
   + \nu^n (V_{G,h}\cdot n, \hat V_{G,h}\cdot n)_{\Gamma_{\mathrm{out}}}.

The outer iteration nevertheless attempts the exact mixed Newton step first,
using the requested ``mu``/``nu`` regularization and recording the requested
``theta`` only as a diagnostic/fallback control. The hand-assembled reference
assembly in this class remains intentionally serial, dense, and explicit.
Runtime selection can still dispatch live solves through alternate staged
implementations, but this class remains the reference backend for validation
and manuscript-aligned development.
"""

from __future__ import annotations

from typing import Callable, Optional

import basix
import numpy as np
from petsc4py import PETSc

from flowcell_2d.flow_cell_mesh_2d import make_structured_tri_mesh, make_unstructured_tri_mesh
from flowcell_2d.memo_backend.assembly import (
    assemble_gateaux_matrix as backend_assemble_gateaux_matrix,
    assemble_gateaux_matrix_fd as backend_assemble_gateaux_matrix_fd,
    initialize_linear_solver,
    local_coeffs as backend_local_coeffs,
    scatter_matrix as backend_scatter_matrix,
    scatter_vector as backend_scatter_vector,
    split_q as backend_split_q,
)
from flowcell_2d.memo_backend.model import IterationParameters, MemoParameters, MemoState, ParameterEstimates
from flowcell_2d.memo_backend.solve import (
    current_iteration_controls as backend_current_iteration_controls,
    evaluate_rt_field as backend_evaluate_rt_field,
    evaluate_wall_rt_field as backend_evaluate_wall_rt_field,
    evaluate_scalar_field as backend_evaluate_scalar_field,
    evaluate_trace_field as backend_evaluate_trace_field,
    evaluate_vector_dg_field as backend_evaluate_vector_dg_field,
    make_initial_state as backend_make_initial_state,
    outlet_observables as backend_outlet_observables,
    residual_array as backend_residual_array,
    select_iteration_parameters as backend_select_iteration_parameters,
    solution_array as backend_solution_array,
    solve as backend_solve,
    solver_diagnostics as backend_solver_diagnostics,
    state_from_q_vector as backend_state_from_q_vector,
    state_is_admissible as backend_state_is_admissible,
    state_margins as backend_state_margins,
    transfer_state_exact_from as backend_transfer_state_exact_from,
    transfer_state_from as backend_transfer_state_from,
    transfer_wall_rt_field as backend_transfer_wall_rt_field,
    vector_from_state as backend_vector_from_state,
)
from flowcell_2d.memo_backend.spaces import (
    assemble_constant_operators as backend_assemble_constant_operators,
    build_rt_global_maps as backend_build_rt_global_maps,
    build_space_layouts as backend_build_space_layouts,
    build_trace_layout as backend_build_trace_layout,
    estimate_discrete_constants as backend_estimate_discrete_constants,
    precompute_cell_data as backend_precompute_cell_data,
    trace_local_dofs as backend_trace_local_dofs,
)
from flowcell_2d.memo_backend.runtime import configure_solver_runtime
from flowcell_2d.solver_diagnostics import IterationControls, OutletObservables
from flowcell_2d.van_genuchten_m import VGM_Expressions


PETSc.Sys.pushErrorHandler("python")


DEFAULT_PRESSURE_FLOOR = 1.0e-8
DEFAULT_SATURATION_FLOOR = 1.0e-8
DEFAULT_SIGMA_THETA = 0.9
DEFAULT_RHO = 0.5
DEFAULT_THETA_INITIAL = 0.0
DEFAULT_THETA_INCREMENT = 0.2
DEFAULT_MU_MIN = 0.0
DEFAULT_NU_MIN = 1.0e-10
DEFAULT_DELTA_S = 1.0e-2
DEFAULT_MAX_IT = 40
DEFAULT_RESIDUAL_TOL = 1.0e-8
DEFAULT_STEP_TOL = 1.0e-10
DEFAULT_TERMINATION_CRITERION = "residual_or_step"
DEFAULT_LINE_SEARCH_BETA = 0.5
DEFAULT_ARMIJO = 1.0e-4
DEFAULT_MIN_ALPHA = 2.0 ** -14
DEFAULT_LAMBDA_G_B = -0.1


class FlowCellPETSc2D:
    r"""Hand-assembled serial PETSc implementation of the memo solver.

    The class keeps a small public surface for the operations we actually use
    in validation, testing, and paper workflows:

    - build the mesh and memo spaces,
    - assemble the constant mixed operators,
    - form the requested frozen linearization and exact Gateaux matrix,
    - construct/transfer admissible states,
    - run the safeguarded full-Newton-first outer iteration,
    - inspect outlet observables and solver diagnostics.
    """

    def __init__(
        self,
        N: int = 4,
        d: int = 0,
        *,
        K_G: np.ndarray | None = None,
        K_L: np.ndarray | None = None,
        P_in: float = 0.28,
        P_out: float = 0.1,
        P_gw: float = 0.01,
        R: float = 0.0089,
        petsc_options: Optional[dict] = None,
        varphi: float = 0.1,
        structured: bool = False,
        num_refinements: int = 0,
        m: float = 0.59,
        a: float = 0.5,
        b: float = 0.5,
        delta_s: float = DEFAULT_DELTA_S,
        quadrature_degree: int | None = None,
        trace_quadrature_degree: int | None = None,
        pressure_floor: float = DEFAULT_PRESSURE_FLOOR,
        saturation_floor: float = DEFAULT_SATURATION_FLOOR,
        residual_tol: float = DEFAULT_RESIDUAL_TOL,
        step_tol: float = DEFAULT_STEP_TOL,
        termination_criterion: str = DEFAULT_TERMINATION_CRITERION,
        max_it: int = DEFAULT_MAX_IT,
        line_search_beta: float = DEFAULT_LINE_SEARCH_BETA,
        armijo: float = DEFAULT_ARMIJO,
        min_alpha: float = DEFAULT_MIN_ALPHA,
        sigma_theta: float = DEFAULT_SIGMA_THETA,
        rho: float = DEFAULT_RHO,
        theta_initial: float = DEFAULT_THETA_INITIAL,
        theta_increment: float = DEFAULT_THETA_INCREMENT,
        mu_min: float = DEFAULT_MU_MIN,
        nu_min: float = DEFAULT_NU_MIN,
        parameter_update: str | Callable[..., dict] = "auto",
        theta_fixed: float | None = None,
        mu_fixed: float | None = None,
        nu_fixed: float | None = None,
        mesh_output_dir: str | None = None,
    ) -> None:
        if d < 0:
            raise ValueError("d must be at least 0")
        self.d = int(d)
        self.N = int(N)
        self.varphi = float(varphi)
        self.structured = bool(structured)
        self.P_in = float(P_in)
        self.P_out = float(P_out)
        self.P_gw = float(P_gw)
        self.R = float(R)
        self.delta_s = float(delta_s)
        self.pressure_floor = float(pressure_floor)
        self.saturation_floor = float(saturation_floor)
        self.residual_tol = float(residual_tol)
        self.step_tol = float(step_tol)
        if termination_criterion not in {"residual_or_step", "residual_and_step", "residual_only"}:
            raise ValueError(
                "termination_criterion must be one of "
                "{'residual_or_step', 'residual_and_step', 'residual_only'}"
            )
        self.termination_criterion = str(termination_criterion)
        self.max_it = int(max_it)
        self.line_search_beta = float(line_search_beta)
        self.armijo = float(armijo)
        self.min_alpha = float(min_alpha)
        self.sigma_theta = float(sigma_theta)
        self.rho = float(rho)
        self.theta_initial = float(theta_initial)
        self.theta_increment = float(theta_increment)
        self.mu_min = float(mu_min)
        self.nu_min = float(nu_min)
        self.parameter_update = parameter_update
        self.theta_fixed = None if theta_fixed is None else float(theta_fixed)
        self.mu_fixed = None if mu_fixed is None else float(mu_fixed)
        self.nu_fixed = None if nu_fixed is None else float(nu_fixed)
        self.petsc_options = dict(petsc_options or {})
        self.options_prefix = f"flow_cell_2d_petsc_{id(self)}_"

        self.K_G = np.eye(2, dtype=float) if K_G is None else np.asarray(K_G, dtype=float)
        self.K_L = np.eye(2, dtype=float) if K_L is None else np.asarray(K_L, dtype=float)
        if self.K_G.shape != (2, 2) or self.K_L.shape != (2, 2):
            raise ValueError("K_G and K_L must be 2x2 matrices")

        self.vgm = VGM_Expressions(R=R, m=m, a=a, b=b)
        self.m = float(self.vgm.m)
        self.a = float(self.vgm.a)
        self.b = float(self.vgm.b)
        self.lambda_g_b = DEFAULT_LAMBDA_G_B
        configure_solver_runtime(self)

        if quadrature_degree is None:
            quadrature_degree = max(2 * self.d + 4, 4)
        if trace_quadrature_degree is None:
            trace_quadrature_degree = max(2 * self.d + 4, 4)
        self.quadrature_degree = int(quadrature_degree)
        self.trace_quadrature_degree = int(trace_quadrature_degree)

        self.mesh = (
            make_structured_tri_mesh(
                N=self.N,
                phi=self.varphi,
                num_refinements=num_refinements,
                output_dir=mesh_output_dir,
            )
            if self.structured
            else make_unstructured_tri_mesh(
                N=self.N,
                phi=self.varphi,
                num_refinements=num_refinements,
                output_dir=mesh_output_dir,
            )
        )

        # Basix numbers triangular RT elements starting at degree 1, where
        # ``degree=1`` is the mathematical lowest-order space RT_0. Therefore
        # the memo space RT_d is created using ``self.d + 1`` here.
        self.scalar_element = basix.create_element(
            basix.ElementFamily.P,
            basix.CellType.triangle,
            self.d,
            lagrange_variant=basix.LagrangeVariant.equispaced,
            discontinuous=True,
        )
        self.trace_element = basix.create_element(
            basix.ElementFamily.P,
            basix.CellType.interval,
            self.d,
            lagrange_variant=basix.LagrangeVariant.equispaced,
            discontinuous=True,
        )
        self.rt_element = basix.create_element(
            basix.ElementFamily.RT,
            basix.CellType.triangle,
            self.d + 1,
        )
        self.scalar_dim = int(self.scalar_element.dim)
        self.trace_dim = int(self.trace_element.dim)
        self.rt_dim = int(self.rt_element.dim)
        self.vector_dim = 2 * self.scalar_dim
        self.rt_edge_dofs = len(self.rt_element.entity_dofs[1][0])
        self.rt_interior_dofs = len(self.rt_element.entity_dofs[2][0])

        self.volume_points, self.volume_weights_ref = basix.make_quadrature(
            basix.CellType.triangle,
            self.quadrature_degree,
        )
        self.trace_points, self.trace_weights_ref = basix.make_quadrature(
            basix.CellType.interval,
            self.trace_quadrature_degree,
        )

        scalar_tab = self.scalar_element.tabulate(1, self.volume_points)
        self.scalar_values_ref = scalar_tab[0, :, :, 0]
        self.scalar_grads_ref = np.stack([scalar_tab[1, :, :, 0], scalar_tab[2, :, :, 0]], axis=-1)
        rt_tab = self.rt_element.tabulate(1, self.volume_points)
        self.rt_values_ref = rt_tab[0]
        self.rt_div_ref = rt_tab[1, :, :, 0] + rt_tab[2, :, :, 1]
        self.trace_values_ref = self.trace_element.tabulate(0, self.trace_points)[0, :, :, 0]
        self.trace_interp = self.trace_element.interpolation_matrix
        self.rt_interp = self.rt_element.interpolation_matrix
        self.rt_edge_transform = self.rt_element.entity_transformations().get("interval")
        self.rt_edge_transform = None if self.rt_edge_transform is None else self.rt_edge_transform[0]
        self.local_edge_vertices = ((1, 2), (0, 2), (0, 1))
        self.local_edge_reference_points = {
            0: np.column_stack([1.0 - self.trace_points[:, 0], self.trace_points[:, 0]]),
            1: np.column_stack([np.zeros_like(self.trace_points[:, 0]), self.trace_points[:, 0]]),
            2: np.column_stack([self.trace_points[:, 0], np.zeros_like(self.trace_points[:, 0])]),
        }
        self.local_edge_reference_lengths = {0: np.sqrt(2.0), 1: 1.0, 2: 1.0}

        self.build_space_layouts()
        self.build_rt_global_maps()
        self.build_trace_layout()
        self.precompute_cell_data()
        self.assemble_constant_operators()
        self.estimate_discrete_constants()

        self.linear_ksp: PETSc.KSP | None = None
        self.linear_mat: PETSc.Mat | None = None
        self.linear_rhs: PETSc.Vec | None = None
        self.linear_sol: PETSc.Vec | None = None
        self.linear_mat_nnz: np.ndarray | None = None
        self.linear_fixed_bottom_left_rows: list[tuple[int, np.ndarray, np.ndarray]] | None = None
        self.linear_fixed_top_right_rows: list[tuple[int, np.ndarray, np.ndarray]] | None = None

        self.iteration_history: list[dict] = []
        self.adaptive_iteration_history: list[dict] = []
        self.current_q: np.ndarray | None = None
        self.current_w: np.ndarray | None = None
        self.latest_parameters: IterationParameters | None = None
        self.latest_requested_parameters: IterationParameters | None = None
        self.latest_parameter_diagnostics: dict[str, float | bool] | None = None
        self.latest_linear_solve_diagnostics: dict[str, float | int | str | bool | None] | None = None
        self.latest_estimates: ParameterEstimates | None = None
        self.latest_localized_estimates = None
        self.latest_stability_certificate_summary: dict[str, float | int | str | bool | None] | None = None
        self.bt_pinv = getattr(self, "bt_pinv", None)
        self._triangulation = None
        self._trifinder = None
        self._transfer_plan_cache: dict[tuple[int, int, int], dict] = {}

        self.Eg_mixed: float | None = None
        self.El_mixed: float | None = None
        self.Eg_mixed_bot: float | None = None
        self.Ug_out: float | None = None
        self.Ul_out: float | None = None
        self.s_out: float | None = None

    def build_space_layouts(self) -> None:
        backend_build_space_layouts(self)

    def build_rt_global_maps(self) -> None:
        backend_build_rt_global_maps(self)

    def build_trace_layout(self) -> None:
        backend_build_trace_layout(self)

    def trace_local_dofs(self, global_edge: int) -> np.ndarray:
        return backend_trace_local_dofs(self, global_edge)

    def precompute_cell_data(self) -> None:
        backend_precompute_cell_data(self)

    def assemble_constant_operators(self) -> None:
        backend_assemble_constant_operators(self)

    def estimate_discrete_constants(self) -> None:
        backend_estimate_discrete_constants(self)

    @staticmethod
    def scatter_vector(
        target: np.ndarray,
        dofs: np.ndarray,
        local: np.ndarray,
        *,
        transform: np.ndarray | None = None,
    ) -> None:
        backend_scatter_vector(target, dofs, local, transform=transform)

    @staticmethod
    def scatter_matrix(
        target: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        local: np.ndarray,
        *,
        row_transform: np.ndarray | None = None,
        col_transform: np.ndarray | None = None,
    ) -> None:
        backend_scatter_matrix(
            target,
            rows,
            cols,
            local,
            row_transform=row_transform,
            col_transform=col_transform,
        )

    def print_dimensionless_parameters(self) -> None:
        print(
            f"K_G = {self.K_G}, K_L = {self.K_L}, P_in = {self.P_in}, "
            f"P_out = {self.P_out}, P_gw = {self.P_gw}, R = {self.R}, "
            f"delta_s = {self.delta_s}, varphi = {self.varphi}"
        )

    def local_coeffs(self, vector: np.ndarray, dofs: np.ndarray, transform: np.ndarray | None = None) -> np.ndarray:
        return backend_local_coeffs(self, vector, dofs, transform=transform)

    def split_q(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return backend_split_q(self, q)

    def vector_from_state(self, state: MemoState) -> np.ndarray:
        return backend_vector_from_state(self, state)

    def state_from_q_vector(
        self,
        q: np.ndarray,
        *,
        U_G: np.ndarray | None = None,
        U_L: np.ndarray | None = None,
    ) -> MemoState:
        return backend_state_from_q_vector(self, q, U_G=U_G, U_L=U_L)

    def assemble(self) -> None:
        initialize_linear_solver(self)

    def assemble_gateaux_matrix(self, q: np.ndarray) -> np.ndarray:
        return backend_assemble_gateaux_matrix(self, q)

    def assemble_gateaux_matrix_fd(self, q: np.ndarray) -> np.ndarray:
        return backend_assemble_gateaux_matrix_fd(self, q)

    def residual_array(self, q: np.ndarray | None = None) -> np.ndarray:
        return backend_residual_array(self, q=q)

    def solution_array(self) -> np.ndarray:
        return backend_solution_array(self)

    def state_margins(self, q: np.ndarray) -> dict[str, float]:
        return backend_state_margins(self, q)

    def state_is_admissible(self, q: np.ndarray) -> bool:
        return backend_state_is_admissible(self, q)

    def select_iteration_parameters(
        self,
        q: np.ndarray,
        *,
        theta_previous: float,
    ) -> IterationParameters:
        return backend_select_iteration_parameters(self, q, theta_previous=theta_previous)

    def make_initial_state(self) -> MemoState:
        return backend_make_initial_state(self)

    def evaluate_scalar_field(self, coeffs: np.ndarray, point: np.ndarray) -> float:
        return backend_evaluate_scalar_field(self, coeffs, point)

    def evaluate_vector_dg_field(self, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
        return backend_evaluate_vector_dg_field(self, coeffs, point)

    def evaluate_rt_field(self, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
        return backend_evaluate_rt_field(self, coeffs, point)

    def evaluate_wall_rt_field(self, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
        return backend_evaluate_wall_rt_field(self, coeffs, point)

    def evaluate_trace_field(self, coeffs: np.ndarray, x_coord: float) -> float:
        return backend_evaluate_trace_field(self, coeffs, x_coord)

    def transfer_state_exact_from(self, source_solver: "FlowCellPETSc2D", source_state: MemoState) -> MemoState:
        return backend_transfer_state_exact_from(self, source_solver, source_state)

    def transfer_state_from(self, source_solver: "FlowCellPETSc2D", source_state: MemoState) -> MemoState:
        return backend_transfer_state_from(self, source_solver, source_state)

    def transfer_wall_rt_field(self, source_solver: "FlowCellPETSc2D", coeffs: np.ndarray) -> np.ndarray:
        return backend_transfer_wall_rt_field(self, source_solver, coeffs)

    def current_iteration_controls(self) -> IterationControls:
        return backend_current_iteration_controls(self)

    def outlet_observables(self, state: MemoState | None = None) -> OutletObservables:
        return backend_outlet_observables(self, state=state)

    def solver_diagnostics(
        self,
        state: MemoState | None = None,
    ) -> dict[str, float | int | str | bool | None]:
        return backend_solver_diagnostics(self, state=state)

    def solve(self, initial_guess: MemoState | None = None) -> MemoState:
        return backend_solve(self, initial_guess=initial_guess)


__all__ = [
    "DEFAULT_ARMIJO",
    "DEFAULT_DELTA_S",
    "DEFAULT_LINE_SEARCH_BETA",
    "DEFAULT_MAX_IT",
    "DEFAULT_MIN_ALPHA",
    "DEFAULT_MU_MIN",
    "DEFAULT_NU_MIN",
    "DEFAULT_RESIDUAL_TOL",
    "DEFAULT_RHO",
    "DEFAULT_SATURATION_FLOOR",
    "DEFAULT_SIGMA_THETA",
    "DEFAULT_STEP_TOL",
    "DEFAULT_THETA_INCREMENT",
    "DEFAULT_THETA_INITIAL",
    "FlowCellPETSc2D",
    "IterationParameters",
    "MemoParameters",
    "MemoState",
    "ParameterEstimates",
]
