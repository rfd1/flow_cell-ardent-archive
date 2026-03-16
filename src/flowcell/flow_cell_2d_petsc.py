"""Memo-exact serial PETSc solver for the 2D mixed flow-cell model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import basix
import numpy as np
from petsc4py import PETSc

from flowcell.flow_cell_mesh_2d import (
    TriangleFlowCellMesh,
    make_structured_tri_mesh,
    make_unstructured_tri_mesh,
)
from flowcell.units import (
    GPU_to_SI,
    R_SI_UNITS,
    bar_to_Pa,
    celcius_to_kelvin,
    inches_to_meters,
    mil_to_meters,
    psig_to_Pa,
)
from flowcell.van_genuchten_m import (
    VGM_Expressions,
    lm_l_below_cut,
    lm_l_prime_below_cut,
    negative_lmlpcp_p_below_cut,
    p_c_prime_below_cut,
)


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
DEFAULT_LINE_SEARCH_BETA = 0.5
DEFAULT_ARMIJO = 1.0e-4
DEFAULT_MIN_ALPHA = 2.0 ** -14
DEFAULT_LAMBDA_G_B = -0.1


def get_p_wg(T: float) -> float:
    """Get the saturation pressure of water in Pa."""

    a1 = 875278.0
    a2 = -5958.08
    a3 = 10.18
    return a1 + a2 * T + a3 * T * T


class Parameters:
    """Dimensionless 2D parameter helper aligned with the legacy 2D defaults."""

    def __init__(
        self,
        p_f__psig: float = 140.0,
        p_w__psig: float = 38.0,
        p_out__psig: float = 0.0,
        r_bar: float = 0.0990,
        m: float = 0.59,
        a: float = 0.5,
        b: float = 0.5,
        delta_s: float = DEFAULT_DELTA_S,
    ) -> None:
        self.l_x = inches_to_meters(3.0)
        self.l_y = inches_to_meters(30.0)
        self.h = 2.0 * mil_to_meters(12.0)
        self.k_l = np.array([[1.75e-10, 0.0], [0.0, 1.04e-10]], dtype=float)
        self.k_g = self.k_l.copy()
        self.mu_l = 1.0e-3
        self.mu_g = 1.81e-5
        self.d_l = 55300.0
        self.T = celcius_to_kelvin(20.0)
        self.r = bar_to_Pa(r_bar)
        self.pi = GPU_to_SI(131.3)
        self.m = float(m)
        self.a = float(a)
        self.b = float(b)
        self.delta_s = float(delta_s)

        self.p_f = psig_to_Pa(p_f__psig)
        self.p_w = psig_to_Pa(p_w__psig)
        self.p_out = psig_to_Pa(p_out__psig)
        self.p_gw = get_p_wg(self.T)
        self.is_scaled = False

    def scale(self) -> None:
        self.d_f = self.p_f / (R_SI_UNITS * self.T)
        L = np.array([[1.0 / self.l_x, 0.0], [0.0, 1.0 / self.l_y]], dtype=float)
        self.K_G = self.d_f * self.h * L @ self.k_g @ L / (self.mu_g * self.pi)
        self.K_L = self.d_l * self.h * L @ self.k_l @ L / (self.mu_l * self.pi)
        self.R = self.r / self.p_f
        self.P_in = self.p_w / self.p_f
        self.P_out = self.p_out / self.p_f
        self.P_gw = self.p_gw / self.p_f
        self.is_scaled = True

    def make_kwargs(self) -> dict:
        if not self.is_scaled:
            self.scale()
        return {
            "P_in": self.P_in,
            "P_out": self.P_out,
            "P_gw": self.P_gw,
            "K_G": self.K_G,
            "K_L": self.K_L,
            "R": self.R,
            "m": self.m,
            "a": self.a,
            "b": self.b,
            "delta_s": self.delta_s,
        }


@dataclass(frozen=True)
class QLayout:
    P: slice
    S: slice
    V_G: slice
    V_S: slice
    T: slice


@dataclass(frozen=True)
class WLayout:
    U_G: slice
    U_L: slice


@dataclass
class IterationParameters:
    theta: float
    mu: float
    nu: float


@dataclass
class ParameterEstimates:
    gamma_G: float
    gamma_S: float
    B_G: float
    B_S: float
    eta_T: float
    M_GP: float
    M_GS: float
    M_LS: float
    M_LG: float
    M_F: float
    M_Gamma: float
    C_Gdiv: float
    C_Ldiv: float
    C_LGamma: float
    C_Z0: float


@dataclass
class FlowCellPETSc2DState:
    P: np.ndarray
    S: np.ndarray
    V_G: np.ndarray
    V_S: np.ndarray
    T: np.ndarray
    U_G: np.ndarray
    U_L: np.ndarray


@dataclass
class _CellData:
    vertices: np.ndarray
    detJ: float
    area: float
    invJT: np.ndarray
    rt_transform: np.ndarray
    scalar_values: np.ndarray
    scalar_gradients: np.ndarray
    rt_values: np.ndarray
    rt_divergence: np.ndarray
    volume_weights: np.ndarray
    outlet_rt_traces: dict[int, np.ndarray]
    inlet_rt_traces: dict[int, np.ndarray]
    outlet_trace_basis: dict[int, np.ndarray]
    trace_weights: dict[int, np.ndarray]


def _safe_eigh_max(A: np.ndarray, B: np.ndarray) -> float:
    evals = np.linalg.eigvals(np.linalg.solve(B, A))
    return float(np.sqrt(max(np.real(evals).max(), 0.0)))


def _safe_qr_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _barycentric_coordinates(vertices: np.ndarray, point: np.ndarray) -> np.ndarray:
    matrix = np.array(
        [
            [vertices[0, 0], vertices[1, 0], vertices[2, 0]],
            [vertices[0, 1], vertices[1, 1], vertices[2, 1]],
            [1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    rhs = np.array([point[0], point[1], 1.0], dtype=float)
    return np.linalg.solve(matrix, rhs)


class FlowCellPETSc2D:
    """Hand-assembled serial PETSc implementation of the memo linearization."""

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
        self._lambda_g_b = DEFAULT_LAMBDA_G_B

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

        self._build_space_layouts()
        self._build_rt_global_maps()
        self._build_trace_layout()
        self._precompute_cell_data()
        self._assemble_constant_operators()
        self._estimate_discrete_constants()

        self.linear_ksp: PETSc.KSP | None = None
        self.linear_mat: PETSc.Mat | None = None
        self.linear_rhs: PETSc.Vec | None = None
        self.linear_sol: PETSc.Vec | None = None

        self.iteration_history: list[dict] = []
        self.adaptive_iteration_history: list[dict] = []
        self._current_q: np.ndarray | None = None
        self._current_w: np.ndarray | None = None
        self.latest_parameters: IterationParameters | None = None
        self.latest_estimates: ParameterEstimates | None = None

        self.Eg_mixed: float | None = None
        self.El_mixed: float | None = None
        self.Eg_mixed_bot: float | None = None
        self.Ug_out: float | None = None
        self.Ul_out: float | None = None
        self.s_out: float | None = None

    def _build_space_layouts(self) -> None:
        num_cells = len(self.mesh.cells)
        n_P = num_cells * self.scalar_dim
        n_S = n_P
        self.scalar_cell_dofs = np.arange(n_P, dtype=np.int32).reshape(num_cells, self.scalar_dim)
        self.s_cell_dofs = self.scalar_cell_dofs.copy()
        n_VS = num_cells * self.vector_dim
        self.vector_cell_dofs = np.arange(n_VS, dtype=np.int32).reshape(num_cells, self.vector_dim)

        self.num_q_dofs_partial = 2 * n_P + n_VS
        self.num_w_dofs_partial = 0
        self.q_layout = QLayout(
            P=slice(0, n_P),
            S=slice(n_P, 2 * n_P),
            V_G=slice(0, 0),
            V_S=slice(2 * n_P, 2 * n_P + n_VS),
            T=slice(0, 0),
        )
        self.w_layout = WLayout(U_G=slice(0, 0), U_L=slice(0, 0))

    def _build_rt_global_maps(self) -> None:
        num_edges = len(self.mesh.edges)
        self.rt_cell_transforms: list[np.ndarray] = []
        self.rt_full_dofs = np.empty((len(self.mesh.cells), self.rt_dim), dtype=np.int32)
        self.rt_wall_dofs = np.full((len(self.mesh.cells), self.rt_dim), -1, dtype=np.int32)
        self.rt_outletzero_dofs = np.full((len(self.mesh.cells), self.rt_dim), -1, dtype=np.int32)

        edge_offsets_full = {edge: edge * self.rt_edge_dofs for edge in range(num_edges)}
        next_full = num_edges * self.rt_edge_dofs

        nonwall_edges = [
            edge for edge, label in enumerate(self.mesh.edge_boundary_labels) if label not in {"left", "right"}
        ]
        edge_offsets_wall = {
            edge: offset * self.rt_edge_dofs for offset, edge in enumerate(nonwall_edges)
        }
        next_wall = len(nonwall_edges) * self.rt_edge_dofs

        outletzero_edges = [
            edge
            for edge, label in enumerate(self.mesh.edge_boundary_labels)
            if label not in {"left", "right", "outlet"}
        ]
        edge_offsets_outletzero = {
            edge: offset * self.rt_edge_dofs for offset, edge in enumerate(outletzero_edges)
        }
        next_outletzero = len(outletzero_edges) * self.rt_edge_dofs

        for cell, edges in enumerate(self.mesh.cell_edges):
            transform = np.eye(self.rt_dim, dtype=float)
            if self.rt_edge_transform is not None:
                for local_edge, sign in enumerate(self.mesh.cell_edge_signs[cell]):
                    if sign > 0:
                        continue
                    edge_dofs = self.rt_element.entity_dofs[1][local_edge]
                    transform[np.ix_(edge_dofs, edge_dofs)] = self.rt_edge_transform
            self.rt_cell_transforms.append(transform)

            for local_edge, global_edge in enumerate(edges):
                edge_dofs = self.rt_element.entity_dofs[1][local_edge]
                full_offset = edge_offsets_full[int(global_edge)]
                self.rt_full_dofs[cell, edge_dofs] = full_offset + np.arange(self.rt_edge_dofs, dtype=np.int32)

                wall_offset = edge_offsets_wall.get(int(global_edge))
                if wall_offset is not None:
                    self.rt_wall_dofs[cell, edge_dofs] = wall_offset + np.arange(self.rt_edge_dofs, dtype=np.int32)

                outletzero_offset = edge_offsets_outletzero.get(int(global_edge))
                if outletzero_offset is not None:
                    self.rt_outletzero_dofs[cell, edge_dofs] = outletzero_offset + np.arange(
                        self.rt_edge_dofs, dtype=np.int32
                    )

            if self.rt_interior_dofs:
                interior = np.asarray(self.rt_element.entity_dofs[2][0], dtype=np.int32)
                full_offset = next_full
                wall_offset = next_wall
                outletzero_offset = next_outletzero
                self.rt_full_dofs[cell, interior] = full_offset + np.arange(self.rt_interior_dofs, dtype=np.int32)
                self.rt_wall_dofs[cell, interior] = wall_offset + np.arange(self.rt_interior_dofs, dtype=np.int32)
                self.rt_outletzero_dofs[cell, interior] = outletzero_offset + np.arange(
                    self.rt_interior_dofs, dtype=np.int32
                )
                next_full += self.rt_interior_dofs
                next_wall += self.rt_interior_dofs
                next_outletzero += self.rt_interior_dofs

        n_P = self.q_layout.P.stop
        n_S = self.q_layout.S.stop
        n_VG = next_full
        n_VS = self.q_layout.V_S.stop - self.q_layout.V_S.start
        self.q_layout = QLayout(
            P=self.q_layout.P,
            S=self.q_layout.S,
            V_G=slice(n_S, n_S + n_VG),
            V_S=slice(n_S + n_VG, n_S + n_VG + n_VS),
            T=slice(0, 0),
        )
        self.w_layout = WLayout(
            U_G=slice(0, next_wall),
            U_L=slice(next_wall, 2 * next_wall),
        )
        self.num_rt_full_dofs = next_full
        self.num_rt_wall_dofs = next_wall
        self.num_rt_outletzero_dofs = next_outletzero

    def _build_trace_layout(self) -> None:
        self.outlet_edge_to_trace_index = {int(edge): i for i, edge in enumerate(self.mesh.outlet_edges)}
        self.outlet_edge_to_trace_offset = {
            int(edge): i * self.trace_dim for i, edge in enumerate(self.mesh.outlet_edges)
        }
        n_T = len(self.mesh.outlet_edges) * self.trace_dim
        start = self.q_layout.V_S.stop
        self.q_layout = QLayout(
            P=self.q_layout.P,
            S=self.q_layout.S,
            V_G=self.q_layout.V_G,
            V_S=self.q_layout.V_S,
            T=slice(start, start + n_T),
        )
        self.num_q_dofs = self.q_layout.T.stop
        self.num_w_dofs = self.w_layout.U_L.stop
        self.num_dofs = self.num_q_dofs + self.num_w_dofs
        self.trace_edge_dofs = np.arange(n_T, dtype=np.int32).reshape(len(self.mesh.outlet_edges), self.trace_dim)
        self.space_dimensions = {
            "P": self.q_layout.P.stop - self.q_layout.P.start,
            "S": self.q_layout.S.stop - self.q_layout.S.start,
            "V_G": self.q_layout.V_G.stop - self.q_layout.V_G.start,
            "V_S": self.q_layout.V_S.stop - self.q_layout.V_S.start,
            "T": self.q_layout.T.stop - self.q_layout.T.start,
            "U_G": self.w_layout.U_G.stop - self.w_layout.U_G.start,
            "U_L": self.w_layout.U_L.stop - self.w_layout.U_L.start,
        }

    def _trace_local_dofs(self, global_edge: int) -> np.ndarray:
        return self.trace_edge_dofs[self.outlet_edge_to_trace_index[int(global_edge)]]

    def _precompute_cell_data(self) -> None:
        rt_edge_tabs = {
            edge: self.rt_element.tabulate(0, points)[0]
            for edge, points in self.local_edge_reference_points.items()
        }
        self.cell_data: list[_CellData] = []
        for cell, vertices_idx in enumerate(self.mesh.cells):
            vertices = self.mesh.coordinates[vertices_idx]
            J = np.column_stack([vertices[1] - vertices[0], vertices[2] - vertices[0]])
            detJ = float(np.linalg.det(J))
            invJT = np.linalg.inv(J).T
            area = 0.5 * abs(detJ)
            scalar_gradients = np.einsum("ab,qib->qia", invJT, self.scalar_grads_ref)
            rt_values = np.einsum("ab,qib->qia", J / detJ, self.rt_values_ref)
            rt_divergence = self.rt_div_ref / detJ
            volume_weights = abs(detJ) * self.volume_weights_ref

            outlet_rt_traces: dict[int, np.ndarray] = {}
            inlet_rt_traces: dict[int, np.ndarray] = {}
            outlet_trace_basis: dict[int, np.ndarray] = {}
            trace_weights: dict[int, np.ndarray] = {}
            for local_edge, global_edge in enumerate(self.mesh.cell_edges[cell]):
                a_local, b_local = self.local_edge_vertices[local_edge]
                p0 = vertices[a_local]
                p1 = vertices[b_local]
                edge_length = float(np.linalg.norm(p1 - p0))
                if edge_length <= 0.0:
                    continue

                rt_values_edge = np.einsum("ab,qib->qia", J / detJ, rt_edge_tabs[local_edge])
                label = self.mesh.edge_boundary_labels[int(global_edge)]
                if label == "outlet":
                    traces = rt_values_edge[:, :, 1]
                    outlet_rt_traces[int(global_edge)] = traces
                    t_global = self.trace_points[:, 0]
                    if self.mesh.cell_edge_signs[cell, local_edge] < 0:
                        t_global = 1.0 - t_global
                    outlet_trace_basis[int(global_edge)] = self.trace_element.tabulate(
                        0, t_global.reshape(-1, 1)
                    )[0, :, :, 0]
                    trace_weights[int(global_edge)] = edge_length * self.trace_weights_ref
                elif label == "inlet":
                    inlet_rt_traces[int(global_edge)] = -rt_values_edge[:, :, 1]
                    trace_weights[int(global_edge)] = edge_length * self.trace_weights_ref

            self.cell_data.append(
                _CellData(
                    vertices=vertices,
                    detJ=detJ,
                    area=area,
                    invJT=invJT,
                    rt_transform=self.rt_cell_transforms[cell],
                    scalar_values=self.scalar_values_ref.copy(),
                    scalar_gradients=scalar_gradients,
                    rt_values=rt_values,
                    rt_divergence=rt_divergence,
                    volume_weights=volume_weights,
                    outlet_rt_traces=outlet_rt_traces,
                    inlet_rt_traces=inlet_rt_traces,
                    outlet_trace_basis=outlet_trace_basis,
                    trace_weights=trace_weights,
                )
            )

    def _assemble_constant_operators(self) -> None:
        self.B = np.zeros((self.num_w_dofs, self.num_q_dofs), dtype=float)
        self.ell = np.zeros(self.num_w_dofs, dtype=float)
        self.M_q = np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        self.M_w = np.zeros((self.num_w_dofs, self.num_w_dofs), dtype=float)
        self.D_g = np.zeros((self.space_dimensions["P"], self.space_dimensions["U_G"]), dtype=float)
        self.D_l = np.zeros((self.space_dimensions["S"], self.space_dimensions["U_L"]), dtype=float)
        self.D_l_zero = np.zeros((self.space_dimensions["S"], self.num_rt_outletzero_dofs), dtype=float)
        self.N_l = np.zeros((self.space_dimensions["T"], self.space_dimensions["U_L"]), dtype=float)
        self.bottom_flux_vector = np.zeros(self.space_dimensions["U_L"], dtype=float)
        self.outlet_flux_vector = np.zeros(self.space_dimensions["U_G"], dtype=float)
        self.outlet_flux_vector_l = np.zeros(self.space_dimensions["U_L"], dtype=float)
        self.outlet_trace_integral = np.zeros(self.space_dimensions["T"], dtype=float)
        self.M_rt_wall = np.zeros((self.space_dimensions["U_G"], self.space_dimensions["U_G"]), dtype=float)
        self.M_rt_outletzero = np.zeros((self.num_rt_outletzero_dofs, self.num_rt_outletzero_dofs), dtype=float)

        for cell, data in enumerate(self.cell_data):
            P_dofs = self.q_layout.P.start + self.scalar_cell_dofs[cell]
            S_dofs = self.q_layout.S.start + self.s_cell_dofs[cell]
            V_G_dofs = self.q_layout.V_G.start + self.rt_full_dofs[cell]
            V_S_dofs = self.q_layout.V_S.start + self.vector_cell_dofs[cell]
            U_G_dofs = self.w_layout.U_G.start + self.rt_wall_dofs[cell]
            U_L_dofs = self.w_layout.U_L.start + self.rt_wall_dofs[cell]

            scalar_mass = np.zeros((self.scalar_dim, self.scalar_dim), dtype=float)
            vector_mass = np.zeros((self.vector_dim, self.vector_dim), dtype=float)
            rt_mass = np.zeros((self.rt_dim, self.rt_dim), dtype=float)
            p_div = np.zeros((self.rt_dim, self.scalar_dim), dtype=float)
            s_div = np.zeros((self.rt_dim, self.scalar_dim), dtype=float)
            vs_rt = np.zeros((self.rt_dim, self.vector_dim), dtype=float)

            for q, weight in enumerate(data.volume_weights):
                phi = data.scalar_values[q]
                rt_val = data.rt_values[q]
                div_rt = data.rt_divergence[q]
                scalar_mass += weight * np.outer(phi, phi)
                for i in range(self.scalar_dim):
                    vector_mass[i, : self.scalar_dim] += 0.0
                for i in range(self.scalar_dim):
                    for j in range(self.scalar_dim):
                        vector_mass[i, j] += weight * phi[i] * phi[j]
                        vector_mass[self.scalar_dim + i, self.scalar_dim + j] += weight * phi[i] * phi[j]
                rt_mass += weight * (rt_val @ rt_val.T)
                p_div += weight * np.outer(div_rt, phi)
                s_div += weight * np.outer(div_rt, phi)
                vs_rt[:, : self.scalar_dim] -= weight * rt_val[:, 0:1] @ phi.reshape(1, -1)
                vs_rt[:, self.scalar_dim :] -= weight * rt_val[:, 1:2] @ phi.reshape(1, -1)

            self._scatter_matrix(self.M_q, P_dofs, P_dofs, scalar_mass)
            self._scatter_matrix(self.M_q, S_dofs, S_dofs, scalar_mass)
            self._scatter_matrix(
                self.M_q,
                V_G_dofs,
                V_G_dofs,
                rt_mass,
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(self.M_q, V_S_dofs, V_S_dofs, vector_mass)

            self._scatter_matrix(
                self.B,
                U_G_dofs,
                P_dofs,
                p_div,
                row_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.B,
                U_G_dofs,
                V_G_dofs,
                -rt_mass,
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.B,
                U_L_dofs,
                S_dofs,
                s_div,
                row_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.B,
                U_L_dofs,
                V_S_dofs,
                vs_rt,
                row_transform=data.rt_transform,
            )

            self._scatter_matrix(
                self.M_w,
                U_G_dofs,
                U_G_dofs,
                rt_mass,
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.M_w,
                U_L_dofs,
                U_L_dofs,
                rt_mass,
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.M_rt_wall,
                self.rt_wall_dofs[cell],
                self.rt_wall_dofs[cell],
                rt_mass,
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.M_rt_outletzero,
                self.rt_outletzero_dofs[cell],
                self.rt_outletzero_dofs[cell],
                rt_mass,
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.D_g,
                self.scalar_cell_dofs[cell],
                self.rt_wall_dofs[cell],
                p_div.T,
                row_transform=None,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.D_l,
                self.s_cell_dofs[cell],
                self.rt_wall_dofs[cell],
                s_div.T,
                row_transform=None,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(
                self.D_l_zero,
                self.s_cell_dofs[cell],
                self.rt_outletzero_dofs[cell],
                s_div.T,
                row_transform=None,
                col_transform=data.rt_transform,
            )

            for local_edge, global_edge in enumerate(self.mesh.cell_edges[cell]):
                label = self.mesh.edge_boundary_labels[int(global_edge)]
                if label == "outlet":
                    rt_trace = data.outlet_rt_traces[int(global_edge)]
                    trace_basis = data.outlet_trace_basis[int(global_edge)]
                    weights = data.trace_weights[int(global_edge)]
                    trace_dofs = self._trace_local_dofs(int(global_edge))
                    outlet_dofs = self.q_layout.T.start + trace_dofs
                    t_ul = np.zeros((self.rt_dim, self.trace_dim), dtype=float)
                    trace_mass = np.zeros((self.trace_dim, self.trace_dim), dtype=float)
                    outlet_flux = np.zeros(self.rt_dim, dtype=float)
                    trace_integral = np.zeros(self.trace_dim, dtype=float)
                    for q, weight in enumerate(weights):
                        psi = trace_basis[q]
                        rt_n = rt_trace[q]
                        t_ul -= weight * np.outer(rt_n, psi)
                        trace_mass += weight * np.outer(psi, psi)
                        outlet_flux += weight * rt_n
                        trace_integral += weight * psi
                    self._scatter_matrix(
                        self.B,
                        U_L_dofs,
                        outlet_dofs,
                        t_ul,
                        row_transform=data.rt_transform,
                    )
                    self._scatter_matrix(self.M_q, outlet_dofs, outlet_dofs, trace_mass)
                    self._scatter_matrix(
                        self.N_l,
                        trace_dofs,
                        self.rt_wall_dofs[cell],
                        -t_ul.T,
                        row_transform=None,
                        col_transform=data.rt_transform,
                    )
                    self._scatter_matrix(
                        self.M_q,
                        V_G_dofs,
                        V_G_dofs,
                        np.zeros((self.rt_dim, self.rt_dim), dtype=float),
                        row_transform=data.rt_transform,
                        col_transform=data.rt_transform,
                    )
                    self._scatter_vector(
                        self.outlet_flux_vector,
                        self.rt_wall_dofs[cell],
                        outlet_flux,
                        transform=data.rt_transform,
                    )
                    self._scatter_vector(
                        self.outlet_flux_vector_l,
                        self.rt_wall_dofs[cell],
                        outlet_flux,
                        transform=data.rt_transform,
                    )
                    self._scatter_vector(
                        self.outlet_trace_integral,
                        trace_dofs,
                        trace_integral,
                    )
                elif label == "inlet":
                    rt_trace = data.inlet_rt_traces[int(global_edge)]
                    weights = data.trace_weights[int(global_edge)]
                    gas_bc = np.zeros(self.rt_dim, dtype=float)
                    liquid_bc = np.zeros(self.rt_dim, dtype=float)
                    inlet_flux = np.zeros(self.rt_dim, dtype=float)
                    for q, weight in enumerate(weights):
                        rt_n = rt_trace[q]
                        gas_bc += weight * self.P_in * rt_n
                        liquid_bc += weight * (1.0 - self.delta_s) * rt_n
                        inlet_flux += weight * rt_n
                    self._scatter_vector(self.ell, U_G_dofs, gas_bc, transform=data.rt_transform)
                    self._scatter_vector(self.ell, U_L_dofs, liquid_bc, transform=data.rt_transform)
                    self._scatter_vector(
                        self.bottom_flux_vector,
                        self.rt_wall_dofs[cell],
                        inlet_flux,
                        transform=data.rt_transform,
                    )

        for edge_index, edge in enumerate(self.mesh.outlet_edges):
            if edge_index >= len(self.trace_edge_dofs):
                break

    def _estimate_discrete_constants(self) -> None:
        rhs_mass_P = self.M_q[self.q_layout.P, self.q_layout.P]
        rhs_mass_S = self.M_q[self.q_layout.S, self.q_layout.S]
        mass_T = self.M_q[self.q_layout.T, self.q_layout.T]
        S_g = self.D_g @ np.linalg.solve(self.M_rt_wall, self.D_g.T)
        S_l = self.D_l_zero @ np.linalg.solve(self.M_rt_outletzero, self.D_l_zero.T)
        c_g_sq = np.real(np.linalg.eigvals(rhs_mass_P @ np.linalg.inv(S_g))).max()
        c_l_sq = np.real(np.linalg.eigvals(rhs_mass_S @ np.linalg.inv(S_l))).max()

        rows = self.D_l.shape[0] + self.N_l.shape[0]
        KKT = np.zeros((self.num_rt_wall_dofs + rows, self.num_rt_wall_dofs + rows), dtype=float)
        constraints = np.vstack([self.D_l, self.N_l])
        KKT[: self.num_rt_wall_dofs, : self.num_rt_wall_dofs] = self.M_rt_wall
        KKT[: self.num_rt_wall_dofs, self.num_rt_wall_dofs :] = constraints.T
        KKT[self.num_rt_wall_dofs :, : self.num_rt_wall_dofs] = constraints
        operator = np.zeros((self.space_dimensions["T"], self.space_dimensions["T"]), dtype=float)
        for i in range(self.space_dimensions["T"]):
            rhs = np.zeros(self.num_rt_wall_dofs + rows, dtype=float)
            rhs[self.num_rt_wall_dofs + self.D_l.shape[0] :] = mass_T[:, i]
            sol = _safe_qr_solve(KKT, rhs)
            u = sol[: self.num_rt_wall_dofs]
            for j in range(self.space_dimensions["T"]):
                rhs_j = np.zeros(self.num_rt_wall_dofs + rows, dtype=float)
                rhs_j[self.num_rt_wall_dofs + self.D_l.shape[0] :] = mass_T[:, j]
                sol_j = _safe_qr_solve(KKT, rhs_j)
                operator[j, i] = sol_j[: self.num_rt_wall_dofs] @ self.M_rt_wall @ u
        c_gamma_sq = np.real(np.linalg.eigvals(np.linalg.solve(mass_T, operator))).max()
        self.C_Gdiv = float(np.sqrt(max(c_g_sq, 0.0)))
        self.C_Ldiv = float(np.sqrt(max(c_l_sq, 0.0)))
        self.C_LGamma = float(np.sqrt(max(c_gamma_sq, 0.0)))
        self.C_Z0 = float(
            max(
                1.0 + self.C_Gdiv * self.C_Gdiv,
                1.0 + self.C_Ldiv * self.C_Ldiv + self.C_LGamma * self.C_LGamma,
            )
        )

    @staticmethod
    def _scatter_vector(
        target: np.ndarray,
        dofs: np.ndarray,
        local: np.ndarray,
        *,
        transform: np.ndarray | None = None,
    ) -> None:
        contribution = np.asarray(local, dtype=float)
        if transform is not None:
            contribution = transform.T @ contribution
        for i_local, i_global in enumerate(dofs):
            if i_global < 0:
                continue
            target[int(i_global)] += contribution[i_local]

    @staticmethod
    def _scatter_matrix(
        target: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        local: np.ndarray,
        *,
        row_transform: np.ndarray | None = None,
        col_transform: np.ndarray | None = None,
    ) -> None:
        contribution = np.asarray(local, dtype=float)
        if col_transform is not None:
            contribution = contribution @ col_transform
        if row_transform is not None:
            contribution = row_transform.T @ contribution
        for i_local, i_global in enumerate(rows):
            if i_global < 0:
                continue
            for j_local, j_global in enumerate(cols):
                if j_global < 0:
                    continue
                target[int(i_global), int(j_global)] += contribution[i_local, j_local]

    def print_dimensionless_parameters(self) -> None:
        print(
            f"K_G = {self.K_G}, K_L = {self.K_L}, P_in = {self.P_in}, "
            f"P_out = {self.P_out}, P_gw = {self.P_gw}, R = {self.R}, "
            f"delta_s = {self.delta_s}, varphi = {self.varphi}"
        )

    def _lambda_g(self, S: np.ndarray | float) -> np.ndarray:
        values = np.asarray(S, dtype=float)
        one_minus_s = 1.0 - values
        denom = 1.0 + self._lambda_g_b * one_minus_s
        return (1.0 + self._lambda_g_b) * one_minus_s / denom

    def _lambda_g_p(self, S: np.ndarray | float) -> np.ndarray:
        values = np.asarray(S, dtype=float)
        one_minus_s = 1.0 - values
        denom = 1.0 + self._lambda_g_b * one_minus_s
        return -(1.0 + self._lambda_g_b) / (denom * denom)

    def _lambda_l_and_s(self, S: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(S, dtype=float)
        lambda_l = np.empty_like(values)
        lambda_s = np.empty_like(values)
        mask = values <= self.vgm.sc
        safe = np.maximum(values[mask], self.saturation_floor)
        lambda_l[mask] = lm_l_below_cut(safe, self.a, self.m)
        lambda_s[mask] = -lm_l_below_cut(safe, self.a, self.m) * p_c_prime_below_cut(safe, self.R, self.m)
        lambda_l[~mask] = self.vgm.ps(values[~mask])
        lambda_s[~mask] = self.vgm.qs(values[~mask])
        return lambda_l, lambda_s

    def _lambda_l_and_s_p(self, S: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(S, dtype=float)
        lambda_l_p = np.empty_like(values)
        lambda_s_p = np.empty_like(values)
        mask = values <= self.vgm.sc
        safe = np.maximum(values[mask], self.saturation_floor)
        lambda_l_p[mask] = lm_l_prime_below_cut(safe, self.a, self.m)
        lambda_s_p[mask] = negative_lmlpcp_p_below_cut(safe, self.a, self.m, self.R)
        lambda_l_p[~mask] = np.polyder(self.vgm.ps)(values[~mask])
        lambda_s_p[~mask] = np.polyder(self.vgm.qs)(values[~mask])
        return lambda_l_p, lambda_s_p

    def _F_g(self, P: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(P, dtype=float)
        denom = np.maximum(values - self.P_gw, self.pressure_floor)
        F = values / denom - values
        Fp = 1.0 / denom - values / (denom * denom) - 1.0
        return F, Fp

    def _F_l(self, P: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(P, dtype=float)
        denom = np.maximum(values - self.P_gw, self.pressure_floor)
        F = self.P_gw / denom - self.P_gw
        Fp = -self.P_gw / (denom * denom)
        return F, Fp

    def _local_coeffs(self, vector: np.ndarray, dofs: np.ndarray, transform: np.ndarray | None = None) -> np.ndarray:
        gathered = np.zeros(len(dofs), dtype=float)
        for i, dof in enumerate(dofs):
            if dof >= 0:
                gathered[i] = vector[int(dof)]
        if transform is not None:
            return transform @ gathered
        return gathered

    def _split_q(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            q[self.q_layout.P],
            q[self.q_layout.S],
            q[self.q_layout.V_G],
            q[self.q_layout.V_S],
            q[self.q_layout.T],
        )

    def vector_from_state(self, state: FlowCellPETSc2DState) -> np.ndarray:
        q = np.zeros(self.num_q_dofs, dtype=float)
        q[self.q_layout.P] = state.P
        q[self.q_layout.S] = state.S
        q[self.q_layout.V_G] = state.V_G
        q[self.q_layout.V_S] = state.V_S
        q[self.q_layout.T] = state.T
        return q

    def state_from_q_vector(
        self,
        q: np.ndarray,
        *,
        U_G: np.ndarray | None = None,
        U_L: np.ndarray | None = None,
    ) -> FlowCellPETSc2DState:
        P, S, V_G, V_S, T = self._split_q(q)
        if U_G is None or U_L is None:
            reconstructed = self._reconstruct_w(q)
            U_G = reconstructed[self.w_layout.U_G]
            U_L = reconstructed[self.w_layout.U_L]
        return FlowCellPETSc2DState(
            P=P.copy(),
            S=S.copy(),
            V_G=V_G.copy(),
            V_S=V_S.copy(),
            T=T.copy(),
            U_G=np.asarray(U_G, dtype=float).copy(),
            U_L=np.asarray(U_L, dtype=float).copy(),
        )

    def assemble(self) -> None:
        if self.linear_ksp is not None:
            return
        self.linear_mat = PETSc.Mat().createDense([self.num_dofs, self.num_dofs], comm=PETSc.COMM_SELF)
        self.linear_mat.setUp()
        self.linear_rhs = PETSc.Vec().createSeq(self.num_dofs, comm=PETSc.COMM_SELF)
        self.linear_sol = PETSc.Vec().createSeq(self.num_dofs, comm=PETSc.COMM_SELF)
        self.linear_ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        self.linear_ksp.setOperators(self.linear_mat)
        self.linear_ksp.setType("preonly")
        self.linear_ksp.getPC().setType("qr")
        self.linear_ksp.setOptionsPrefix(self.options_prefix)
        defaults = {"ksp_type": "preonly", "pc_type": "qr"}
        opts = PETSc.Options()
        opts.prefixPush(self.options_prefix)
        for key, value in {**defaults, **self.petsc_options}.items():
            opts[key] = value
        opts.prefixPop()
        self.linear_ksp.setFromOptions()

    def _assemble_nonlinear_q_vector(self, q: np.ndarray) -> np.ndarray:
        residual = np.zeros(self.num_q_dofs, dtype=float)
        P, S, V_G, V_S, T = self._split_q(q)
        for cell, data in enumerate(self.cell_data):
            P_loc = P[self.scalar_cell_dofs[cell]]
            S_loc = S[self.s_cell_dofs[cell]]
            V_G_loc = self._local_coeffs(V_G, self.rt_full_dofs[cell], transform=data.rt_transform)
            V_S_loc = V_S[self.vector_cell_dofs[cell]]

            local_P = np.zeros(self.scalar_dim, dtype=float)
            local_S = np.zeros(self.scalar_dim, dtype=float)
            local_VG = np.zeros(self.rt_dim, dtype=float)
            local_VS = np.zeros(self.vector_dim, dtype=float)
            for q_idx, weight in enumerate(data.volume_weights):
                phi = data.scalar_values[q_idx]
                rt_basis = data.rt_values[q_idx]
                P_q = float(phi @ P_loc)
                S_q = float(phi @ S_loc)
                V_G_q = rt_basis.T @ V_G_loc
                V_S_q = np.array(
                    [
                        float(phi @ V_S_loc[: self.scalar_dim]),
                        float(phi @ V_S_loc[self.scalar_dim :]),
                    ],
                    dtype=float,
                )
                lambda_g = float(self._lambda_g(S_q))
                lambda_l, lambda_s = self._lambda_l_and_s(S_q)
                F_g, _ = self._F_g(P_q)
                F_l, _ = self._F_l(P_q)
                local_P -= weight * self.mesh.active_cells[cell] * F_g * phi
                local_S += weight * self.mesh.active_cells[cell] * F_l * phi
                local_VG += weight * (self.K_G @ (P_q * lambda_g * V_G_q)) @ rt_basis.T
                coeff_vs = self.K_L @ (lambda_l * V_G_q + lambda_s * V_S_q)
                local_VS[: self.scalar_dim] += weight * coeff_vs[0] * phi
                local_VS[self.scalar_dim :] += weight * coeff_vs[1] * phi

            self._scatter_vector(residual, self.q_layout.P.start + self.scalar_cell_dofs[cell], local_P)
            self._scatter_vector(residual, self.q_layout.S.start + self.s_cell_dofs[cell], local_S)
            self._scatter_vector(
                residual,
                self.q_layout.V_G.start + self.rt_full_dofs[cell],
                local_VG,
                transform=data.rt_transform,
            )
            self._scatter_vector(residual, self.q_layout.V_S.start + self.vector_cell_dofs[cell], local_VS)

            for local_edge, global_edge in enumerate(self.mesh.cell_edges[cell]):
                if self.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                    continue
                trace_basis = data.outlet_trace_basis[int(global_edge)]
                weights = data.trace_weights[int(global_edge)]
                rt_trace = data.outlet_rt_traces[int(global_edge)]
                T_dofs = self._trace_local_dofs(int(global_edge))
                T_loc = T[T_dofs]
                boundary = np.zeros(self.trace_dim, dtype=float)
                for q_idx, weight in enumerate(weights):
                    psi = trace_basis[q_idx]
                    T_q = float(psi @ T_loc)
                    V_G_q = rt_trace[q_idx] @ V_G_loc
                    lambda_l = float(self._lambda_l_and_s(T_q)[0])
                    boundary += weight * (self.K_L[1, 1] * lambda_l * V_G_q) * psi
                self._scatter_vector(residual, self.q_layout.T.start + T_dofs, boundary)
        return residual

    def _assemble_a_L_matrix(self, q: np.ndarray) -> np.ndarray:
        matrix = np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        P, S, V_G, _, T = self._split_q(q)
        for cell, data in enumerate(self.cell_data):
            P_dofs = self.q_layout.P.start + self.scalar_cell_dofs[cell]
            V_G_dofs = self.q_layout.V_G.start + self.rt_full_dofs[cell]
            V_S_dofs = self.q_layout.V_S.start + self.vector_cell_dofs[cell]
            P_loc = P[self.scalar_cell_dofs[cell]]
            S_loc = S[self.s_cell_dofs[cell]]
            V_G_loc = self._local_coeffs(V_G, self.rt_full_dofs[cell], transform=data.rt_transform)

            local_PP = np.zeros((self.scalar_dim, self.scalar_dim), dtype=float)
            local_VGVG = np.zeros((self.rt_dim, self.rt_dim), dtype=float)
            local_VSVS = np.zeros((self.vector_dim, self.vector_dim), dtype=float)
            for q_idx, weight in enumerate(data.volume_weights):
                phi = data.scalar_values[q_idx]
                rt_basis = data.rt_values[q_idx]
                P_q = float(phi @ P_loc)
                S_q = float(phi @ S_loc)
                lambda_g = float(self._lambda_g(S_q))
                _, F_g_p = self._F_g(P_q)
                _, lambda_s = self._lambda_l_and_s(S_q)
                local_PP -= weight * self.mesh.active_cells[cell] * F_g_p * np.outer(phi, phi)
                local_VGVG += weight * P_q * lambda_g * (rt_basis @ self.K_G @ rt_basis.T)
                for i in range(self.scalar_dim):
                    for j in range(self.scalar_dim):
                        block = weight * lambda_s * phi[i] * phi[j] * self.K_L
                        local_VSVS[i, j] += block[0, 0]
                        local_VSVS[i, self.scalar_dim + j] += block[0, 1]
                        local_VSVS[self.scalar_dim + i, j] += block[1, 0]
                        local_VSVS[self.scalar_dim + i, self.scalar_dim + j] += block[1, 1]
            self._scatter_matrix(matrix, P_dofs, P_dofs, local_PP)
            self._scatter_matrix(
                matrix,
                V_G_dofs,
                V_G_dofs,
                local_VGVG,
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )
            self._scatter_matrix(matrix, V_S_dofs, V_S_dofs, local_VSVS)

            for global_edge in self.mesh.cell_edges[cell]:
                if self.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                    continue
                trace_basis = data.outlet_trace_basis[int(global_edge)]
                weights = data.trace_weights[int(global_edge)]
                rt_trace = data.outlet_rt_traces[int(global_edge)]
                T_dofs = self.q_layout.T.start + self._trace_local_dofs(int(global_edge))
                T_loc = T[T_dofs - self.q_layout.T.start]
                local_TT = np.zeros((self.trace_dim, self.trace_dim), dtype=float)
                for q_idx, weight in enumerate(weights):
                    psi = trace_basis[q_idx]
                    T_q = float(psi @ T_loc)
                    lambda_l_p = float(self._lambda_l_and_s_p(T_q)[0])
                    V_G_q = rt_trace[q_idx] @ V_G_loc
                    coeff = float(self.K_L[1, 1] * lambda_l_p * V_G_q)
                    local_TT += weight * coeff * np.outer(psi, psi)
                self._scatter_matrix(matrix, T_dofs, T_dofs, local_TT)
        return matrix

    def _assemble_a_N_matrix(self, q: np.ndarray) -> np.ndarray:
        matrix = np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        P, S, V_G, V_S, T = self._split_q(q)
        for cell, data in enumerate(self.cell_data):
            P_dofs = self.q_layout.P.start + self.scalar_cell_dofs[cell]
            S_dofs = self.q_layout.S.start + self.s_cell_dofs[cell]
            V_G_dofs = self.q_layout.V_G.start + self.rt_full_dofs[cell]
            V_S_dofs = self.q_layout.V_S.start + self.vector_cell_dofs[cell]

            P_loc = P[self.scalar_cell_dofs[cell]]
            S_loc = S[self.s_cell_dofs[cell]]
            V_G_loc = self._local_coeffs(V_G, self.rt_full_dofs[cell], transform=data.rt_transform)
            V_S_loc = V_S[self.vector_cell_dofs[cell]]

            local_SP = np.zeros((self.scalar_dim, self.scalar_dim), dtype=float)
            local_VGP = np.zeros((self.rt_dim, self.scalar_dim), dtype=float)
            local_VGS = np.zeros((self.rt_dim, self.scalar_dim), dtype=float)
            local_VSS = np.zeros((self.vector_dim, self.scalar_dim), dtype=float)
            local_VSVG = np.zeros((self.vector_dim, self.rt_dim), dtype=float)

            for q_idx, weight in enumerate(data.volume_weights):
                phi = data.scalar_values[q_idx]
                rt_basis = data.rt_values[q_idx]
                P_q = float(phi @ P_loc)
                S_q = float(phi @ S_loc)
                V_G_q = rt_basis.T @ V_G_loc
                V_S_q = np.array(
                    [
                        float(phi @ V_S_loc[: self.scalar_dim]),
                        float(phi @ V_S_loc[self.scalar_dim :]),
                    ],
                    dtype=float,
                )
                lambda_g = float(self._lambda_g(S_q))
                lambda_g_p = float(self._lambda_g_p(S_q))
                lambda_l, lambda_s = self._lambda_l_and_s(S_q)
                lambda_l_p, lambda_s_p = self._lambda_l_and_s_p(S_q)
                _, F_l_p = self._F_l(P_q)

                vg_from_p = self.K_G @ (lambda_g * V_G_q)
                vg_from_s = self.K_G @ (P_q * lambda_g_p * V_G_q)
                vs_from_s = self.K_L @ (lambda_l_p * V_G_q + lambda_s_p * V_S_q)

                local_SP += weight * self.mesh.active_cells[cell] * F_l_p * np.outer(phi, phi)
                local_VGP += weight * np.outer(rt_basis @ vg_from_p, phi)
                local_VGS += weight * np.outer(rt_basis @ vg_from_s, phi)

                for i in range(self.scalar_dim):
                    for j in range(self.scalar_dim):
                        scale = weight * phi[i] * phi[j]
                        local_VSS[i, j] += scale * vs_from_s[0]
                        local_VSS[self.scalar_dim + i, j] += scale * vs_from_s[1]

                vg_basis = weight * lambda_l * (rt_basis @ self.K_L.T)
                for i in range(self.scalar_dim):
                    row_scale = phi[i]
                    local_VSVG[i, :] += row_scale * vg_basis[:, 0]
                    local_VSVG[self.scalar_dim + i, :] += row_scale * vg_basis[:, 1]

            self._scatter_matrix(matrix, S_dofs, P_dofs, local_SP)
            self._scatter_matrix(
                matrix,
                V_G_dofs,
                P_dofs,
                local_VGP,
                row_transform=data.rt_transform,
            )
            self._scatter_matrix(
                matrix,
                V_G_dofs,
                S_dofs,
                local_VGS,
                row_transform=data.rt_transform,
            )
            self._scatter_matrix(matrix, V_S_dofs, S_dofs, local_VSS)
            self._scatter_matrix(
                matrix,
                V_S_dofs,
                V_G_dofs,
                local_VSVG,
                col_transform=data.rt_transform,
            )

            for global_edge in self.mesh.cell_edges[cell]:
                if self.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                    continue
                trace_basis = data.outlet_trace_basis[int(global_edge)]
                weights = data.trace_weights[int(global_edge)]
                rt_trace = data.outlet_rt_traces[int(global_edge)]
                T_loc = T[self._trace_local_dofs(int(global_edge))]
                T_dofs = self.q_layout.T.start + self._trace_local_dofs(int(global_edge))
                local_TVG = np.zeros((self.trace_dim, self.rt_dim), dtype=float)
                for q_idx, weight in enumerate(weights):
                    psi = trace_basis[q_idx]
                    T_q = float(psi @ T_loc)
                    lambda_l = float(self._lambda_l_and_s(T_q)[0])
                    local_TVG += weight * self.K_L[1, 1] * lambda_l * np.outer(psi, rt_trace[q_idx])
                self._scatter_matrix(
                    matrix,
                    T_dofs,
                    V_G_dofs,
                    local_TVG,
                    col_transform=data.rt_transform,
                )
        return matrix

    def _assemble_gateaux_matrix(self, q: np.ndarray) -> np.ndarray:
        return self._assemble_a_L_matrix(q) + self._assemble_a_N_matrix(q)

    def _assemble_gateaux_matrix_fd(self, q: np.ndarray) -> np.ndarray:
        matrix = np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        for j in range(self.num_q_dofs):
            eps = 1.0e-7 * max(1.0, abs(q[j]))
            direction = np.zeros(self.num_q_dofs, dtype=float)
            direction[j] = eps
            plus = self._assemble_nonlinear_q_vector(q + direction)
            minus = self._assemble_nonlinear_q_vector(q - direction)
            matrix[:, j] = (plus - minus) / (2.0 * eps)
        return matrix

    def _assemble_mu_regularization(self, mu: float) -> np.ndarray:
        if mu == 0.0:
            return np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        matrix = np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        matrix[self.q_layout.T, self.q_layout.T] = mu * self.M_q[self.q_layout.T, self.q_layout.T]
        return matrix

    def _assemble_trace_regularization(self, nu: float) -> np.ndarray:
        if nu == 0.0:
            return np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        matrix = np.zeros((self.num_q_dofs, self.num_q_dofs), dtype=float)
        for cell, data in enumerate(self.cell_data):
            V_G_dofs = self.q_layout.V_G.start + self.rt_full_dofs[cell]
            for global_edge in self.mesh.cell_edges[cell]:
                if self.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                    continue
                rt_trace = data.outlet_rt_traces[int(global_edge)]
                weights = data.trace_weights[int(global_edge)]
                local = np.zeros((self.rt_dim, self.rt_dim), dtype=float)
                for q_idx, weight in enumerate(weights):
                    local += weight * nu * np.outer(rt_trace[q_idx], rt_trace[q_idx])
                self._scatter_matrix(
                    matrix,
                    V_G_dofs,
                    V_G_dofs,
                    local,
                    row_transform=data.rt_transform,
                    col_transform=data.rt_transform,
                )
        return matrix

    def _assemble_linearized_q_matrix(self, q: np.ndarray, params: IterationParameters) -> np.ndarray:
        a_L = self._assemble_a_L_matrix(q)
        a_N = self._assemble_a_N_matrix(q)
        matrix = a_L + params.theta * a_N + self._assemble_mu_regularization(params.mu)
        if params.nu != 0.0:
            matrix += self._assemble_trace_regularization(params.nu)
        return matrix

    def _assemble_saddle_system(
        self,
        q: np.ndarray,
        params: IterationParameters,
    ) -> tuple[np.ndarray, np.ndarray]:
        Aqq = self._assemble_linearized_q_matrix(q, params)
        rhs_q = -self._assemble_nonlinear_q_vector(q)
        rhs_w = self.ell - self.B @ q
        saddle = np.zeros((self.num_dofs, self.num_dofs), dtype=float)
        saddle[: self.num_q_dofs, : self.num_q_dofs] = Aqq
        saddle[: self.num_q_dofs, self.num_q_dofs :] = self.B.T
        saddle[self.num_q_dofs :, : self.num_q_dofs] = self.B
        rhs = np.concatenate([rhs_q, rhs_w])
        return saddle, rhs

    def _solve_linear_system(self, matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        self.assemble()
        assert self.linear_mat is not None
        assert self.linear_rhs is not None
        assert self.linear_sol is not None
        assert self.linear_ksp is not None
        mat_arr = self.linear_mat.getDenseArray()
        mat_arr[:, :] = matrix
        self.linear_mat.assemble()
        rhs_arr = self.linear_rhs.getArray(readonly=False)
        rhs_arr[:] = rhs
        self.linear_ksp.solve(self.linear_rhs, self.linear_sol)
        return self.linear_sol.getArray(readonly=True).copy()

    def _reconstruct_w(self, q: np.ndarray) -> np.ndarray:
        nonlinear_q = self._assemble_nonlinear_q_vector(q)
        w, *_ = np.linalg.lstsq(self.B.T, -nonlinear_q, rcond=None)
        full = np.zeros(self.num_w_dofs, dtype=float)
        full[:] = w
        return full

    def residual_array(self, q: np.ndarray | None = None) -> np.ndarray:
        if q is None:
            if self._current_q is None:
                raise RuntimeError("No current solution available")
            q = self._current_q
        nonlinear_q = self._assemble_nonlinear_q_vector(q)
        w = self._reconstruct_w(q)
        reduced_q = nonlinear_q + self.B.T @ w
        reduced_w = self.ell - self.B @ q
        return np.concatenate([reduced_q, reduced_w])

    def solution_array(self) -> np.ndarray:
        if self._current_q is None:
            raise RuntimeError("Call solve_iteratively() first")
        return self._current_q.copy()

    def _q_norm(self, q: np.ndarray) -> float:
        return float(np.sqrt(max(q @ self.M_q @ q, 0.0)))

    def _fraction_to_boundary_scale(self, q: np.ndarray, dq: np.ndarray) -> float:
        alpha = 1.0
        for slc, lower, upper in (
            (self.q_layout.P, self.P_gw + self.pressure_floor, None),
            (self.q_layout.S, self.saturation_floor, 1.0 - self.saturation_floor),
            (self.q_layout.T, self.saturation_floor, 1.0 - self.saturation_floor),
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

    def _outlet_coupling_min(self, q: np.ndarray) -> float:
        _, _, V_G, _, T = self._split_q(q)
        min_value = np.inf
        for cell, data in enumerate(self.cell_data):
            V_G_loc = self._local_coeffs(V_G, self.rt_full_dofs[cell], transform=data.rt_transform)
            for global_edge in self.mesh.cell_edges[cell]:
                if self.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                    continue
                rt_trace = data.outlet_rt_traces[int(global_edge)]
                trace_basis = data.outlet_trace_basis[int(global_edge)]
                T_loc = T[self._trace_local_dofs(int(global_edge))]
                for q_idx in range(len(trace_basis)):
                    T_q = float(trace_basis[q_idx] @ T_loc)
                    lambda_l = float(self._lambda_l_and_s(T_q)[0])
                    value = self.K_L[1, 1] * lambda_l * float(rt_trace[q_idx] @ V_G_loc)
                    min_value = min(min_value, value)
        return float(min_value)

    def _state_margins(self, q: np.ndarray) -> dict[str, float]:
        margins = {
            "pressure_gap_min": float(np.min(q[self.q_layout.P] - self.P_gw)),
            "saturation_min": float(np.min(q[self.q_layout.S])),
            "saturation_max_margin": float(np.min(1.0 - q[self.q_layout.S])),
            "trace_min": float(np.min(q[self.q_layout.T])) if self.space_dimensions["T"] else np.inf,
            "trace_max_margin": float(np.min(1.0 - q[self.q_layout.T])) if self.space_dimensions["T"] else np.inf,
            "outlet_coupling_min": self._outlet_coupling_min(q) if self.space_dimensions["T"] else np.inf,
        }
        return margins

    def _state_is_admissible(self, q: np.ndarray) -> bool:
        margins = self._state_margins(q)
        return (
            margins["pressure_gap_min"] > self.pressure_floor
            and margins["saturation_min"] > self.saturation_floor
            and margins["saturation_max_margin"] > self.saturation_floor
            and margins["trace_min"] > self.saturation_floor
            and margins["trace_max_margin"] > self.saturation_floor
            and margins["outlet_coupling_min"] >= -1.0e-10
        )

    def _compute_parameter_estimates(self, q: np.ndarray) -> ParameterEstimates:
        P, S, V_G, V_S, T = self._split_q(q)
        gamma_G = np.inf
        gamma_S = np.inf
        eta_T = 0.0
        M_GP = 0.0
        M_GS = 0.0
        M_LS = 0.0
        M_LG = 0.0
        M_F = 0.0
        M_Gamma = 0.0
        kG_min = float(np.min(np.linalg.eigvalsh(self.K_G)))
        kL_min = float(np.min(np.linalg.eigvalsh(self.K_L)))
        kL_norm = float(np.linalg.norm(self.K_L, 2))

        for cell, data in enumerate(self.cell_data):
            P_loc = P[self.scalar_cell_dofs[cell]]
            S_loc = S[self.s_cell_dofs[cell]]
            V_G_loc = self._local_coeffs(V_G, self.rt_full_dofs[cell], transform=data.rt_transform)
            V_S_loc = V_S[self.vector_cell_dofs[cell]]
            for q_idx in range(len(data.volume_weights)):
                phi = data.scalar_values[q_idx]
                rt_basis = data.rt_values[q_idx]
                P_q = float(phi @ P_loc)
                S_q = float(phi @ S_loc)
                V_G_q = rt_basis.T @ V_G_loc
                V_S_q = np.array(
                    [
                        float(phi @ V_S_loc[: self.scalar_dim]),
                        float(phi @ V_S_loc[self.scalar_dim :]),
                    ]
                )
                lambda_g = float(self._lambda_g(S_q))
                lambda_g_p = float(self._lambda_g_p(S_q))
                lambda_l, lambda_s = self._lambda_l_and_s(S_q)
                lambda_l_p, lambda_s_p = self._lambda_l_and_s_p(S_q)
                _, F_l_p = self._F_l(P_q)
                gamma_G = min(gamma_G, kG_min * P_q * lambda_g)
                gamma_S = min(gamma_S, kL_min * lambda_s)
                M_GP = max(M_GP, np.linalg.norm(self.K_G @ (lambda_g * V_G_q), 2))
                M_GS = max(M_GS, np.linalg.norm(self.K_G @ (P_q * lambda_g_p * V_G_q), 2))
                M_LS = max(
                    M_LS,
                    np.linalg.norm(self.K_L @ (lambda_l_p * V_G_q + lambda_s_p * V_S_q), 2),
                )
                M_LG = max(M_LG, kL_norm * abs(lambda_l))
                if self.mesh.active_cells[cell]:
                    M_F = max(M_F, abs(F_l_p))

            for global_edge in self.mesh.cell_edges[cell]:
                if self.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                    continue
                rt_trace = data.outlet_rt_traces[int(global_edge)]
                trace_basis = data.outlet_trace_basis[int(global_edge)]
                T_loc = T[self._trace_local_dofs(int(global_edge))]
                for q_idx in range(len(trace_basis)):
                    T_q = float(trace_basis[q_idx] @ T_loc)
                    lambda_l = float(self._lambda_l_and_s(T_q)[0])
                    lambda_l_p = float(self._lambda_l_and_s_p(T_q)[0])
                    V_G_q = float(rt_trace[q_idx] @ V_G_loc)
                    coeff = self.K_L[1, 1] * lambda_l_p * V_G_q
                    eta_T = max(eta_T, max(0.0, -coeff))
                    M_Gamma = max(M_Gamma, kL_norm * abs(lambda_l))

        B_G = (
            M_GP * self.C_Gdiv
            + 0.5 * M_GS * self.C_Ldiv
            + 0.5 * M_LG
            + 0.5 * M_F * self.C_Gdiv * self.C_Ldiv
        )
        B_S = (
            0.5 * M_GS * self.C_Ldiv
            + M_LS * self.C_Ldiv
            + 0.5 * M_LG
            + 0.5 * M_F * self.C_Gdiv * self.C_Ldiv
        )
        return ParameterEstimates(
            gamma_G=float(gamma_G),
            gamma_S=float(gamma_S),
            B_G=float(B_G),
            B_S=float(B_S),
            eta_T=float(eta_T),
            M_GP=float(M_GP),
            M_GS=float(M_GS),
            M_LS=float(M_LS),
            M_LG=float(M_LG),
            M_F=float(M_F),
            M_Gamma=float(M_Gamma),
            C_Gdiv=self.C_Gdiv,
            C_Ldiv=self.C_Ldiv,
            C_LGamma=self.C_LGamma,
            C_Z0=self.C_Z0,
        )

    def _select_iteration_parameters(
        self,
        q: np.ndarray,
        *,
        theta_previous: float,
    ) -> IterationParameters:
        estimates = self._compute_parameter_estimates(q)
        self.latest_estimates = estimates
        if callable(self.parameter_update):
            payload = self.parameter_update(self, q, estimates, theta_previous)
            params = IterationParameters(
                theta=float(payload["theta"]),
                mu=float(payload["mu"]),
                nu=float(payload["nu"]),
            )
            self.latest_parameters = params
            return params

        if self.parameter_update == "fixed":
            params = IterationParameters(
                theta=self.theta_fixed if self.theta_fixed is not None else theta_previous,
                mu=self.mu_fixed if self.mu_fixed is not None else self.mu_min,
                nu=self.nu_fixed if self.nu_fixed is not None else self.nu_min,
            )
            self.latest_parameters = params
            return params

        theta_candidates = [1.0]
        if estimates.B_G > 0.0:
            theta_candidates.append(self.sigma_theta * estimates.gamma_G / estimates.B_G)
        if estimates.B_S > 0.0:
            theta_candidates.append(self.sigma_theta * estimates.gamma_S / estimates.B_S)
        theta_bar = max(0.0, min(theta_candidates))
        theta = min(theta_bar, theta_previous + self.theta_increment, 1.0)
        if self.theta_fixed is not None:
            theta = self.theta_fixed
        m_S = max(estimates.gamma_S - theta * estimates.B_S, 1.0e-12)
        mu = max(self.mu_min, estimates.eta_T - self.rho * m_S / (self.C_LGamma * self.C_LGamma))
        nu = max(
            self.nu_min,
            (theta * estimates.M_Gamma) ** 2 * self.C_LGamma * self.C_LGamma / (4.0 * (1.0 - self.rho) * m_S),
        )
        if self.mu_fixed is not None:
            mu = self.mu_fixed
        if self.nu_fixed is not None:
            nu = self.nu_fixed
        params = IterationParameters(theta=float(theta), mu=float(mu), nu=float(nu))
        self.latest_parameters = params
        return params

    def _fit_initial_flux(self, rhs: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        return np.linalg.lstsq(matrix, rhs, rcond=None)[0]

    def _make_initial_q_guess(self) -> np.ndarray:
        q = np.zeros(self.num_q_dofs, dtype=float)
        for cell, data in enumerate(self.cell_data):
            nodal_points = self.scalar_element.points
            physical_points = np.array(
                [
                    data.vertices[0] * (1.0 - xi - eta) + data.vertices[1] * xi + data.vertices[2] * eta
                    for xi, eta in nodal_points
                ],
                dtype=float,
            )
            P_values = self.P_in - physical_points[:, 1] * (self.P_in - self.P_out)
            S_values = np.clip(1.0 - self.delta_s - 0.3 * physical_points[:, 1], self.saturation_floor, 1.0 - self.saturation_floor)
            q[self.q_layout.P.start + self.scalar_cell_dofs[cell]] = P_values
            q[self.q_layout.S.start + self.s_cell_dofs[cell]] = S_values
            q[self.q_layout.V_S.start + self.vector_cell_dofs[cell][: self.scalar_dim]] = 0.0
            q[self.q_layout.V_S.start + self.vector_cell_dofs[cell][self.scalar_dim :]] = 0.3

        for edge_index, edge in enumerate(self.mesh.outlet_edges):
            edge_vertices = self.mesh.coordinates[self.mesh.edges[edge]]
            t_points = self.trace_element.points[:, 0]
            y = edge_vertices[0, 1]
            x_points = edge_vertices[0, 0] + (edge_vertices[1, 0] - edge_vertices[0, 0]) * t_points
            del x_points
            T_values = np.clip(1.0 - self.delta_s - 0.3 * y, self.saturation_floor, 1.0 - self.saturation_floor)
            q[self.q_layout.T.start + self.trace_edge_dofs[edge_index]] = T_values

        rhs_g = self.ell[self.w_layout.U_G] - self.B[self.w_layout.U_G, self.q_layout.P] @ q[self.q_layout.P]
        block_g = self.B[self.w_layout.U_G, self.q_layout.V_G]
        q[self.q_layout.V_G] = self._fit_initial_flux(rhs_g, block_g)

        rhs_l = (
            self.ell[self.w_layout.U_L]
            - self.B[self.w_layout.U_L, self.q_layout.S] @ q[self.q_layout.S]
            - self.B[self.w_layout.U_L, self.q_layout.T] @ q[self.q_layout.T]
        )
        block_l = self.B[self.w_layout.U_L, self.q_layout.V_S]
        q[self.q_layout.V_S] = self._fit_initial_flux(rhs_l, block_l)
        return q

    def _find_cell(self, point: np.ndarray) -> int:
        tol = 1.0e-10
        for cell, vertices in enumerate(self.mesh.cells):
            bary = _barycentric_coordinates(self.mesh.coordinates[vertices], point)
            if np.all(bary >= -tol):
                return cell
        raise ValueError(f"Point {point} is not inside the mesh")

    def _evaluate_scalar_field(self, coeffs: np.ndarray, point: np.ndarray) -> float:
        cell = self._find_cell(point)
        vertices = self.mesh.coordinates[self.mesh.cells[cell]]
        bary = _barycentric_coordinates(vertices, point)
        xi = np.array([bary[1], bary[2]], dtype=float)
        tab = self.scalar_element.tabulate(0, xi.reshape(1, 2))[0, 0, :, 0]
        return float(tab @ coeffs[self.scalar_cell_dofs[cell]])

    def _evaluate_vector_dg_field(self, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
        cell = self._find_cell(point)
        vertices = self.mesh.coordinates[self.mesh.cells[cell]]
        bary = _barycentric_coordinates(vertices, point)
        xi = np.array([bary[1], bary[2]], dtype=float)
        tab = self.scalar_element.tabulate(0, xi.reshape(1, 2))[0, 0, :, 0]
        local = coeffs[self.vector_cell_dofs[cell]]
        return np.array(
            [
                float(tab @ local[: self.scalar_dim]),
                float(tab @ local[self.scalar_dim :]),
            ],
            dtype=float,
        )

    def _evaluate_rt_field(self, coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
        cell = self._find_cell(point)
        vertices = self.mesh.coordinates[self.mesh.cells[cell]]
        bary = _barycentric_coordinates(vertices, point)
        xi = np.array([bary[1], bary[2]], dtype=float)
        ref_val = self.rt_element.tabulate(0, xi.reshape(1, 2))[0, 0]
        data = self.cell_data[cell]
        coeff_loc = self._local_coeffs(coeffs, self.rt_full_dofs[cell], transform=data.rt_transform)
        phys_basis = np.einsum("ab,ib->ia", np.column_stack([vertices[1] - vertices[0], vertices[2] - vertices[0]]) / data.detJ, ref_val)
        return phys_basis.T @ coeff_loc

    def _evaluate_trace_field(self, coeffs: np.ndarray, x_coord: float) -> float:
        for edge_index, edge in enumerate(self.mesh.outlet_edges):
            v0, v1 = self.mesh.coordinates[self.mesh.edges[edge]]
            xmin = min(v0[0], v1[0]) - 1.0e-10
            xmax = max(v0[0], v1[0]) + 1.0e-10
            if xmin <= x_coord <= xmax:
                t = (x_coord - v0[0]) / (v1[0] - v0[0]) if abs(v1[0] - v0[0]) > 1.0e-14 else 0.0
                basis = self.trace_element.tabulate(0, np.array([[t]], dtype=float))[0, 0, :, 0]
                return float(basis @ coeffs[self.trace_edge_dofs[edge_index]])
        raise ValueError(f"x={x_coord} is not on the outlet")

    def transfer_state_from(
        self,
        source_solver: "FlowCellPETSc2D",
        source_state: FlowCellPETSc2DState,
    ) -> FlowCellPETSc2DState:
        q = np.zeros(self.num_q_dofs, dtype=float)
        for cell, data in enumerate(self.cell_data):
            physical_points = np.array(
                [
                    data.vertices[0] * (1.0 - xi - eta) + data.vertices[1] * xi + data.vertices[2] * eta
                    for xi, eta in self.scalar_element.points
                ],
                dtype=float,
            )
            P_vals = np.array([source_solver._evaluate_scalar_field(source_state.P, pt) for pt in physical_points])
            S_vals = np.array([source_solver._evaluate_scalar_field(source_state.S, pt) for pt in physical_points])
            V_S_vals = np.array([source_solver._evaluate_vector_dg_field(source_state.V_S, pt) for pt in physical_points])
            q[self.q_layout.P.start + self.scalar_cell_dofs[cell]] = P_vals
            q[self.q_layout.S.start + self.s_cell_dofs[cell]] = S_vals
            q[self.q_layout.V_S.start + self.vector_cell_dofs[cell][: self.scalar_dim]] = V_S_vals[:, 0]
            q[self.q_layout.V_S.start + self.vector_cell_dofs[cell][self.scalar_dim :]] = V_S_vals[:, 1]

            rt_points = np.array(
                [
                    data.vertices[0] * (1.0 - xi - eta) + data.vertices[1] * xi + data.vertices[2] * eta
                    for xi, eta in self.rt_element.points
                ],
                dtype=float,
            )
            values_ref = []
            J = np.column_stack([data.vertices[1] - data.vertices[0], data.vertices[2] - data.vertices[0]])
            for pt in rt_points:
                value_phys = source_solver._evaluate_rt_field(source_state.V_G, pt)
                values_ref.append(data.detJ * np.linalg.inv(J) @ value_phys)
            values_ref = np.asarray(values_ref, dtype=float).reshape(-1)
            local_rt = self.rt_interp @ values_ref
            global_dofs = self.q_layout.V_G.start + self.rt_full_dofs[cell]
            transformed = np.linalg.solve(data.rt_transform, local_rt)
            for local_idx, global_idx in enumerate(global_dofs):
                q[global_idx] = transformed[local_idx]

        for edge_index, edge in enumerate(self.mesh.outlet_edges):
            v0, v1 = self.mesh.coordinates[self.mesh.edges[edge]]
            x_points = v0[0] + (v1[0] - v0[0]) * self.trace_element.points[:, 0]
            T_vals = np.array([source_solver._evaluate_trace_field(source_state.T, x) for x in x_points], dtype=float)
            q[self.q_layout.T.start + self.trace_edge_dofs[edge_index]] = T_vals
        return self.state_from_q_vector(q)

    def compute_dimensionless_outlet_velocities(self, U_G: np.ndarray, U_L: np.ndarray) -> None:
        self.Ug_out = float(self.outlet_flux_vector @ U_G)
        self.Ul_out = float(self.outlet_flux_vector_l @ U_L)

    def compute_s_out(self, T: np.ndarray) -> None:
        self.s_out = float(self.outlet_trace_integral @ T)

    def get_mass_balance_error_mixed(self, state: FlowCellPETSc2DState) -> None:
        gas_entering = 0.0
        liquid_source = 0.0
        for cell, data in enumerate(self.cell_data):
            P_loc = state.P[self.scalar_cell_dofs[cell]]
            if not self.mesh.active_cells[cell]:
                continue
            for q_idx, weight in enumerate(data.volume_weights):
                P_q = float(data.scalar_values[q_idx] @ P_loc)
                F_g, _ = self._F_g(P_q)
                F_l, _ = self._F_l(P_q)
                gas_entering += weight * F_g
                liquid_source += weight * F_l
        bottom_flux = float(self.bottom_flux_vector @ state.U_L)
        gas_bottom_flux = float(self.bottom_flux_vector @ state.U_G)
        self.Eg_mixed = (self.Ug_out - gas_entering) / gas_entering if abs(gas_entering) > 0.0 else np.nan
        self.El_mixed = (self.Ul_out - bottom_flux + liquid_source) / self.Ul_out if abs(self.Ul_out) > 0.0 else np.nan
        self.Eg_mixed_bot = gas_bottom_flux / gas_entering if abs(gas_entering) > 0.0 else np.nan

    def _backtracking_search(
        self,
        q: np.ndarray,
        delta_q: np.ndarray,
        residual_norm: float,
        *,
        iteration: int,
        params: IterationParameters,
        linearization: str,
    ) -> tuple[bool, np.ndarray | None, float | None, float | None, int, bool]:
        alpha = self._fraction_to_boundary_scale(q, delta_q)
        rejection = 0
        best_q: np.ndarray | None = None
        best_alpha: float | None = None
        best_residual = residual_norm
        best_rejection = 0

        while alpha >= self.min_alpha:
            q_trial = q + alpha * delta_q
            trial_residual = float(np.linalg.norm(self.residual_array(q_trial)))
            admissible = self._state_is_admissible(q_trial)
            decreased = admissible and trial_residual < best_residual - 1.0e-14 * max(1.0, residual_norm)
            armijo_ok = admissible and trial_residual <= (1.0 - self.armijo * alpha) * residual_norm
            if decreased:
                best_q = q_trial
                best_alpha = alpha
                best_residual = trial_residual
                best_rejection = rejection
            if armijo_ok:
                return True, q_trial, alpha, trial_residual, rejection, True
            self.adaptive_iteration_history.append(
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
                }
            )
            alpha *= self.line_search_beta
            rejection += 1

        if best_q is not None and best_alpha is not None:
            return True, best_q, best_alpha, best_residual, best_rejection, False
        return False, None, None, None, rejection, False

    def solve_iteratively(
        self,
        initial_guess: FlowCellPETSc2DState | None = None,
    ) -> FlowCellPETSc2DState:
        self.assemble()
        q = self._make_initial_q_guess() if initial_guess is None else self.vector_from_state(initial_guess)
        if not self._state_is_admissible(q):
            raise RuntimeError("Initial guess is not admissible for the memo iteration")

        self.iteration_history = []
        self.adaptive_iteration_history = []
        theta_previous = self.theta_initial
        residual_norm = float(np.linalg.norm(self.residual_array(q)))
        if residual_norm < self.residual_tol:
            state = self.state_from_q_vector(q)
            self._current_q = q.copy()
            self._current_w = np.concatenate([state.U_G, state.U_L])
            self.compute_dimensionless_outlet_velocities(state.U_G, state.U_L)
            self.compute_s_out(state.T)
            self.get_mass_balance_error_mixed(state)
            return state

        for iteration in range(self.max_it):
            params = self._select_iteration_parameters(q, theta_previous=theta_previous)
            saddle, rhs = self._assemble_saddle_system(q, params)
            solution = self._solve_linear_system(saddle, rhs)
            delta_q = solution[: self.num_q_dofs]
            linear_w = solution[self.num_q_dofs :]
            accepted, q_new, alpha, new_residual, rejection, armijo_satisfied = self._backtracking_search(
                q,
                delta_q,
                residual_norm,
                iteration=iteration,
                params=params,
                linearization="memo",
            )
            used_params = params
            used_solution = solution
            used_linear_w = linear_w
            linearization_used = "memo"
            if not accepted and params.theta < 1.0:
                fallback_params = IterationParameters(theta=1.0, mu=params.mu, nu=params.nu)
                fallback_saddle, fallback_rhs = self._assemble_saddle_system(q, fallback_params)
                fallback_solution = self._solve_linear_system(fallback_saddle, fallback_rhs)
                fallback_delta_q = fallback_solution[: self.num_q_dofs]
                fallback_linear_w = fallback_solution[self.num_q_dofs :]
                accepted, q_new, alpha, new_residual, rejection, armijo_satisfied = self._backtracking_search(
                    q,
                    fallback_delta_q,
                    residual_norm,
                    iteration=iteration,
                    params=fallback_params,
                    linearization="gateaux_fallback",
                )
                if accepted:
                    delta_q = fallback_delta_q
                    used_params = fallback_params
                    used_solution = fallback_solution
                    used_linear_w = fallback_linear_w
                    linearization_used = "gateaux_fallback"
            if not accepted:
                raise RuntimeError("Backtracking line search failed to find an admissible decreasing step")

            assert q_new is not None
            assert alpha is not None
            assert new_residual is not None
            step_norm = self._q_norm(alpha * delta_q)
            state_norm = max(self._q_norm(q), 1.0)
            margins = self._state_margins(q_new)
            self.iteration_history.append(
                {
                    "iteration": iteration,
                    "theta": used_params.theta,
                    "theta_requested": params.theta,
                    "mu": used_params.mu,
                    "nu": used_params.nu,
                    "alpha": alpha,
                    "fnorm_before": residual_norm,
                    "fnorm_after": new_residual,
                    "step_norm": step_norm,
                    "rejections": rejection,
                    "linear_step_norm": float(np.linalg.norm(used_solution)),
                    "linear_w_norm": float(np.linalg.norm(used_linear_w)),
                    "armijo_satisfied": armijo_satisfied,
                    "linearization": linearization_used,
                    **margins,
                }
            )
            self.adaptive_iteration_history.append(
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
                }
            )
            q = q_new
            residual_norm = new_residual
            theta_previous = used_params.theta
            if residual_norm < self.residual_tol or step_norm <= self.step_tol * state_norm:
                break
        else:
            raise RuntimeError("Memo outer iteration did not converge within the iteration limit")

        state = self.state_from_q_vector(q)
        self._current_q = q.copy()
        self._current_w = np.concatenate([state.U_G, state.U_L])
        self.compute_dimensionless_outlet_velocities(state.U_G, state.U_L)
        self.compute_s_out(state.T)
        self.get_mass_balance_error_mixed(state)
        return state
