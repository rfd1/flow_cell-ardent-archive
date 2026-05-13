"""Legacy 1D PETSc solver retained for historical reference.

Use ``flowcell_1d.flow_cell`` for active workflows. This module remains only
for older 1D comparison studies and archived scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from petsc4py import PETSc

from flowcell_1d.flow_cell_mesh import make_structured_vertices, make_unstructured_vertices
from flowcell_1d.units import (
    GPU_to_SI,
    R_SI_UNITS,
    bar_to_Pa,
    celcius_to_kelvin,
    inches_to_meters,
    mil_to_meters,
    psig_to_Pa,
)
from flowcell_1d.van_genuchten_m import (
    VGM_Expressions,
    lm_l_below_cut,
    lm_l_prime_below_cut,
    negative_lmlpcp_p_below_cut,
    p_c_prime_below_cut,
)
from flowcell_1d.solver_diagnostics import OutletObservables


PETSc.Sys.pushErrorHandler("python")


DEFAULT_PRESSURE_FLOOR = 1.0e-8
DEFAULT_SATURATION_FLOOR = 1.0e-8
DEFAULT_BOUNDARY_STABILIZATION_DELTA = 0.0
DEFAULT_VELOCITY_H1_REGULARIZATION_EPSILON = 0.0
DEFAULT_JACOBIAN_MASS_SHIFT = 0.0
DEFAULT_FRACTION_TO_BOUNDARY_SAFETY = 0.99
ADAPTIVE_OUTLET_REGULARIZATION_MAX_STAGES = 12
ADAPTIVE_OUTLET_REGULARIZATION_STAGE_MAX_IT = 25
ADAPTIVE_OUTLET_REGULARIZATION_CLEANUP_MAX_IT = 80
ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL = 1.0e-6
ADAPTIVE_OUTLET_REGULARIZATION_DECREASE_FACTOR = 0.5
ADAPTIVE_OUTLET_REGULARIZATION_INCREASE_FACTOR = 2.0
ADAPTIVE_OUTLET_REGULARIZATION_MAX_FACTOR = 10.0
ADAPTIVE_OUTLET_REGULARIZATION_ACCEPT_EPS = 1.0e-4
PICARD_STATE_METHODS = ("picard-state", "picard-pure-state")
PICARD_DEFECT_METHODS = ("picard-defect", "picard-pure-defect")
PICARD_METHODS = PICARD_STATE_METHODS + PICARD_DEFECT_METHODS
NEWTON_ABLATION_METHODS = (
    "newton-ablate-gas",
    "newton-ablate-liquid",
    "newton-ablate-outlet",
    "newton-ablate-coefficients",
)
NEWTON_ABLATION_OMITS = {
    "newton-ablate-gas": frozenset({"gas"}),
    "newton-ablate-liquid": frozenset({"liquid"}),
    "newton-ablate-outlet": frozenset({"outlet"}),
    "newton-ablate-coefficients": frozenset({"gas", "liquid", "outlet"}),
}
DENSE_DEFECT_METHODS = PICARD_DEFECT_METHODS + NEWTON_ABLATION_METHODS
NONLINEAR_METHODS = ("newton",) + PICARD_METHODS + NEWTON_ABLATION_METHODS
DEFAULT_PICARD_MAX_IT = 200
DEFAULT_PICARD_RESIDUAL_TOL = 1.0e-8
DEFAULT_PICARD_STEP_TOL = 1.0e-10
DEFAULT_PICARD_LINE_SEARCH_BETA = 0.5
DEFAULT_PICARD_MIN_ALPHA = 1.0e-10
DEFAULT_PICARD_ARMIJO = 1.0e-4


def get_p_wg(T: float) -> float:
    """Get the saturation pressure of water in Pa."""
    a1 = 875278.0
    a2 = -5958.08
    a3 = 10.18
    return a1 + a2 * T + a3 * T * T


class Parameters:
    """Dimensionless parameter helper matching ``src.flow_cell.Parameters``."""

    def __init__(
        self,
        p_f__psig: float = 140.0,
        p_w__psig: float = 40.0,
        p_atm__psig: float = 0.0,
        r_bar: float = 0.0990,
        m: float = 0.59,
        a: float = 0.5,
        b: float = 0.5,
        k_yy: float = 1.04e-10,
    ) -> None:
        self.l_x = inches_to_meters(3.0)
        self.l_y = inches_to_meters(30.0)
        self.h = 2.0 * mil_to_meters(12.0)
        self.k_yy = k_yy
        self.beta = self.l_x / self.l_y
        self.mu_l = 1.0e-3
        self.mu_g = 1.81e-5
        self.d_l = 55300.0
        self.T = celcius_to_kelvin(20.0)
        self.r = bar_to_Pa(r_bar)
        self.pi = GPU_to_SI(131.3)
        self.m = m
        self.a = a
        self.b = b

        self.p_f = psig_to_Pa(p_f__psig)
        self.p_w = psig_to_Pa(p_w__psig)
        self.p_atm = psig_to_Pa(p_atm__psig)
        self.p_gw = get_p_wg(self.T)

        self.is_scaled = False

    def scale(self) -> None:
        self.d_f = self.p_f / (R_SI_UNITS * self.T)
        self.K_yy = self.p_f * self.h * self.k_yy / (
            R_SI_UNITS * self.T * self.mu_g * self.l_y * self.l_y * self.pi
        )
        self.R = self.r / self.p_f
        self.P_w = self.p_w / self.p_f
        self.P_gw = self.p_gw / self.p_f
        self.P_atm = self.p_atm / self.p_f
        self.v = (self.mu_g / self.d_f) / (self.mu_l / self.d_l)
        self.is_scaled = True

    def make_kwargs(self) -> dict:
        if not self.is_scaled:
            self.scale()
        return {
            key: getattr(self, key)
            for key in [
                "P_gw",
                "P_w",
                "P_atm",
                "K_yy",
                "R",
                "m",
                "a",
                "b",
                "v",
                "beta",
            ]
        }


@dataclass(frozen=True)
class BlockLayout:
    P: slice
    Vg: slice
    Ug: slice
    s: slice
    Vs: slice
    Ul: slice
    T: slice


@dataclass(frozen=True)
class ReferenceBasis:
    nodes: np.ndarray
    values: np.ndarray
    derivatives: np.ndarray


def _lagrange_basis(nodes: np.ndarray, xq: np.ndarray) -> ReferenceBasis:
    if len(nodes) == 1:
        values = np.ones((len(xq), 1), dtype=float)
        derivatives = np.zeros_like(values)
        return ReferenceBasis(nodes=nodes, values=values, derivatives=derivatives)

    values = np.zeros((len(xq), len(nodes)), dtype=float)
    derivatives = np.zeros_like(values)
    for i, node_i in enumerate(nodes):
        poly = np.poly1d([1.0])
        for j, node_j in enumerate(nodes):
            if i == j:
                continue
            poly *= np.poly1d([1.0, -node_j]) / (node_i - node_j)
        values[:, i] = poly(xq)
        derivatives[:, i] = np.polyder(poly)(xq)
    return ReferenceBasis(nodes=nodes, values=values, derivatives=derivatives)


def _cg_coordinates(vertices: np.ndarray, degree: int) -> np.ndarray:
    coords = [vertices[0]]
    ref_nodes = np.linspace(0.0, 1.0, degree + 1)
    for left, right in zip(vertices[:-1], vertices[1:]):
        local = left + (right - left) * ref_nodes
        coords.extend(local[1:])
    return np.asarray(coords, dtype=float)


def _dg_coordinates(vertices: np.ndarray, degree: int) -> np.ndarray:
    coords = []
    if degree == 0:
        ref_nodes = np.array([0.5], dtype=float)
    else:
        ref_nodes = np.linspace(0.0, 1.0, degree + 1)
    for left, right in zip(vertices[:-1], vertices[1:]):
        coords.extend(left + (right - left) * ref_nodes)
    return np.asarray(coords, dtype=float)


class FlowCellPETSc1D:
    """Hand-assembled 1D mixed flow-cell solver using PETSc SNES."""

    def __init__(
        self,
        N: int = 10,
        k: int = 1,
        v: Optional[float] = None,
        K_yy: Optional[float] = None,
        P_w: float = 0.28,
        P_atm: float = 0.1,
        P_gw: float = 0.01,
        R: float = 0.0089,
        petsc_options: Optional[dict] = None,
        varphi: float = 1.0 / 10.0,
        structured: bool = False,
        num_refinements: int = 0,
        m: float = 0.59,
        beta: Optional[float] = None,
        a: float = 0.5,
        b: float = 0.5,
        quadrature_degree: Optional[int] = None,
        pressure_floor: float = DEFAULT_PRESSURE_FLOOR,
        saturation_floor: float = DEFAULT_SATURATION_FLOOR,
        boundary_stabilization_delta: float = DEFAULT_BOUNDARY_STABILIZATION_DELTA,
        velocity_h1_regularization_epsilon: float = DEFAULT_VELOCITY_H1_REGULARIZATION_EPSILON,
        jacobian_mass_shift: float = DEFAULT_JACOBIAN_MASS_SHIFT,
        enable_fraction_to_boundary: bool = True,
        enforce_cone_constraints: bool = False,
        enforce_saturation_upper_bound: bool = False,
        enforce_trace_bounds: bool = False,
        fraction_to_boundary_safety: float = DEFAULT_FRACTION_TO_BOUNDARY_SAFETY,
        use_adaptive_regularization: bool = False,
        line_search_type: str = "bt",
        nonlinear_method: str = "newton",
        lambda_g_b: float = -0.1,
        sigma_min_diagnostics: bool = True,
        sigma_min_max_dofs: int = 768,
        picard_max_it: int = DEFAULT_PICARD_MAX_IT,
        picard_residual_tol: float = DEFAULT_PICARD_RESIDUAL_TOL,
        picard_step_tol: float = DEFAULT_PICARD_STEP_TOL,
        picard_line_search_beta: float = DEFAULT_PICARD_LINE_SEARCH_BETA,
        picard_min_alpha: float = DEFAULT_PICARD_MIN_ALPHA,
        picard_armijo: float = DEFAULT_PICARD_ARMIJO,
    ) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        if v is None:
            raise ValueError("v must be provided, e.g. via Parameters().make_kwargs()")
        if nonlinear_method not in NONLINEAR_METHODS:
            raise ValueError(
                f"nonlinear_method must be one of {NONLINEAR_METHODS}, got {nonlinear_method!r}"
            )
        if lambda_g_b <= -1.0:
            raise ValueError("lambda_g_b must be greater than -1 so gas mobility stays finite")

        self.k = int(k)
        self.p = self.k - 1
        self.N = int(N)
        self.N_eff = self.N * 2 ** int(num_refinements)
        self.varphi = float(varphi)
        self.structured = bool(structured)
        self.K_yy = 1.0 if K_yy is None else float(K_yy)
        self.P_w = float(P_w)
        self.P_atm = float(P_atm)
        self.P_gw = float(P_gw)
        self.R = float(R)
        self.v = float(v)
        self.beta = 1.0 if beta is None else float(beta)
        self.line_search_type = line_search_type
        self.pressure_floor = float(pressure_floor)
        self.saturation_floor = float(saturation_floor)
        self.boundary_stabilization_delta = float(boundary_stabilization_delta)
        self.outlet_regularization_shift = float(boundary_stabilization_delta)
        self.velocity_h1_regularization_epsilon = float(velocity_h1_regularization_epsilon)
        self.velocity_h1_regularization_shift = float(velocity_h1_regularization_epsilon)
        self.jacobian_mass_shift = float(jacobian_mass_shift)
        self.enable_fraction_to_boundary = bool(enable_fraction_to_boundary)
        self.enforce_cone_constraints = bool(enforce_cone_constraints)
        self.enforce_saturation_upper_bound = bool(enforce_saturation_upper_bound)
        self.enforce_trace_bounds = bool(enforce_trace_bounds)
        self.fraction_to_boundary_safety = float(fraction_to_boundary_safety)
        self.use_adaptive_regularization = bool(use_adaptive_regularization)
        self.petsc_options = dict(petsc_options or {})
        self.nonlinear_method = nonlinear_method
        self.sigma_min_diagnostics = bool(sigma_min_diagnostics)
        self.sigma_min_max_dofs = int(sigma_min_max_dofs)
        self.picard_max_it = int(picard_max_it)
        self.picard_residual_tol = float(picard_residual_tol)
        self.picard_step_tol = float(picard_step_tol)
        self.picard_line_search_beta = float(picard_line_search_beta)
        self.picard_min_alpha = float(picard_min_alpha)
        self.picard_armijo = float(picard_armijo)

        self.vgm = VGM_Expressions(R=R, m=m, a=a, b=b)
        self.a = float(self.vgm.a)
        self.b = float(self.vgm.b)
        self.m = float(self.vgm.m)
        self._lambda_g_b = float(lambda_g_b)

        self.vertices = (
            make_structured_vertices(
                N=self.N,
                phi=self.varphi,
                num_refinements=num_refinements,
            )
            if self.structured
            else make_unstructured_vertices(
                N=self.N,
                phi=self.varphi,
                num_refinements=num_refinements,
            )
        )
        self.num_elements = len(self.vertices) - 1
        self.element_lengths = np.diff(self.vertices)
        self.h = float(np.min(self.element_lengths))
        self.active_cells = np.arange(self.num_elements) < self.N_eff

        self.cg_coords = _cg_coordinates(self.vertices, self.k)
        self.dg_coords = _dg_coordinates(self.vertices, self.p)
        self.n_cg = len(self.cg_coords)
        self.n_dg = len(self.dg_coords)
        self.num_dofs = 3 * self.n_dg + 3 * self.n_cg + 1
        self.layout = BlockLayout(
            P=slice(0, self.n_dg),
            Vg=slice(self.n_dg, self.n_dg + self.n_cg),
            Ug=slice(self.n_dg + self.n_cg, self.n_dg + 2 * self.n_cg),
            s=slice(self.n_dg + 2 * self.n_cg, 2 * self.n_dg + 2 * self.n_cg),
            Vs=slice(2 * self.n_dg + 2 * self.n_cg, 3 * self.n_dg + 2 * self.n_cg),
            Ul=slice(3 * self.n_dg + 2 * self.n_cg, 3 * self.n_dg + 3 * self.n_cg),
            T=slice(3 * self.n_dg + 3 * self.n_cg, 3 * self.n_dg + 3 * self.n_cg + 1),
        )

        if quadrature_degree is None:
            quadrature_degree = max(2 * self.k + 4, 8)
        self.quadrature_degree = int(quadrature_degree)
        xq, wq = np.polynomial.legendre.leggauss(self.quadrature_degree)
        self.quad_x = 0.5 * (xq + 1.0)
        self.quad_w = 0.5 * wq
        self.cg_basis = _lagrange_basis(np.linspace(0.0, 1.0, self.k + 1), self.quad_x)
        dg_nodes = np.array([0.5], dtype=float) if self.p == 0 else np.linspace(0.0, 1.0, self.p + 1)
        self.dg_basis = _lagrange_basis(dg_nodes, self.quad_x)

        self._residual_buffer = np.zeros(self.num_dofs, dtype=float)
        self._jacobian_buffer = np.zeros((self.num_dofs, self.num_dofs), dtype=float)

        self._solution_vec: Optional[PETSc.Vec] = None
        self._residual_vec: Optional[PETSc.Vec] = None
        self._jacobian_mat: Optional[PETSc.Mat] = None
        self.snes: Optional[PETSc.SNES] = None
        self.options_prefix = f"flow_cell_petsc_{id(self)}_"
        self.iteration_history = []
        self.adaptive_iteration_history = []
        self.linearized_sigma_min_history: list[float] = []
        self._last_linearized_sigma_min = np.nan
        self._last_fraction_to_boundary_scale = 1.0

        self.Eg_mixed: Optional[float] = None
        self.El_mixed: Optional[float] = None
        self.Eg_mixed_bot: Optional[float] = None
        self.Ug_out: Optional[float] = None
        self.Ul_out: Optional[float] = None
        self.NN_out: Optional[float] = None
        self.NW_out: Optional[float] = None
        self.s_out: Optional[float] = None

    def print_dimensionless_parameters(self) -> None:
        print(
            f"K_yy = {self.K_yy}, beta = {self.beta}, v = {self.v}, "
            f"P_w = {self.P_w}, P_atm = {self.P_atm}, P_gw = {self.P_gw}, "
            f"R = {self.R}, m = {self.m}, varphi = {self.varphi}, "
            f"boundary_stabilization_delta = {self.boundary_stabilization_delta}, "
            f"velocity_h1_regularization_epsilon = {self.velocity_h1_regularization_epsilon}, "
            f"jacobian_mass_shift = {self.jacobian_mass_shift}, "
            f"nonlinear_method = {self.nonlinear_method}, "
            f"lambda_g_b = {self._lambda_g_b}, "
            f"sigma_min_diagnostics = {self.sigma_min_diagnostics}, "
            f"sigma_min_max_dofs = {self.sigma_min_max_dofs}"
        )

    def _cg_element_dofs(self, cell: int) -> np.ndarray:
        start = cell * self.k
        return np.arange(start, start + self.k + 1, dtype=int)

    def _dg_element_dofs(self, cell: int) -> np.ndarray:
        width = self.p + 1
        start = cell * width
        return np.arange(start, start + width, dtype=int)

    def _split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        return (
            x[self.layout.P],
            x[self.layout.Vg],
            x[self.layout.Ug],
            x[self.layout.s],
            x[self.layout.Vs],
            x[self.layout.Ul],
            float(x[self.layout.T][0]),
        )

    def _get_lmlbar_and_D(self, s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(s, dtype=float)
        lml = np.empty_like(values)
        D = np.empty_like(values)
        mask = values <= self.vgm.sc
        safe = np.maximum(values[mask], self.saturation_floor)
        lml[mask] = lm_l_below_cut(safe, self.a, self.m)
        D[mask] = -lm_l_below_cut(safe, self.a, self.m) * p_c_prime_below_cut(safe, self.R, self.m)
        lml[~mask] = self.vgm.ps(values[~mask])
        D[~mask] = self.vgm.qs(values[~mask])
        return lml, D

    def _get_lmlbar_and_D_prime(self, s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(s, dtype=float)
        lml_p = np.empty_like(values)
        D_p = np.empty_like(values)
        mask = values <= self.vgm.sc
        safe = np.maximum(values[mask], self.saturation_floor)
        lml_p[mask] = lm_l_prime_below_cut(safe, self.a, self.m)
        D_p[mask] = negative_lmlpcp_p_below_cut(safe, self.a, self.m, self.R)
        lml_p[~mask] = np.polyder(self.vgm.ps)(values[~mask])
        D_p[~mask] = np.polyder(self.vgm.qs)(values[~mask])
        return lml_p, D_p

    def _get_lmgbar(self, s: np.ndarray | float) -> np.ndarray:
        values = np.asarray(s, dtype=float)
        one_minus_s = 1.0 - values
        denom = 1.0 + self._lambda_g_b * one_minus_s
        return (1.0 + self._lambda_g_b) * one_minus_s / denom

    def _get_lmgbar_prime(self, s: np.ndarray | float) -> np.ndarray:
        values = np.asarray(s, dtype=float)
        one_minus_s = 1.0 - values
        denom = 1.0 + self._lambda_g_b * one_minus_s
        return -(1.0 + self._lambda_g_b) / (denom * denom)

    def _safe_F(self, P: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.asarray(P, dtype=float)
        denom = np.maximum(values - self.P_gw, self.pressure_floor)
        F = 1.0 / denom - 1.0
        F_p = -(1.0 / (denom * denom))
        PF_p = F + values * F_p
        return F, F_p, PF_p

    def _adaptive_regularization_active(self) -> bool:
        return (
            self.boundary_stabilization_delta > 0.0
            or self.velocity_h1_regularization_epsilon > 0.0
        )

    def _any_jacobian_regularization_active(self) -> bool:
        return (
            self.outlet_regularization_shift > 0.0
            or self.velocity_h1_regularization_shift > 0.0
            or self.jacobian_mass_shift > 0.0
        )

    def _set_outlet_regularization_shift(self, eta: float) -> None:
        self.outlet_regularization_shift = float(eta)

    def _set_velocity_h1_regularization_shift(self, epsilon: float) -> None:
        self.velocity_h1_regularization_shift = float(epsilon)

    @staticmethod
    def _fraction_to_boundary_bound(
        current: np.ndarray,
        step: np.ndarray,
        *,
        lower: Optional[float] = None,
        upper: Optional[float] = None,
        safety: float,
    ) -> float:
        alpha = 1.0
        if lower is not None:
            margin = current - lower
            if np.any(margin < 0.0):
                return 0.0
            mask = step < 0.0
            if np.any(mask):
                alpha = min(alpha, float(np.min(safety * margin[mask] / (-step[mask]))))
        if upper is not None:
            margin = upper - current
            if np.any(margin < 0.0):
                return 0.0
            mask = step > 0.0
            if np.any(mask):
                alpha = min(alpha, float(np.min(safety * margin[mask] / step[mask])))
        return max(0.0, min(1.0, alpha))

    def _fraction_to_boundary_scale(self, x: np.ndarray, step: np.ndarray) -> float:
        alpha = 1.0
        safety = self.fraction_to_boundary_safety
        pressure_lower = self.P_gw + self.pressure_floor
        saturation_lower = self.saturation_floor
        saturation_upper = 1.0 - self.saturation_floor

        alpha = min(
            alpha,
            self._fraction_to_boundary_bound(
                x[self.layout.P],
                step[self.layout.P],
                lower=pressure_lower,
                safety=safety,
            ),
        )
        alpha = min(
            alpha,
            self._fraction_to_boundary_bound(
                x[self.layout.s],
                step[self.layout.s],
                lower=saturation_lower,
                upper=saturation_upper if self.enforce_saturation_upper_bound else None,
                safety=safety,
            ),
        )
        if self.enforce_trace_bounds:
            alpha = min(
                alpha,
                self._fraction_to_boundary_bound(
                    x[self.layout.T],
                    step[self.layout.T],
                    lower=saturation_lower,
                    upper=saturation_upper if self.enforce_saturation_upper_bound else None,
                    safety=safety,
                ),
            )
        if self.enforce_cone_constraints:
            alpha = min(
                alpha,
                self._fraction_to_boundary_bound(
                    x[self.layout.Vg],
                    step[self.layout.Vg],
                    lower=0.0,
                    safety=safety,
                ),
            )
            alpha = min(
                alpha,
                self._fraction_to_boundary_bound(
                    x[self.layout.Vs],
                    step[self.layout.Vs],
                    lower=0.0,
                    safety=safety,
                ),
            )

        return max(0.0, min(1.0, alpha))

    def _line_search_precheck(self, x: PETSc.Vec, y: PETSc.Vec) -> None:
        self._last_fraction_to_boundary_scale = 1.0
        if not self.enable_fraction_to_boundary:
            return

        x_arr = x.getArray(readonly=True)
        y_arr = y.getArray(readonly=False)
        alpha = self._fraction_to_boundary_scale(x_arr, y_arr)
        if alpha < 1.0:
            y_arr[:] *= alpha
        self._last_fraction_to_boundary_scale = alpha

    def _state_margins(self, x: np.ndarray) -> dict[str, float]:
        margins = {
            "pressure_gap_min": float(np.min(x[self.layout.P] - self.P_gw)),
            "saturation_min": float(np.min(x[self.layout.s])),
        }
        margins["trace_min"] = float(np.min(x[self.layout.T]))
        if self.enforce_saturation_upper_bound:
            margins["saturation_upper_margin"] = float(np.min(1.0 - x[self.layout.s]))
            if self.enforce_trace_bounds:
                margins["trace_upper_margin"] = float(np.min(1.0 - x[self.layout.T]))
        if self.enforce_cone_constraints:
            margins["vg_min"] = float(np.min(x[self.layout.Vg]))
            margins["vs_min"] = float(np.min(x[self.layout.Vs]))
        return margins

    def _state_is_admissible(self, x: np.ndarray) -> bool:
        margins = self._state_margins(x)
        if margins["pressure_gap_min"] < self.pressure_floor:
            return False
        if margins["saturation_min"] < self.saturation_floor:
            return False
        if self.enforce_saturation_upper_bound:
            if margins["saturation_upper_margin"] < self.saturation_floor:
                return False
            if self.enforce_trace_bounds and margins["trace_upper_margin"] < self.saturation_floor:
                return False
        if self.enforce_trace_bounds and margins["trace_min"] < self.saturation_floor:
            return False
        if self.enforce_cone_constraints:
            if margins["vg_min"] < 0.0 or margins["vs_min"] < 0.0:
                return False
        return True

    def _latest_snes_fnorm(self) -> float:
        assert self.snes is not None
        fnorms, _ = self.snes.getConvergenceHistory()
        if len(fnorms) == 0:
            return np.inf
        return float(fnorms[-1])

    def _current_residual_norm(self, x: np.ndarray) -> float:
        return float(np.linalg.norm(self.residual_array(x)))

    def _set_solution_array(self, x: np.ndarray) -> None:
        assert self._solution_vec is not None
        sol = self._solution_vec.getArray(readonly=False)
        sol[:] = np.asarray(x, dtype=float)

    def assemble(self) -> None:
        if self.snes is not None:
            return

        self._solution_vec = PETSc.Vec().createSeq(self.num_dofs, comm=PETSc.COMM_SELF)
        self._residual_vec = PETSc.Vec().createSeq(self.num_dofs, comm=PETSc.COMM_SELF)
        self._jacobian_mat = PETSc.Mat().createDense([self.num_dofs, self.num_dofs], comm=PETSc.COMM_SELF)
        self._jacobian_mat.setUp()

        self.snes = PETSc.SNES().create(comm=PETSc.COMM_SELF)
        self.snes.setType("newtonls")
        self.snes.setFunction(self._petsc_residual, self._residual_vec)
        self.snes.setJacobian(self._petsc_jacobian, self._jacobian_mat, self._jacobian_mat)
        self.snes.setConvergenceHistory()
        self.snes.setOptionsPrefix(self.options_prefix)

        defaults = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "snes_type": "newtonls",
            "snes_linesearch_type": self.line_search_type,
            "snes_max_it": 50,
            "snes_rtol": 1.0e-10,
            "snes_atol": 1.0e-8,
            "snes_stol": 1.0e-10,
        }
        opts = PETSc.Options()
        opts.prefixPush(self.options_prefix)
        for key, value in {**defaults, **self.petsc_options}.items():
            opts[key] = value
        opts.prefixPop()
        self.snes.setFromOptions()
        self.snes.setLineSearchPreCheck(self._line_search_precheck)

    def _make_initial_guess(self) -> np.ndarray:
        x0 = np.zeros(self.num_dofs, dtype=float)
        P0 = self.P_w - self.dg_coords * (self.P_w - self.P_atm)
        s0 = 0.99 - 0.3 * self.dg_coords
        Pcg = self.P_w - self.cg_coords * (self.P_w - self.P_atm)
        scg = 0.99 - 0.3 * self.cg_coords
        Vg0 = np.full_like(self.cg_coords, self.P_w - self.P_atm)
        Vs0 = np.full_like(self.dg_coords, 0.3)
        lambda_g = self._get_lmgbar(scg)
        lambda_l, D = self._get_lmlbar_and_D(scg)
        Ug0 = self.K_yy * Pcg * lambda_g * Vg0
        Ul0 = self.v * self.K_yy * (lambda_l * Vg0 + D * 0.3)
        x0[self.layout.P] = P0
        x0[self.layout.Vg] = Vg0
        x0[self.layout.Ug] = Ug0
        x0[self.layout.s] = s0
        x0[self.layout.Vs] = Vs0
        x0[self.layout.Ul] = Ul0
        x0[self.layout.T] = np.array([0.69], dtype=float)
        return x0

    def _assemble_system(
        self,
        x: np.ndarray,
        residual: Optional[np.ndarray] = None,
        jacobian: Optional[np.ndarray] = None,
    ) -> None:
        if residual is not None:
            residual.fill(0.0)
        if jacobian is not None:
            jacobian.fill(0.0)

        P, Vg, Ug, s, Vs, Ul, T = self._split(x)
        phi = self.cg_basis.values
        dphi = self.cg_basis.derivatives
        psi = self.dg_basis.values
        weights = self.quad_w
        nuK = self.v * self.K_yy
        outlet_shift = self.outlet_regularization_shift
        velocity_h1_shift = self.velocity_h1_regularization_shift
        mass_shift = self.jacobian_mass_shift

        for cell in range(self.num_elements):
            h = self.element_lengths[cell]
            cg_dofs = self._cg_element_dofs(cell)
            dg_dofs = self._dg_element_dofs(cell)

            rows_P = self.layout.P.start + dg_dofs
            rows_Vg = self.layout.Vg.start + cg_dofs
            rows_Ug = self.layout.Ug.start + cg_dofs
            rows_s = self.layout.s.start + dg_dofs
            rows_Vs = self.layout.Vs.start + dg_dofs
            rows_Ul = self.layout.Ul.start + cg_dofs

            P_loc = P[dg_dofs]
            Vg_loc = Vg[cg_dofs]
            Ug_loc = Ug[cg_dofs]
            s_loc = s[dg_dofs]
            Vs_loc = Vs[dg_dofs]
            Ul_loc = Ul[cg_dofs]
            active = self.active_cells[cell]

            for q, weight in enumerate(weights):
                phi_q = phi[q]
                dphi_q = dphi[q]
                psi_q = psi[q]
                mass = h * weight
                grad = weight

                P_q = float(psi_q @ P_loc)
                s_q = float(psi_q @ s_loc)
                Vs_q = float(psi_q @ Vs_loc)
                Vg_q = float(phi_q @ Vg_loc)
                Ug_q = float(phi_q @ Ug_loc)
                Ul_q = float(phi_q @ Ul_loc)
                dUg_q = float(dphi_q @ Ug_loc) / h
                dUl_q = float(dphi_q @ Ul_loc) / h

                F_q, Fp_q, PFp_q = self._safe_F(P_q)
                lambda_g_q = float(self._get_lmgbar(s_q))
                lambda_g_p_q = float(self._get_lmgbar_prime(s_q))
                lambda_l_q = float(self._get_lmlbar_and_D(s_q)[0])
                D_q = float(self._get_lmlbar_and_D(s_q)[1])
                lambda_l_p_q = float(self._get_lmlbar_and_D_prime(s_q)[0])
                D_p_q = float(self._get_lmlbar_and_D_prime(s_q)[1])

                if residual is not None:
                    residual[rows_P] += mass * dUg_q * psi_q
                    residual[rows_Vg] += mass * (Ug_q - self.K_yy * P_q * lambda_g_q * Vg_q) * phi_q
                    residual[rows_Ug] += mass * Vg_q * phi_q - grad * P_q * dphi_q
                    residual[rows_s] += mass * dUl_q * psi_q
                    residual[rows_Vs] += mass * (Ul_q - nuK * (lambda_l_q * Vg_q + D_q * Vs_q)) * psi_q
                    residual[rows_Ul] += mass * Vs_q * phi_q - grad * s_q * dphi_q
                    if active:
                        residual[rows_P] -= mass * P_q * F_q * psi_q
                        residual[rows_s] += mass * self.P_gw * F_q * psi_q

                if jacobian is not None:
                    jacobian[np.ix_(rows_P, self.layout.Ug.start + cg_dofs)] += grad * np.outer(psi_q, dphi_q)
                    jacobian[np.ix_(rows_Vg, self.layout.Ug.start + cg_dofs)] += mass * np.outer(phi_q, phi_q)
                    jacobian[np.ix_(rows_Vg, self.layout.P.start + dg_dofs)] -= (
                        mass * self.K_yy * lambda_g_q * Vg_q * np.outer(phi_q, psi_q)
                    )
                    jacobian[np.ix_(rows_Vg, self.layout.s.start + dg_dofs)] -= (
                        mass * self.K_yy * P_q * lambda_g_p_q * Vg_q * np.outer(phi_q, psi_q)
                    )
                    jacobian[np.ix_(rows_Vg, self.layout.Vg.start + cg_dofs)] -= (
                        mass * self.K_yy * P_q * lambda_g_q * np.outer(phi_q, phi_q)
                    )

                    jacobian[np.ix_(rows_Ug, self.layout.P.start + dg_dofs)] -= grad * np.outer(dphi_q, psi_q)
                    jacobian[np.ix_(rows_Ug, self.layout.Vg.start + cg_dofs)] += mass * np.outer(phi_q, phi_q)

                    jacobian[np.ix_(rows_s, self.layout.Ul.start + cg_dofs)] += grad * np.outer(psi_q, dphi_q)

                    jacobian[np.ix_(rows_Vs, self.layout.Ul.start + cg_dofs)] += mass * np.outer(psi_q, phi_q)
                    jacobian[np.ix_(rows_Vs, self.layout.Vg.start + cg_dofs)] -= (
                        mass * nuK * lambda_l_q * np.outer(psi_q, phi_q)
                    )
                    jacobian[np.ix_(rows_Vs, self.layout.s.start + dg_dofs)] -= (
                        mass * nuK * (lambda_l_p_q * Vg_q + D_p_q * Vs_q) * np.outer(psi_q, psi_q)
                    )
                    jacobian[np.ix_(rows_Vs, self.layout.Vs.start + dg_dofs)] -= (
                        mass * nuK * D_q * np.outer(psi_q, psi_q)
                    )

                    jacobian[np.ix_(rows_Ul, self.layout.s.start + dg_dofs)] -= grad * np.outer(dphi_q, psi_q)
                    jacobian[np.ix_(rows_Ul, self.layout.Vs.start + dg_dofs)] += mass * np.outer(phi_q, psi_q)

                    if active:
                        jacobian[np.ix_(rows_P, self.layout.P.start + dg_dofs)] -= (
                            mass * PFp_q * np.outer(psi_q, psi_q)
                        )
                        jacobian[np.ix_(rows_s, self.layout.P.start + dg_dofs)] += (
                            mass * self.P_gw * Fp_q * np.outer(psi_q, psi_q)
                        )
                    if mass_shift > 0.0:
                        dg_mass = mass_shift * mass * np.outer(psi_q, psi_q)
                        cg_mass = mass_shift * mass * np.outer(phi_q, phi_q)
                        jacobian[np.ix_(rows_P, self.layout.P.start + dg_dofs)] += dg_mass
                        jacobian[np.ix_(rows_Vg, self.layout.Vg.start + cg_dofs)] += cg_mass
                        jacobian[np.ix_(rows_s, self.layout.s.start + dg_dofs)] += dg_mass
                        jacobian[np.ix_(rows_Vs, self.layout.Vs.start + dg_dofs)] += dg_mass
                    if velocity_h1_shift > 0.0:
                        jacobian[np.ix_(rows_Vg, self.layout.Vg.start + cg_dofs)] += (
                            velocity_h1_shift * (weight / h) * np.outer(dphi_q, dphi_q)
                        )

        if residual is not None:
            residual[self.layout.Ug.start] -= self.P_w
            residual[self.layout.Ug.stop - 1] += self.P_atm
            residual[self.layout.Ul.start] -= 1.0
            residual[self.layout.Ul.stop - 1] += T
            lambda_l_T = float(self._get_lmlbar_and_D(T)[0])
            residual[self.layout.T.start] = Ul[-1] - nuK * lambda_l_T * Vg[-1]

        if jacobian is not None:
            # Match the manuscript semantics: outlet stabilization regularizes the
            # Newton Jacobian only, not the nonlinear residual.
            jacobian[self.layout.Vg.stop - 1, self.layout.Vg.stop - 1] += outlet_shift
            if mass_shift > 0.0:
                jacobian[self.layout.T.start, self.layout.T.start] += mass_shift
            jacobian[self.layout.Ul.stop - 1, self.layout.T.start] += 1.0
            lambda_l_T = float(self._get_lmlbar_and_D(T)[0])
            lambda_l_T_p = float(self._get_lmlbar_and_D_prime(T)[0])
            jacobian[self.layout.T.start, self.layout.Ul.stop - 1] += 1.0
            jacobian[self.layout.T.start, self.layout.Vg.stop - 1] -= nuK * lambda_l_T
            jacobian[self.layout.T.start, self.layout.T.start] -= nuK * lambda_l_T_p * Vg[-1]

    @staticmethod
    def _matrix_sigma_min(matrix: np.ndarray) -> float:
        try:
            singular_values = np.linalg.svd(matrix, compute_uv=False)
        except np.linalg.LinAlgError:
            return float("nan")
        if singular_values.size == 0:
            return float("nan")
        return float(singular_values[-1])

    def _record_linearized_sigma_min(self, matrix: np.ndarray) -> float:
        if not self.sigma_min_diagnostics or self.num_dofs > self.sigma_min_max_dofs:
            self._last_linearized_sigma_min = np.nan
            self.linearized_sigma_min_history.append(np.nan)
            return float("nan")
        sigma_min = self._matrix_sigma_min(matrix)
        self._last_linearized_sigma_min = sigma_min
        self.linearized_sigma_min_history.append(sigma_min)
        return sigma_min

    def _assemble_newton_coefficient_derivative_matrix(
        self,
        x: np.ndarray,
        *,
        include_gas: bool,
        include_liquid: bool,
        include_outlet: bool,
    ) -> np.ndarray:
        matrix = np.zeros((self.num_dofs, self.num_dofs), dtype=float)
        P, Vg, _, s, Vs, _, T = self._split(x)

        phi = self.cg_basis.values
        psi = self.dg_basis.values
        nuK = self.v * self.K_yy

        for cell in range(self.num_elements):
            h = self.element_lengths[cell]
            cg_dofs = self._cg_element_dofs(cell)
            dg_dofs = self._dg_element_dofs(cell)

            rows_Vg = self.layout.Vg.start + cg_dofs
            rows_Vs = self.layout.Vs.start + dg_dofs

            P_loc = P[dg_dofs]
            Vg_loc = Vg[cg_dofs]
            s_loc = s[dg_dofs]
            Vs_loc = Vs[dg_dofs]

            for q, weight in enumerate(self.quad_w):
                phi_q = phi[q]
                psi_q = psi[q]
                mass = h * weight

                P_q = float(psi_q @ P_loc)
                Vg_q = float(phi_q @ Vg_loc)
                s_q = float(psi_q @ s_loc)
                Vs_q = float(psi_q @ Vs_loc)

                if include_gas:
                    lambda_g_q = float(self._get_lmgbar(s_q))
                    lambda_g_p_q = float(self._get_lmgbar_prime(s_q))
                    matrix[np.ix_(rows_Vg, self.layout.P.start + dg_dofs)] -= (
                        mass * self.K_yy * lambda_g_q * Vg_q * np.outer(phi_q, psi_q)
                    )
                    matrix[np.ix_(rows_Vg, self.layout.s.start + dg_dofs)] -= (
                        mass * self.K_yy * P_q * lambda_g_p_q * Vg_q * np.outer(phi_q, psi_q)
                    )

                if include_liquid:
                    lambda_l_p_q = float(self._get_lmlbar_and_D_prime(s_q)[0])
                    D_p_q = float(self._get_lmlbar_and_D_prime(s_q)[1])
                    matrix[np.ix_(rows_Vs, self.layout.s.start + dg_dofs)] -= (
                        mass
                        * nuK
                        * (lambda_l_p_q * Vg_q + D_p_q * Vs_q)
                        * np.outer(psi_q, psi_q)
                    )

        if include_outlet:
            lambda_l_T_p = float(self._get_lmlbar_and_D_prime(T)[0])
            matrix[self.layout.T.start, self.layout.T.start] -= nuK * lambda_l_T_p * Vg[-1]

        return matrix

    def assemble_newton_ablation_matrix(self, x: np.ndarray, method: str) -> np.ndarray:
        """Assemble a Newton defect matrix with selected coefficient sensitivities removed."""

        if method not in NEWTON_ABLATION_OMITS:
            raise ValueError(f"Unknown Newton ablation method {method!r}")
        matrix = np.zeros((self.num_dofs, self.num_dofs), dtype=float)
        self._assemble_system(np.asarray(x, dtype=float), residual=None, jacobian=matrix)
        omits = NEWTON_ABLATION_OMITS[method]
        matrix -= self._assemble_newton_coefficient_derivative_matrix(
            np.asarray(x, dtype=float),
            include_gas="gas" in omits,
            include_liquid="liquid" in omits,
            include_outlet="outlet" in omits,
        )
        return matrix

    def assemble_picard_matrix(self, x: np.ndarray, *, include_regularization: bool = True) -> np.ndarray:
        """Assemble the frozen-coefficient Picard defect matrix at ``x``.

        The exact nonlinear residual remains defined by ``_assemble_system``.
        This matrix freezes nonlinear coefficients at the current state and
        omits coefficient-derivative blocks from the Newton Jacobian.
        """

        matrix = self._assemble_picard_base_matrix(np.asarray(x, dtype=float))
        if include_regularization:
            matrix += self._assemble_picard_regularization_matrix()
        return matrix

    def _assemble_picard_base_matrix(self, x: np.ndarray) -> np.ndarray:
        matrix = np.zeros((self.num_dofs, self.num_dofs), dtype=float)
        P, Vg, _, s, _, _, T = self._split(x)
        del Vg

        phi = self.cg_basis.values
        dphi = self.cg_basis.derivatives
        psi = self.dg_basis.values
        weights = self.quad_w
        nuK = self.v * self.K_yy

        for cell in range(self.num_elements):
            h = self.element_lengths[cell]
            cg_dofs = self._cg_element_dofs(cell)
            dg_dofs = self._dg_element_dofs(cell)

            rows_P = self.layout.P.start + dg_dofs
            rows_Vg = self.layout.Vg.start + cg_dofs
            rows_Ug = self.layout.Ug.start + cg_dofs
            rows_s = self.layout.s.start + dg_dofs
            rows_Vs = self.layout.Vs.start + dg_dofs
            rows_Ul = self.layout.Ul.start + cg_dofs

            P_loc = P[dg_dofs]
            s_loc = s[dg_dofs]
            active = self.active_cells[cell]

            for q, weight in enumerate(weights):
                phi_q = phi[q]
                dphi_q = dphi[q]
                psi_q = psi[q]
                mass = h * weight
                grad = weight

                P_q = float(psi_q @ P_loc)
                s_q = float(psi_q @ s_loc)
                F_q = float(self._safe_F(P_q)[0])
                lambda_g_q = float(self._get_lmgbar(s_q))
                lambda_l_q, D_q = self._get_lmlbar_and_D(s_q)
                lambda_l_q = float(lambda_l_q)
                D_q = float(D_q)

                matrix[np.ix_(rows_P, self.layout.Ug.start + cg_dofs)] += grad * np.outer(psi_q, dphi_q)
                if active:
                    matrix[np.ix_(rows_P, self.layout.P.start + dg_dofs)] -= (
                        mass * F_q * np.outer(psi_q, psi_q)
                    )

                matrix[np.ix_(rows_Vg, self.layout.Ug.start + cg_dofs)] += mass * np.outer(phi_q, phi_q)
                matrix[np.ix_(rows_Vg, self.layout.Vg.start + cg_dofs)] -= (
                    mass * self.K_yy * P_q * lambda_g_q * np.outer(phi_q, phi_q)
                )

                matrix[np.ix_(rows_Ug, self.layout.P.start + dg_dofs)] -= grad * np.outer(dphi_q, psi_q)
                matrix[np.ix_(rows_Ug, self.layout.Vg.start + cg_dofs)] += mass * np.outer(phi_q, phi_q)

                matrix[np.ix_(rows_s, self.layout.Ul.start + cg_dofs)] += grad * np.outer(psi_q, dphi_q)

                matrix[np.ix_(rows_Vs, self.layout.Ul.start + cg_dofs)] += mass * np.outer(psi_q, phi_q)
                matrix[np.ix_(rows_Vs, self.layout.Vg.start + cg_dofs)] -= (
                    mass * nuK * lambda_l_q * np.outer(psi_q, phi_q)
                )
                matrix[np.ix_(rows_Vs, self.layout.Vs.start + dg_dofs)] -= (
                    mass * nuK * D_q * np.outer(psi_q, psi_q)
                )

                matrix[np.ix_(rows_Ul, self.layout.s.start + dg_dofs)] -= grad * np.outer(dphi_q, psi_q)
                matrix[np.ix_(rows_Ul, self.layout.Vs.start + dg_dofs)] += mass * np.outer(phi_q, psi_q)

        matrix[self.layout.Ul.stop - 1, self.layout.T.start] += 1.0
        lambda_l_T = float(self._get_lmlbar_and_D(T)[0])
        matrix[self.layout.T.start, self.layout.Ul.stop - 1] += 1.0
        matrix[self.layout.T.start, self.layout.Vg.stop - 1] -= nuK * lambda_l_T
        return matrix

    def _assemble_picard_regularization_matrix(self) -> np.ndarray:
        matrix = np.zeros((self.num_dofs, self.num_dofs), dtype=float)
        outlet_shift = self.outlet_regularization_shift
        velocity_h1_shift = self.velocity_h1_regularization_shift
        mass_shift = self.jacobian_mass_shift

        if mass_shift > 0.0 or velocity_h1_shift > 0.0:
            phi = self.cg_basis.values
            dphi = self.cg_basis.derivatives
            psi = self.dg_basis.values
            for cell in range(self.num_elements):
                h = self.element_lengths[cell]
                cg_dofs = self._cg_element_dofs(cell)
                dg_dofs = self._dg_element_dofs(cell)
                rows_P = self.layout.P.start + dg_dofs
                rows_Vg = self.layout.Vg.start + cg_dofs
                rows_s = self.layout.s.start + dg_dofs
                rows_Vs = self.layout.Vs.start + dg_dofs
                for q, weight in enumerate(self.quad_w):
                    if mass_shift > 0.0:
                        dg_mass = mass_shift * h * weight * np.outer(psi[q], psi[q])
                        cg_mass = mass_shift * h * weight * np.outer(phi[q], phi[q])
                        matrix[np.ix_(rows_P, rows_P)] += dg_mass
                        matrix[np.ix_(rows_Vg, rows_Vg)] += cg_mass
                        matrix[np.ix_(rows_s, rows_s)] += dg_mass
                        matrix[np.ix_(rows_Vs, rows_Vs)] += dg_mass
                    if velocity_h1_shift > 0.0:
                        matrix[np.ix_(rows_Vg, rows_Vg)] += (
                            velocity_h1_shift * (weight / h) * np.outer(dphi[q], dphi[q])
                        )

        matrix[self.layout.Vg.stop - 1, self.layout.Vg.stop - 1] += outlet_shift
        if mass_shift > 0.0:
            matrix[self.layout.T.start, self.layout.T.start] += mass_shift
        return matrix

    def _assemble_picard_state_system(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        matrix = self._assemble_picard_base_matrix(x)
        rhs = np.zeros(self.num_dofs, dtype=float)
        P, _, _, _, _, _, _ = self._split(x)
        psi = self.dg_basis.values

        for cell in range(self.num_elements):
            if not self.active_cells[cell]:
                continue
            h = self.element_lengths[cell]
            dg_dofs = self._dg_element_dofs(cell)
            rows_s = self.layout.s.start + dg_dofs
            P_loc = P[dg_dofs]
            for q, weight in enumerate(self.quad_w):
                psi_q = psi[q]
                P_q = float(psi_q @ P_loc)
                F_q = float(self._safe_F(P_q)[0])
                rhs[rows_s] -= h * weight * self.P_gw * F_q * psi_q

        rhs[self.layout.Ug.start] += self.P_w
        rhs[self.layout.Ug.stop - 1] -= self.P_atm
        rhs[self.layout.Ul.start] += 1.0

        regularization = self._assemble_picard_regularization_matrix()
        matrix += regularization
        rhs += regularization @ x
        return matrix, rhs

    def _petsc_residual(self, snes: PETSc.SNES, x: PETSc.Vec, f: PETSc.Vec) -> None:
        x_arr = x.getArray(readonly=True)
        self._assemble_system(x_arr, residual=self._residual_buffer, jacobian=None)
        f_arr = f.getArray(readonly=False)
        f_arr[:] = self._residual_buffer

    def _petsc_jacobian(self, snes: PETSc.SNES, x: PETSc.Vec, J: PETSc.Mat, Pmat: PETSc.Mat) -> None:
        x_arr = x.getArray(readonly=True)
        self._assemble_system(x_arr, residual=None, jacobian=self._jacobian_buffer)
        self._record_linearized_sigma_min(self._jacobian_buffer)
        J_arr = J.getDenseArray()
        J_arr[:, :] = self._jacobian_buffer
        J.assemble()
        if Pmat.handle != J.handle:
            P_arr = Pmat.getDenseArray()
            P_arr[:, :] = self._jacobian_buffer
            Pmat.assemble()

    def residual_array(self, x: Optional[np.ndarray] = None) -> np.ndarray:
        if x is None:
            x = self.solution_array()
        residual = np.zeros(self.num_dofs, dtype=float)
        self._assemble_system(np.asarray(x, dtype=float), residual=residual, jacobian=None)
        return residual

    def solution_array(self) -> np.ndarray:
        if self._solution_vec is None:
            raise RuntimeError("Call assemble() and solve_iteratively() first")
        return self._solution_vec.getArray(readonly=True).copy()

    def _store_final_history(self) -> None:
        assert self.snes is not None
        fnorms, lit_counts = self.snes.getConvergenceHistory()
        if (
            self.sigma_min_diagnostics
            and not any(np.isfinite(value) for value in self.linearized_sigma_min_history)
            and self._solution_vec is not None
        ):
            self._assemble_system(self.solution_array(), residual=None, jacobian=self._jacobian_buffer)
            self._record_linearized_sigma_min(self._jacobian_buffer)
        rows = []
        for i, (fnorm, lits) in enumerate(zip(fnorms, lit_counts)):
            sigma_min = (
                self.linearized_sigma_min_history[i]
                if i < len(self.linearized_sigma_min_history)
                else self._last_linearized_sigma_min
            )
            rows.append(
                {
                    "iteration": i,
                    "nonlinear_method": "newton",
                    "linearization": "newton",
                    "fnorm": fnorm,
                    "linear_its": int(lits),
                    "linearized_sigma_min": sigma_min,
                    "outlet_regularization_shift": self.outlet_regularization_shift,
                    "velocity_h1_regularization_shift": self.velocity_h1_regularization_shift,
                    "jacobian_mass_shift": self.jacobian_mass_shift,
                }
            )
        self.iteration_history = rows

    def _solve_direct_snes(self, x0: np.ndarray) -> np.ndarray:
        assert self.snes is not None
        self.linearized_sigma_min_history = []
        self._last_linearized_sigma_min = np.nan
        self._set_solution_array(x0)
        self.snes.solve(None, self._solution_vec)
        reason = self.snes.getConvergedReason()
        self._store_final_history()
        if reason <= 0:
            fnorms, _ = self.snes.getConvergenceHistory()
            raise RuntimeError(f"SNES did not converge (reason {reason}). History: {fnorms}")
        return self.solution_array()

    def _cleanup_direct_solution(self, solution: np.ndarray) -> np.ndarray:
        if not self._adaptive_regularization_active():
            return solution

        assert self.snes is not None
        best_x = np.asarray(solution, dtype=float).copy()
        best_norm = self._current_residual_norm(best_x)
        cleanup_pairs: list[tuple[float, float]] = []
        if self.velocity_h1_regularization_epsilon > 0.0:
            cleanup_pairs.append((self.boundary_stabilization_delta, 0.0))
        cleanup_pairs.append((0.0, 0.0))

        for eta_cleanup, epsilon_cleanup in cleanup_pairs:
            self._set_outlet_regularization_shift(eta_cleanup)
            self._set_velocity_h1_regularization_shift(epsilon_cleanup)
            self.snes.setTolerances(max_it=ADAPTIVE_OUTLET_REGULARIZATION_CLEANUP_MAX_IT)
            try:
                trial_x = self._solve_direct_snes(best_x)
            except RuntimeError:
                continue
            trial_norm = self._current_residual_norm(trial_x)
            if (
                self._state_is_admissible(trial_x)
                and np.isfinite(trial_norm)
                and trial_norm < best_norm
            ):
                best_x = trial_x
                best_norm = trial_norm

        self._set_solution_array(best_x)
        return best_x

    def _solve_with_adaptive_regularization(self, x0: np.ndarray) -> np.ndarray:
        assert self.snes is not None
        target_delta = float(self.boundary_stabilization_delta)
        target_epsilon = float(self.velocity_h1_regularization_epsilon)
        eta_floor = max(target_delta, np.finfo(float).eps) if target_delta > 0.0 else 0.0
        epsilon_floor = max(target_epsilon, np.finfo(float).eps) if target_epsilon > 0.0 else 0.0
        eta = eta_floor
        epsilon = epsilon_floor
        eta_max = (
            ADAPTIVE_OUTLET_REGULARIZATION_MAX_FACTOR * eta_floor
            if target_delta > 0.0
            else 0.0
        )
        epsilon_max = (
            ADAPTIVE_OUTLET_REGULARIZATION_MAX_FACTOR * epsilon_floor
            if target_epsilon > 0.0
            else 0.0
        )

        self.adaptive_iteration_history = []
        self._set_solution_array(x0)
        residual_norm = self._current_residual_norm(x0)
        if residual_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL:
            self._set_outlet_regularization_shift(target_delta)
            self._set_velocity_h1_regularization_shift(target_epsilon)
            return self._solve_direct_snes(x0)

        best_x = np.asarray(x0, dtype=float).copy()
        best_norm = residual_norm

        for stage in range(ADAPTIVE_OUTLET_REGULARIZATION_MAX_STAGES):
            self._set_solution_array(best_x)
            self._set_outlet_regularization_shift(eta)
            self._set_velocity_h1_regularization_shift(epsilon)
            self.snes.setTolerances(max_it=ADAPTIVE_OUTLET_REGULARIZATION_STAGE_MAX_IT)
            self.snes.solve(None, self._solution_vec)

            trial_x = self.solution_array()
            trial_norm = self._current_residual_norm(trial_x)
            admissible = self._state_is_admissible(trial_x)
            snes_reason = int(self.snes.getConvergedReason())
            accepted = (
                admissible
                and np.isfinite(trial_norm)
                and (
                    trial_norm < best_norm * (1.0 - ADAPTIVE_OUTLET_REGULARIZATION_ACCEPT_EPS)
                    or trial_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL
                )
            )
            self.adaptive_iteration_history.append(
                {
                    "iteration": stage,
                    "eta_shift": eta,
                    "epsilon_shift": epsilon,
                    "jacobian_mass_shift": self.jacobian_mass_shift,
                    "fnorm_before": best_norm,
                    "fnorm_after": trial_norm,
                    "accepted": accepted,
                    "admissible": admissible,
                    "snes_reason": snes_reason,
                    "fraction_to_boundary_scale": self._last_fraction_to_boundary_scale,
                    **self._state_margins(trial_x),
                }
            )

            if accepted:
                best_x = trial_x
                best_norm = trial_norm
                if best_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL:
                    break
                if snes_reason > 0:
                    if target_delta > 0.0:
                        eta = max(
                            eta_floor,
                            eta * ADAPTIVE_OUTLET_REGULARIZATION_DECREASE_FACTOR,
                        )
                    if target_epsilon > 0.0:
                        epsilon = max(
                            epsilon_floor,
                            epsilon * ADAPTIVE_OUTLET_REGULARIZATION_DECREASE_FACTOR,
                        )
                continue

            if target_delta > 0.0:
                eta = min(
                    eta_max,
                    max(eta_floor, eta * ADAPTIVE_OUTLET_REGULARIZATION_INCREASE_FACTOR),
                )
            if target_epsilon > 0.0:
                epsilon = min(
                    epsilon_max,
                    max(
                        epsilon_floor,
                        epsilon * ADAPTIVE_OUTLET_REGULARIZATION_INCREASE_FACTOR,
                    ),
                )

        cleanup_pairs: list[tuple[float, float]] = []
        if target_epsilon > 0.0:
            cleanup_pairs.append((target_delta, 0.0))
        cleanup_pairs.append((0.0, 0.0))

        cleanup_success = False
        for eta_cleanup, epsilon_cleanup in cleanup_pairs:
            self._set_solution_array(best_x)
            self._set_outlet_regularization_shift(eta_cleanup)
            self._set_velocity_h1_regularization_shift(epsilon_cleanup)
            self.snes.setTolerances(max_it=ADAPTIVE_OUTLET_REGULARIZATION_CLEANUP_MAX_IT)
            self.snes.solve(None, self._solution_vec)
            trial_x = self.solution_array()
            trial_norm = self._current_residual_norm(trial_x)
            if (
                self._state_is_admissible(trial_x)
                and np.isfinite(trial_norm)
                and trial_norm < best_norm
            ):
                best_x = trial_x
                best_norm = trial_norm
            if (
                self.snes.getConvergedReason() > 0
                and trial_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL
                and self._state_is_admissible(trial_x)
            ):
                cleanup_success = True
                break

        self._set_solution_array(best_x)
        self._set_outlet_regularization_shift(0.0)
        self._set_velocity_h1_regularization_shift(0.0)
        self._store_final_history()
        if not (cleanup_success or best_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL):
            raise RuntimeError(f"Adaptive regularized Newton failed: best residual is {best_norm:.6e}")
        return best_x

    def _picard_linear_update(
        self,
        x: np.ndarray,
        residual: np.ndarray,
        *,
        iteration: int,
    ) -> tuple[np.ndarray, str, float]:
        if self.nonlinear_method in PICARD_DEFECT_METHODS:
            matrix = self.assemble_picard_matrix(x)
            rhs = -residual
        elif self.nonlinear_method in PICARD_STATE_METHODS:
            matrix, rhs = self._assemble_picard_state_system(x)
        elif self.nonlinear_method in NEWTON_ABLATION_METHODS:
            matrix = self.assemble_newton_ablation_matrix(x, self.nonlinear_method)
            rhs = -residual
        else:
            raise RuntimeError(f"Unexpected dense defect method {self.nonlinear_method!r}")

        sigma_min = self._record_linearized_sigma_min(matrix)
        try:
            solved = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                f"{self.nonlinear_method} linear solve failed at iteration {iteration}"
            ) from exc

        if self.nonlinear_method in PICARD_STATE_METHODS:
            return solved - x, "dense_solve", sigma_min
        return solved, "dense_solve", sigma_min

    def _picard_uses_line_search(self) -> bool:
        return self.nonlinear_method in ("picard-state", "picard-defect") + NEWTON_ABLATION_METHODS

    def _solve_picard(self, x0: np.ndarray) -> np.ndarray:
        if self.nonlinear_method in NEWTON_ABLATION_METHODS:
            method_family = "Newton ablation"
        else:
            method_family = "Picard"
        if self.use_adaptive_regularization and self._adaptive_regularization_active():
            raise RuntimeError(
                "Adaptive regularization is currently implemented only for Newton; "
                f"run {method_family} with fixed boundary/velocity shifts for the prototype study."
            )

        self._set_outlet_regularization_shift(self.boundary_stabilization_delta)
        self._set_velocity_h1_regularization_shift(self.velocity_h1_regularization_epsilon)
        x = np.asarray(x0, dtype=float).copy()
        if not self._state_is_admissible(x):
            raise RuntimeError(f"Initial guess is not admissible for {method_family} iteration")

        self.iteration_history = []
        self.adaptive_iteration_history = []
        self.linearized_sigma_min_history = []
        self._last_linearized_sigma_min = np.nan
        previous_step_norm = np.nan
        self._set_solution_array(x)
        residual = self.residual_array(x)
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm <= self.picard_residual_tol:
            self.iteration_history.append(
                {
                    "iteration": 0,
                    "nonlinear_method": self.nonlinear_method,
                    "linearization": self.nonlinear_method,
                    "fnorm_before": residual_norm,
                    "fnorm_after": residual_norm,
                    "alpha": 0.0,
                    "rejections": 0,
                    "step_norm": 0.0,
                    "linearized_sigma_min": np.nan,
                    "residual_contraction": 1.0,
                    "update_contraction": np.nan,
                    "accepted": True,
                    "stop_reason": "initial_residual",
                    **self._state_margins(x),
                }
            )
            return x

        for iteration in range(self.picard_max_it):
            delta, linear_reason, sigma_min = self._picard_linear_update(
                x,
                residual,
                iteration=iteration,
            )
            if not np.all(np.isfinite(delta)):
                raise RuntimeError(f"{self.nonlinear_method} produced a non-finite update")

            if not self._picard_uses_line_search():
                alpha = 1.0
                trial = x + delta
                trial_norm = self._current_residual_norm(trial)
                admissible = self._state_is_admissible(trial)
                finite = np.isfinite(trial_norm)
                step_norm = float(np.linalg.norm(delta))
                state_norm = max(float(np.linalg.norm(x)), 1.0)
                residual_contraction = trial_norm / residual_norm if residual_norm > 0.0 else np.nan
                update_contraction = (
                    step_norm / previous_step_norm
                    if np.isfinite(previous_step_norm) and previous_step_norm > 0.0
                    else np.nan
                )
                if not admissible or not finite:
                    stop_reason = "inadmissible" if not admissible else "nonfinite_residual"
                    self.iteration_history.append(
                        {
                            "iteration": iteration,
                            "nonlinear_method": self.nonlinear_method,
                            "linearization": self.nonlinear_method,
                            "linear_solve_reason": linear_reason,
                            "fnorm_before": residual_norm,
                            "fnorm_after": float(trial_norm),
                            "alpha": alpha,
                            "rejections": 0,
                            "step_norm": step_norm,
                            "state_norm": state_norm,
                            "linearized_sigma_min": sigma_min,
                            "residual_contraction": residual_contraction,
                            "update_contraction": update_contraction,
                            "accepted": False,
                            "armijo_satisfied": False,
                            "stop_reason": stop_reason,
                            "outlet_regularization_shift": self.outlet_regularization_shift,
                            "velocity_h1_regularization_shift": self.velocity_h1_regularization_shift,
                            "jacobian_mass_shift": self.jacobian_mass_shift,
                            **self._state_margins(trial),
                        }
                    )
                    raise RuntimeError(
                        f"{self.nonlinear_method} full Picard step produced {stop_reason}"
                    )

                stop_reason = ""
                if trial_norm <= self.picard_residual_tol:
                    stop_reason = "residual"
                elif step_norm <= self.picard_step_tol * state_norm:
                    stop_reason = "step"

                margins = self._state_margins(trial)
                self.iteration_history.append(
                    {
                        "iteration": iteration,
                        "nonlinear_method": self.nonlinear_method,
                        "linearization": self.nonlinear_method,
                        "linear_solve_reason": linear_reason,
                        "fnorm_before": residual_norm,
                        "fnorm_after": trial_norm,
                        "alpha": alpha,
                        "rejections": 0,
                        "step_norm": step_norm,
                        "state_norm": state_norm,
                        "linearized_sigma_min": sigma_min,
                        "residual_contraction": residual_contraction,
                        "update_contraction": update_contraction,
                        "accepted": True,
                        "armijo_satisfied": False,
                        "stop_reason": stop_reason,
                        "outlet_regularization_shift": self.outlet_regularization_shift,
                        "velocity_h1_regularization_shift": self.velocity_h1_regularization_shift,
                        "jacobian_mass_shift": self.jacobian_mass_shift,
                        **margins,
                    }
                )
                self.adaptive_iteration_history.append(
                    {
                        "iteration": iteration,
                        "rejection": 0,
                        "nonlinear_method": self.nonlinear_method,
                        "linearization": self.nonlinear_method,
                        "alpha": alpha,
                        "accepted": True,
                        "admissible": True,
                        "residual": trial_norm,
                        "linearized_sigma_min": sigma_min,
                        "armijo_satisfied": False,
                    }
                )

                x = trial
                self._set_solution_array(x)
                residual = self.residual_array(x)
                residual_norm = float(trial_norm)
                previous_step_norm = step_norm
                if stop_reason:
                    return x
                continue

            alpha = self._fraction_to_boundary_scale(x, delta)
            rejection = 0
            accepted = False
            trial = x.copy()
            trial_norm = residual_norm
            armijo_satisfied = False
            while alpha >= self.picard_min_alpha:
                candidate = x + alpha * delta
                candidate_norm = self._current_residual_norm(candidate)
                admissible = self._state_is_admissible(candidate)
                finite = np.isfinite(candidate_norm)
                armijo_satisfied = bool(
                    admissible
                    and finite
                    and candidate_norm <= (1.0 - self.picard_armijo * alpha) * residual_norm
                )
                decreased = bool(
                    admissible
                    and finite
                    and candidate_norm < residual_norm - 1.0e-14 * max(1.0, residual_norm)
                )
                if armijo_satisfied or decreased:
                    trial = candidate
                    trial_norm = float(candidate_norm)
                    accepted = True
                    break
                self.adaptive_iteration_history.append(
                    {
                        "iteration": iteration,
                        "rejection": rejection,
                        "nonlinear_method": self.nonlinear_method,
                        "linearization": self.nonlinear_method,
                        "alpha": alpha,
                        "accepted": False,
                        "admissible": admissible,
                        "residual": float(candidate_norm),
                        "linearized_sigma_min": sigma_min,
                        "armijo_satisfied": armijo_satisfied,
                    }
                )
                alpha *= self.picard_line_search_beta
                rejection += 1

            if not accepted:
                self.iteration_history.append(
                    {
                        "iteration": iteration,
                        "nonlinear_method": self.nonlinear_method,
                        "linearization": self.nonlinear_method,
                        "linear_solve_reason": linear_reason,
                        "fnorm_before": residual_norm,
                        "fnorm_after": trial_norm,
                        "alpha": alpha,
                        "rejections": rejection,
                        "step_norm": np.nan,
                        "state_norm": max(float(np.linalg.norm(x)), 1.0),
                        "linearized_sigma_min": sigma_min,
                        "residual_contraction": np.nan,
                        "update_contraction": np.nan,
                        "accepted": False,
                        "armijo_satisfied": False,
                        "stop_reason": "line_search_failed",
                        "outlet_regularization_shift": self.outlet_regularization_shift,
                        "velocity_h1_regularization_shift": self.velocity_h1_regularization_shift,
                        "jacobian_mass_shift": self.jacobian_mass_shift,
                        **self._state_margins(x),
                    }
                )
                raise RuntimeError(
                    f"{self.nonlinear_method} line search failed to decrease the exact residual"
                )

            step_norm = float(np.linalg.norm(alpha * delta))
            state_norm = max(float(np.linalg.norm(x)), 1.0)
            residual_contraction = trial_norm / residual_norm if residual_norm > 0.0 else np.nan
            update_contraction = (
                step_norm / previous_step_norm
                if np.isfinite(previous_step_norm) and previous_step_norm > 0.0
                else np.nan
            )
            stop_reason = ""
            if trial_norm <= self.picard_residual_tol:
                stop_reason = "residual"
            elif step_norm <= self.picard_step_tol * state_norm:
                stop_reason = "step"

            margins = self._state_margins(trial)
            self.iteration_history.append(
                {
                    "iteration": iteration,
                    "nonlinear_method": self.nonlinear_method,
                    "linearization": self.nonlinear_method,
                    "linear_solve_reason": linear_reason,
                    "fnorm_before": residual_norm,
                    "fnorm_after": trial_norm,
                    "alpha": alpha,
                    "rejections": rejection,
                    "step_norm": step_norm,
                    "state_norm": state_norm,
                    "linearized_sigma_min": sigma_min,
                    "residual_contraction": residual_contraction,
                    "update_contraction": update_contraction,
                    "accepted": True,
                    "armijo_satisfied": armijo_satisfied,
                    "stop_reason": stop_reason,
                    "outlet_regularization_shift": self.outlet_regularization_shift,
                    "velocity_h1_regularization_shift": self.velocity_h1_regularization_shift,
                    "jacobian_mass_shift": self.jacobian_mass_shift,
                    **margins,
                }
            )
            self.adaptive_iteration_history.append(
                {
                    "iteration": iteration,
                    "rejection": rejection,
                    "nonlinear_method": self.nonlinear_method,
                    "linearization": self.nonlinear_method,
                    "alpha": alpha,
                    "accepted": True,
                    "admissible": True,
                    "residual": trial_norm,
                    "linearized_sigma_min": sigma_min,
                    "armijo_satisfied": armijo_satisfied,
                }
            )

            x = trial
            self._set_solution_array(x)
            residual = self.residual_array(x)
            residual_norm = trial_norm
            previous_step_norm = step_norm
            if stop_reason:
                return x

        raise RuntimeError(
            f"{self.nonlinear_method} did not converge within {self.picard_max_it} iterations; "
            f"final residual {residual_norm:.6e}"
        )

    def solve_iteratively(self, initial_guess: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        self.assemble()
        assert self._solution_vec is not None
        assert self.snes is not None

        x0 = self._make_initial_guess() if initial_guess is None else np.asarray(initial_guess, dtype=float).copy()
        if x0.shape != (self.num_dofs,):
            raise ValueError(f"initial_guess must have shape {(self.num_dofs,)}, got {x0.shape}")

        if self.nonlinear_method != "newton":
            solution = self._solve_picard(x0)
        elif self.use_adaptive_regularization and self._adaptive_regularization_active():
            solution = self._solve_with_adaptive_regularization(x0)
        else:
            self._set_outlet_regularization_shift(self.boundary_stabilization_delta)
            self._set_velocity_h1_regularization_shift(self.velocity_h1_regularization_epsilon)
            solution = self._solve_direct_snes(x0)
            solution = self._cleanup_direct_solution(solution)

        result = self._split(solution)
        self.compute_dimensionless_outlet_velocities(result[2], result[5])
        self.compute_s_out(result[6])
        self.get_mass_balance_error_mixed(*result)
        return result

    def compute_dimensionless_outlet_velocities(self, Ug: np.ndarray, Ul: np.ndarray) -> None:
        self.NN_out = float(Ug[-1])
        self.NW_out = float(Ul[-1])
        self.Ug_out = self.NN_out
        self.Ul_out = self.NW_out

    def compute_s_out(self, T: float) -> None:
        self.s_out = float(T)

    def _integrate_active(self, element_values: np.ndarray) -> float:
        total = 0.0
        for cell, active in enumerate(self.active_cells):
            if not active:
                continue
            h = self.element_lengths[cell]
            total += h * np.sum(self.quad_w * element_values[cell])
        return total

    def get_mass_balance_error_mixed(
        self,
        P: np.ndarray,
        Vg: np.ndarray,
        Ug: np.ndarray,
        s: np.ndarray,
        Vs: np.ndarray,
        Ul: np.ndarray,
        T: float,
    ) -> None:
        del Vg, s, Vs, T
        F_vals = np.zeros((self.num_elements, len(self.quad_w)), dtype=float)
        PF_vals = np.zeros_like(F_vals)
        psi = self.dg_basis.values
        for cell in range(self.num_elements):
            dg_dofs = self._dg_element_dofs(cell)
            P_loc = P[dg_dofs]
            for q in range(len(self.quad_w)):
                P_q = float(psi[q] @ P_loc)
                F_q, _, _ = self._safe_F(P_q)
                F_vals[cell, q] = F_q
                PF_vals[cell, q] = P_q * F_q

        gas_entering = self._integrate_active(PF_vals)
        gas_exiting = float(Ug[-1])
        self.Eg_mixed = (gas_exiting - gas_entering) / gas_entering

        liquid_evaporating = self.P_gw * self._integrate_active(F_vals)
        liquid_entering = float(Ul[0])
        liquid_exiting = float(Ul[-1])
        self.El_mixed = (liquid_exiting + liquid_evaporating - liquid_entering) / liquid_entering
        self.Eg_mixed_bot = float(Ug[0])

    def outlet_observables(
        self,
        solution: Optional[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]
        ] = None,
    ) -> OutletObservables:
        if solution is None:
            solution = self._split(self.solution_array())
        P, Vg, Ug, s, Vs, Ul, T = solution
        self.compute_dimensionless_outlet_velocities(Ug, Ul)
        self.compute_s_out(T)
        self.get_mass_balance_error_mixed(P, Vg, Ug, s, Vs, Ul, T)
        return OutletObservables(
            ug_out=float(self.Ug_out),
            ul_out=float(self.Ul_out),
            s_out=float(self.s_out),
            nn_out=float(self.NN_out),
            nw_out=float(self.NW_out),
            eg_mixed=float(self.Eg_mixed),
            el_mixed=float(self.El_mixed),
            eg_mixed_bot=float(self.Eg_mixed_bot),
        )
