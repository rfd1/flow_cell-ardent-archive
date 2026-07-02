"""Active manuscript-facing 1D DOLFINx/multiphenicsx flow-cell solver."""

import numpy as np
import time
from functools import partial
from typing import Callable
import dolfinx
from dolfinx.fem import (Function, functionspace, Expression,
                         dirichletbc, locate_dofs_geometrical,
                         Constant, assemble_scalar, form,
                         locate_dofs_topological,
                         create_interpolation_data)
from dolfinx.fem.petsc import assemble_vector
import multiphenicsx.fem
import multiphenicsx.fem.petsc
from flowcell_1d.flow_cell_mesh import make_gmsh_unstructured, make_gmsh_structured
from flowcell_1d.paths import MESH_ARTIFACTS_DIR
from dolfinx.mesh import (locate_entities,
                          create_unit_square,
                          meshtags, CellType)
from dolfinx import default_scalar_type
from mpi4py import MPI
from petsc4py import PETSc
from ufl import (TestFunction, TrialFunction,
                 dot, as_matrix,
                 unit_vector, Measure)
import ufl
from flowcell_1d.units import (inches_to_meters, celcius_to_kelvin,
                       psig_to_Pa, mil_to_meters, R_SI_UNITS,
                       GPU_to_SI, bar_to_Pa)
from flowcell_1d.van_genuchten_m import (
    VGM_Expressions, VGM_TAIL_Q, VGM_TAIL_SC_G, lm_l_below_cut,
    lm_g_below_cut, lm_g_power_tail, lm_g_vgm_tail, p_c_prime_below_cut,
    lm_l_prime_below_cut, negative_lmlpcp_p_below_cut)
from flowcell_1d.vgm_gas_tail import (
    VGMGasTailSpec,
    vgm_gas_tail_numeric,
    vgm_gas_tail_ufl,
)
from flowcell_1d.vgm_gas_regularization import (
    DEFAULT_ALPHA,
    DEFAULT_CHI,
    vgm_alpha_numeric,
    vgm_alpha_ufl,
    vgm_chi_numeric,
    vgm_chi_ufl,
)
from flowcell_1d.kirchhoff_transform import (
    DENSE_TABLE_TANGENT_INVERSE_SURROGATE,
    MANUSCRIPT_GAS_MOBILITY,
    MANUSCRIPT_INVERSE_SURROGATE,
    MANUSCRIPT_RAW_VGM_B,
    MANUSCRIPT_RAW_VGM_CAP_S_C,
    KirchhoffTransform,
)
from flowcell_1d.legacy_1d_artifacts import normalize_gas_mobility
from flowcell_1d.linear_algebra import SigmaMinResult, compute_sigma_max, compute_sigma_min
from flowcell_1d.solver_diagnostics import IterationControls, OutletObservables
from flowcell_1d.constitutive_variants import (
    CAPILLARY_MODELS,
    DEFAULT_CAPILLARY_BC_BETA,
    DEFAULT_GAS_POWER,
    DEFAULT_GAS_M,
    DEFAULT_LIQUID_MOBILITY,
    DEFAULT_LIQUID_POWER,
    LIQUID_MOBILITY_MODELS,
    capped_raw_vgm_gas_mobility_derivative_numeric,
    capped_raw_vgm_gas_mobility_numeric,
    capped_raw_vgm_gas_mobility_ufl,
    finite_slope_diffusion_numeric,
    finite_slope_diffusion_ufl,
    normalize_capillary_model,
    normalize_liquid_mobility,
    capillary_shape_prime_ufl,
    capillary_shape_second_ufl,
    power_law_gas_mobility_numeric,
    power_law_gas_mobility_ufl,
    power_law_liquid_mobility_numeric,
    power_law_liquid_mobility_ufl,
    power_law_liquid_mobility_prime_ufl,
    power_law_vgm_diffusion_coefficients,
    power_law_vgm_diffusion_numeric,
    power_law_vgm_diffusion_ufl,
    power_law_vgm_diffusion_prime_ufl,
    raw_vgm_gas_mobility_derivatives_numeric,
    raw_vgm_gas_mobility_numeric,
    raw_vgm_gas_mobility_ufl,
    vgm_m_gas_numeric,
    vgm_m_gas_ufl,
)


# better error handling
PETSc.Sys.pushErrorHandler('python')

DEFAULT_BOUNDARY_STABILIZATION_DELTA = 0.0
DEFAULT_PRESSURE_FLOOR = 1.0e-8
DEFAULT_SATURATION_FLOOR = 1.0e-8
DEFAULT_VELOCITY_H1_REGULARIZATION_EPSILON = 0.0
DEFAULT_JACOBIAN_MASS_SHIFT = 0.0
DEFAULT_FRACTION_TO_BOUNDARY_SAFETY = 0.99
DEFAULT_THETA_INITIAL = 1.0
DEFAULT_THETA_INCREMENT = 0.0
DEFAULT_MU_MIN = 0.0
DEFAULT_NU_MIN = 0.0
DEFAULT_SIGMA_MIN_DENSE_MAX_DOFS = 2048
DEFAULT_SIGMA_MIN_DENSE_MAX_BYTES = 256 * 1024**2
DEFAULT_SIGMA_MIN_TOL = 1.0e-10
DEFAULT_SIGMA_MIN_MAX_IT = 1000
ADAPTIVE_OUTLET_REGULARIZATION_MAX_STAGES = 12
ADAPTIVE_OUTLET_REGULARIZATION_STAGE_MAX_IT = 25
ADAPTIVE_OUTLET_REGULARIZATION_CLEANUP_MAX_IT = 80
ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL = 1.0e-6
ADAPTIVE_OUTLET_REGULARIZATION_DECREASE_FACTOR = 0.5
ADAPTIVE_OUTLET_REGULARIZATION_INCREASE_FACTOR = 2.0
ADAPTIVE_OUTLET_REGULARIZATION_MAX_FACTOR = 10.0
ADAPTIVE_OUTLET_REGULARIZATION_ACCEPT_EPS = 1.0e-4


def get_p_wg(T):
    """Get saturation pressure of water

    Note
    ----
    Quadratic used for fit over small regime


    Parameters
    ----------
    T : float
        temperature in kelvin

    Returns
    -------
    float
        saturation pressure of water
    """
    a1 = 875278.  # Pa
    a2 = -5958.08  # Pa/K
    a3 = 10.18  # Pa/K/K
    return a1 + a2*T + a3*T*T


class Parameters:
    def __init__(self, p_f__psig=140., p_w__psig=40.,
                 p_atm__psig=0., r_bar=0.0990, m=0.59,
                 a=0.5, b=0.5,
                 k_yy=1.04e-10):
        self.l_x = inches_to_meters(3.)
        self.l_y = inches_to_meters(30.)
        self.h = 2.*mil_to_meters(12.)  # NOTE: really decreases with inc. p_f
        self.k_yy = k_yy  # m2
        self.beta = self.l_x / self.l_y  # aspect ratio
        self.mu_l = 1e-3  # Pa * s
        self.mu_g = 1.81e-5  # Pa * s
        self.d_l = 55300.  # mol/m3 (corresponds to 997 kg/m3)
        self.T = celcius_to_kelvin(20.)
        self.r = bar_to_Pa(r_bar)
        self.pi = GPU_to_SI(131.3)
        # self.pi = GPU_to_SI(210.)
        self.m = m
        self.a = a
        self.b = b

        self.p_f = psig_to_Pa(p_f__psig)
        self.p_w = psig_to_Pa(p_w__psig)
        self.p_atm = psig_to_Pa(p_atm__psig)
        self.p_gw = get_p_wg(self.T)

        self.is_scaled = False

    def estimate__grad_cgw(self):
        """Estimate the gradient of the water concentration in the gas phase"""
        return self.p_gw/self.p_atm*(
            np.log(self.p_w) - np.log(self.p_atm)
        )/self.l_y

    def scale(self):
        self.p_ref = self.p_atm
        self.d_f = self.p_ref/(R_SI_UNITS*self.T)
        self.K_yy = self.p_ref*self.h*self.k_yy/(
            R_SI_UNITS*self.T*self.mu_g*self.l_y*self.l_y*self.pi
        )

        self.P_feed = self.p_f/self.p_ref
        self.R = self.r/self.p_ref
        self.P_w = self.p_w/self.p_ref
        self.P_gw = self.p_gw/self.p_ref
        self.P_atm = self.p_atm/self.p_ref
        self.v = (self.mu_g/self.d_f)/(self.mu_l/self.d_l)
        self.is_scaled = True

    def make_kwargs(self) -> dict:
        if not self.is_scaled:
            self.scale()
        return {key: getattr(self, key)
                for key in ['P_feed', 'P_gw', 'P_w',
                            'P_atm', 'K_yy', 'R', 'm',
                            'a', 'b', 'v', 'beta']}


class FlowCell:
    def __init__(self, N: int = 10, k: int = 1, v=None,
                 K_yy=None, P_w=0.28, P_atm=0.1, P_gw=0.01,
                 P_feed=1.0, R=0.0089, petsc_options=None, varphi=1./10.,
                 structured=False, num_refinements=0, m=0.59, beta=None,
                 a=0.5, b=0.5,
                 boundary_stabilization_delta: float = DEFAULT_BOUNDARY_STABILIZATION_DELTA,
                 velocity_h1_regularization_epsilon: float = DEFAULT_VELOCITY_H1_REGULARIZATION_EPSILON,
                 jacobian_mass_shift: float = DEFAULT_JACOBIAN_MASS_SHIFT,
                 pressure_floor: float = DEFAULT_PRESSURE_FLOOR,
                 saturation_floor: float = DEFAULT_SATURATION_FLOOR,
                 enable_fraction_to_boundary: bool = False,
                 enforce_cone_constraints: bool = False,
                 enforce_saturation_upper_bound: bool = False,
                 enforce_trace_bounds: bool = False,
                 fraction_to_boundary_safety: float = DEFAULT_FRACTION_TO_BOUNDARY_SAFETY,
                 parameter_update: str | Callable[..., dict] = "auto",
                 theta_initial: float = DEFAULT_THETA_INITIAL,
                 theta_increment: float = DEFAULT_THETA_INCREMENT,
                 mu_min: float = DEFAULT_MU_MIN,
                 nu_min: float = DEFAULT_NU_MIN,
                 theta_fixed: float | None = None,
                 mu_fixed: float | None = None,
                 nu_fixed: float | None = None,
                 sigma_min_diagnostics: bool = False,
                 sigma_min_method: str = "auto",
                 sigma_min_dense_max_dofs: int = DEFAULT_SIGMA_MIN_DENSE_MAX_DOFS,
                 sigma_min_dense_max_bytes: int = DEFAULT_SIGMA_MIN_DENSE_MAX_BYTES,
                 sigma_min_tol: float = DEFAULT_SIGMA_MIN_TOL,
                 sigma_min_max_it: int = DEFAULT_SIGMA_MIN_MAX_IT,
                 banach_certificate_diagnostics: bool = False,
                 formulation: str = "kirchhoff",
                 gas_mobility: str = MANUSCRIPT_GAS_MOBILITY,
                 liquid_mobility: str = DEFAULT_LIQUID_MOBILITY,
                 liquid_power: float = DEFAULT_LIQUID_POWER,
                 gas_power: float = DEFAULT_GAS_POWER,
                 raw_vgm_b: float = MANUSCRIPT_RAW_VGM_B,
                 raw_vgm_cap_s_c: float = MANUSCRIPT_RAW_VGM_CAP_S_C,
                 lambda_g_b: float = -0.1,
                 gas_tail_spec: VGMGasTailSpec | None = None,
                 gas_alpha: float = DEFAULT_ALPHA,
                 gas_chi: float = DEFAULT_CHI,
                 gas_m: float | None = None,
                 capillary_model: str = "vgm",
                 capillary_bc_beta: float = DEFAULT_CAPILLARY_BC_BETA,
                 kirchhoff_inverse_surrogate: str = MANUSCRIPT_INVERSE_SURROGATE,
                 kirchhoff_inverse_tangent_degree: int | None = None,
                 cgw_gradient_model: str = "full",
                 vgm_sc: float = 0.995,
                 vgm_m1: float = 5000.0,
                 vgm_m2: float = 10000.0,
                 mesh_output_dir=None):

        # assert that varphi is consistent with N
        self.k = k
        if K_yy is None:
            K_yy = 1.0
        self.N_eff = N*2**num_refinements

        self.varphi = varphi
        self.mesh_output_dir = mesh_output_dir if mesh_output_dir is not None else MESH_ARTIFACTS_DIR
        if structured:
            # raise NotImplementedError(
            #     "Structured meshes not implemented yet, use unstructured"
            # )

            # int1 = int(N*varphi)
            # assert abs(int1 - N*varphi) < np.finfo(float).eps, "phi/N inconsistent"
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_structured(
                 N=N,
                 phi=varphi,
                 num_refinements=num_refinements,
                 output_dir=self.mesh_output_dir,
             )
        else:
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_unstructured(
                 N,
                 varphi,
                 num_refinements=num_refinements,
                 output_dir=self.mesh_output_dir,
             )
        assert self.ct is not None, "Mesh creation failed"
        assert self.ft is not None, "Mesh creation failed"
        self.dx = Measure("dx", domain=self.mesh, subdomain_data=self.ct)
        self.dx_active = self.dx(self.markers['active'])
        ds = Measure("ds", domain=self.mesh, subdomain_data=self.ft)
        self.facets_top = self.ft.find(self.markers['top'])
        self.dGt = ds(self.markers['top'])
        self.dGb = ds(self.markers['bottom'])

        # define constants
        self.one = Constant(self.mesh, default_scalar_type(1.))
        self.zero = Constant(self.mesh, default_scalar_type(0.))
        self.K_yy = Constant(self.mesh, default_scalar_type(K_yy))
        self.P_w = Constant(self.mesh, default_scalar_type(P_w))
        self.P_gin = Constant(self.mesh, default_scalar_type(P_w))
        # NOTE: by default P_gin=P_w (Pc(0)=0), 
        #       but with other models it may not
        self.P_atm = Constant(self.mesh, default_scalar_type(P_atm))
        self.P_gw = Constant(self.mesh, default_scalar_type(P_gw))
        self.P_feed = Constant(self.mesh, default_scalar_type(P_feed))
        self.R = Constant(self.mesh, default_scalar_type(R))
        self.v = Constant(self.mesh, default_scalar_type(v))
        self.beta = Constant(self.mesh, default_scalar_type(beta))
        resolved_boundary_delta = float(boundary_stabilization_delta)
        if nu_fixed is not None:
            if (
                resolved_boundary_delta > 0.0
                and not np.isclose(resolved_boundary_delta, float(nu_fixed))
            ):
                raise ValueError(
                    "boundary_stabilization_delta and nu_fixed must agree when both are provided"
                )
            resolved_boundary_delta = float(nu_fixed)
        resolved_velocity_epsilon = float(velocity_h1_regularization_epsilon)
        if mu_fixed is not None:
            if (
                resolved_velocity_epsilon > 0.0
                and not np.isclose(resolved_velocity_epsilon, float(mu_fixed))
            ):
                raise ValueError(
                    "velocity_h1_regularization_epsilon and mu_fixed must agree when both are provided"
                )
            resolved_velocity_epsilon = float(mu_fixed)
        self.boundary_stabilization_delta = resolved_boundary_delta
        self.velocity_h1_regularization_epsilon = resolved_velocity_epsilon
        self.jacobian_mass_shift = float(jacobian_mass_shift)
        self.pressure_floor = float(pressure_floor)
        self.saturation_floor = float(saturation_floor)
        self.enable_fraction_to_boundary = bool(enable_fraction_to_boundary)
        self.enforce_cone_constraints = bool(enforce_cone_constraints)
        self.enforce_saturation_upper_bound = bool(enforce_saturation_upper_bound)
        self.enforce_trace_bounds = bool(enforce_trace_bounds)
        self.fraction_to_boundary_safety = float(fraction_to_boundary_safety)
        self.parameter_update = parameter_update
        self.theta_initial = float(theta_initial)
        self.theta_increment = float(theta_increment)
        self.mu_min = float(mu_min)
        self.nu_min = float(nu_min)
        self.theta_fixed = None if theta_fixed is None else float(theta_fixed)
        self.mu_fixed = None if mu_fixed is None else float(mu_fixed)
        self.nu_fixed = None if nu_fixed is None else float(nu_fixed)
        self.sigma_min_diagnostics = bool(sigma_min_diagnostics)
        self.sigma_min_method = str(sigma_min_method)
        self.sigma_min_dense_max_dofs = int(sigma_min_dense_max_dofs)
        self.sigma_min_dense_max_bytes = int(sigma_min_dense_max_bytes)
        self.sigma_min_tol = float(sigma_min_tol)
        self.sigma_min_max_it = int(sigma_min_max_it)
        self.banach_certificate_diagnostics = bool(banach_certificate_diagnostics)
        if self.banach_certificate_diagnostics and not self.sigma_min_diagnostics:
            raise ValueError(
                "banach_certificate_diagnostics requires sigma_min_diagnostics=True"
            )
        if formulation not in ("kirchhoff", "pressure-saturation"):
            raise ValueError(
                f"formulation must be 'kirchhoff' or 'pressure-saturation', got {formulation!r}"
            )
        gas_mobility = normalize_gas_mobility(gas_mobility)
        if gas_mobility not in (
            "rational",
            "capped-raw-vgm",
            "raw-vgm",
            "vgm",
            "vgm-tail",
            "vgm-endpoint-tail",
            "vgm-alpha",
            "vgm-chi",
            "vgm-m",
            "vgm-m-linear",
            "power-law",
        ):
            raise ValueError(
                "gas_mobility must be 'rational', 'corey' (alias), "
                "'capped-raw-vgm', 'raw-vgm', 'vgm', 'vgm-tail', "
                "'vgm-endpoint-tail', 'vgm-alpha', 'vgm-chi', 'vgm-m', "
                "'vgm-m-linear', or 'power-law', "
                f"got {gas_mobility!r}"
            )
        liquid_mobility = normalize_liquid_mobility(liquid_mobility)
        if liquid_mobility not in LIQUID_MOBILITY_MODELS:
            raise ValueError(
                f"liquid_mobility must be one of {LIQUID_MOBILITY_MODELS}, "
                f"got {liquid_mobility!r}"
            )
        if not np.isfinite(float(liquid_power)) or float(liquid_power) <= 0.0:
            raise ValueError("liquid_power must be positive")
        if not np.isfinite(float(gas_power)) or float(gas_power) <= 0.0:
            raise ValueError("gas_power must be positive")
        if gas_mobility == "vgm-endpoint-tail" and gas_tail_spec is None:
            raise ValueError("gas_tail_spec is required when gas_mobility='vgm-endpoint-tail'")
        if gas_mobility != "vgm-endpoint-tail" and gas_tail_spec is not None:
            raise ValueError("gas_tail_spec is only used with gas_mobility='vgm-endpoint-tail'")
        if lambda_g_b <= -1.0:
            raise ValueError("lambda_g_b must be greater than -1 so rational gas mobility stays finite")
        capillary_model = normalize_capillary_model(capillary_model)
        if capillary_model not in CAPILLARY_MODELS:
            raise ValueError(
                f"capillary_model must be one of {CAPILLARY_MODELS}, got {capillary_model!r}"
            )
        if capillary_model == "shifted-brooks-corey" and capillary_bc_beta <= -1.0:
            raise ValueError("capillary_bc_beta must be greater than -1")
        if cgw_gradient_model not in ("full", "neglected"):
            raise ValueError(
                "cgw_gradient_model must be 'full' or 'neglected', "
                f"got {cgw_gradient_model!r}"
            )
        self.formulation = formulation
        self.gas_mobility = gas_mobility
        self.liquid_mobility = liquid_mobility
        self.liquid_power = float(liquid_power)
        self.gas_power = float(gas_power)
        self.raw_vgm_b = float(raw_vgm_b)
        self.raw_vgm_cap_s_c = float(raw_vgm_cap_s_c)
        self.gas_tail_spec = gas_tail_spec
        self.gas_alpha = float(gas_alpha)
        self.gas_chi = float(gas_chi)
        self.gas_m = float(m if gas_m is None else gas_m)
        self.capillary_model = capillary_model
        self.capillary_bc_beta = float(capillary_bc_beta)
        self.kirchhoff_inverse_surrogate = kirchhoff_inverse_surrogate
        self.kirchhoff_inverse_tangent_degree = (
            None
            if kirchhoff_inverse_tangent_degree is None
            else int(kirchhoff_inverse_tangent_degree)
        )
        self.cgw_gradient_model = cgw_gradient_model
        self.linearized_sigma_min_results: list[dict[str, object]] = []
        self.linearized_sigma_min_star_result: SigmaMinResult | None = None
        self._sigma_min_capture_active = False
        self._sigma_min_capture_role = ""
        self._sigma_min_capture_results: list[dict[str, object]] = []
        self.outlet_regularization_shift = Constant(
            self.mesh,
            default_scalar_type(self.boundary_stabilization_delta)
        )
        self.velocity_h1_regularization_shift = Constant(
            self.mesh,
            default_scalar_type(self.velocity_h1_regularization_epsilon)
        )
        self.jacobian_mass_shift_constant = Constant(
            self.mesh,
            default_scalar_type(self.jacobian_mass_shift)
        )
        self.vgm_sc = float(vgm_sc)
        self.vgm_m1 = float(vgm_m1)
        self.vgm_m2 = float(vgm_m2)
        self.vgm = VGM_Expressions(
            R=R, m=m, a=a, b=b,
            sc=self.vgm_sc, M1=self.vgm_m1, M2=self.vgm_m2,
        )
        if self.gas_mobility == "vgm-tail":
            self.vgm_gas = VGM_Expressions(R=R, m=self.gas_m, a=a, b=b, sc_g=VGM_TAIL_SC_G, q=VGM_TAIL_Q)
        else:
            self.vgm_gas = VGM_Expressions(R=R, m=self.gas_m, a=a, b=b)
        self.lambda_g_b = float(lambda_g_b)
        self.m = Constant(self.mesh, default_scalar_type(self.vgm.m))
        self.m_g = Constant(self.mesh, default_scalar_type(self.gas_m))
        self.n = 1./(1. - self.m)
        self.ps = [
            Constant(self.mesh, default_scalar_type(p_))
            for p_ in self.vgm.get_coeffs_lml()
        ]
        self.qs = [
            Constant(self.mesh, default_scalar_type(q_))
            for q_ in self.vgm.get_coeffs_negativelmlpcp()
        ]
        self.power_law_qs_numeric = power_law_vgm_diffusion_coefficients(
            liquid_power=self.liquid_power,
            R=R,
            m=m,
            sc=self.vgm.sc,
        )
        self.power_law_qs = [
            Constant(self.mesh, default_scalar_type(q_))
            for q_ in self.power_law_qs_numeric
        ]
        self.rs = [
            Constant(self.mesh, default_scalar_type(r_))
            for r_ in self.vgm_gas.get_coeffs_lmg()
        ]
        self.sc = Constant(self.mesh, default_scalar_type(self.vgm.sc))
        self.sc_g = Constant(self.mesh, default_scalar_type(self.vgm_gas.sc_g))
        assert np.isclose(self.vgm.a, 0.5), "a should be 0.5 for the VGM model, got a = {}".format(
                self.vgm.a
            )
        self.a = Constant(self.mesh, default_scalar_type(self.vgm.a))
        self.b = Constant(self.mesh, default_scalar_type(self.vgm.b))

        self.kirchhoff = None
        if self.formulation == "kirchhoff":
            self.kirchhoff = KirchhoffTransform(
                a=float(self.vgm.a),
                b=float(self.vgm.b),
                m=float(self.vgm.m),
                m_g=float(self.gas_m),
                R=float(R),
                p_gw=float(P_gw),
                nu=float(v),
                saturation_floor=self.saturation_floor,
                gas_mobility=self.gas_mobility,
                liquid_mobility=self.liquid_mobility,
                liquid_power=self.liquid_power,
                gas_power=self.gas_power,
                raw_vgm_b=self.raw_vgm_b,
                raw_vgm_cap_s_c=self.raw_vgm_cap_s_c,
                cgw_gradient_model=self.cgw_gradient_model,
                corey_b=float(self.lambda_g_b),
                gas_tail_spec=self.gas_tail_spec,
                gas_alpha=self.gas_alpha,
                gas_chi=self.gas_chi,
                capillary_model=self.capillary_model,
                capillary_bc_beta=self.capillary_bc_beta,
                inverse_surrogate=self.kirchhoff_inverse_surrogate,
                vgm_sc=self.vgm_sc,
                vgm_m1=self.vgm_m1,
                vgm_m2=self.vgm_m2,
            )

        self.V_P = functionspace(self.mesh, ("DG", k - 1))
        self.V_Vp = functionspace(self.mesh, ("DG", k))
        self.V_Ug = functionspace(self.mesh, ("CG", k))
        self.V_Pi = functionspace(self.mesh, ("DG", k - 1))
        self.V_Vpi = functionspace(self.mesh, ("DG", k))
        self.V_Ul = functionspace(self.mesh, ("CG", k))
        self.V_Theta = self.V_Ul.clone()

        self.V_inverse_bulk = None
        self.V_inverse_trace = None
        self.z0_bulk = None
        self.s0_bulk = None
        self.psi_prime0_bulk = None
        self.z0_trace = None
        self.s0_trace = None
        self.psi_prime0_trace = None
        if self._uses_dense_inverse_tangent():
            inverse_degree = (
                self.kirchhoff_inverse_tangent_degree
                if self.kirchhoff_inverse_tangent_degree is not None
                else max(8, 2 * self.k + 2)
            )
            if inverse_degree < 0:
                raise ValueError("kirchhoff_inverse_tangent_degree must be non-negative")
            self.kirchhoff_inverse_tangent_degree = inverse_degree
            self.V_inverse_bulk = functionspace(self.mesh, ("DG", inverse_degree))
            self.V_inverse_trace = functionspace(self.mesh, ("DG", inverse_degree))
            self.z0_bulk = Function(self.V_inverse_bulk)
            self.s0_bulk = Function(self.V_inverse_bulk)
            self.psi_prime0_bulk = Function(self.V_inverse_bulk)
            self.z0_trace = Function(self.V_inverse_trace)
            self.s0_trace = Function(self.V_inverse_trace)
            self.psi_prime0_trace = Function(self.V_inverse_trace)

        # Backward-compatible aliases for legacy helpers that still inspect
        # the active 1D solver object directly.
        self.V_Vg = self.V_Vp
        self.V_s = self.V_Pi
        self.V_Vs = self.V_Vpi
        self.V_R = self.V_Theta

        dofs_V_P = np.arange(0, self.V_P.dofmap.index_map.size_local
                             + self.V_P.dofmap.index_map.num_ghosts)
        dofs_V_Vp = np.arange(0, self.V_Vp.dofmap.index_map.size_local
                              + self.V_Vp.dofmap.index_map.num_ghosts)
        dofs_V_Ug = np.arange(0, self.V_Ug.dofmap.index_map.size_local
                             + self.V_Ug.dofmap.index_map.num_ghosts)
        dofs_V_Pi = np.arange(0, self.V_Pi.dofmap.index_map.size_local
                              + self.V_Pi.dofmap.index_map.num_ghosts)
        dofs_V_Vpi = np.arange(0, self.V_Vpi.dofmap.index_map.size_local
                               + self.V_Vpi.dofmap.index_map.num_ghosts)
        dofs_V_Ul = np.arange(0, self.V_Ul.dofmap.index_map.size_local
                             + self.V_Ul.dofmap.index_map.num_ghosts)
        dofs_V_Theta = dolfinx.fem.locate_dofs_topological(
            self.V_Theta, self.mesh.topology.dim - 1,
            self.facets_top)
        self.dofs_V_Theta = np.asarray(dofs_V_Theta, dtype=np.int32)
        block_sizes = [
            len(dofs_V_P),
            len(dofs_V_Vp),
            len(dofs_V_Ug),
            len(dofs_V_Pi),
            len(dofs_V_Vpi),
            len(dofs_V_Ul),
            len(dofs_V_Theta),
        ]
        block_offsets = np.cumsum([0] + block_sizes)
        self.vector_slices = {
            "P": slice(block_offsets[0], block_offsets[1]),
            "Vp": slice(block_offsets[1], block_offsets[2]),
            "Ug": slice(block_offsets[2], block_offsets[3]),
            "Pi": slice(block_offsets[3], block_offsets[4]),
            "Vpi": slice(block_offsets[4], block_offsets[5]),
            "Ul": slice(block_offsets[5], block_offsets[6]),
            "Theta": slice(block_offsets[6], block_offsets[7]),
        }
        self.vector_slices["Vg"] = self.vector_slices["Vp"]
        self.vector_slices["s"] = self.vector_slices["Pi"]
        self.vector_slices["Vs"] = self.vector_slices["Vpi"]
        self.vector_slices["T"] = self.vector_slices["Theta"]
        self.restrictions = [
            multiphenicsx.fem.DofMapRestriction(
                self.V_P.dofmap, dofs_V_P),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Vp.dofmap, dofs_V_Vp),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Ug.dofmap, dofs_V_Ug),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Pi.dofmap, dofs_V_Pi),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Vpi.dofmap, dofs_V_Vpi),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Ul.dofmap, dofs_V_Ul),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Theta.dofmap, dofs_V_Theta)
        ]

        self.n_y = ufl.unit_vector(1, 2)
        self._last_fraction_to_boundary_scale = 1.0
        self.latest_parameters: IterationControls | None = None
        self.latest_requested_parameters: IterationControls | None = None
        self.latest_outlet_observables: OutletObservables | None = None
        self.init_iterative()

    def print_dimensionless_parameters(self):
        """Print dimensionless parameters for the flow cell"""
        print(f"K_yy = {self.K_yy.value}, beta = {self.beta.value}, v = {self.v.value}")
        print(f"P_w = {self.P_w.value}, P_atm = {self.P_atm.value}, P_gw = {self.P_gw.value}, P_feed = {self.P_feed.value}")
        print(f"R = {self.R.value}, m = {self.m.value}")
        print(f"sc = {self.sc.value}")
        print(f"varphi = {self.varphi}")
        print(f"boundary_stabilization_delta = {self.boundary_stabilization_delta}")
        print(f"velocity_h1_regularization_epsilon = {self.velocity_h1_regularization_epsilon}")
        print(f"jacobian_mass_shift = {self.jacobian_mass_shift}")
        print(f"sigma_min_diagnostics = {self.sigma_min_diagnostics}")
        print(f"cgw_gradient_model = {self.cgw_gradient_model}")
        print(f"liquid_mobility = {self.liquid_mobility}")
        print(f"liquid_power = {self.liquid_power}")
        print(f"gas_power = {self.gas_power}")
        print(f"raw_vgm_b = {self.raw_vgm_b}")
        print(f"raw_vgm_cap_s_c = {self.raw_vgm_cap_s_c}")
        print(f"lambda_g_b = {self.lambda_g_b}")
        print(f"gas_alpha = {self.gas_alpha}")
        print(f"gas_chi = {self.gas_chi}")
        print(f"gas_m = {self.gas_m}")
        print(f"capillary_model = {self.capillary_model}")
        print(f"capillary_bc_beta = {self.capillary_bc_beta}")
        print(f"kirchhoff_inverse_surrogate = {self.kirchhoff_inverse_surrogate}")
        print(f"kirchhoff_inverse_tangent_degree = {self.kirchhoff_inverse_tangent_degree}")
        if self.gas_tail_spec is not None:
            print(f"gas_tail_spec = {self.gas_tail_spec.label}")

    def get_lmlbar_and_D(self, s, below_cut=False):
        if self.liquid_mobility == "power-law":
            lm_l__bar = power_law_liquid_mobility_ufl(
                s,
                power=self.liquid_power,
            )
            if self.capillary_model == "vgm":
                D_below = -lm_l__bar * p_c_prime_below_cut(s, self.R, self.m)
                if below_cut:
                    return lm_l__bar, D_below
                D = power_law_vgm_diffusion_ufl(
                    s,
                    liquid_power=self.liquid_power,
                    R=self.R,
                    m=self.m,
                    sc=self.sc,
                    coefficients=self.power_law_qs,
                )
            else:
                D = finite_slope_diffusion_ufl(
                    s,
                    lm_l__bar,
                    R=self.R,
                    capillary_model=self.capillary_model,
                    beta=self.capillary_bc_beta,
                )
            return lm_l__bar, D

        coeffs = [self.one, s, s*s, s*s*s, s*s*s*s]
        lm_l = lm_l_below_cut(s, self.a, self.m)
        if below_cut:
            return lm_l, -lm_l*p_c_prime_below_cut(s, self.R, self.m)

        lm_l__bar = ufl.conditional(
            ufl.le(s, self.sc),
            lm_l,
            sum(i*j for (i, j) in zip(coeffs, self.ps))
        )
        D = ufl.conditional(
            ufl.le(s, self.sc),
            -lm_l*p_c_prime_below_cut(s, self.R, self.m),
            sum(i*j for (i, j) in zip(coeffs[:-1], self.qs))
        )
        if self.capillary_model != "vgm":
            D = finite_slope_diffusion_ufl(
                s,
                lm_l__bar,
                R=self.R,
                capillary_model=self.capillary_model,
                beta=self.capillary_bc_beta,
            )
        return lm_l__bar, D

    def get_lmgbar(self, s, below_cut=False):
        if self.gas_mobility == "power-law":
            return power_law_gas_mobility_ufl(s, power=self.gas_power)
        if self.gas_mobility == "capped-raw-vgm":
            return capped_raw_vgm_gas_mobility_ufl(
                s,
                b=self.raw_vgm_b,
                m=float(self.vgm.m),
                s_c=self.raw_vgm_cap_s_c,
            )
        if self.gas_mobility == "raw-vgm":
            return raw_vgm_gas_mobility_ufl(
                s,
                b=self.raw_vgm_b,
                m=float(self.vgm.m),
            )
        if self.gas_mobility == "vgm":
            lm_g = lm_g_below_cut(s, self.b, self.m_g)
            if below_cut:
                return lm_g
            coeffs = [self.one, s, s*s, s*s*s, s*s*s*s]
            poly = sum(i*j for (i, j) in zip(coeffs, self.rs))
            return ufl.conditional(ufl.le(s, self.sc_g), lm_g, poly)
        if self.gas_mobility == "vgm-tail":
            lm_g = lm_g_below_cut(s, self.b, self.m_g)
            if below_cut:
                return lm_g
            tail = lm_g_power_tail(s, self.b, self.m_g, sc_g=self.vgm_gas.sc_g, q=self.vgm_gas.q)
            return ufl.conditional(ufl.le(s, self.sc_g), lm_g, tail)
        if self.gas_mobility == "vgm-endpoint-tail":
            lm_g = lm_g_below_cut(s, self.b, self.m_g)
            if below_cut:
                return lm_g
            return vgm_gas_tail_ufl(
                s,
                self.gas_tail_spec,
                b=float(self.vgm.b),
                m=float(self.gas_m),
            )
        if self.gas_mobility == "vgm-alpha":
            return vgm_alpha_ufl(s, alpha=self.gas_alpha, m=float(self.gas_m))
        if self.gas_mobility == "vgm-chi":
            return vgm_chi_ufl(s, chi=self.gas_chi, m=float(self.gas_m))
        if self.gas_mobility == "vgm-m":
            return vgm_m_gas_ufl(s, m_g=float(self.gas_m), b=float(self.vgm.b))
        if self.gas_mobility == "vgm-m-linear":
            return vgm_m_gas_ufl(
                s,
                m_g=float(self.gas_m),
                b=float(self.vgm.b),
                linear_endpoint=True,
            )
        oms = self.one - s
        b = self.lambda_g_b
        return (1. + b)*oms/(1. + b*oms)

    def get_lmlbar_and_D_prime(self, s, below_cut=False):
        if self.liquid_mobility == "power-law":
            lm_l__bar = power_law_liquid_mobility_ufl(
                s,
                power=self.liquid_power,
            )
            lm_l__bar_prime = power_law_liquid_mobility_prime_ufl(
                s,
                power=self.liquid_power,
            )
            if self.capillary_model == "vgm":
                D_prime_below = power_law_vgm_diffusion_prime_ufl(
                    s,
                    liquid_power=self.liquid_power,
                    R=self.R,
                    m=self.m,
                    sc=self.sc,
                    coefficients=self.power_law_qs,
                )
                if below_cut:
                    return lm_l__bar_prime, D_prime_below
                return lm_l__bar_prime, D_prime_below
            theta = self.one - s
            dshape = capillary_shape_prime_ufl(
                theta,
                capillary_model=self.capillary_model,
                beta=self.capillary_bc_beta,
            )
            d2shape = capillary_shape_second_ufl(
                theta,
                capillary_model=self.capillary_model,
                beta=self.capillary_bc_beta,
            )
            D_prime = self.R * (lm_l__bar_prime * dshape - lm_l__bar * d2shape)
            return lm_l__bar_prime, D_prime

        coeffs = [self.zero, self.one, 2.*s, 3.*s*s, 4.*s*s*s]
        lm_l_prime = lm_l_prime_below_cut(s, self.a, self.m)
        negative_lmlpcp_p = negative_lmlpcp_p_below_cut(
            s, self.a, self.m, self.R)
        if below_cut:
            return lm_l_prime, negative_lmlpcp_p

        lm_l__bar_prime = ufl.conditional(
            ufl.le(s, self.sc),
            lm_l_prime,
            sum(i*j for (i, j) in zip(coeffs, self.ps))
        )
        D_prime = ufl.conditional(
            ufl.le(s, self.sc),
            negative_lmlpcp_p,
            sum(i*j for (i, j) in zip(coeffs[:-1], self.qs))
        )
        if self.capillary_model != "vgm":
            theta = self.one - s
            lm_l__bar, D = self.get_lmlbar_and_D(s, below_cut=below_cut)
            dshape = capillary_shape_prime_ufl(
                theta,
                capillary_model=self.capillary_model,
                beta=self.capillary_bc_beta,
            )
            d2shape = capillary_shape_second_ufl(
                theta,
                capillary_model=self.capillary_model,
                beta=self.capillary_bc_beta,
            )
            D_prime = self.R * (lm_l__bar_prime * dshape - lm_l__bar * d2shape)
        return lm_l__bar_prime, D_prime

    def init_iterative(self):
        self.P_k = Function(self.V_P)
        self.Pi_k = Function(self.V_Pi)
        self.Theta_k = Function(self.V_Theta)
        self.Vp_k = Function(self.V_Vp)
        self.Vpi_k = Function(self.V_Vpi)
        self.Vp_kp1 = Function(self.V_Vp)
        self.P_kp1 = Function(self.V_P)
        self.iteration_history = []
        self.adaptive_iteration_history = []

    def _get_lmgbar_numeric(self, s_values):
        values = np.asarray(s_values, dtype=float)
        if self.gas_mobility == "power-law":
            return np.asarray(
                power_law_gas_mobility_numeric(values, power=self.gas_power),
                dtype=float,
            )
        if self.gas_mobility == "capped-raw-vgm":
            return np.asarray(
                capped_raw_vgm_gas_mobility_numeric(
                    values,
                    b=self.raw_vgm_b,
                    m=self.vgm.m,
                    s_c=self.raw_vgm_cap_s_c,
                ),
                dtype=float,
            )
        if self.gas_mobility == "raw-vgm":
            return np.asarray(
                raw_vgm_gas_mobility_numeric(values, b=self.raw_vgm_b, m=self.vgm.m),
                dtype=float,
            )
        if self.gas_mobility == "vgm":
            return np.asarray(self.vgm_gas.lm_g(values), dtype=float)
        if self.gas_mobility == "vgm-tail":
            return np.asarray(
                lm_g_vgm_tail(values, self.vgm_gas.b, self.gas_m, sc_g=self.vgm_gas.sc_g, q=self.vgm_gas.q),
                dtype=float,
            )
        if self.gas_mobility == "vgm-endpoint-tail":
            return np.asarray(
                vgm_gas_tail_numeric(values, self.gas_tail_spec, b=self.vgm.b, m=self.gas_m),
                dtype=float,
            )
        if self.gas_mobility == "vgm-alpha":
            return np.asarray(
                vgm_alpha_numeric(values, alpha=self.gas_alpha, m=self.gas_m),
                dtype=float,
            )
        if self.gas_mobility == "vgm-chi":
            return np.asarray(
                vgm_chi_numeric(values, chi=self.gas_chi, m=self.gas_m),
                dtype=float,
            )
        if self.gas_mobility == "vgm-m":
            return np.asarray(
                vgm_m_gas_numeric(values, m_g=self.gas_m, b=self.vgm.b),
                dtype=float,
            )
        if self.gas_mobility == "vgm-m-linear":
            return np.asarray(
                vgm_m_gas_numeric(values, m_g=self.gas_m, b=self.vgm.b, linear_endpoint=True),
                dtype=float,
            )
        one_minus_s = 1.0 - values
        b = self.lambda_g_b
        return (1.0 + b) * one_minus_s / (1.0 + b * one_minus_s)

    def _get_lmgbar_prime_numeric(self, s_values):
        values = np.asarray(s_values, dtype=float)
        if self.gas_mobility == "power-law":
            theta = np.maximum(1.0 - values, np.finfo(float).tiny)
            return -self.gas_power * theta ** (self.gas_power - 1.0)
        if self.gas_mobility == "capped-raw-vgm":
            return capped_raw_vgm_gas_mobility_derivative_numeric(
                values,
                b=self.raw_vgm_b,
                m=self.vgm.m,
                s_c=self.raw_vgm_cap_s_c,
            )
        if self.gas_mobility == "raw-vgm":
            return raw_vgm_gas_mobility_derivatives_numeric(
                values,
                b=self.raw_vgm_b,
                m=self.vgm.m,
            )[0]
        b = self.lambda_g_b
        denominator = 1.0 + (1.0 - values) * b
        return -(1.0 + b) / denominator / denominator

    def _get_lmlbar_and_D_numeric(self, s_values):
        values = np.asarray(s_values, dtype=float)
        if self.liquid_mobility == "power-law":
            lm_l = np.asarray(
                power_law_liquid_mobility_numeric(values, power=self.liquid_power),
                dtype=float,
            )
            if self.capillary_model == "vgm":
                D = np.asarray(
                    power_law_vgm_diffusion_numeric(
                        values,
                        liquid_power=self.liquid_power,
                        R=self.vgm.R,
                        m=self.vgm.m,
                        sc=self.vgm.sc,
                        coefficients=self.power_law_qs_numeric,
                    ),
                    dtype=float,
                )
            else:
                D = finite_slope_diffusion_numeric(
                    values,
                    lm_l,
                    R=self.vgm.R,
                    capillary_model=self.capillary_model,
                    beta=self.capillary_bc_beta,
                )
            return lm_l, D
        lm_l = np.asarray(self.vgm.ps(values), dtype=float)
        D = np.asarray(self.vgm.qs(values), dtype=float)
        below_cut = values <= self.vgm.sc
        if np.any(below_cut):
            safe_values = np.maximum(values[below_cut], np.finfo(float).eps)
            lm_l_below = lm_l_below_cut(safe_values, self.vgm.a, self.vgm.m)
            lm_l[below_cut] = lm_l_below
            D[below_cut] = -lm_l_below * p_c_prime_below_cut(
                safe_values, self.vgm.R, self.vgm.m
            )
        if self.capillary_model != "vgm":
            D = finite_slope_diffusion_numeric(
                values,
                lm_l,
                R=self.vgm.R,
                capillary_model=self.capillary_model,
                beta=self.capillary_bc_beta,
            )
        return lm_l, D

    def _get_lambda_w_numeric(self, s_values):
        values = np.asarray(s_values, dtype=float)
        lm_l, _ = self._get_lmlbar_and_D_numeric(values)
        liquid_mobility = self.v.value * lm_l
        if self.cgw_gradient_model == "neglected":
            return liquid_mobility
        return self.P_gw.value * self._get_lmgbar_numeric(values) + liquid_mobility

    def _recover_saturation_numeric(self, P_values, Pi_values):
        if self.formulation == "pressure-saturation":
            return np.asarray(Pi_values, dtype=float)
        assert self.kirchhoff is not None
        return self.kirchhoff.psi_numeric(np.asarray(Pi_values, dtype=float) - np.asarray(P_values, dtype=float))

    def _recover_trace_saturation_numeric(self, theta_values):
        if self.formulation == "pressure-saturation":
            return np.asarray(theta_values, dtype=float)
        assert self.kirchhoff is not None
        return self.kirchhoff.psi_numeric(np.asarray(theta_values, dtype=float) - self.P_atm.value)

    def _active_trace_values(self, Theta):
        theta_values = Theta.x.array if hasattr(Theta, "x") else Theta
        return np.asarray(theta_values, dtype=float)[self.dofs_V_Theta]

    def _active_trace_saturation_values(self, Theta):
        return self._recover_trace_saturation_numeric(self._active_trace_values(Theta))

    def _uses_dense_inverse_tangent(self) -> bool:
        return (
            self.formulation == "kirchhoff"
            and self.kirchhoff_inverse_surrogate == DENSE_TABLE_TANGENT_INVERSE_SURROGATE
        )

    def _recover_saturation_ufl(self, P, Pi):
        if self.formulation == "pressure-saturation":
            return Pi
        assert self.kirchhoff is not None
        if self._uses_dense_inverse_tangent():
            assert self.z0_bulk is not None
            assert self.s0_bulk is not None
            assert self.psi_prime0_bulk is not None
            return self.s0_bulk + self.psi_prime0_bulk * ((Pi - P) - self.z0_bulk)
        return self.kirchhoff.psi_ufl(Pi - P)

    def _recover_trace_saturation_ufl(self, Theta):
        if self.formulation == "pressure-saturation":
            return Theta
        assert self.kirchhoff is not None
        if self._uses_dense_inverse_tangent():
            assert self.z0_trace is not None
            assert self.s0_trace is not None
            assert self.psi_prime0_trace is not None
            return self.s0_trace + self.psi_prime0_trace * (
                (Theta - self.P_atm) - self.z0_trace
            )
        return self.kirchhoff.psi_ufl(Theta - self.P_atm)

    def get_lambda_w(self, saturation):
        lm_l, _ = self.get_lmlbar_and_D(saturation)
        liquid_mobility = self.v * lm_l
        if self.cgw_gradient_model == "neglected":
            return liquid_mobility
        return self.P_gw * self.get_lmgbar(saturation) + liquid_mobility

    def get_cgw_gradient_neglected_water_source(self, P):
        if self.cgw_gradient_model != "neglected":
            return self.zero
        return self.P_gw * (self.P_feed/(P - self.P_gw) - self.one)

    def _build_problem(self, petsc_options, petsc_options_prefix):
        F, u = self.express_in_variational_form()
        problem = multiphenicsx.fem.petsc.NonlinearProblem(
            F, u,
            restriction=self.restrictions,
            petsc_options=petsc_options,
            kind='mpi',
            petsc_options_prefix=petsc_options_prefix
        )
        problem.solver.setConvergenceHistory()
        return problem

    def _interpolate_inverse_anchor(self, target: Function, expression) -> None:
        interpolation_points = target.function_space.element.interpolation_points
        points = (
            interpolation_points()
            if callable(interpolation_points)
            else interpolation_points
        )
        target.interpolate(Expression(expression, points))
        target.x.scatter_forward()

    def _update_inverse_linearization(self, u) -> None:
        if not self._uses_dense_inverse_tangent():
            return
        assert self.kirchhoff is not None
        assert self.z0_bulk is not None
        assert self.s0_bulk is not None
        assert self.psi_prime0_bulk is not None
        assert self.z0_trace is not None
        assert self.s0_trace is not None
        assert self.psi_prime0_trace is not None

        P, _, _, Pi, _, _, Theta = u
        self._interpolate_inverse_anchor(self.z0_bulk, Pi - P)
        self.s0_bulk.x.array[:] = self.kirchhoff.psi_numeric(self.z0_bulk.x.array)
        self.psi_prime0_bulk.x.array[:] = self.kirchhoff.psi_prime_numeric(
            self.z0_bulk.x.array
        )

        self._interpolate_inverse_anchor(self.z0_trace, Theta - self.P_atm)
        self.s0_trace.x.array[:] = self.kirchhoff.psi_numeric(self.z0_trace.x.array)
        self.psi_prime0_trace.x.array[:] = self.kirchhoff.psi_prime_numeric(
            self.z0_trace.x.array
        )

        self.s0_bulk.x.scatter_forward()
        self.psi_prime0_bulk.x.scatter_forward()
        self.s0_trace.x.scatter_forward()
        self.psi_prime0_trace.x.scatter_forward()

    def _configure_problem_residual(self, problem):
        problem.solver.setFunction(
            partial(self._assemble_residual_with_inverse_linearization, problem),
            problem.b,
        )

    def _assemble_residual_with_inverse_linearization(self, problem, _snes, x, b):
        dolfinx.la.petsc._ghost_update(
            x,
            PETSc.InsertMode.INSERT,
            PETSc.ScatterMode.FORWARD,
        )
        multiphenicsx.fem.petsc.assign(x, problem.u, restriction=self.restrictions)
        self._update_inverse_linearization(problem.u)
        multiphenicsx.fem.petsc.assemble_residual(
            problem.u,
            problem.F,
            problem.J,
            [],
            self.restrictions,
            self.restrictions,
            _snes,
            x,
            b,
        )

    def _adaptive_regularization_active(self):
        return (
            self.boundary_stabilization_delta > 0.0
            or self.velocity_h1_regularization_epsilon > 0.0
        )

    def _any_jacobian_regularization_active(self):
        return (
            float(self.outlet_regularization_shift.value) > 0.0
            or float(self.velocity_h1_regularization_shift.value) > 0.0
            or self.jacobian_mass_shift > 0.0
        )

    def _compile_jacobian_regularization(self):
        trials = [
            TrialFunction(self.V_P),
            TrialFunction(self.V_Vp),
            TrialFunction(self.V_Ug),
            TrialFunction(self.V_Pi),
            TrialFunction(self.V_Vpi),
            TrialFunction(self.V_Ul),
            TrialFunction(self.V_Theta),
        ]
        tests = [
            TestFunction(self.V_P),
            TestFunction(self.V_Vp),
            TestFunction(self.V_Ug),
            TestFunction(self.V_Pi),
            TestFunction(self.V_Vpi),
            TestFunction(self.V_Ul),
            TestFunction(self.V_Theta),
        ]
        J_reg = [
            [
                self.zero * trials[col] * tests[row] * self.dx
                for col in range(7)
            ]
            for row in range(7)
        ]
        # These regularizers act only on the Newton Jacobian, never the residual.
        J_reg[0][0] = self.jacobian_mass_shift_constant * trials[0] * tests[0] * self.dx
        J_reg[1][1] = (
            self.outlet_regularization_shift * trials[1] * tests[1] * self.dGt
            + self.velocity_h1_regularization_shift
            * ufl.dot(ufl.grad(trials[1]), self.n_y)
            * ufl.dot(ufl.grad(tests[1]), self.n_y)
            * self.dx
            + self.jacobian_mass_shift_constant * trials[1] * tests[1] * self.dx
        )
        J_reg[3][3] = self.jacobian_mass_shift_constant * trials[3] * tests[3] * self.dx
        J_reg[4][4] = self.jacobian_mass_shift_constant * trials[4] * tests[4] * self.dx
        J_reg[6][6] = self.jacobian_mass_shift_constant * trials[6] * tests[6] * self.dGt
        return dolfinx.fem.form(
            J_reg,
            dtype=PETSc.ScalarType,
        )

    def _configure_problem_jacobian(self, problem):
        problem.A.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
        if problem.P_mat is not None:
            problem.P_mat.setOption(
                PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR,
                False,
            )
        problem.solver.setJacobian(
            partial(self._assemble_regularized_jacobian, problem),
            problem.A,
            problem.P_mat,
        )

    def _configure_line_search_guard(self, problem):
        if self.enable_fraction_to_boundary:
            problem.solver.setLineSearchPreCheck(self._line_search_precheck)

    def _begin_sigma_min_capture(self, role: str) -> None:
        self._sigma_min_capture_active = bool(self.sigma_min_diagnostics)
        self._sigma_min_capture_role = role
        self._sigma_min_capture_results = []

    def _end_sigma_min_capture(self) -> list[dict[str, object]]:
        captured = list(self._sigma_min_capture_results)
        self._sigma_min_capture_active = False
        self._sigma_min_capture_role = ""
        self._sigma_min_capture_results = []
        return captured

    def _sigma_min_result_payload(self, result: SigmaMinResult, *, role: str) -> dict[str, object]:
        payload = dict(result.as_dict())
        payload["linearized_sigma_min_role"] = role
        payload["linearized_sigma_min_index"] = len(self.linearized_sigma_min_results)
        return payload

    def _record_linearized_sigma_min(self, matrix, *, role: str) -> SigmaMinResult:
        result = compute_sigma_min(
            matrix,
            method=self.sigma_min_method,
            dense_max_dofs=self.sigma_min_dense_max_dofs,
            dense_max_bytes=self.sigma_min_dense_max_bytes,
            tol=self.sigma_min_tol,
            max_it=self.sigma_min_max_it,
        )
        payload = self._sigma_min_result_payload(result, role=role)
        self.linearized_sigma_min_results.append(payload)
        if self._sigma_min_capture_active:
            self._sigma_min_capture_results.append(payload)
        if role == "converged":
            self.linearized_sigma_min_star_result = result
        return result

    def _capture_current_solution_sigma_min(self, problem, *, role: str = "converged") -> SigmaMinResult | None:
        if not self.sigma_min_diagnostics:
            return None
        spaces = [
            self.V_P,
            self.V_Vp,
            self.V_Ug,
            self.V_Pi,
            self.V_Vpi,
            self.V_Ul,
            self.V_Theta,
        ]
        x = multiphenicsx.fem.petsc.create_vector(
            spaces,
            kind=PETSc.Vec.Type.MPI,
            restriction=self.restrictions,
        )
        multiphenicsx.fem.petsc.assign(problem.u, x, restriction=self.restrictions)
        self._begin_sigma_min_capture(role)
        captured: list[dict[str, object]] = []
        try:
            self._assemble_regularized_jacobian(problem, None, x, problem.A, problem.P_mat)
            captured = self._end_sigma_min_capture()
        finally:
            if self._sigma_min_capture_active:
                captured = self._end_sigma_min_capture()
            x.destroy()
        if not captured:
            return None
        return self.linearized_sigma_min_star_result

    def _assemble_regularized_jacobian(self, problem, _snes, x, J, P_mat):
        dolfinx.la.petsc._ghost_update(
            x,
            PETSc.InsertMode.INSERT,
            PETSc.ScatterMode.FORWARD,
        )
        multiphenicsx.fem.petsc.assign(x, problem.u, restriction=self.restrictions)
        self._update_inverse_linearization(problem.u)

        J.zeroEntries()
        multiphenicsx.fem.petsc.assemble_matrix(
            J,
            problem.J,
            [],
            diag=1.0,
            restriction=(self.restrictions, self.restrictions),
        )
        if self._any_jacobian_regularization_active():
            multiphenicsx.fem.petsc.assemble_matrix(
                J,
                self._jacobian_regularization_form,
                [],
                diag=0.0,
                restriction=(self.restrictions, self.restrictions),
            )
        J.assemble()

        if P_mat is not None and P_mat.handle != J.handle:
            P_mat.zeroEntries()
            multiphenicsx.fem.petsc.assemble_matrix(
                P_mat,
                problem.J,
                [],
                diag=1.0,
                restriction=(self.restrictions, self.restrictions),
            )
            if self._any_jacobian_regularization_active():
                multiphenicsx.fem.petsc.assemble_matrix(
                    P_mat,
                    self._jacobian_regularization_form,
                    [],
                    diag=0.0,
                    restriction=(self.restrictions, self.restrictions),
                )
            P_mat.assemble()

        if self._sigma_min_capture_active and problem is self.problem:
            self._record_linearized_sigma_min(
                J,
                role=self._sigma_min_capture_role or "newton_iterate",
            )
            if (
                self.banach_certificate_diagnostics
                and self._frozen_problem is not None
            ):
                self._record_banach_certificate(problem, J)

    def _solver_options(self, line_search_type, max_it=1):
        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "mat_mumps_icntl_14": 100,
            "ksp_error_if_not_converged": True,
            "snes_error_if_not_converged": False,
            "snes_max_it": max_it,
            "snes_rtol": 1e-10,
            "snes_atol": 1e-6,
            "snes_stol": 1e-10,
            "snes_linesearch_type": line_search_type,
            "snes_type": "newtonls"
        }
        if line_search_type == "bt":
            petsc_options["snes_linesearch_order"] = 3
        return petsc_options

    def express_in_variational_form(self):
        if self.formulation == "pressure-saturation":
            return self._express_in_variational_form_ps()
        return self._express_in_variational_form_kirchhoff()

    def _express_in_variational_form_kirchhoff(self, u=None):
        """Assemble entire problem in Kirchhoff (P, Pi) form."""
        (P, Vp, Ug, Pi, Vpi, Ul, Theta) = (
            Function(self.V_P),
            Function(self.V_Vp),
            Function(self.V_Ug),
            Function(self.V_Pi),
            Function(self.V_Vpi),
            Function(self.V_Ul),
            Function(self.V_Theta)
        ) if u is None else u
        (
            hat_p, hat_vp, hat_ug, hat_pi, hat_vpi, hat_ul, hat_theta
        ) = (
            TestFunction(self.V_P),
            TestFunction(self.V_Vp),
            TestFunction(self.V_Ug),
            TestFunction(self.V_Pi),
            TestFunction(self.V_Vpi),
            TestFunction(self.V_Ul),
            TestFunction(self.V_Theta)
        )

        saturation = self._recover_saturation_ufl(P, Pi)
        saturation_out = self._recover_trace_saturation_ufl(Theta)
        lambda_w = self.get_lambda_w(saturation)
        lambda_w_theta = self.get_lambda_w(saturation_out)
        lambda_g = self.get_lmgbar(saturation)
        water_source = self.get_cgw_gradient_neglected_water_source(P)
        F = [
            ufl.dot(ufl.grad(Ug), self.n_y)*hat_p*self.dx
            - P*(self.P_feed/(P - self.P_gw) - self.one)*hat_p*self.dx_active,

            Ug*hat_vp*self.dx
            - P*lambda_g*self.K_yy*Vp*hat_vp*self.dx,

            Vp*hat_ug*self.dx
            - P*ufl.dot(ufl.grad(hat_ug), self.n_y)*self.dx
            + self.P_atm*hat_ug*self.dGt
            - self.P_w*hat_ug*self.dGb,

            ufl.dot(ufl.grad(Ul), self.n_y)*hat_pi*self.dx
            + water_source*hat_pi*self.dx_active,

            Ul*hat_vpi*self.dx - self.K_yy*lambda_w*Vpi*hat_vpi*self.dx,

            Vpi*hat_ul*self.dx
            - Pi*ufl.dot(ufl.grad(hat_ul), self.n_y)*self.dx
            + Theta*hat_ul*self.dGt
            - self.P_w*hat_ul*self.dGb,

            hat_theta*(Ul - self.K_yy*lambda_w_theta*Vp)*self.dGt
        ]
        return F, (P, Vp, Ug, Pi, Vpi, Ul, Theta)

    def _express_in_variational_form_kirchhoff_frozen(self, u):
        """Frozen-coefficient (Picard) residual sharing the unknowns of ``u``.

        The residual F0 agrees with the full Kirchhoff residual at the freeze
        state, but every nonlinear coefficient is replaced by an externally
        refreshed coefficient Function so that the block Jacobian of F0 is
        exactly the frozen Picard matrix A0 of the manuscript linearization:

        * the constitutive weights P*lambda_G, Lambda^W, and the outlet-trace
          weight are frozen whole (no pressure or saturation sensitivity), and
        * the membrane source P*(P_feed/(P - P_gw) - 1) is split affinely as
          mu*(P_feed + P_gw - P) with mu = P/(P - P_gw) frozen, keeping a
          reaction block that is linear in P with a positive frozen weight.

        The Newton matrix then satisfies A1 = A0 + E where E collects exactly
        the coefficient-derivative (chain-rule) blocks that Picard freezes.
        """
        assert self.formulation == "kirchhoff"
        assert self._uses_dense_inverse_tangent(), (
            "the frozen Picard matrix requires the dense-table inverse "
            "surrogate so the freeze state matches the Newton anchors"
        )
        (P, Vp, Ug, Pi, Vpi, Ul, Theta) = u
        (
            hat_p, hat_vp, hat_ug, hat_pi, hat_vpi, hat_ul, hat_theta
        ) = (
            TestFunction(self.V_P),
            TestFunction(self.V_Vp),
            TestFunction(self.V_Ug),
            TestFunction(self.V_Pi),
            TestFunction(self.V_Vpi),
            TestFunction(self.V_Ul),
            TestFunction(self.V_Theta)
        )

        # Frozen coefficient fields: self._frozen_P copies the pressure at the
        # freeze state, while s0_bulk / s0_trace are the dense-table anchors
        # refreshed by _update_inverse_linearization at the same state.
        mu_frozen = self._frozen_P/(self._frozen_P - self.P_gw)
        gas_weight_frozen = self._frozen_P*self.get_lmgbar(self.s0_bulk)
        water_weight_frozen = self.get_lambda_w(self.s0_bulk)
        trace_weight_frozen = self.get_lambda_w(self.s0_trace)
        if self.cgw_gradient_model == "neglected":
            water_source_frozen = (
                self.P_gw/(self._frozen_P - self.P_gw)
            )*(self.P_feed + self.P_gw - P)
        else:
            water_source_frozen = self.zero

        F0 = [
            ufl.dot(ufl.grad(Ug), self.n_y)*hat_p*self.dx
            - mu_frozen*(self.P_feed + self.P_gw - P)*hat_p*self.dx_active,

            Ug*hat_vp*self.dx
            - gas_weight_frozen*self.K_yy*Vp*hat_vp*self.dx,

            Vp*hat_ug*self.dx
            - P*ufl.dot(ufl.grad(hat_ug), self.n_y)*self.dx
            + self.P_atm*hat_ug*self.dGt
            - self.P_w*hat_ug*self.dGb,

            ufl.dot(ufl.grad(Ul), self.n_y)*hat_pi*self.dx
            + water_source_frozen*hat_pi*self.dx_active,

            Ul*hat_vpi*self.dx
            - self.K_yy*water_weight_frozen*Vpi*hat_vpi*self.dx,

            Vpi*hat_ul*self.dx
            - Pi*ufl.dot(ufl.grad(hat_ul), self.n_y)*self.dx
            + Theta*hat_ul*self.dGt
            - self.P_w*hat_ul*self.dGb,

            hat_theta*(Ul - self.K_yy*trace_weight_frozen*Vp)*self.dGt
        ]
        return F0

    def _refresh_frozen_state(self, u) -> None:
        """Freeze the Picard coefficients at the state ``u``.

        The dense-table anchors (s0_bulk, s0_trace) are refreshed by
        _update_inverse_linearization, which the Jacobian callback always runs
        first; here only the frozen pressure copy needs updating.
        """
        self._frozen_P.x.array[:] = u[0].x.array
        self._frozen_P.x.scatter_forward()

    def assemble_frozen_picard_matrix(self, u=None):
        """Assemble the frozen Picard matrix A0 at the state ``u``.

        Returns the assembled PETSc matrix owned by the internal frozen
        problem; callers must copy it if they need it beyond the next call.
        """
        if self._frozen_problem is None:
            raise RuntimeError(
                "assemble_frozen_picard_matrix requires "
                "banach_certificate_diagnostics=True at construction"
            )
        if u is None:
            u = self.problem.u
        assert u is self.problem.u, (
            "the frozen residual shares the unknowns of self.problem"
        )
        self._update_inverse_linearization(u)
        self._refresh_frozen_state(u)
        A0 = self._frozen_problem.A
        A0.zeroEntries()
        multiphenicsx.fem.petsc.assemble_matrix(
            A0,
            self._frozen_problem.J,
            [],
            diag=1.0,
            restriction=(self.restrictions, self.restrictions),
        )
        A0.assemble()
        return A0

    def assemble_frozen_picard_residual_norm(self, u=None) -> float:
        """Max-norm of F0(u) - F(u); zero (to roundoff) by construction."""
        if self._frozen_problem is None:
            raise RuntimeError(
                "assemble_frozen_picard_residual_norm requires "
                "banach_certificate_diagnostics=True at construction"
            )
        if u is None:
            u = self.problem.u
        assert u is self.problem.u
        self._update_inverse_linearization(u)
        self._refresh_frozen_state(u)
        difference = 0.0
        for frozen_form, full_form in zip(
            self._frozen_residual_forms, self._full_residual_forms
        ):
            frozen_vec = assemble_vector(dolfinx.fem.form(frozen_form))
            full_vec = assemble_vector(dolfinx.fem.form(full_form))
            frozen_vec.axpy(-1.0, full_vec)
            difference = max(difference, float(frozen_vec.norm(PETSc.NormType.INFINITY)))
            frozen_vec.destroy()
            full_vec.destroy()
        return difference

    def _record_banach_certificate(self, problem, J) -> None:
        """Record sigma_min(A0), ||A1 - A0||_2, and the Weyl lower bound.

        Extends the payload just appended by _record_linearized_sigma_min so
        the certificate rides the existing sigma-min trace bookkeeping.
        """
        if not self.linearized_sigma_min_results:
            return
        A0 = self.assemble_frozen_picard_matrix(problem.u)
        perturbation = J.copy()
        perturbation.axpy(
            -1.0,
            A0,
            structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN,
        )
        sigma_min_a0 = compute_sigma_min(
            A0,
            method=self.sigma_min_method,
            dense_max_dofs=self.sigma_min_dense_max_dofs,
            dense_max_bytes=self.sigma_min_dense_max_bytes,
            tol=self.sigma_min_tol,
            max_it=self.sigma_min_max_it,
        )
        perturbation_norm = compute_sigma_max(
            perturbation,
            dense_max_dofs=self.sigma_min_dense_max_dofs,
            dense_max_bytes=self.sigma_min_dense_max_bytes,
            max_it=self.sigma_min_max_it,
        )
        payload = self.linearized_sigma_min_results[-1]
        bound = float(sigma_min_a0.value) - float(perturbation_norm.value)
        payload.update(sigma_min_a0.as_dict(prefix="sigma_min_A0"))
        payload.update(perturbation_norm.as_dict(prefix="perturbation_norm"))
        payload["banach_lower_bound"] = bound
        payload["bound_binds"] = bool(np.isfinite(bound) and bound > 0.0)
        payload["banach_includes_regularization"] = bool(
            self._any_jacobian_regularization_active()
        )
        # Relative (multiplicative) coupling of the coefficient-derivative
        # blocks: q = ||A0^{-1} E||_2 and the spectral radius of A0^{-1} E.
        # These quantify how strongly the state sensitivity dominates the
        # frozen Picard operator; dense-gated like the sigma-min diagnostics.
        nrows = int(J.getSize()[0])
        coupling_norm = float("nan")
        coupling_radius = float("nan")
        if nrows <= self.sigma_min_dense_max_dofs:
            from flowcell_1d.linear_algebra import _as_dense

            try:
                a0_dense = _as_dense(A0)
                e_dense = _as_dense(perturbation)
                coupled = np.linalg.solve(a0_dense, e_dense)
                coupling_norm = float(
                    np.linalg.svd(coupled, compute_uv=False)[0]
                )
                coupling_radius = float(
                    np.max(np.abs(np.linalg.eigvals(coupled)))
                )
            except np.linalg.LinAlgError:
                pass
        payload["picard_coupling_norm"] = coupling_norm
        payload["picard_coupling_spectral_radius"] = coupling_radius
        perturbation.destroy()

    def _express_in_variational_form_ps(self):
        """Assemble entire problem in pressure-saturation (P, s) form.

        Mirrors the dbc1bb4 expanded mixed structure:
        unknowns (P, Vg, Ug, s, Vs, Ul, R) where Vs = d_y(s) and the
        water Darcy flux is Ul = nu*K_yy*(lm_l*Vg + Dbar*Vs) with
        Dbar(s) = -lm_l(s)*p_c'(s) (polynomial-extended above sc=0.995).
        With cgw_gradient_model='neglected', the water mass balance includes
        the active vapor source term implied by grad(c_G^w) ~= 0.
        """
        (P, Vg, Ug, s, Vs, Ul, R) = (
            Function(self.V_P),
            Function(self.V_Vp),
            Function(self.V_Ug),
            Function(self.V_Pi),
            Function(self.V_Vpi),
            Function(self.V_Ul),
            Function(self.V_Theta),
        )
        (vg, tg, lmd_g, vl, tl, lmd_l, M) = (
            TestFunction(self.V_P),
            TestFunction(self.V_Vp),
            TestFunction(self.V_Ug),
            TestFunction(self.V_Pi),
            TestFunction(self.V_Vpi),
            TestFunction(self.V_Ul),
            TestFunction(self.V_Theta),
        )

        lm_l__bar, Dbar = self.get_lmlbar_and_D(s)
        lm_l__bar_T, _ = self.get_lmlbar_and_D(R)
        lambda_g = self.get_lmgbar(s)
        water_source = self.get_cgw_gradient_neglected_water_source(P)

        F = [
            ufl.dot(ufl.grad(Ug), self.n_y)*vg*self.dx
            - P*(self.P_feed/(P - self.P_gw) - self.one)*vg*self.dx_active,

            Ug*tg*self.dx
            - P*lambda_g*self.K_yy*Vg*tg*self.dx,

            Vg*lmd_g*self.dx
            - P*ufl.dot(ufl.grad(lmd_g), self.n_y)*self.dx
            + self.P_atm*lmd_g*self.dGt
            - self.P_w*lmd_g*self.dGb,

            ufl.dot(ufl.grad(Ul), self.n_y)*vl*self.dx
            + water_source*vl*self.dx_active,

            Ul*tl*self.dx - self.v*self.K_yy*(lm_l__bar*Vg + Dbar*Vs)*tl*self.dx,

            Vs*lmd_l*self.dx
            - s*ufl.dot(ufl.grad(lmd_l), self.n_y)*self.dx
            + R*lmd_l*self.dGt
            - self.one*lmd_l*self.dGb,

            M*(Ul - self.v*self.K_yy*lm_l__bar_T*Vg)*self.dGt,
        ]
        return F, (P, Vg, Ug, s, Vs, Ul, R)

    def assemble(self):
        nonlinear_max_it = 100 if self._adaptive_regularization_active() else 1
        self.problem = self._build_problem(
            self._solver_options("bt", max_it=nonlinear_max_it),
            petsc_options_prefix="flow_cell_bt_"
        )
        self.problem_newton = self._build_problem(
            self._solver_options("basic", max_it=1),
            petsc_options_prefix="flow_cell_basic_"
        )
        self._frozen_problem = None
        self._frozen_P = None
        self._full_residual_forms = None
        if self.banach_certificate_diagnostics:
            if self.formulation != "kirchhoff" or not self._uses_dense_inverse_tangent():
                raise ValueError(
                    "banach_certificate_diagnostics requires the Kirchhoff "
                    "formulation with the dense-table inverse surrogate"
                )
            self._frozen_P = Function(self.V_P)
            self._refresh_frozen_state(self.problem.u)
            F0 = self._express_in_variational_form_kirchhoff_frozen(self.problem.u)
            self._full_residual_forms, _ = self._express_in_variational_form_kirchhoff(
                u=self.problem.u
            )
            self._frozen_residual_forms = F0
            self._frozen_problem = multiphenicsx.fem.petsc.NonlinearProblem(
                F0, self.problem.u,
                restriction=self.restrictions,
                petsc_options=self._solver_options("basic", max_it=1),
                kind='mpi',
                petsc_options_prefix="flow_cell_frozen_",
            )
        self._jacobian_regularization_form = self._compile_jacobian_regularization()
        self._configure_line_search_guard(self.problem)
        self._configure_line_search_guard(self.problem_newton)
        if (
            self.boundary_stabilization_delta > 0.0
            or self.velocity_h1_regularization_epsilon > 0.0
            or self.jacobian_mass_shift > 0.0
            or self.sigma_min_diagnostics
            or self._uses_dense_inverse_tangent()
        ):
            self._configure_problem_jacobian(self.problem)
            self._configure_problem_jacobian(self.problem_newton)
        if self._uses_dense_inverse_tangent():
            self._configure_problem_residual(self.problem)
            self._configure_problem_residual(self.problem_newton)

    def _interpolation_cells(self, function_space):
        mesh = function_space.mesh
        tdim = mesh.topology.dim
        cell_map = mesh.topology.index_map(tdim)
        return np.arange(
            cell_map.size_local + cell_map.num_ghosts,
            dtype=np.int32,
        )

    def _interpolate_initial_guess(self, source_u, target_u):
        if len(source_u) != len(target_u):
            raise ValueError(
                f"Expected {len(target_u)} initial guess fields, got {len(source_u)}"
            )

        for source_field, target_field in zip(source_u, target_u):
            cells = self._interpolation_cells(target_field.function_space)
            interpolation_data = create_interpolation_data(
                target_field.function_space,
                source_field.function_space,
                cells,
            )
            target_field.interpolate_nonmatching(
                source_field,
                cells,
                interpolation_data=interpolation_data,
            )
            target_field.x.scatter_forward()

    def _initialize_solution_guess(self, u, initial_guess=None):
        if initial_guess is not None:
            self._interpolate_initial_guess(initial_guess, u)
            return

        P, Vp, Ug, Pi, Vpi, Ul, Theta = u
        P.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
        if self.formulation == "pressure-saturation":
            # Match the dbc1bb4 seed: s = 0.99 - 0.3*y, plus matching flux/trace.
            Pi.interpolate(lambda x: 0.99 - 0.3*x[1])
            Theta.x.array[:] = 0.69
            water_mobility = self._get_lambda_w_numeric
        else:
            assert self.kirchhoff is not None
            Pi.interpolate(
                lambda x: (
                    self.P_w
                    - x[1]*(self.P_w - self.P_atm)
                    + self.kirchhoff.phi_numeric(0.999 - 0.3*x[1])
                )
            )
            Theta.x.array[:] = self.P_atm.value + self.kirchhoff.phi_numeric(0.699)
            water_mobility = self.kirchhoff.water_mobility_numeric
        # Preserve the historical seed used in the published 1D workflow.
        # The more aggressive flux-based initialization converges to the same
        # state here, but it substantially increases the number of outer
        # iterations on the legacy solve path.
        gradient_seed = 0.1 * self.P_feed.value
        Vp.interpolate(lambda x: np.full_like(x[1], gradient_seed))
        Ug.x.array[:] = 0.0
        Vpi.interpolate(lambda x: np.full_like(x[1], gradient_seed))
        Ul.interpolate(
            lambda x: self.K_yy.value
            * water_mobility(0.999 - 0.3*x[1])
            * gradient_seed
        )
        for field in u:
            field.x.scatter_forward()

    def _copy_solution_state(self, source_u, target_u):
        for source_field, target_field in zip(source_u, target_u):
            target_field.x.array[:] = source_field.x.array[:]
            target_field.x.scatter_forward()

    def _snapshot_solution_state(self, u):
        return [field.x.array.copy() for field in u]

    def _restore_solution_state(self, target_u, state):
        for values, field in zip(state, target_u):
            field.x.array[:] = values
            field.x.scatter_forward()

    def _latest_snes_fnorm(self, problem):
        fnorms, _ = problem._snes.getConvergenceHistory()
        if len(fnorms) == 0:
            return np.inf
        return float(fnorms[-1])

    def _current_problem_residual_norm(self, problem):
        multiphenicsx.fem.petsc.assign(problem.u, problem.x, restriction=self.restrictions)
        self._update_inverse_linearization(problem.u)
        multiphenicsx.fem.petsc.assemble_residual(
            problem.u,
            problem.F,
            problem.J,
            [],
            self.restrictions,
            self.restrictions,
            problem.solver,
            problem.x,
            problem.b,
        )
        return float(problem.b.norm())

    @staticmethod
    def _fraction_to_boundary_bound(current, step, *, lower=None, upper=None, safety):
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

    def _fraction_to_boundary_scale(self, x, step):
        alpha = 1.0
        safety = self.fraction_to_boundary_safety
        pressure_lower = self.P_gw.value + self.pressure_floor
        if self.formulation == "pressure-saturation":
            sat_lower = self.saturation_floor
            sat_upper = 1.0 - self.saturation_floor
        else:
            sat_lower = self.kirchhoff.phi_floor
            sat_upper = self.kirchhoff.phi_upper

        alpha = min(
            alpha,
            self._fraction_to_boundary_bound(
                x[self.vector_slices["P"]],
                step[self.vector_slices["P"]],
                lower=pressure_lower,
                safety=safety,
            ),
        )
        if self.formulation == "pressure-saturation":
            transformed_gap = x[self.vector_slices["Pi"]]
            transformed_step = step[self.vector_slices["Pi"]]
        else:
            transformed_gap = x[self.vector_slices["Pi"]] - x[self.vector_slices["P"]]
            transformed_step = step[self.vector_slices["Pi"]] - step[self.vector_slices["P"]]
        alpha = min(
            alpha,
            self._fraction_to_boundary_bound(
                transformed_gap,
                transformed_step,
                lower=sat_lower,
                upper=sat_upper if self.enforce_saturation_upper_bound else None,
                safety=safety,
            ),
        )
        if self.enforce_trace_bounds:
            if self.formulation == "pressure-saturation":
                trace_gap = x[self.vector_slices["Theta"]]
            else:
                trace_gap = x[self.vector_slices["Theta"]] - self.P_atm.value
            alpha = min(
                alpha,
                self._fraction_to_boundary_bound(
                    trace_gap,
                    step[self.vector_slices["Theta"]],
                    lower=sat_lower,
                    upper=sat_upper if self.enforce_saturation_upper_bound else None,
                    safety=safety,
                ),
            )
        if self.enforce_cone_constraints:
            alpha = min(
                alpha,
                self._fraction_to_boundary_bound(
                    x[self.vector_slices["Vp"]],
                    step[self.vector_slices["Vp"]],
                    lower=0.0,
                    safety=safety,
                ),
            )
            alpha = min(
                alpha,
                self._fraction_to_boundary_bound(
                    x[self.vector_slices["Vpi"]],
                    step[self.vector_slices["Vpi"]],
                    lower=0.0,
                    safety=safety,
                ),
            )
        return max(0.0, min(1.0, alpha))

    def _line_search_precheck(self, x, y):
        self._last_fraction_to_boundary_scale = 1.0
        if not self.enable_fraction_to_boundary:
            return

        x_arr = x.getArray(readonly=True)
        y_arr = y.getArray(readonly=False)
        alpha = self._fraction_to_boundary_scale(x_arr, y_arr)
        if alpha < 1.0:
            y_arr[:] *= alpha
        self._last_fraction_to_boundary_scale = alpha

    def _state_margins_from_fields(self, u):
        saturation = self._recover_saturation_numeric(u[0].x.array, u[3].x.array)
        trace_values = self._active_trace_values(u[6])
        trace_saturation = self._recover_trace_saturation_numeric(trace_values)
        margins = {
            "pressure_gap_min": float(np.min(u[0].x.array) - self.P_gw.value),
            "saturation_min": float(np.min(saturation)),
            "saturation_max": float(np.max(saturation)),
        }
        if self.formulation == "pressure-saturation":
            # In (P, s) form the "transform gap" is just s - s_floor.
            margins["transform_gap_min"] = float(np.min(u[3].x.array) - self.saturation_floor)
            margins["trace_transform_gap_min"] = float(np.min(trace_values) - self.saturation_floor)
        else:
            margins["transform_gap_min"] = float(
                np.min(u[3].x.array - u[0].x.array - self.kirchhoff.phi_floor)
            )
            margins["trace_transform_gap_min"] = float(
                np.min(trace_values - self.P_atm.value - self.kirchhoff.phi_floor)
            )
        margins["trace_min"] = float(np.min(trace_saturation))
        margins["trace_max"] = float(np.max(trace_saturation))
        if self.enforce_saturation_upper_bound:
            margins["saturation_upper_margin"] = float(np.min((1.0 - self.saturation_floor) - saturation))
            if self.formulation == "pressure-saturation":
                margins["transform_upper_margin"] = float(
                    np.min((1.0 - self.saturation_floor) - u[3].x.array)
                )
            else:
                margins["transform_upper_margin"] = float(
                    np.min(self.kirchhoff.phi_upper - (u[3].x.array - u[0].x.array))
                )
            if self.enforce_trace_bounds:
                margins["trace_upper_margin"] = float(np.min((1.0 - self.saturation_floor) - trace_saturation))
                if self.formulation == "pressure-saturation":
                    margins["trace_transform_upper_margin"] = float(
                        np.min((1.0 - self.saturation_floor) - trace_values)
                    )
                else:
                    margins["trace_transform_upper_margin"] = float(
                        np.min(self.kirchhoff.phi_upper - (trace_values - self.P_atm.value))
                    )
        if self.enforce_cone_constraints:
            margins["vp_min"] = float(np.min(u[1].x.array))
            margins["vpi_min"] = float(np.min(u[4].x.array))
        return margins

    def recover_saturation_field(self, solution=None) -> Function:
        if solution is None:
            if not hasattr(self, "problem"):
                raise RuntimeError("Call assemble() and solve_iteratively() before requesting recovered saturation")
            solution = self.problem.u
        saturation = Function(self.V_Pi)
        saturation.x.array[:] = self._recover_saturation_numeric(
            solution[0].x.array,
            solution[3].x.array,
        )
        saturation.x.scatter_forward()
        return saturation

    def admissibility_diagnostics(self, solution=None) -> dict[str, float]:
        """Measured admissibility margins and balance defects at a state.

        Returns the saturation range, outlet-trace saturation range, the
        pressure gap min(P) - P_gw, and the frozen-coefficient floors
        min K*P*lambda_G(s) (gas weight of the Picard block) and
        min K*Lambda^W(s) (water weight).  Nodal floors are evaluated at the
        degrees of freedom of P and Pi; the ``*_dense`` variants re-sample the
        recovered saturation on the high-degree inverse anchor space and are
        the defensible essential-infimum estimates.

        For the Kirchhoff formulation the dictionary also reports the two
        discrete balance defects of the humid-gas system: the identity the
        assembled system satisfies by construction (``humid_balance_defect``)
        and the residual of the exact dry-nitrogen balance
        (``dry_nitrogen_balance_defect``), whose relative size quantifies the
        neglected c_gw-gradient term in the gas equation.
        """
        if solution is None:
            if not hasattr(self, "problem"):
                raise RuntimeError(
                    "Call assemble() and solve_iteratively() before requesting "
                    "admissibility diagnostics"
                )
            solution = self.problem.u
        P, _, Ug, Pi, _, Ul, Theta = solution
        P_values = np.asarray(P.x.array, dtype=float)
        saturation = self._recover_saturation_numeric(P.x.array, Pi.x.array)
        trace_saturation = self._recover_trace_saturation_numeric(
            self._active_trace_values(Theta)
        )
        K = float(self.K_yy.value)
        gas_weight = K*P_values*self._get_lmgbar_numeric(saturation)
        water_weight = K*self._get_lambda_w_numeric(saturation)
        diagnostics = {
            "saturation_min": float(np.min(saturation)),
            "saturation_max": float(np.max(saturation)),
            "trace_saturation_min": float(np.min(trace_saturation)),
            "trace_saturation_max": float(np.max(trace_saturation)),
            "pressure_gap_min": float(np.min(P_values) - self.P_gw.value),
            "gas_weight_min": float(np.min(gas_weight)),
            "water_weight_min": float(np.min(water_weight)),
        }
        if self.V_inverse_bulk is not None and self.formulation == "kirchhoff":
            P_dense = Function(self.V_inverse_bulk)
            z_dense = Function(self.V_inverse_bulk)
            self._interpolate_inverse_anchor(P_dense, P)
            self._interpolate_inverse_anchor(z_dense, Pi - P)
            P_dense_values = np.asarray(P_dense.x.array, dtype=float)
            saturation_dense = self.kirchhoff.psi_numeric(z_dense.x.array)
            gas_weight_dense = (
                K*P_dense_values*self._get_lmgbar_numeric(saturation_dense)
            )
            water_weight_dense = K*self._get_lambda_w_numeric(saturation_dense)
            diagnostics.update({
                "saturation_min_dense": float(np.min(saturation_dense)),
                "saturation_max_dense": float(np.max(saturation_dense)),
                "gas_weight_min_dense": float(np.min(gas_weight_dense)),
                "water_weight_min_dense": float(np.min(water_weight_dense)),
            })
        if self.formulation == "kirchhoff":
            humid_source = assemble_scalar(form(
                P*(self.P_feed/(P - self.P_gw) - self.one)*self.dx_active
            ))
            dry_source = assemble_scalar(form(
                (self.P_feed + self.P_gw - P)*self.dx_active
            ))
            gas_out = assemble_scalar(form(Ug*self.dGt))
            gas_in = assemble_scalar(form(Ug*self.dGb))
            dry_out = assemble_scalar(form(
                ((P - self.P_gw)/P)*Ug*self.dGt
            ))
            dry_in = assemble_scalar(form(
                ((P - self.P_gw)/P)*Ug*self.dGb
            ))
            diagnostics.update({
                "humid_balance_defect": float(gas_out - gas_in - humid_source),
                "dry_nitrogen_balance_defect": float(dry_out - dry_in - dry_source),
                "dry_nitrogen_balance_defect_relative": float(
                    (dry_out - dry_in - dry_source)/dry_source
                ),
            })
        return diagnostics

    def _state_is_admissible(self, u):
        margins = self._state_margins_from_fields(u)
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
            if margins["vp_min"] < 0.0 or margins["vpi_min"] < 0.0:
                return False
        return True

    def _select_iteration_controls(
        self,
        *,
        eta: float | None = None,
        epsilon: float | None = None,
        theta_previous: float | None = None,
    ) -> tuple[IterationControls, IterationControls]:
        eta_value = float(self.boundary_stabilization_delta if eta is None else eta)
        epsilon_value = float(
            self.velocity_h1_regularization_epsilon if epsilon is None else epsilon
        )
        requested_theta = 1.0
        if callable(self.parameter_update):
            payload = self.parameter_update(
                self,
                {
                    "theta_previous": theta_previous,
                    "eta": eta_value,
                    "epsilon": epsilon_value,
                },
            )
            requested_theta = float(payload.get("theta", 1.0))
            mu = float(payload.get("mu", max(self.mu_min, epsilon_value)))
            nu = float(payload.get("nu", max(self.nu_min, eta_value)))
        else:
            if self.parameter_update not in {"auto", "fixed", "legacy"}:
                raise ValueError(
                    "parameter_update must be 'auto', 'fixed', 'legacy', or a callable"
                )
            if self.theta_fixed is not None:
                requested_theta = self.theta_fixed
            mu = self.mu_fixed if self.mu_fixed is not None else max(self.mu_min, epsilon_value)
            nu = self.nu_fixed if self.nu_fixed is not None else max(self.nu_min, eta_value)

        # The DOLFINx backend still uses the full nonlinear Jacobian.
        actual = IterationControls(theta=1.0, mu=float(mu), nu=float(nu))
        requested = IterationControls(
            theta=float(requested_theta),
            mu=float(mu),
            nu=float(nu),
        )
        self.latest_parameters = actual
        self.latest_requested_parameters = requested
        return actual, requested

    def current_iteration_controls(self) -> IterationControls:
        if self.latest_parameters is not None:
            return self.latest_parameters
        controls, _ = self._select_iteration_controls()
        return controls

    def _set_boundary_stabilization(self, delta_h: float):
        self.boundary_stabilization_delta = float(delta_h)
        self.outlet_regularization_shift.value = default_scalar_type(delta_h)

    def _set_outlet_regularization_shift(self, eta: float):
        # eta is the total outlet trace shift added to the Newton Jacobian.
        self.outlet_regularization_shift.value = default_scalar_type(eta)

    def _set_velocity_h1_regularization_shift(self, epsilon: float):
        self.velocity_h1_regularization_shift.value = default_scalar_type(epsilon)

    def _continuation_deltas(self, target_delta: float) -> list[float]:
        if target_delta <= 0.0:
            return []

        if target_delta < 1.0e-12:
            return [target_delta]

        staged = np.geomspace(target_delta * 1.0e-3, target_delta, num=7)
        staged = np.unique(np.append(staged, target_delta))
        return [float(delta) for delta in staged if delta > 0.0]

    def _store_snes_history(self, problem, include_well_posedness=False):
        fnorms, lit_counts = problem._snes.getConvergenceHistory()
        controls = self.current_iteration_controls()
        requested = self.latest_requested_parameters or controls
        self.iteration_history = [
            {
                "iteration": i,
                "boundary_stabilization_delta": self.boundary_stabilization_delta,
                "velocity_h1_regularization_epsilon": self.velocity_h1_regularization_epsilon,
                "jacobian_mass_shift": self.jacobian_mass_shift,
                "theta": controls.theta,
                "theta_requested": requested.theta,
                "mu": controls.mu,
                "nu": controls.nu,
                "linearization": "full_newton",
                "fnorm": fnorm,
                "linear_its": int(lits),
            }
            for i, (fnorm, lits) in enumerate(zip(fnorms, lit_counts))
        ]
        if not include_well_posedness:
            return

        if self.iteration_history:
            self.iteration_history[-1].update(self._state_margins_from_fields(problem.u))

    def _solve_with_outer_iteration(self):
        count = 0
        while (self.problem._snes.getConvergedReason() is None or \
                self.problem._snes.getConvergedReason() <= 0) and (count < 100):
            for i in range(len(self.problem.u)):
                self.problem_newton.u[i].x.array[:] = self.problem.u[i].x.array[:]

            self._begin_sigma_min_capture("newton_iterate")
            try:
                self.problem.solve()
                sigma_results = self._end_sigma_min_capture()
            finally:
                if self._sigma_min_capture_active:
                    sigma_results = self._end_sigma_min_capture()
            self.problem_newton.solve()
            controls, requested = self._select_iteration_controls()
            sigma_payload = sigma_results[-1] if sigma_results else {}
            self.iteration_history.append({
                "iteration": count,
                "boundary_stabilization_delta": self.boundary_stabilization_delta,
                "theta": controls.theta,
                "theta_requested": requested.theta,
                "mu": controls.mu,
                "nu": controls.nu,
                "linearization": "full_newton",
                **sigma_payload,
                **self._state_margins_from_fields(self.problem_newton.u),
            })
            count += 1

        assert self.problem._snes.getConvergedReason() > 0, \
            "didnt converge: f monitor is\n {}".format(
                self.problem._snes.getConvergenceHistory()
            )
        return self.problem.u

    def _solve_stabilization_continuation(
        self,
        target_delta: float,
        continuation_deltas: list[float],
        *,
        max_it: int = 25,
    ) -> bool:
        self.iteration_history = []
        self.problem._snes.setTolerances(max_it=max_it)
        for delta_h in continuation_deltas:
            self._set_outlet_regularization_shift(delta_h)
            print(f"stabilization continuation delta_h: {delta_h:.5e}")
            self.problem.solve()
            stage_tolerance = 1.0e-5 if delta_h < target_delta else 5.0e-5
            if (
                self.problem._snes.getConvergedReason() <= 0
                and self._latest_snes_fnorm(self.problem) >= stage_tolerance
            ):
                self._set_outlet_regularization_shift(target_delta)
                return False
            self._copy_solution_state(self.problem.u, self.problem_newton.u)

        self._set_outlet_regularization_shift(target_delta)
        self._store_snes_history(self.problem, include_well_posedness=True)
        return True

    def _solve_with_adaptive_outlet_regularized_newton(self, initial_guess=None):
        target_delta = float(self.boundary_stabilization_delta)
        target_epsilon = float(self.velocity_h1_regularization_epsilon)
        eta_floor = max(target_delta, np.finfo(float).eps) if target_delta > 0.0 else 0.0
        epsilon_floor = (
            max(target_epsilon, np.finfo(float).eps)
            if target_epsilon > 0.0
            else 0.0
        )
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

        self._initialize_solution_guess(self.problem.u, initial_guess=initial_guess)
        self._initialize_solution_guess(
            self.problem_newton.u,
            initial_guess=initial_guess,
        )

        residual_norm = self._current_problem_residual_norm(self.problem)
        if residual_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL:
            self._set_outlet_regularization_shift(target_delta)
            self._set_velocity_h1_regularization_shift(target_epsilon)
            self.problem._snes.setTolerances(max_it=5)
            self.problem.solve()
            self._copy_solution_state(self.problem.u, self.problem_newton.u)
            self._store_snes_history(self.problem, include_well_posedness=True)
            return self.problem.u

        best_state = self._snapshot_solution_state(self.problem.u)
        best_norm = residual_norm

        for stage in range(ADAPTIVE_OUTLET_REGULARIZATION_MAX_STAGES):
            self._restore_solution_state(self.problem.u, best_state)
            self._set_outlet_regularization_shift(eta)
            self._set_velocity_h1_regularization_shift(epsilon)
            controls, requested = self._select_iteration_controls(
                eta=eta,
                epsilon=epsilon,
            )
            self.problem._snes.setTolerances(
                max_it=ADAPTIVE_OUTLET_REGULARIZATION_STAGE_MAX_IT
            )
            self.problem.solve()

            trial_norm = self._current_problem_residual_norm(self.problem)
            admissible = self._state_is_admissible(self.problem.u)
            snes_reason = int(self.problem._snes.getConvergedReason())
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
                    "rejection": 0,
                    "eta_shift": eta,
                    "epsilon_shift": epsilon,
                    "jacobian_mass_shift": self.jacobian_mass_shift,
                    "theta": controls.theta,
                    "theta_requested": requested.theta,
                    "mu": controls.mu,
                    "nu": controls.nu,
                    "linearization": "full_newton",
                    "fnorm_before": best_norm,
                    "fnorm_after": trial_norm,
                    "fraction_to_boundary_scale": self._last_fraction_to_boundary_scale,
                    "accepted": accepted,
                    "admissible": admissible,
                    "snes_reason": snes_reason,
                    **self._state_margins_from_fields(self.problem.u),
                }
            )

            if accepted:
                best_state = self._snapshot_solution_state(self.problem.u)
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

            self._restore_solution_state(self.problem.u, best_state)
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

        self._restore_solution_state(self.problem.u, best_state)
        cleanup_success = False
        cleanup_pairs = []
        if target_epsilon > 0.0:
            cleanup_pairs.append((target_delta, 0.0))
        cleanup_pairs.append((0.0, 0.0))
        for eta_cleanup, epsilon_cleanup in cleanup_pairs:
            self._restore_solution_state(self.problem.u, best_state)
            self._set_outlet_regularization_shift(eta_cleanup)
            self._set_velocity_h1_regularization_shift(epsilon_cleanup)
            self.problem._snes.setTolerances(
                max_it=ADAPTIVE_OUTLET_REGULARIZATION_CLEANUP_MAX_IT
            )
            self.problem.solve()
            trial_norm = self._current_problem_residual_norm(self.problem)
            if (
                self._state_is_admissible(self.problem.u)
                and np.isfinite(trial_norm)
                and trial_norm < best_norm
            ):
                best_state = self._snapshot_solution_state(self.problem.u)
                best_norm = trial_norm
            if (
                self.problem._snes.getConvergedReason() > 0
                and trial_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL
                and self._state_is_admissible(self.problem.u)
            ):
                cleanup_success = True
                break

        self._restore_solution_state(self.problem.u, best_state)
        self._set_outlet_regularization_shift(0.0)
        self._set_velocity_h1_regularization_shift(0.0)
        assert cleanup_success or best_norm < ADAPTIVE_OUTLET_REGULARIZATION_FINAL_ATOL, \
            "didnt converge: best residual is {:.6e}".format(best_norm)
        self._copy_solution_state(self.problem.u, self.problem_newton.u)
        self._store_snes_history(self.problem, include_well_posedness=True)
        return self.problem.u

    def assemble_alpha_Vg(self, old_values):
        s_k = old_values[3]
        P_k = old_values[0]
        alpha_5k_inv = self.one / (self.K_yy * P_k * self.get_lmgbar(s_k))

        self.indicator_0toy = Function(functionspace(self.mesh, ("DG", 0)))
        eta = TestFunction(self.indicator_0toy.function_space)

        self.bottom_integral_a5ki = form(alpha_5k_inv*self.indicator_0toy*self.dx)
        self.top_integral_a5ki = form(alpha_5k_inv*(self.one - self.indicator_0toy)*self.dx)
        self.alpha_Vg_cell_form = form(alpha_5k_inv * eta * self.dx)

        tdim = self.mesh.topology.dim
        self.mesh.topology.create_connectivity(tdim, 0)
        cell_to_vertices = self.mesh.topology.connectivity(tdim, 0)
        num_cells = self.mesh.topology.index_map(tdim).size_local
        self.alpha_Vg_cell_dofs = np.zeros(num_cells, dtype=np.int32)
        self.alpha_Vg_cell_ymins = np.zeros(num_cells, dtype=float)
        self.alpha_Vg_cell_ymaxs = np.zeros(num_cells, dtype=float)

        for cell in range(num_cells):
            vertices = cell_to_vertices.links(cell)
            y_coords = self.mesh.geometry.x[vertices, 1]
            self.alpha_Vg_cell_dofs[cell] = self.indicator_0toy.function_space.dofmap.cell_dofs(cell)[0]
            self.alpha_Vg_cell_ymins[cell] = np.min(y_coords)
            self.alpha_Vg_cell_ymaxs[cell] = np.max(y_coords)

    def eval_alpha_Vg(self):
        cell_vector = assemble_vector(self.alpha_Vg_cell_form)
        cell_vector.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

        cell_integrals = np.asarray(
            cell_vector.array[self.alpha_Vg_cell_dofs],
            dtype=float,
        )
        cell_order = np.argsort(self.alpha_Vg_cell_ymins, kind="mergesort")
        cell_ymins = self.alpha_Vg_cell_ymins[cell_order]
        cell_ymaxs = self.alpha_Vg_cell_ymaxs[cell_order]
        cell_integrals = cell_integrals[cell_order]
        total_integral = float(np.sum(cell_integrals))
        indicator = np.zeros_like(cell_integrals)

        coords = self.V_Ug.tabulate_dof_coordinates()[:, 1]
        integral = 0.0
        for j, y_j in enumerate(coords):
            if j == 0:
                continue

            bottom_end = np.searchsorted(cell_ymaxs, y_j, side="right")
            top_start = np.searchsorted(cell_ymins, y_j, side="left")
            indicator[:bottom_end] = 1.0
            indicator[top_start:] = 0.0
            bottom_value = float(np.dot(indicator, cell_integrals))
            top_value = total_integral - bottom_value
            dy = y_j - coords[j - 1]
            integral += min(bottom_value, top_value) * dy

        return float(integral)

    def eval_alpha_Vs(self, s_k):
        lm_l__bar, Dbar = self.get_lmlbar_and_D(s_k)

        # form alpha_k^9
        alpha_9k = self.v*self.K_yy*Dbar
        
        one_minus_x = Function(functionspace(self.mesh, ("CG", self.k + 3)))
        one_minus_x.interpolate(lambda x: 1. - x[1])

        alpha_Vs_inv = assemble_scalar(
            form(
                one_minus_x/alpha_9k * self.dx
            )
        )
        return 1./alpha_Vs_inv

    def eval_coeffs(self, s_k, P_k, Vg_k, alpha_Vgk, alpha_Vsk, C_p=1./np.pi):
        lm_l__bar, _ = self.get_lmlbar_and_D(s_k)

        lambda_g_prime = self._get_lmgbar_prime_numeric(s_k.x.array)
        P_klmgprime = P_k.x.array*lambda_g_prime

        # alpha4k = self.K_yy*P_k*Vg_k*lambda_g_prime
        # alpha6k = -self.P_gw/(P_k - self.P_gw)/(P_k - self.P_gw)
        P_gw = self.P_gw.value
        P_atm = self.P_atm.value
        alpha6k_Linfty = P_gw*self.P_feed.value/(P_atm - P_gw)/(P_atm - P_gw)
        Vg_dg = Function(self.V_P)
        Vg_dg.interpolate(Vg_k)
        alpha4k_Linfty = self.K_yy.value * np.max(
            np.abs(
                Vg_dg.x.array*P_klmgprime
            )
        )

        coeffs = [
            0.5*(alpha_Vgk - alpha4k_Linfty/2./C_p - alpha6k_Linfty/2.),
            0.5*(alpha_Vsk - alpha4k_Linfty/2./C_p - alpha6k_Linfty/2.),
        ]
        return coeffs

    def assess_wp_t2k(self, s, P, Vs, Vg, s_k=None, P_k=None, Vg_k=None):
        # Check if the problem is well-posed (e.g., unique solution exists)
        # This could involve checking the coercivity of the bilinear form, etc.
        # Note: if *_k are not provided, we set current values to them *
        if s_k is None:
            s_k = s
        if P_k is None:
            P_k = P
        if Vg_k is None:
            Vg_k = Vg
        lm_l__bar, _ = self.get_lmlbar_and_D(s_k)

        lambda_g = self.get_lmgbar(s_k)
        lambda_g_prime = ufl.diff(lambda_g, s_k)

        alpha7k = self.v*self.K_yy*lm_l__bar
        alpha4k = self.K_yy*P_k*Vg_k*lambda_g_prime
        alpha3k = self.K_yy*lambda_g*Vg_k

        result = assemble_scalar(form(
            (alpha3k*P*Vg + alpha4k*s*Vg + alpha7k*Vs*Vg)*self.dx
        ))
        return result

    def assess_wp_t1k(self, s, P, Vs, Vg_k, s_k=None, P_k=None, Vs_k=None):
        # Check if the problem is well-posed (e.g., unique solution exists)
        # This could involve checking the coercivity of the bilinear form, etc.
        # Note: if *_k are not provided, we set current values to them *

        if s_k is None:
            s_k = s
        if P_k is None:
            P_k = P
        if Vs_k is None:
            Vs_k = Vs

        lm_l__bar, Dbar = self.get_lmlbar_and_D(s_k)
        alpha_8k = self.v*self.K_yy*(
            ufl.diff(lm_l__bar, s_k)*Vg_k + ufl.diff(Dbar, s_k)*Vs_k
        )
        alpha_6k = -self.P_gw*self.P_feed/(P_k - self.P_gw)/(P_k - self.P_gw)

        result = assemble_scalar(form(
            alpha_6k*P*s*self.dx_active
            + alpha_8k*Vs*s*self.dx
        ))

        return result

    def compute_dimensionless_outlet_velocities(self, Ug, Ul):
        self.NN_out = assemble_scalar(form(Ug*self.dGt))
        self.NW_out = assemble_scalar(form(Ul*self.dGt))
        # Ug is the total humid-gas molar flux, so the measured outlet gas
        # flow is its outlet trace directly.  The collected liquid excludes
        # the water vapor carried out by the gas at the outlet composition
        # c_gw = P_gw/P_atm.
        self.Ug_out = assemble_scalar(form(Ug*self.dGt))
        if self.cgw_gradient_model == "neglected":
            self.Ul_out = assemble_scalar(form(Ul*self.dGt))
        else:
            self.Ul_out = assemble_scalar(form(
                (Ul - self.P_gw/self.P_atm*Ug)*self.dGt
            ))

    def compute_s_out(self, Theta):
        theta_out = assemble_scalar(form(Theta*self.dGt))
        if self.formulation == "pressure-saturation":
            self.s_out = float(theta_out)
        else:
            self.s_out = float(self.kirchhoff.psi_numeric(theta_out - self.P_atm.value))

    def outlet_observables(self, solution=None) -> OutletObservables:
        if solution is None:
            if not hasattr(self, "problem"):
                raise RuntimeError("Call assemble() and solve_iteratively() before requesting outlet observables")
            solution = self.problem.u
        P, Vp, Ug, Pi, Vpi, Ul, Theta = solution
        del Vp, Pi, Vpi
        self.compute_dimensionless_outlet_velocities(Ug, Ul)
        self.compute_s_out(Theta)
        self.get_mass_balance_error_mixed(Ul, Ug, P)
        observables = OutletObservables(
            ug_out=float(self.Ug_out),
            ul_out=float(self.Ul_out),
            s_out=float(self.s_out),
            nn_out=float(self.NN_out),
            nw_out=float(self.NW_out),
            eg_mixed=float(self.Eg_mixed),
            el_mixed=float(self.El_mixed),
            eg_mixed_bot=float(self.Eg_mixed_bot),
        )
        self.latest_outlet_observables = observables
        return observables

    def solver_diagnostics(self, solution=None) -> dict[str, float | int | str | None]:
        observables = self.outlet_observables(solution=solution)
        controls = self.current_iteration_controls()
        requested = self.latest_requested_parameters or controls
        final_fnorm = np.nan
        snes_reason = None
        if hasattr(self, "problem"):
            final_fnorm = self._latest_snes_fnorm(self.problem)
            snes_reason = int(self.problem._snes.getConvergedReason())
        return {
            "backend": "dolfinx_multiphenicsx",
            "theta": controls.theta,
            "theta_requested": requested.theta,
            "mu": controls.mu,
            "nu": controls.nu,
            "iteration_count": len(self.iteration_history),
            "adaptive_iteration_count": len(self.adaptive_iteration_history),
            "final_residual": float(final_fnorm),
            "snes_reason": snes_reason,
            "fallback_to_full_newton": False,
            **observables.as_dict(),
            **self.admissibility_diagnostics(solution=solution),
        }

    def compute_stream_info(self, s, Pg, k_yy,
                            h, p_f, d_f, mu_g):
        lm_l__bar, Dbar = self.get_lmlbar_and_D(s)

        kappa = p_f*d_f*k_yy*self.beta*h/mu_g

        self.Vg = -assemble_scalar(form(
            kappa*Pg*self.get_lmgbar(s)*ufl.grad(Pg)*self.dGt
        ))
        self.Vl = -assemble_scalar(form(
            kappa*self.nu*lm_l__bar*ufl.grad(Pg)*self.dGt
        ))

        self.s_out = assemble_scalar(form(s*self.dGt))

    # def solve_iteratively_new(self):
    #     """Solve equations iteratively

    #     Parameters
    #     ----------
    #     tol : float, optional
    #         tolerance for error, by default 1e-8

    #     Returns
    #     -------
    #     s, Pg
    #         saturation, pressure
    #     """
    #     # self.s_guess.interpolate(lambda x: 0.99 - x[1]*0.3)
    #     # self.P_guess.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
    #     # u = self.problem.solve()

    #     P, Vg, Ug, s, Vs, Ul, L = self.u
    #     s.interpolate(lambda x: 0.99 - x[1]*0.3)
    #     P.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
    #     Ul.interpolate(lambda x: np.ones_like(x[1])*10.)
    #     Vg.interpolate(lambda x: np.ones_like(x[1])*0.1)
    #     # Ug.interpolate(lambda x: x[1]*0.1)
    #     # Vs.interpolate(lambda x: np.ones_like(x[1])*0.01)
    #     L.x.array[:] = 0.99 - 0.3

    #     max_iterations = 25
    #     i = 0
    #     while i < max_iterations:
    #         self.A.zeroEntries()
    #         multiphenicsx.fem.petsc.assemble_matrix(
    #             self.A, self.jacobian,
    #             restriction=(self.restrictions, self.restrictions)
    #         )
    #         self.A.assemble()

    #         diagonal = self.A.getDiagonal()
    #         print(diagonal.array)

    #         zero_rows = self.A.findZeroRows()
    #         diagonal.array[zero_rows.array] = np.zeros(
    #             len(zero_rows.array), dtype=PETSc.ScalarType
    #         )

    #         self.A.setDiagonal(diagonal, PETSc.InsertMode.INSERT_VALUES)


    #         dolfinx.la.petsc._zero_vector(self.b)
    #         multiphenicsx.fem.petsc.assemble_vector(
    #             self.b, self.residual,
    #             restriction=self.restrictions
    #         )
    #         self.b.ghostUpdate(
    #             addv=PETSc.InsertMode.ADD_VALUES,
    #             mode=PETSc.ScatterMode.REVERSE)
    #         print(self.b.view())

    #         self.b.scale(-1)
    #         self.b.ghostUpdate(
    #             addv=PETSc.InsertMode.INSERT_VALUES,
    #             mode=PETSc.ScatterMode.FORWARD)
            
    #         dolfinx.la.petsc._zero_vector(self.x)

    #         self.ksp_solver.solve(self.b, self.x)
    #         self.x.scatter_forward()

    #         i += 1
    #         # Compute norm of update
    #         correction_norm = self.x.norm(0)
    #         print(f"Iteration {i}: Correction norm {correction_norm}")
    #         if correction_norm < 1e-10:
    #             break
    #     assert i < max_iterations, "Did not converge within the maximum number of iterations"
    #     return self.problem.u

    def solve_iteratively(self, initial_guess=None):
        """Solve equations iteratively

        Parameters
        ----------
        tol : float, optional
            tolerance for error, by default 1e-8

        Returns
        -------
        (P, Vp, Ug, Pi, Vpi, Ul, Theta)
            transformed pressure/water-potential mixed state
        """
        # self.s_guess.interpolate(lambda x: 0.99 - x[1]*0.3)
        # self.P_guess.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
        # u = self.problem.solve()
        self.iteration_history = []
        self.linearized_sigma_min_results = []
        self.linearized_sigma_min_star_result = None
        self._sigma_min_capture_active = False
        self._sigma_min_capture_role = ""
        self._sigma_min_capture_results = []
        target_delta = float(self.boundary_stabilization_delta)
        target_epsilon = float(self.velocity_h1_regularization_epsilon)
        print(f"boundary_stabilization_delta: {target_delta:.5e}")
        print(f"velocity_h1_regularization_epsilon: {target_epsilon:.5e}")
        print(f"jacobian_mass_shift: {self.jacobian_mass_shift:.5e}")

        if target_delta <= 0.0 and target_epsilon <= 0.0:
            self._initialize_solution_guess(self.problem.u, initial_guess=initial_guess)
            self._initialize_solution_guess(
                self.problem_newton.u,
                initial_guess=initial_guess,
            )
            solution = self._solve_with_outer_iteration()
        else:
            solution = self._solve_with_adaptive_outlet_regularized_newton(
                initial_guess=initial_guess,
            )

        self._capture_current_solution_sigma_min(self.problem, role="converged")
        return solution

    def get_mass_balance_error_mixed(self, Ul, Ug, Pg, *unused_legacy_args):
        del unused_legacy_args
        gas_exiting = assemble_scalar(form(Ug*self.dGt))
        f_active = Pg*(self.P_feed/(Pg - self.P_gw) - self.one)
        gas_entering = assemble_scalar(form(
            f_active*self.dx_active
        ))

        self.Eg_mixed = (gas_exiting - gas_entering) / gas_entering

        water_exiting = assemble_scalar(form(Ul*self.dGt))
        water_entering = assemble_scalar(form(Ul*self.dGb))
        self.Eg_mixed_bot = assemble_scalar(form(Ug*self.dGb))
        water_evaporating = 0.0
        if self.cgw_gradient_model == "neglected":
            water_evaporating = assemble_scalar(form(
                self.P_gw*(self.P_feed/(Pg - self.P_gw) - self.one)*self.dx_active
            ))
        self.El_mixed = (
            water_exiting + water_evaporating - water_entering
        ) / water_entering
