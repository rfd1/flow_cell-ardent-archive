import numpy as np
from dolfinx.fem import (Function, functionspace, Expression,
                         dirichletbc, locate_dofs_geometrical,
                         Constant, assemble_scalar, form,
                         locate_dofs_topological)
import dolfinx.fem.petsc
import multiphenicsx.fem
import multiphenicsx.fem.petsc
from src.flow_cell_mesh import make_gmsh_unstructured, make_gmsh_structured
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
from src.units import (inches_to_meters, celcius_to_kelvin,
                       psig_to_Pa, mil_to_meters, R_SI_UNITS,
                       GPU_to_SI, bar_to_Pa)
from src.van_genuchten_m import (
    VGM_Expressions, lm_l_below_cut, lm_g_below_cut, p_c_prime_below_cut,
    lm_l_prime_below_cut, negative_lmlpcp_p_below_cut)


# better error handling
PETSc.Sys.pushErrorHandler('python')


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
    def __init__(self, p_f__psig=140., p_w__psig=38.,
                 p_atm__psig=0., r_bar=0.0990, m=0.59,
                 a=0.5, b=0.5):
        self.l_x = inches_to_meters(3.)
        self.l_y = inches_to_meters(30.)
        self.h = 2.*mil_to_meters(12.)  # NOTE: really decreases with inc. p_f
        self.k_yy = 1.04e-10  # m2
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
        self.d_f = self.p_f/(R_SI_UNITS*self.T)
        self.K_yy = self.p_f*self.h*self.k_yy/(
            R_SI_UNITS*self.T*self.mu_g*self.l_y*self.l_y*self.pi
        )

        self.R = self.r/self.p_f
        self.P_w = self.p_w/self.p_f
        self.P_gw = self.p_gw/self.p_f
        self.P_atm = self.p_atm/self.p_f
        self.v = (self.mu_g/self.d_f)/(self.mu_l/self.d_l)
        self.is_scaled = True

    def make_kwargs(self) -> dict:
        if not self.is_scaled:
            self.scale()
        return {key: getattr(self, key)
                for key in ['P_gw', 'P_w',
                            'P_atm', 'K_yy', 'R', 'm',
                            'a', 'b', 'v', 'beta']}


class FlowCell:
    def __init__(self, N: int = 10, k: int = 1, v=None,
                 K_yy=None, P_w=0.28, P_atm=0.1, P_gw=0.01,
                 R=0.0089, petsc_options=None, varphi=1./10.,
                 structured=False, num_refinements=0, m=0.59, beta=None,
                 a=0.5, b=0.5):

        # assert that varphi is consistent with N
        self.k = k
        if K_yy is None:
            K_yy = 1.0

        self.varphi = varphi
        if structured:
            # raise NotImplementedError(
            #     "Structured meshes not implemented yet, use unstructured"
            # )

            # int1 = int(N*varphi)
            # assert abs(int1 - N*varphi) < np.finfo(float).eps, "phi/N inconsistent"
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_structured(
                 N=10,
                 phi=varphi, num_refinements=num_refinements, N2=90)
        else:
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_unstructured(
                 N, varphi, r=1.3, num_refinements=num_refinements)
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
        self.R = Constant(self.mesh, default_scalar_type(R))
        self.v = Constant(self.mesh, default_scalar_type(v))
        self.beta = Constant(self.mesh, default_scalar_type(beta))
        self.vgm = VGM_Expressions(R=R, m=m, a=a, b=b)
        self.m = Constant(self.mesh, default_scalar_type(self.vgm.m))
        self.n = 1./(1. - self.m)
        self.ps = [
            Constant(self.mesh, default_scalar_type(p_))
            for p_ in self.vgm.get_coeffs_lml()
        ]
        self.qs = [
            Constant(self.mesh, default_scalar_type(q_))
            for q_ in self.vgm.get_coeffs_negativelmlpcp()
        ]
        self.rs = [
            Constant(self.mesh, default_scalar_type(r_))
            for r_ in self.vgm.get_coeffs_lmg()
        ]
        self.sc = Constant(self.mesh, default_scalar_type(self.vgm.sc))
        self.sc_g = Constant(self.mesh, default_scalar_type(self.vgm.sc_g))
        assert np.isclose(self.vgm.a, 0.5), "a should be 0.5 for the VGM model, got a = {}".format(
                self.vgm.a
            )
        self.a = Constant(self.mesh, default_scalar_type(self.vgm.a))
        self.b = Constant(self.mesh, default_scalar_type(self.vgm.b))

        self.V_P = functionspace(self.mesh, ("DG", k - 1))
        self.V_Vg = functionspace(self.mesh, ("DG", k - 1))
        self.V_Ug = functionspace(self.mesh, ("CG", k))
        self.V_s = functionspace(self.mesh, ("DG", k - 1))
        self.V_Vs = functionspace(self.mesh, ("DG", k - 1))
        self.V_Ul = functionspace(self.mesh, ("CG", k))
        self.V_R = self.V_Ul.clone()
        dofs_V_P = np.arange(0, self.V_P.dofmap.index_map.size_local
                             + self.V_P.dofmap.index_map.num_ghosts)
        dofs_V_Vg = np.arange(0, self.V_Vg.dofmap.index_map.size_local
                             + self.V_Vg.dofmap.index_map.num_ghosts)
        dofs_V_Ug = np.arange(0, self.V_Ug.dofmap.index_map.size_local
                             + self.V_Ug.dofmap.index_map.num_ghosts)
        dofs_V_s = np.arange(0, self.V_s.dofmap.index_map.size_local
                             + self.V_s.dofmap.index_map.num_ghosts)
        dofs_V_Vs = np.arange(0, self.V_Vs.dofmap.index_map.size_local
                             + self.V_Vs.dofmap.index_map.num_ghosts)
        dofs_V_Ul = np.arange(0, self.V_Ul.dofmap.index_map.size_local
                             + self.V_Ul.dofmap.index_map.num_ghosts)
        dofs_V_R = dolfinx.fem.locate_dofs_topological(
            self.V_R, self.mesh.topology.dim - 1,
            self.facets_top)
        self.restrictions = [
            multiphenicsx.fem.DofMapRestriction(
                self.V_P.dofmap, dofs_V_P),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Vg.dofmap, dofs_V_Vg),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Ug.dofmap, dofs_V_Ug),
            multiphenicsx.fem.DofMapRestriction(
                self.V_s.dofmap, dofs_V_s),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Vs.dofmap, dofs_V_Vs),
            multiphenicsx.fem.DofMapRestriction(
                self.V_Ul.dofmap, dofs_V_Ul),
            multiphenicsx.fem.DofMapRestriction(
                self.V_R.dofmap, dofs_V_R)
        ]

        self.n_y = ufl.unit_vector(1, 2)
        self.init_iterative()

    def print_dimensionless_parameters(self):
        """Print dimensionless parameters for the flow cell"""
        print(f"K_yy = {self.K_yy.value}, beta = {self.beta.value}, v = {self.v.value}")
        print(f"P_w = {self.P_w.value}, P_atm = {self.P_atm.value}, P_gw = {self.P_gw.value}")
        print(f"R = {self.R.value}, m = {self.m.value}")
        print(f"sc = {self.sc.value}")
        print(f"varphi = {self.varphi}")

    def get_lmlbar_and_D(self, s, below_cut=False):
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
        return lm_l__bar, D

    def get_lmgbar(self, s, below_cut=False):
        # one_minus_s = self.one - s
        # pref = ufl.sqrt(one_minus_s)
        # lm_g = lm_g_below_cut(s, self.b, self.m)
        # if below_cut:
        #     return lm_g

        # lm_g__bar = ufl.conditional(
        #     ufl.le(s, self.sc),
        #     lm_g,
        #     pref*(self.rs[0] + one_minus_s*self.rs[1] + one_minus_s*one_minus_s*self.rs[2])
        # )
        # return lm_g_below_cut(s, self.b, self.m)
        # oms = self.one - s
        # b = 0.1
        # return (1. + b)*oms/(1. + b*oms)
        coeffs = [self.one, s, s*s, s*s*s, s*s*s*s]
        # # lm_l = lm_l_below_cut(s, self.a, self.m)
        # # if below_cut:
        # #     return lm_l, -lm_l*p_c_prime_below_cut(s, self.R, self.m)

        lm_g__bar = ufl.conditional(
            ufl.le(s, self.sc_g),
            lm_g_below_cut(s, self.b, self.m),
            sum(i*j for (i, j) in zip(coeffs, self.rs))
        )
        return lm_g__bar

    def get_lmlbar_and_D_prime(self, s, below_cut=False):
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
        return lm_l__bar_prime, D_prime

    def assemble_gas_problem(self):
        (dP, dVg, Ug) = (
            TrialFunction(self.V_P),
            TrialFunction(self.V_Vg),
            TrialFunction(self.V_Ug)
        )
        (p_hat, v_g_hat, u_g_hat) = (
            TestFunction(self.V_P),
            TestFunction(self.V_Vg),
            TestFunction(self.V_Ug)
        )
        F_prime_k = -self.P_gw/(self.P_k - self.P_gw)/(self.P_k - self.P_gw) - self.one
        F_k = self.P_k*(self.one/(self.P_k - self.P_gw) - self.one)
        lambda_g = lm_g_below_cut(self.s_k, self.b, self.m)
        a = [
            [-F_prime_k*dP*p_hat*self.dx_active, None, ufl.dot(ufl.grad(Ug), self.n_y)*p_hat*self.dx],
            [dP*self.K_yy*lambda_g*self.Vg_k*v_g_hat*self.dx,
             self.P_k*self.K_yy*lambda_g*dVg*v_g_hat*self.dx, -Ug*v_g_hat*self.dx],
            [dP*ufl.dot(ufl.grad(u_g_hat), self.n_y)*self.dx,
             -dVg*u_g_hat*self.dx, None],
        ]
        ell = [
            F_k*p_hat*self.dx_active,
            -self.P_k*self.K_yy*lambda_g*self.Vg_k*v_g_hat*self.dx,
            -self.P_w*u_g_hat*self.dGb + self.P_atm*u_g_hat*self.dGt
            - (-self.Vg_k*u_g_hat*self.dx + self.P_k*ufl.dot(ufl.grad(u_g_hat), self.n_y)*self.dx)
        ]

        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "qr",
            # "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
            "ksp_monitor": None,
        }
        self.gas_problem = multiphenicsx.fem.petsc.LinearProblem(
            a, ell,
            restriction=self.restrictions[:3],
            petsc_options=petsc_options,
            kind='mpi',
            petsc_options_prefix="flow_cell_gas_problem_"
        )

    def assemble_liquid_problem(self):
        lm_l__bar, Dbar = self.get_lmlbar_and_D(self.s_k)
        lm_l__bar_T, Dbar_T = self.get_lmlbar_and_D(self.T_k)
        lm_l__bar_prime, Dbar_prime = self.get_lmlbar_and_D_prime(self.s_k)
        lm_l__bar_T_prime, Dbar_T_prime = self.get_lmlbar_and_D_prime(self.T_k)
        (dS, Vs_kp1, Ul, dT) = (
            TrialFunction(self.V_s),
            TrialFunction(self.V_Vs),
            TrialFunction(self.V_Ul),
            TrialFunction(self.V_R)
        )
        (s_hat, v_s_hat, u_l_hat, t_hat) = (
            TestFunction(self.V_s),
            TestFunction(self.V_Vs),
            TestFunction(self.V_Ul),
            TestFunction(self.V_R)
        )
        vK = self.v*self.K_yy
        a_2 = [
            [None, None, s_hat*ufl.dot(ufl.grad(Ul), self.n_y)*self.dx, None],
            [vK*(lm_l__bar_prime*self.Vg_kp1 + Dbar_prime*self.Vs_k)*dS*v_s_hat*self.dx,
             vK*Dbar*Vs_kp1*v_s_hat*self.dx, -v_s_hat*Ul*self.dx, None],
            [dS*ufl.dot(ufl.grad(u_l_hat), self.n_y)*self.dx, -Vs_kp1*u_l_hat*self.dx, None, -dT*u_l_hat*self.dGt],
            [None, None, t_hat*Ul*self.dGt, -t_hat*vK*self.Vg_kp1*lm_l__bar_T_prime*dT*self.dGt],
        ]
        G_kp1 = self.P_gw*(self.one/(self.P_kp1 - self.P_gw) - self.one)
        ell_2 = [
            -G_kp1*s_hat*self.dx_active,
            -vK*lm_l__bar*self.Vg_kp1*v_s_hat*self.dx,
            -u_l_hat*self.dGb - self.s_k*ufl.dot(ufl.grad(u_l_hat), self.n_y)*self.dx + self.T_k*u_l_hat*self.dGt,
            t_hat*vK*self.Vg_kp1*lm_l__bar_T*self.dGt,
        ]
        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "qr",
            # "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
            "ksp_monitor": None,
        }
        self.liquid_problem = multiphenicsx.fem.petsc.LinearProblem(
            a_2, ell_2,
            restriction=self.restrictions[3:],
            petsc_options=petsc_options,
            kind='mpi',
            petsc_options_prefix="flow_cell_liquid_problem_"
        )

    def assemble_liquid_problem_nonlinear(self):
        """Assemble Entire Problem"""
        (s, Vs, Ul, L) = (
            Function(self.V_s),
            Function(self.V_Vs),
            Function(self.V_Ul),
            Function(self.V_R)
        )
        (
            vl, tl, lmd_l, M
        ) = (
            TestFunction(self.V_s),
            TestFunction(self.V_Vs),
            TestFunction(self.V_Ul),
            TestFunction(self.V_R)
        )
        
        lm_l__bar, Dbar = self.get_lmlbar_and_D(s)
        lm_l__bar_T, Dbar_T = self.get_lmlbar_and_D(L)

        F = [
            ufl.dot(ufl.grad(Ul), self.n_y)*vl*self.dx
            + (self.P_gw/(self.P_k - self.P_gw) - self.P_gw)*vl*self.dx_active,
    
            Ul*tl*self.dx - self.v*self.K_yy*(lm_l__bar*self.Vg_kp1 + Dbar*Vs)*tl*self.dx,

            Vs*lmd_l*self.dx
            - s*ufl.dot(ufl.grad(lmd_l), self.n_y)*self.dx
            + L*lmd_l*self.dGt
            - lmd_l*self.dGb,

            M*(Ul - self.v*self.K_yy*lm_l__bar_T*self.Vg_kp1)*self.dGt
        ]

        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
            "snes_monitor": None,
            "snes_error_if_not_converged": False,
            "snes_max_it": 1,
            "snes_rtol": 1e-10,
            "snes_atol": 1e-8,
            "snes_stol": 1e-10,
            "snes_converged_reason": None,
            "snes_linesearch_monitor": None,
        }
        self.liquid_problem = multiphenicsx.fem.petsc.NonlinearProblem(
            F, [s, Vs, Ul, L],
            restriction=self.restrictions[3:],
            petsc_options=petsc_options,
            kind='mpi',
            petsc_options_prefix="flow_cell_liquid_problem_nonlinear_"
        )
        self.liquid_problem.solver.setConvergenceHistory()

    def assemble_full_problem_uncoupled(self):
        """Assemble Entire Problem"""
        (P, Vg, Ug, s, Vs, Ul, L) = (
            Function(self.V_P),
            Function(self.V_Vg),
            Function(self.V_Ug),
            Function(self.V_s),
            Function(self.V_Vs),
            Function(self.V_Ul),
            Function(self.V_R)
        )
        (
            vg, tg, lmd_g, vl, tl, lmd_l, M
        ) = (
            TestFunction(self.V_P),
            TestFunction(self.V_Vg),
            TestFunction(self.V_Ug),
            TestFunction(self.V_s),
            TestFunction(self.V_Vs),
            TestFunction(self.V_Ul),
            TestFunction(self.V_R)
        )
        
        lm_l__bar, Dbar = self.get_lmlbar_and_D(s)
        lm_l__bar_T, Dbar_T = self.get_lmlbar_and_D(L)

        F = [
            ufl.dot(ufl.grad(Ug), self.n_y)*vg*self.dx
            -  P*(self.one/(P - self.P_gw) - self.one)*vg*self.dx_active,

            Ug*tg*self.dx - P*lm_g(self.s_k, self.b, self.m)*self.K_yy*Vg*tg*self.dx,

            Vg*lmd_g*self.dx
            - P*ufl.dot(ufl.grad(lmd_g), self.n_y)*self.dx
            + self.P_atm*lmd_g*self.dGt
            - self.P_w*lmd_g*self.dGb,

            ufl.dot(ufl.grad(Ul), self.n_y)*vl*self.dx
            +  (self.P_gw/(self.P_k - self.P_gw) - self.P_gw)*vl*self.dx_active,
    
            Ul*tl*self.dx - self.v*self.K_yy*(lm_l__bar*self.Vg_k + Dbar*Vs)*tl*self.dx,

            Vs*lmd_l*self.dx
            - s*ufl.dot(ufl.grad(lmd_l), self.n_y)*self.dx
            + L*lmd_l*self.dGt
            - lmd_l*self.dGb,

            M*(Ul - self.v*self.K_yy*lm_l__bar_T*self.Vg_k)*self.dGt
        ]

        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
            "snes_monitor": None,
            # "snes_error_if_not_converged": True,
            "snes_max_it": 1,
            "snes_rtol": 1e-10,
            "snes_atol": 1e-9,
            "snes_stol": 1e-10,
            "snes_converged_reason": None,
            "snes_linesearch_monitor": None,
        }
        self.problem = multiphenicsx.fem.petsc.NonlinearProblem(
            F, [P, Vg, Ug, s, Vs, Ul, L],
            restriction=self.restrictions,
            petsc_options=petsc_options,
            kind='mpi',
            petsc_options_prefix="flow_cell_nonlinear_decoupled"
        )
        self.problem.solver.setConvergenceHistory()

    def init_iterative(self):
        self.P_k = Function(self.V_P)
        self.s_k = Function(self.V_s)
        self.T_k = Function(self.V_R)
        self.Vg_k = Function(self.V_Vg)
        self.Vs_k = Function(self.V_Vs)
        self.Vg_kp1 = Function(self.V_Vg)
        self.P_kp1 = Function(self.V_P)

    def assemble_iterative(self):
        """Assemble Entire Problem"""
        # self.assemble_gas_problem()
        # self.nonlinear_liquid_problem = True
        # if not self.nonlinear_liquid_problem:
        #     self.assemble_liquid_problem()
        # else:
        #     self.assemble_liquid_problem_nonlinear()
        self.assemble_full_problem_uncoupled()

    def assemble(self):
        """Assemble Entire Problem"""
        (P, Vg, Ug, s, Vs, Ul, L) = (
            Function(self.V_P),
            Function(self.V_Vg),
            Function(self.V_Ug),
            Function(self.V_s),
            Function(self.V_Vs),
            Function(self.V_Ul),
            Function(self.V_R)
        )
        (
            vg, tg, lmd_g, vl, tl, lmd_l, M
        ) = (
            TestFunction(self.V_P),
            TestFunction(self.V_Vg),
            TestFunction(self.V_Ug),
            TestFunction(self.V_s),
            TestFunction(self.V_Vs),
            TestFunction(self.V_Ul),
            TestFunction(self.V_R)
        )

        lm_l__bar, Dbar = self.get_lmlbar_and_D(s)
        lm_l__bar_T, Dbar_T = self.get_lmlbar_and_D(L)

        lambda_g = self.get_lmgbar(s)

        F = [
            ufl.dot(ufl.grad(Ug), self.n_y)*vg*self.dx
            -  P*(self.one/(P - self.P_gw) - self.one)*vg*self.dx_active,

            Ug*tg*self.dx - P*lambda_g*self.K_yy*Vg*tg*self.dx,

            Vg*lmd_g*self.dx
            - P*ufl.dot(ufl.grad(lmd_g), self.n_y)*self.dx
            + self.P_atm*lmd_g*self.dGt
            - self.P_w*lmd_g*self.dGb,

            ufl.dot(ufl.grad(Ul), self.n_y)*vl*self.dx
            +  (self.P_gw/(P - self.P_gw) - self.P_gw)*vl*self.dx_active,

            Ul*tl*self.dx - self.v*self.K_yy*(lm_l__bar*Vg + Dbar*Vs)*tl*self.dx,

            Vs*lmd_l*self.dx
            - s*ufl.dot(ufl.grad(lmd_l), self.n_y)*self.dx
            + L*lmd_l*self.dGt
            - lmd_l*self.dGb,

            M*(Ul - self.v*self.K_yy*lm_l__bar_T*Vg)*self.dGt
        ]

        petsc_options = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "ksp_error_if_not_converged": True,
            "snes_monitor": None,
            "snes_error_if_not_converged": True,
            "snes_max_it": 100,
            "snes_rtol": 1e-10,
            "snes_atol": 1e-8,
            "snes_stol": 1e-10,
            # "snes_converged_reason": None,
            "snes_linesearch_monitor": None,
            "snes_linesearch_type": "bt",
            "snes_linesearch_order": 3,
            "snes_type": "newtonls"
        }
        self.problem = multiphenicsx.fem.petsc.NonlinearProblem(
            F, [P, Vg, Ug, s, Vs, Ul, L],
            restriction=self.restrictions,
            petsc_options=petsc_options,
            kind='mpi',
            petsc_options_prefix="flow_cell_"
        )
        self.problem.solver.setConvergenceHistory()

    def compute_stream_info(self, s, Pg, k_yy,
                            h, p_f, d_f, mu_g):
        lm_l__bar, Dbar = self.get_lmlbar_and_D(s)

        kappa = p_f*d_f*k_yy*self.beta*h/mu_g

        self.Vg = -assemble_scalar(form(
            kappa*Pg*lm_g(s, self.b, self.m)*ufl.grad(Pg)*self.dGt
        ))
        self.Vl = -assemble_scalar(form(
            kappa*self.nu*lm_l__bar*ufl.grad(Pg)*self.dGt
        ))

        self.s_out = assemble_scalar(form(s*self.dGt))

    def solve_iteratively_new(self):
        # self.s_guess.interpolate(lambda x: 0.99 - x[1]*0.3)
        # self.P_guess.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
        # u = self.problem.solve()
        # self.s_k.interpolate(lambda x: 0.99 - x[1]*0.3)
        # self.P_k.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
        # self.Vg_k.interpolate(lambda x: np.ones_like(x[1])*0.1)
        # self.T_k.x.array[:] = 0.99 - 0.3

        # if self.nonlinear_liquid_problem:
        #     s, Vs, Ul, L = self.liquid_problem.u
        #     s.interpolate(lambda x: 0.99 - x[1]*0.3)
        #     Ul.interpolate(lambda x: np.ones_like(x[1])*10.)
        #     L.x.array[:] = 0.99 - 0.3
        P, Vg, Ug, s, Vs, Ul, L = self.problem.u
        s.interpolate(lambda x: 0.99 - x[1]*0.3)
        P.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
        Ul.interpolate(lambda x: np.ones_like(x[1])*10.)
        Vg.interpolate(lambda x: np.ones_like(x[1])*0.1)
        # Ug.interpolate(lambda x: x[1]*0.1)
        # Vs.interpolate(lambda x: np.ones_like(x[1])*0.01)
        L.x.array[:] = 0.99 - 0.3

        error = 1000
        alpha = 1.0
        while error > 1e-6:
            self.problem.solve()
            P, Vg, Ug, s, Vs, Ul, L = self.problem.u
            # update P_k, s_k, Vg_k, Vs_k, T_k for next iteration while calculating error
            error_P = np.linalg.norm(P.x.array - self.P_k.x.array, np.inf)
            error_Vg = np.linalg.norm(Vg.x.array - self.Vg_k.x.array, np.inf)
            print(f"Iteration errors: ", end="")
            print(f"error_P = {error_P:.3e}, ", end="")
            error_s = np.linalg.norm(s.x.array - self.s_k.x.array, np.inf)
            error_Vs = np.linalg.norm(Vs.x.array - self.Vs_k.x.array, np.inf)
            error_T = np.linalg.norm(L.x.array - self.T_k.x.array, np.inf)
            print(f"error_s = {error_s:.3e}, ", end="")
            print(f"error_Vs = {error_Vs:.3e}, ", end="")
            print(f"error_T = {error_T:.3e}")
            error = max(error_P, error_s, error_Vg, error_Vs, error_T)
            print(f"error_Vg = {error_Vg:.3e}, ",)
            print(f"Iterative solve error = {error:.3e}")

            self.P_k.x.array[:] = P.x.array
            self.Vg_k.x.array[:] = Vg.x.array
            self.s_k.x.array[:] = s.x.array

            self.s_k.x.array[:] = np.clip(self.s_k.x.array, 0.001, 1.-0.001)
            print(f"sk min = {np.min(self.s_k.x.array)}", end=", ")
            print(f"sk max = {np.max(self.s_k.x.array)}", end=", ")
            print("-----")

        return self.P_k, self.Vg_k, Ug, self.s_k, self.Vs_k, Ul, self.T_k

    def solve_iteratively(self):
        """Solve equations iteratively

        Parameters
        ----------
        tol : float, optional
            tolerance for error, by default 1e-8

        Returns
        -------
        s, Pg
            saturation, pressure
        """
        # self.s_guess.interpolate(lambda x: 0.99 - x[1]*0.3)
        # self.P_guess.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
        # u = self.problem.solve()

        P, Vg, Ug, s, Vs, Ul, L = self.problem.u
        s.interpolate(lambda x: 0.99 - x[1]*0.3)
        P.interpolate(lambda x: self.P_w - x[1]*(self.P_w - self.P_atm))
        Ul.interpolate(lambda x: np.ones_like(x[1])*10.)
        Vg.interpolate(lambda x: np.ones_like(x[1])*0.1)
        # Ug.interpolate(lambda x: x[1]*0.1)
        # Vs.interpolate(lambda x: np.ones_like(x[1])*0.01)
        L.x.array[:] = 0.99 - 0.3

        self.problem.solve()
        # print(f"START: skp1(max) = {np.max(u.x.array[subset_s])}", end=", ")
        # print(f"skp1(min) = {np.min(u.x.array[subset_s])}", end=", ")
        # print(f"Pg(min) = {np.min(P.x.array[subset_g])}", end=", ")
        # print(f"Pg(max) = {np.max(P.x.array[subset_g])}")
        # self.snes_solver.solve(None, u.x.petsc_vec)
        assert self.problem._snes.getConvergedReason() > 0, \
            "didnt converge: f monitor is\n {}".format(
                self.problem._snes.getConvergenceHistory()
            )
        # P, Vg, Ug, s, Vs, Ul = ufl.split(u)
        # print(f"END: skp1(max) = {np.max(u.x.array[subset_s])}", end=", ")
        # print(f"skp1(min) = {np.min(u.x.array[subset_s])}", end=", ")
        # print(f"Pg(min) = {np.min(u.x.array[subset_g])}", end=", ")
        # print(f"Pg(max) = {np.max(u.x.array[subset_g])}")

        # ss = Function(V__s)
        # ss.interpolate(s)
        # print(f"ss min = {np.min(ss.x.array)}", end=", ")
        # print(f"ss max= {np.max(ss.x.array)}", end=", ")
        # PP = Function(V__P)
        # PP.interpolate(P)
        # print(f"PP min= {np.min(PP.x.array)}", end=", ")
        # print(f"PP max= {np.max(PP.x.array)}")

        return self.problem.u

    def get_mass_balance_error_mixed(self, Ul, Ug, s, Pg):
        gas_exiting = assemble_scalar(form(Ug*self.dGt))
        f_active = Pg*(self.one/(Pg - self.P_gw) - self.one)
        gas_entering = assemble_scalar(form(
            f_active*self.dx_active
        ))

        self.Eg_mixed = (gas_exiting - gas_entering) / gas_entering

        liquid_exiting = assemble_scalar(form(Ul*self.dGt))
        liquid_evaporating = assemble_scalar(form(
            self.P_gw*(self.one/(Pg - self.P_gw) - self.one)*self.dx_active
        ))
        liquid_entering = assemble_scalar(form(Ul*self.dGb))
        self.Eg_mixed_bot = assemble_scalar(form(
            Ug*self.dGb))/gas_entering
        # liquid_exiting = assemble_scalar(form(ufl.dot(U_l, self.n_y)*self.dGt))
        self.El_mixed = (liquid_exiting + liquid_evaporating - liquid_entering) / liquid_entering

    def compute_g(self, Y, s_Y, s, Vg, Vs):
        lm_l, a_t = self.get_lmlbar_and_D(s)
        lm_l_prime, D_prime = self.get_lmlbar_and_D_prime(s)
        c_t = lm_l_prime*Vg + D_prime*Vs

        a_x = self.vgm.negative_lml_pcp(s_Y)

        self.indicator = Function(functionspace(self.mesh, ("DG", 0)))
        cells_active = locate_entities(
            self.mesh, self.mesh.topology.dim, lambda x: x[1] >= Y)
        cells_inactive = locate_entities(
            self.mesh, self.mesh.topology.dim, lambda x: x[1] <= Y)

        self.indicator.x.array[cells_active] = np.full_like(
            cells_active, 1.0, dtype=default_scalar_type
            )
        self.indicator.x.array[cells_inactive] = np.full_like(
            cells_inactive, 0.0, dtype=default_scalar_type
            )

        return 1./a_x * assemble_scalar(form(
            self.indicator*c_t*c_t/a_t*self.dx
        ))

