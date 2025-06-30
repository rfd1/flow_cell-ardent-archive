import numpy as np
from dolfinx.fem import (Function, functionspace, Expression,
                         dirichletbc, locate_dofs_geometrical,
                         Constant, assemble_scalar, form,
                         locate_dofs_topological)
from dolfinx.fem.petsc import LinearProblem, create_matrix
from dolfinx.la import create_petsc_vector
from src.NonlinearProblems import NonlinearPDE_SNESProblem
from src.flow_cell_mesh import make_gmsh_unstructured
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
from src.van_genuchten_m import VGM_Expressions, lm_l_below_cut, lm_g, p_c_prime_below_cut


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
            raise NotImplementedError(
                "Structured meshes not implemented yet, use unstructured"
            )

            # int1 = int(N*varphi)
            # assert abs(int1 - N*varphi) < np.finfo(float).eps, "phi/N inconsistent"
            # (self.mesh, self.ct,
            #  self.ft, self.markers, self.h) = make_gmsh_structured(N)
        else:
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_unstructured(
                 N, varphi, r=1.3, num_refinements=num_refinements)
        self.dx = Measure("dx", domain=self.mesh, subdomain_data=self.ct)
        self.dx_active = self.dx(self.markers['active'])
        ds = Measure("ds", domain=self.mesh, subdomain_data=self.ft)
        self.dGt = ds(self.markers['top'])
        self.dGb = ds(self.markers['bottom'])

        # define constants
        self.one = Constant(self.mesh, default_scalar_type(1.))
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
        self.sc = Constant(self.mesh, default_scalar_type(self.vgm.sc))
        assert np.isclose(self.vgm.a, 0.5) and np.isclose(self.vgm.b, 0.5), \
            "a and b should be 0.5 for the VGM model, got a = {}, b = {}".format(
                self.vgm.a, self.vgm.b
            )
        self.a = Constant(self.mesh, default_scalar_type(self.vgm.a))
        self.b = Constant(self.mesh, default_scalar_type(self.vgm.b))

        # function spaces
        self.V = functionspace(self.mesh, ("CG", self.k, (2,)))
        self.n_y = ufl.unit_vector(1, 2)

    def print_dimensionless_parameters(self):
        """Print dimensionless parameters for the flow cell"""
        print(f"K_yy = {self.K_yy.value}, beta = {self.beta.value}, v = {self.v.value}")
        print(f"P_w = {self.P_w.value}, P_atm = {self.P_atm.value}, P_gw = {self.P_gw.value}")
        print(f"R = {self.R.value}, m = {self.m.value}")
        print(f"sc = {self.sc.value}")
        print(f"varphi = {self.varphi}")

    def _init_mixed(self):
        # function spaces
        self.petsc_options = {
            "ksp_type": "preonly",
            "ksp_monitor": None,
            "ksp_converged_reason": None,
            # "ksp_converged_reason": None,
            "pc_type": "lu",
            # "pc_type": "qr",
            # "pc_factor_mat_solver_type": "mumps",
        }
        self.H = functionspace(self.mesh, ("CG", self.k))

    def get_lmlbar_and_D(self, s, below_cut=False):
        one = Constant(self.mesh, default_scalar_type(1.))
        coeffs = [one, s, s*s, s*s*s, s*s*s*s]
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

    def assemble(self):
        """Assemble Entire Problem"""
        u = Function(self.V)
        s, Pg = ufl.split(u)
        v = TestFunction(self.V)
        v_s, v_g = ufl.split(v)

        V0 = self.V.sub(0)
        V_s, _ = V0.collapse()
        s_bc = Function(V_s)
        s_bc.x.array[:] = 1.0
        dofs_D = locate_dofs_topological(
            (V0,  V_s), self.mesh.topology.dim - 1,
            self.ft.find(self.markers['bottom']))
        bc_s = dirichletbc(s_bc, dofs_D, V0)

        V1 = self.V.sub(1)
        V_g, _ = V1.collapse()
        P_bc2 = Function(V_g)
        P_bc2.x.array[:] = self.P_gin.value
        dofs_2 = locate_dofs_topological(
            (V1,  V_g), self.mesh.topology.dim - 1,
            self.ft.find(self.markers['bottom']))
        bc_g = dirichletbc(P_bc2, dofs_2, V1)

        P_bc3 = Function(V_g)
        P_bc3.x.array[:] = self.P_atm.value
        dofs_3 = locate_dofs_topological(
            (V1,  V_g), self.mesh.topology.dim - 1,
            self.ft.find(self.markers['top']))
        bc_g2 = dirichletbc(P_bc3, dofs_3, V1)

        # VGM model, cut
        lm_l__bar, Dbar = self.get_lmlbar_and_D(s)

        U_gN = - (Pg - self.P_gw)*lm_g(s, self.b, self.m)*self.K_yy*ufl.grad(Pg)
        U_gW = - self.P_gw*lm_g(s, self.b, self.m)*self.K_yy*ufl.grad(Pg)
        U_l = -self.v*self.K_yy*(
            lm_l__bar*ufl.grad(Pg) + Dbar*ufl.grad(s)
        )
        F_active = self.one + self.P_gw - Pg

        a_g = ufl.dot(U_gN, ufl.grad(v_g))*self.dx
        a_g += F_active*v_g*self.dx_active

        a_s = ufl.dot(U_l + U_gW, ufl.grad(v_s)) * self.dx
        a_s += (
            self.v*lm_l__bar + self.P_gw*lm_g(s, self.b, self.m)
        )*self.K_yy*ufl.dot(ufl.grad(Pg), self.n_y)*v_s*self.dGt

        snes_problem = NonlinearPDE_SNESProblem(a_g + a_s,
                                                u,
                                                bcs=[bc_s, bc_g, bc_g2])

        b = create_petsc_vector(self.V.dofmap.index_map,
                                self.V.dofmap.index_map_bs)
        J = create_matrix(snes_problem.a)

        self.snes_solver = PETSc.SNES().create()
        # self.snes_solver.setType("vinewtonrsls")
        self.snes_solver.setType("newtonls")
        self.snes_solver.setFunction(snes_problem.F, b)
        self.snes_solver.setJacobian(snes_problem.J, J)
        self.snes_solver.setTolerances(max_it=30)
        self.snes_solver.getKSP().setType("preonly")
        self.snes_solver.getKSP().setTolerances(
            rtol=1.0e-7,
            atol=1.0e-8
            )
        self.snes_solver.setTolerances(
            rtol=1.0e-12,
            atol=1.0e-12
        )
        self.snes_solver.getKSP().getPC().setType("lu")

        problem_prefix = f"dolfinx_solve_{id(self)}"
        self.snes_solver.setOptionsPrefix(problem_prefix)

        # Set PETSc options
        petsc_options = {
            "ksp_type": "preonly",
            "ksp_monitor": None,
            "snes_monitor": None,
            "ksp_converged_reason": None,
            "snes_converged_reason": None,
            # "pc_type": "lu",
            # "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        }
        opts = PETSc.Options()
        opts.prefixPush(problem_prefix)
        if petsc_options is not None:
            for k, v in petsc_options.items():
                opts[k] = v
        opts.prefixPop()
        self.snes_solver.setFromOptions()

        self.snes_solver.setConvergenceHistory()

    def get_mass_balance_error(self, s, Pg):
        lm_l__bar, D_bar = self.get_lmlbar_and_D(s)

        U_gN = - (Pg - self.P_gw)*lm_g(s, self.b, self.m)*self.K_yy*ufl.grad(Pg)
        U_gW = - self.P_gw*lm_g(s, self.b, self.m)*self.K_yy*ufl.grad(Pg)
        U_l = -self.v*self.K_yy*(
            lm_l__bar*ufl.grad(Pg) + D_bar*ufl.grad(s)
        )
        F_active = self.one + self.P_gw - Pg

        nitrogen_exiting = assemble_scalar(form(ufl.dot(U_gN, self.n_y)*self.dGt))
        nitrogen_entering = assemble_scalar(form(
            F_active*self.dx_active
        ))
        self.E_N = (nitrogen_exiting - nitrogen_entering) / nitrogen_entering

        water_exiting = assemble_scalar(form(ufl.dot((U_l + U_gW),self.n_y)*self.dGt))
        water_entering = assemble_scalar(form(ufl.dot(U_l, self.n_y)*self.dGb))
        self.E_W = (water_exiting - water_entering) / water_entering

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
        u = Function(self.V)
        Vs, subset_s = self.V.sub(0).collapse()
        Vg, subset_g = self.V.sub(1).collapse()

        s, Pg = u.split()
        s.interpolate(lambda x: 0.99 - x[1]*0.3)
        Pg.interpolate(lambda x: self.P_gin - x[1]*(self.P_gin - self.P_atm))

        print(f"START: skp1(max) = {np.max(u.x.array[subset_s])}", end=", ")
        print(f"skp1(min) = {np.min(u.x.array[subset_s])}", end=", ")
        print(f"Pg(min) = {np.min(Pg.x.array[subset_g])}", end=", ")
        print(f"Pg(max) = {np.max(Pg.x.array[subset_g])}")
        self.snes_solver.solve(None, u.x.petsc_vec)
        r = self.snes_solver.getIterationNumber()
        print(f"Number of s iterations: {r}")
        assert self.snes_solver.getConvergedReason() > 0, \
            "didnt converge: f monitor is\n {}".format(
                self.snes_solver.getConvergenceHistory()
            )
        s, Pg = u.split()
        print(f"END: skp1(max) = {np.max(u.x.array[subset_s])}", end=", ")
        print(f"skp1(min) = {np.min(u.x.array[subset_s])}", end=", ")
        print(f"Pg(min) = {np.min(u.x.array[subset_g])}", end=", ")
        print(f"Pg(max) = {np.max(u.x.array[subset_g])}")

        ss = Function(Vs)
        ss.interpolate(s)
        print(f"ss min = {np.min(ss.x.array)}", end=", ")
        print(f"ss max= {np.max(ss.x.array)}", end=", ")
        PP = Function(Vg)
        PP.interpolate(Pg)
        print(f"PP min= {np.min(PP.x.array)}", end=", ")
        print(f"PP max= {np.max(PP.x.array)}")

        return ss, PP

    def solve_mixed_iteratively(self, s, Pg):
        """Solve equations iteratively"""
        self._init_mixed()

        def _assemble_problem(f, g, Q, T, **kwargs):
            a = ufl.div(Q)*ufl.div(T)*self.dx
            a += ufl.dot(Q, T)*self.dx
            L = f*ufl.div(T)*self.dx
            L += ufl.dot(g, T)*self.dx
            return LinearProblem(
                a, L, petsc_options=self.petsc_options,
                **kwargs)

        # Gas problem
        Q_g = TrialFunction(self.H)
        tau_g = TestFunction(self.H)

        f_g = self.indicator*(Pg/(Pg - self.P_gw) - Pg)
        Pg_x_lmg = Pg*lm_g(s, self.b, self.m)
        g_g = - Pg_x_lmg*self.K_g*ufl.grad(Pg)

        # BC for gas
        def f1(x):
            values = np.zeros((2, x.shape[1]))
            return values

        markers_left_right = self.ft.find(self.markers['left']).tolist()
        markers_left_right += self.ft.find(self.markers['right']).tolist()

        markers_left_bottom_right = (
            markers_left_right
            + self.ft.find(self.markers['bottom']).tolist()
        )
        markers_left_bottom_right = np.array(
            sorted(markers_left_bottom_right), dtype=np.int32
        )
        Ugbc = Function(self.H)
        Ugbc.interpolate(f1)
        dofs_g = locate_dofs_topological(
            self.H, self.mesh.topology.dim - 1,
            markers_left_bottom_right)
        bc_g = dirichletbc(Ugbc, dofs_g)

        Q_g_problem = _assemble_problem(
            f_g, g_g, Q_g, tau_g, bcs=[bc_g])

        # Liquid Problem
        Q_l = TrialFunction(self.H)
        tau_l = TestFunction(self.H)

        markers_left_right = self.ft.find(self.markers['left']).tolist()
        markers_left_right += self.ft.find(self.markers['right']).tolist()
        markers_left_right = np.array(
            sorted(markers_left_right), dtype=np.int32
        )
        Ulbc_1 = Function(self.H)
        Ulbc_1.interpolate(f1)
        dofs_l = locate_dofs_topological(
            self.H, self.mesh.topology.dim - 1,
            markers_left_right)
        bc_l1 = dirichletbc(Ulbc_1, dofs_l)

        lm_l__bar, D = self.get_lmlbar_and_D(s)

        Ulbc_2 = Function(self.H)
        Ulbc_2.interpolate(
            Expression(
                -self.K_l*lm_l__bar*ufl.grad(Pg),
                self.H.element.interpolation_points()
            ))
        dofs_l2 = locate_dofs_topological(
            self.H, self.mesh.topology.dim - 1,
            self.ft.find(self.markers['top']))
        bc_l2 = dirichletbc(Ulbc_2, dofs_l2)

        f_l = -self.indicator*(self.P_gw/(Pg - self.P_gw) - self.P_gw)
        g_l = -self.K_l*(lm_l__bar*ufl.grad(Pg) + D*ufl.grad(s))

        Q_l_problem = _assemble_problem(
            f_l, g_l, Q_l, tau_l, bcs=[bc_l1, bc_l2])

        Qg = Q_g_problem.solve()
        Ql = Q_l_problem.solve()

        return Qg, Ql

    def compute_stream_info_mixed(self, Ug, Ul,
                                  L, p_f, l_x, pi):
        L_inv = as_matrix(np.linalg.inv(L))

        Vg = ufl.dot(L_inv*Ug, self.n_y)
        Vl = ufl.dot(L_inv*Ul, self.n_y)

        self.Vg_out = p_f*l_x*pi*assemble_scalar(form(Vg*self.dGt))
        self.Vl_out = p_f*l_x*pi*assemble_scalar(form(Vl*self.dGt))

    def get_mass_balance_error_mixed(self, Ul, Ug, s, Pg):
        lm_l__bar, D = self.get_lmlbar_and_D(s)
        self.Eg_mixed = assemble_scalar(form(ufl.dot(Ug, self.n_y)*self.dGt))
        gas_going_in = assemble_scalar(form(
            self.indicator*(Pg/(Pg - self.P_gw) - Pg)*self.dx
        ))
        self.Eg_mixed -= gas_going_in
        self.Eg_mixed /= gas_going_in
        Ulin = assemble_scalar(form(ufl.dot(Ul, self.n_y)*self.dGt))
        self.El_mixed = Ulin
        self.El_mixed -= assemble_scalar(form(ufl.dot(Ul, self.n_y)*self.dGb))
        self.El_mixed += assemble_scalar(form(
            self.indicator*(self.P_gw/(Pg - self.P_gw) - self.P_gw)*self.dx
        ))
        self.El_mixed /= Ulin
        self.Eg_mixed_bot = assemble_scalar(form(
            ufl.dot(Ug, self.n_y)*self.dGb))/gas_going_in
