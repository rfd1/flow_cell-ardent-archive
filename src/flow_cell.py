import numpy as np
from dolfinx.fem import (Function, functionspace,
                         dirichletbc, locate_dofs_geometrical,
                         Constant, assemble_scalar, form)
from dolfinx.fem.petsc import LinearProblem, create_matrix
from dolfinx.la import create_petsc_vector
from src.NonlinearProblems import NonlinearPDE_SNESProblem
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
from basix.ufl import element, mixed_element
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
                 p_out__psig=0.):
        self.l_x = inches_to_meters(3.)
        self.l_y = inches_to_meters(30.)
        self.h = 2.*mil_to_meters(12.)  # NOTE: really decreases with inc. p_f
        self.k_g = np.array([
            [1e-10, 0.],
            [0., 8e-10]
        ])
        self.k_l = np.array([
            [1e-10, 0.],
            [0., 5.e-11]
        ])
        self.mu_l = 1e-3  # Pa * s
        self.mu_g = 1.81e-5  # Pa * s
        self.d_l = 55300.  # mol/m3 (corresponds to 997 kg/m3)
        self.T = celcius_to_kelvin(20.)
        self.r = bar_to_Pa(0.0990)
        self.pi = GPU_to_SI(100.)

        self.p_f = psig_to_Pa(p_f__psig)
        self.p_w = psig_to_Pa(p_w__psig)
        self.p_out = psig_to_Pa(p_out__psig)
        self.p_gw = get_p_wg(self.T)

        self.is_scaled = False

    def scale(self):
        self.d_f = self.p_f/(R_SI_UNITS*self.T)
        self.L = np.array([
            [1./self.l_x, 0.],
            [0., 1./self.l_y]
        ])
        self.K_g = self.d_f*self.h*self.L*self.k_g*self.L/(
            self.mu_g*self.pi)
        self.K_l = self.d_l*self.h*self.L*self.k_l*self.L/(
            self.mu_l*self.pi)

        self.R = self.r/self.p_f
        self.P_w = self.p_w/self.p_f
        self.P_gw = self.p_gw/self.p_f
        self.P_out = self.p_out/self.p_f
        self.is_scaled = True

    def make_kwargs(self) -> dict:
        if not self.is_scaled:
            self.scale()
        return {key: getattr(self, key)
                for key in ['P_gw', 'P_w',
                            'P_out', 'K_l', 'K_g', 'R']}


class Base:

    def initialize_boundaries(self):
        boundaries = [
            (1, self.on_bottom),
            (2, self.on_top),
            (3, self.on_left),
            (4, self.on_right)
        ]

        facet_indices, facet_markers = [], []
        fdim = self.mesh.topology.dim - 1
        for (marker, locator) in boundaries:
            facets = locate_entities(self.mesh, fdim, locator)
            facet_indices.append(facets)
            facet_markers.append(np.full_like(facets, marker))
        facet_indices = np.hstack(facet_indices).astype(np.int32)
        facet_markers = np.hstack(facet_markers).astype(np.int32)
        sorted_facets = np.argsort(facet_indices)
        facet_tag = meshtags(
            self.mesh, fdim,
            facet_indices[sorted_facets],
            facet_markers[sorted_facets]
        )
        ds = ufl.Measure("ds", domain=self.mesh, subdomain_data=facet_tag)
        self.dGb = ds(1)
        self.dGt = ds(2)
        self.dGl = ds(3)
        self.dGr = ds(4)

    def initial_guess_Pg(self, x):
        """Function for interpolating initial guess for permeate pressure

        Parameters
        ----------
        x : np.array
            coordinates

        Returns
        -------
        float
            value of pressure at x
        """
        return self.P_gin - x[1]*(self.P_gin - self.P_out)

    def on_left(self, x):
        """Whether or not on feed inlet boundary"""
        return np.isclose(x[0], 0., atol=1e-10)

    def on_right(self, x):
        """Whether or not on feed exit boundary"""
        return np.isclose(x[0], 1.)

    def on_top(self, x):
        return np.isclose(x[1], 1.)

    def on_bottom(self, x):
        return np.isclose(x[1], 0., atol=1e-10)


class FlowCell(Base):
    def __init__(self, N: int = 10, k: int = 1, K_l=None,
                 K_g=None, P_w=0.28, P_out=0.1, P_gw=0.01,
                 R=None, petsc_options=None, varphi=1./10.):

        # assert that varphi is consistent with N
        int1 = int(N*varphi)
        assert abs(int1 - N*varphi) < np.finfo(float).eps, "phi/N inconsistent"
        self.h = 1./N
        self.k = k

        print("K_l: ", K_l)
        print("K_g: ", K_g)
        print("P_gw: ", P_gw)
        # defaults
        if K_g is None:
            K_g = ufl.Identity(2)
            K_ginv = ufl.Identity(2)
        elif isinstance(K_g, np.ndarray):
            K_ginv = as_matrix(np.linalg.inv(K_g))
            K_g = as_matrix(K_g)
        self.K_g = K_g
        self.K_ginv = K_ginv
        if K_l is None:
            K_l = ufl.Identity(2)
            K_linv = ufl.Identity(2)
        elif isinstance(K_l, np.ndarray):
            K_linv = as_matrix(np.linalg.inv(K_l))
            K_l = as_matrix(K_l)
        self.K_l = K_l
        self.K_linv = K_linv

        # mesh
        self.mesh = create_unit_square(MPI.COMM_WORLD, N, N,
                                       cell_type=CellType.quadrilateral)
        self.varphi = varphi
        self.dx = Measure("dx", domain=self.mesh)

        # define constants
        self.P_gin = Constant(self.mesh, default_scalar_type(P_w))
        self.P_w = Constant(self.mesh, default_scalar_type(P_w))
        self.P_out = Constant(self.mesh, default_scalar_type(P_out))
        self.P_gw = Constant(self.mesh, default_scalar_type(P_gw))
        self.vgm = VGM_Expressions(R=R)
        self.R = Constant(self.mesh, default_scalar_type(R))
        self.m = Constant(self.mesh, default_scalar_type(self.vgm.m))
        self.n = 1./(1. - self.m)

        # function spaces
        V = element("P", self.mesh.basix_cell(), self.k)
        V_el = mixed_element([V, V])
        self.V = functionspace(self.mesh, V_el)

        self.initialize_boundaries()
        self.n_y = unit_vector(1, 2)

        # discontinuous flux
        def in_active_region(x):
            return x[1] <= self.varphi

        def in_impermeable_region(x):
            return x[1] >= self.varphi

        self.indicator = Function(functionspace(self.mesh, ("DG", 0)))
        cells_active = locate_entities(self.mesh, self.mesh.topology.dim,
                                       in_active_region)
        cells_inactive = locate_entities(self.mesh, self.mesh.topology.dim,
                                         in_impermeable_region)

        self.indicator.x.array[cells_active] = np.full_like(
            cells_active, 1.0, dtype=default_scalar_type
            )
        self.indicator.x.array[cells_inactive] = np.full_like(
            cells_inactive, 0.0, dtype=default_scalar_type
            )

    def on_left_or_right(self, x):
        return np.logical_or(self.on_left(x), self.on_right(x))

    def on_left_or_right_or_top(self, x):
        return np.logical_or(self.on_top(x), self.on_left_or_right(x))

    def on_left_or_right_or_bottom(self, x):
        return np.logical_or(self.on_bottom(x), self.on_left_or_right(x))

    def zero_flux(self, x):
        """The liquid velocity on the left and right is zero"""
        return np.zeros((2, x.shape[1]))

    def initial_guess_saturation(self, x):
        """Function for interpolating initial guess for saturation

        Parameters
        ----------
        x : np.array
            coordinates

        Returns
        -------
        float
            value of saturation at x
        """
        return 0.99 - x[1]*0.3

    def _init_mixed(self):
        # function spaces
        self.petsc_options = {
            "ksp_type": "preonly",
            "ksp_monitor": None,
            "ksp_converged_reason": None,
            # "ksp_converged_reason": None,
            # "pc_type": "lu",
            "pc_type": "qr",
            # "pc_factor_mat_solver_type": "mumps",
        }
        H_el = element("Raviart-Thomas", self.mesh.basix_cell(), self.k)
        self.H = functionspace(self.mesh, H_el)

    def assemble_gas_problem(self, s, Pg):
        one = Constant(self.mesh, default_scalar_type(1.))

        Ug = TrialFunction(self.H)
        tau = TestFunction(self.H)

        Pg_x_lmg = Pg*lm_g(s, self.vgm.b, self.m)

        a1 = ufl.div(Ug)*ufl.div(tau)*self.dx
        l1 = self.indicator*ufl.div(tau)*(
            one - Pg
        )*self.dx
        a2 = ufl.dot(Ug, tau)*self.dx
        l2 = - Pg_x_lmg*ufl.dot(self.K_g*ufl.grad(Pg), tau)*self.dx

        self.Ug_problem = LinearProblem(
            a1 + a2, l1 + l2,
            petsc_options=self.petsc_options)

    def assemble_saturation_problem(self, Pc):
        """Assemble problem to calculate s(k+1),
        the dimensionless liquid pressure on the permeate side"""
        s = TrialFunction(self.V2)
        v = TestFunction(self.V2)

        s_expr = ufl.conditional(ufl.ge(Pc, 0.),
                                 (1. + (Pc/self.R)**self.n)**(-self.m),
                                 1.)
        a = s*v*self.dx
        L = s_expr*v*self.dx

        self.s_problem = LinearProblem(
            a, L,
            petsc_options=self.petsc_options)

    def assemble_liquid_problem(self, s, Pg):
        Ul = TrialFunction(self.H)
        tau = TestFunction(self.H)

        a_ = Constant(self.mesh, default_scalar_type(self.vgm.a))
        lm_l_ = lm_l_below_cut(s, a_, self.m)
        pc_p_ = p_c_prime_below_cut(s, self.R, self.m)

        a1 = ufl.div(Ul)*ufl.div(tau)*self.dx
        a2 = ufl.dot(Ul, tau)*self.dx
        l2 = - ufl.dot(lm_l_*self.K_l*(ufl.grad(Pg) - pc_p_*ufl.grad(s)),
                       tau)*self.dx

        self.Ul_problem = LinearProblem(
            a1 + a2, l2,
            petsc_options=self.petsc_options)

    def assemble(self):
        """Assemble Entire Problem"""
        one = Constant(self.mesh, default_scalar_type(1.))
        u = Function(self.V)
        s, Pg = ufl.split(u)
        v = TestFunction(self.V)
        v_s, v_g = ufl.split(v)

        V0 = self.V.sub(0)
        V_s, _ = V0.collapse()
        s_bc = Function(V_s)
        s_bc.interpolate(lambda x: 1. + x[1])
        dofs_D = locate_dofs_geometrical((V0, V_s), self.on_bottom)
        bc_s = dirichletbc(s_bc, dofs_D, V0)

        V1 = self.V.sub(1)
        V_g, _ = V1.collapse()
        P_bc2 = Function(V_g)
        P_bc2.interpolate(lambda x: self.P_gin + x[1]*(self.P_out - self.P_gin))
        dofs_D = locate_dofs_geometrical(
            (V1, V_g), lambda x: np.logical_or(self.on_bottom(x), self.on_top(x)))
        bc_g = dirichletbc(P_bc2, dofs_D, V1)

        # VGM model, cut
        ps = self.vgm.get_coeffs_lml()
        ps = [Constant(self.mesh, default_scalar_type(p_)) for p_ in ps]
        qs = self.vgm.get_coeffs_pc()
        qs = [Constant(self.mesh, default_scalar_type(q_)) for q_ in qs]
        sc = Constant(self.mesh, default_scalar_type(self.vgm.sc))
        a_ = Constant(self.mesh, default_scalar_type(self.vgm.a))
        cubic = ps[0] + ps[1]*s + ps[2]*s*s + ps[3]*s*s*s + ps[4]*s*s*s*s
        cubic2 = qs[0] + qs[1]*s + qs[2]*s*s + qs[3]*s*s*s + qs[4]*s*s*s*s + qs[5]*s*s*s*s*s
        lm_l_ = lm_l_below_cut(s, a_, self.m)
        pc_p_ = p_c_prime_below_cut(s, self.R, self.m)
        lm_l = ufl.conditional(ufl.le(s, sc), lm_l_, cubic)
        neg_dPcds_x_lml = ufl.conditional(ufl.le(s, sc),
                                          -lm_l_*pc_p_,
                                          cubic*cubic2)
        Pg_x_lmg = Pg*lm_g(s, self.vgm.b, self.m)

        # Brooks and Corey model
        # lm_l = s**(two/self.m + three)
        # lm_g = (one - s)*(one - s)*(one - s**(two/self.m + one))
        # neg_dPcds_x_lml = self.R/self.m*s**(one/self.m + two)
        # Pg_x_lmg = Pg*lm_g

        # simple
        # lm_l = 1. #s*s
        # lm_g = 1.  #(one - s)*(one - s)
        # neg_dPcds_x_lml = self.R
        # Pg_x_lmg = lm_g

        a_s = ufl.dot(
                self.K_l*(lm_l*ufl.grad(Pg)
                          + neg_dPcds_x_lml*ufl.grad(s)),
                ufl.grad(v_s)
                ) * self.dx - v_s*lm_l*dot(
                self.K_l*ufl.grad(Pg), self.n_y
                )*self.dGt
        # + self.P_gw*v_s*self.indicator/(Pg - self.P_gw)*self.dx
        # l_s = self.indicator*self.P_gw*v_s*self.dx

        a_g = ufl.dot(
            Pg_x_lmg*self.K_g*ufl.grad(Pg), ufl.grad(v_g)
        )*self.dx + self.indicator*Pg*v_g*self.dx
        l_g = self.indicator*v_g*self.dx

        snes_problem = NonlinearPDE_SNESProblem(a_s + a_g - l_g,
                                                u,
                                                bcs=[bc_s, bc_g])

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
            # "ksp_converged_reason": None,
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

        zero = Function(self.V)
        with zero.x.petsc_vec.localForm() as loc:
            loc.set(0.01)

        one = Function(self.V)
        with one.x.petsc_vec.localForm() as loc:
            loc.set(0.99)

        # self.snes_solver.setVariableBounds(zero.x.petsc_vec, one.x.petsc_vec)
        self.snes_solver.setConvergenceHistory()

    def compute_stream_info(self, s, Pg, k_l,
                            k_g, L, h, p_f, l_x,
                            mu_g, mu_l):
        ps = self.vgm.get_coeffs_lml()
        ps = [Constant(self.mesh, default_scalar_type(p_)) for p_ in ps]
        qs = self.vgm.get_coeffs_pc()
        qs = [Constant(self.mesh, default_scalar_type(q_)) for q_ in qs]
        sc = Constant(self.mesh, default_scalar_type(self.vgm.sc))
        a_ = Constant(self.mesh, default_scalar_type(self.vgm.a))
        cubic = ps[0] + ps[1]*s + ps[2]*s*s + ps[3]*s*s*s + ps[4]*s*s*s*s
        cubic2 = qs[0] + qs[1]*s + qs[2]*s*s + qs[3]*s*s*s + qs[4]*s*s*s*s + qs[5]*s*s*s*s*s
        lm_l_ = lm_l_below_cut(s, a_, self.m)
        lm_l = ufl.conditional(ufl.le(s, sc), lm_l_, cubic)
        pc_p_ = p_c_prime_below_cut(s, self.R, self.m)
        neg_dPcds_x_lml = ufl.conditional(ufl.le(s, sc),
                                          -lm_l_*pc_p_,
                                          cubic*cubic2)

        k_g = as_matrix(k_g)
        L = as_matrix(L)
        k_l = as_matrix(k_l)

        Vg = ufl.dot(
            lm_g(s, self.vgm.b, self.vgm.m)*k_g*L*ufl.grad(Pg), self.n_y
        )
        Vl = ufl.dot(
            k_l*L*(lm_l*ufl.grad(Pg) + neg_dPcds_x_lml*ufl.grad(s)),
            self.n_y
        )

        self.Vg_out = -h*p_f*l_x/mu_g*assemble_scalar(form(Vg*self.dGt))
        self.Vl_out = -h*p_f*l_x/mu_l*assemble_scalar(form(Vl*self.dGt))
        self.s_out = assemble_scalar(form(s*self.dGt))
        self.Vg_bot = -h*p_f*l_x/mu_g*assemble_scalar(form(Vg*self.dGb))
        self.Vl_bot = -h*p_f*l_x/mu_l*assemble_scalar(form(Vl*self.dGb))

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
        Pg.interpolate(lambda x: self.P_gin - x[1]*(self.P_gin - self.P_out))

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
        self.assemble_gas_problem(s, Pg)
        self.assemble_liquid_problem(s, Pg)

        Ug = self.Ug_problem.solve()
        Ul = self.Ul_problem.solve()

        return Ug, Ul

    def compute_stream_info_mixed(self, Ug, Ul,
                                  L, p_f, l_x, pi):
        L_inv = as_matrix(np.linalg.inv(L))

        Vg = ufl.dot(L_inv*Ug, self.n_y)
        Vl = ufl.dot(L_inv*Ul, self.n_y)

        self.Vg_out = p_f*l_x*pi*assemble_scalar(form(Vg*self.dGt))
        self.Vl_out = p_f*l_x*pi*assemble_scalar(form(Vl*self.dGt))
