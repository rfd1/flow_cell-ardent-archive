"""Legacy 2D DOLFINx solver retained for historical reference.

This module is not part of the active memo submission path. Use
``flowcell_2d.memo_flow_cell`` for active workflows and
``flowcell_2d.flow_cell_2d_petsc`` for memo-faithful validation.
"""

from pathlib import Path

import numpy as np
from dolfinx.fem import (Function, functionspace, Expression,
                         dirichletbc, locate_dofs_geometrical,
                         Constant, assemble_scalar, form,
                         locate_dofs_topological)
from dolfinx.fem.petsc import LinearProblem, create_matrix
from dolfinx.la import create_petsc_vector
from flowcell_2d.NonlinearProblems import NonlinearPDE_SNESProblem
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
from flowcell_2d.units import (inches_to_meters, celcius_to_kelvin,
                       psig_to_Pa, mil_to_meters, R_SI_UNITS,
                       GPU_to_SI, bar_to_Pa)
from flowcell_2d.van_genuchten_m import VGM_Expressions, lm_l_below_cut, lm_g, p_c_prime_below_cut
from flowcell_2d.paths import MESH_ARTIFACTS_DIR, ensure_dir


def get_default_matrix(K):
    if K is None:
        return ufl.Identity(2)
    elif isinstance(K, np.ndarray):
        return ufl.as_matrix(K)
    else:
        raise Exception("Type {} not accounted for in K".format(type(K)))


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


def make_gmsh_structured(N):
    # assert that N is divisible by 2
    import gmsh
    from dolfinx.io import gmshio
    gmsh.initialize()
    gdim = 2
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0

    # gmsh.option.setNumber("General.Terminal", 0)  # to disable meshing info
    gmsh.model.add("Model")

    markers = {}

    z = 0

    # We start by defining some points and some lines.
    # To make the code shorter we
    # can redefine a namespace:
    factory = gmsh.model.occ
    factory.addPoint(0., 1., z, tag=1)
    factory.addPoint(1., 1., z, tag=2)
    top = factory.addLine(1, 2)
    factory.addPoint(1., 0., z, tag=3)
    right = factory.addLine(2, 3)
    factory.addPoint(0., 0., z, tag=4)
    bottom = factory.addLine(3, 4)
    left = factory.addLine(4, 1)

    markers['top'] = top
    markers['right'] = right
    markers['bottom'] = bottom
    markers['left'] = left

    loop_fluid = factory.addCurveLoop([top, right, bottom, left])
    markers['fluid'] = factory.addPlaneSurface([loop_fluid])

    factory.synchronize()

    key = 'fluid'
    gmsh.model.addPhysicalGroup(2, [markers[key]], markers[key])
    gmsh.model.setPhysicalName(2, markers[key], key)

    # for key in ('permeate_inflow', 'permeate_outflow', 'feed_outflow', 'left'):
    for key in ('left', 'right', 'bottom', 'top'):  # cant use perm out because same as left
        gmsh.model.addPhysicalGroup(1, [markers[key]], markers[key])
        gmsh.model.setPhysicalName(1, markers[key], key)

    gmsh.model.mesh.setTransfiniteCurve(top, N + 1)
    gmsh.model.mesh.setTransfiniteCurve(right, N + 1)
    gmsh.model.mesh.setTransfiniteCurve(bottom, N + 1)
    gmsh.model.mesh.setTransfiniteCurve(left, N + 1)
    gmsh.model.mesh.setTransfiniteSurface(markers['fluid'], "Left", [1, 2, 3, 4])

    gmsh.model.mesh.setRecombine(2, markers['fluid'])
    gmsh.model.mesh.generate(gdim)
    types, tags, _ = gmsh.model.mesh.getElements(dim=2) # 2D elements only
    h = 100
    for tag in tags:
        qual = gmsh.model.mesh.getElementQualities(tag, qualityName="minEdge")
        smallest_diameter, t = max(zip(qual, tag))
        if smallest_diameter < h:
            h = smallest_diameter

    domain, cells, facets = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, model_rank, gdim=gdim,
    )

    gmsh.finalize()
    return (domain, cells, facets, markers, h)


def make_gmsh_unstructured(N, phi, r=2., num_refinements=0, output_dir=None):
    # N is the number of elements in the active layer along the y-direction
    import gmsh
    from dolfinx.io import gmshio, XDMFFile
    gmsh.initialize()
    gdim = 2
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0

    # gmsh.option.setNumber("General.Terminal", 0)  # to disable meshing info
    gmsh.model.add("Model")

    markers = {}

    z = 0

    # first define top fluid
    factory = gmsh.model.occ
    factory.addPoint(0., phi, z, tag=1)
    factory.addPoint(0., 1., z, tag=2)
    top_left = factory.addLine(1, 2)
    factory.addPoint(1., 1., z, tag=3)
    top_top = factory.addLine(2, 3)
    factory.addPoint(1., phi, z, tag=4)
    top_right = factory.addLine(3, 4)
    top_bottom = factory.addLine(4, 1)

    loop_top_fluid = factory.addCurveLoop([top_top, top_right, top_bottom, top_left])
    markers['top_fluid'] = factory.addPlaneSurface([loop_top_fluid])

    markers['top'] = top_top

    # make bottom fluid
    factory.addPoint(0., 0., z, tag=5)
    bot_left = factory.addLine(5, 1)
    factory.addPoint(1., 0., z, tag=6)
    bot_right = factory.addLine(4, 6)
    bot_bot = factory.addLine(6, 5)

    loop_bot_fluid = factory.addCurveLoop([top_bottom, bot_right, bot_bot, bot_left])
    markers['bot_fluid'] = factory.addPlaneSurface([loop_bot_fluid])
    markers['bottom'] = bot_bot

    factory.synchronize()

    for key in ('top_fluid', 'bot_fluid'):
        gmsh.model.addPhysicalGroup(2, [markers[key]], markers[key])
        gmsh.model.setPhysicalName(2, markers[key], key)

    # for key in ('permeate_inflow', 'permeate_outflow', 'feed_outflow', 'left'):
    markers['left'] = gmsh.model.addPhysicalGroup(1, [top_left, bot_left])
    gmsh.model.setPhysicalName(1, markers['left'], 'left')
    markers['right'] = gmsh.model.addPhysicalGroup(1, [top_right, bot_right])
    gmsh.model.setPhysicalName(1, markers['right'], 'right')
    for key in ('bottom', 'top'):  # cant use perm out because same as left
        markers[key] = gmsh.model.addPhysicalGroup(1, [markers[key]], markers[key])
        gmsh.model.setPhysicalName(1, markers[key], key)

    # length of last element in y-direction
    h_inf = phi*(1. - r)/(1. - r**N)*r**(N-1)

    N2 = 10
    def fun(x):
        return (h_inf - (1-phi)*(1. - x)/(1 - x**N2))**2
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(fun, bounds=(1., 2.), method='bounded')
    assert res.success, "Unsuccessful minimum"

    r2 = res.x

    Nx = N + N2

    gmsh.model.mesh.setTransfiniteCurve(top_top, Nx + 1)
    gmsh.model.mesh.setTransfiniteCurve(top_right, N2 + 1, "Progression", -r2)
    gmsh.model.mesh.setTransfiniteCurve(top_bottom, Nx + 1)
    gmsh.model.mesh.setTransfiniteCurve(top_left, N2 + 1, "Progression", r2)
    gmsh.model.mesh.setTransfiniteSurface(markers['top_fluid'], "Left", [1, 2, 3, 4])

    gmsh.model.mesh.setTransfiniteCurve(bot_left, N + 1, "Progression", r)
    gmsh.model.mesh.setTransfiniteCurve(bot_right, N + 1, "Progression", -r)
    gmsh.model.mesh.setTransfiniteCurve(bot_bot, Nx + 1)
    gmsh.model.mesh.setTransfiniteSurface(markers['bot_fluid'], "Left")

    gmsh.model.mesh.setRecombine(2, markers['top_fluid'])
    gmsh.model.mesh.setRecombine(2, markers['bot_fluid'])
    gmsh.model.mesh.generate(gdim)
    if num_refinements > 0:
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
    for i in range(num_refinements):
        # each refinement cuts each rectangle into 4 smaller rectangles,
        # bisecting by the midpoint
        gmsh.model.mesh.refine()

    types, tags, _ = gmsh.model.mesh.getElements(dim=2) # 2D elements only
    h = 100
    for tag in tags:
        qual = gmsh.model.mesh.getElementQualities(tag, qualityName="minEdge")
        smallest_diameter, t = min(zip(qual, tag))
        if smallest_diameter < h:
            h = smallest_diameter

    print(h, phi*(1. - r)/(1. - r**N)/2**num_refinements)
    domain, cells, facets = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, model_rank, gdim=gdim,
    )
    gmsh.finalize()

    output_dir = ensure_dir(MESH_ARTIFACTS_DIR if output_dir is None else output_dir)
    mesh_file = output_dir / "unstructured-mesh.xdmf"
    with XDMFFile(domain.comm, str(mesh_file), 'w') as file:
        # domain.topology.create_connectivity(1, 2)
        file.write_mesh(domain)
        # if cells is not None:
        #     file.write_meshtags(
        #         cells,
        #         domain.geometry,
        #         geometry_xpath=f"/Xdmf/Domain/Grid[@Name='{name}']/Geometry",
        #     )
        # if facets is not None:
        #     file.write_meshtags(
        #         facets,
        #         domain.geometry,
        #         geometry_xpath=f"/Xdmf/Domain/Grid[@Name='{name}']/Geometry",
        #     

    return (domain, cells, facets, markers, h)


class Parameters:
    def __init__(self, p_f__psig=140., p_w__psig=38.,
                 p_out__psig=0., r_bar=0.0990, m=0.59,
                 a=0.5, b=0.5):
        self.l_x = inches_to_meters(3.)
        self.l_y = inches_to_meters(30.)
        self.h = 2.*mil_to_meters(12.)  # NOTE: really decreases with inc. p_f
        self.k_l = np.array([
            [1.75e-10, 0.],
            [0., 1.04e-10]
        ])
        beta = self.k_l[0, 0]/self.k_l[1, 1]
        self.k_g = np.zeros((2, 2))
        # self.k_g[1, 1] = 9.028e-11
        # self.k_g[0, 0] = beta*self.k_g[1, 1]
        self.k_g[:, :] = self.k_l[:, :]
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
        self.p_out = psig_to_Pa(p_out__psig)
        self.p_gw = get_p_wg(self.T)

        self.is_scaled = False

    def estimate__grad_cgw(self):
        """Estimate the gradient of the water concentration in the gas phase"""
        return self.p_gw/self.p_out*(
            np.log(self.p_w) - np.log(self.p_out)
        )/self.l_y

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
                            'P_out', 'K_l', 'K_g', 'R', 'm',
                            'a', 'b']}


class FlowCell:
    def __init__(self, N: int = 10, k: int = 1, K_l=None,
                 K_g=None, P_w=0.28, P_out=0.1, P_gw=0.01,
                 R=0.0089, petsc_options=None, varphi=1./10.,
                 structured=True, num_refinements=0, m=0.59,
                 a=0.5, b=0.5, mesh_output_dir=None):

        # assert that varphi is consistent with N
        self.k = k

        self.K_g = get_default_matrix(K_g)
        self.K_l = get_default_matrix(K_l)

        # mesh
        self.varphi = varphi
        mesh_output_dir = mesh_output_dir if mesh_output_dir is not None else MESH_ARTIFACTS_DIR
        if structured:
            int1 = int(N*varphi)
            assert abs(int1 - N*varphi) < np.finfo(float).eps, "phi/N inconsistent"
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_structured(N)
        else:
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_unstructured(
                 N, varphi, r=1.3, num_refinements=num_refinements, output_dir=mesh_output_dir)
        self.dx = Measure("dx", domain=self.mesh, subdomain_data=self.ct)
        ds = Measure("ds", domain=self.mesh, subdomain_data=self.ft)
        self.dGt = ds(self.markers['top'])
        self.dGr = ds(self.markers['right'])
        self.dGb = ds(self.markers['bottom'])
        self.dGl = ds(self.markers['left'])

        # define constants
        self.P_gin = Constant(self.mesh, default_scalar_type(P_w))
        self.P_w = Constant(self.mesh, default_scalar_type(P_w))
        self.P_out = Constant(self.mesh, default_scalar_type(P_out))
        self.P_gw = Constant(self.mesh, default_scalar_type(P_gw))
        self.R = Constant(self.mesh, default_scalar_type(R))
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
        self.a = Constant(self.mesh, default_scalar_type(self.vgm.a))
        self.b = Constant(self.mesh, default_scalar_type(self.vgm.b))

        # function spaces
        self.V = functionspace(self.mesh, ("CG", self.k, (2,)))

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
        self.H = functionspace(self.mesh, ("Raviart-Thomas", self.k))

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
        s_bc.interpolate(lambda x: 1. + x[1])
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
        P_bc3.x.array[:] = self.P_out.value
        dofs_3 = locate_dofs_topological(
            (V1,  V_g), self.mesh.topology.dim - 1,
            self.ft.find(self.markers['top']))
        bc_g2 = dirichletbc(P_bc3, dofs_3, V1)

        # VGM model, cut
        lm_l__bar, D = self.get_lmlbar_and_D(s)
        Pg_x_lmg = Pg*lm_g(s, self.b, self.m)

        a_g = ufl.dot(Pg_x_lmg*self.K_g*ufl.grad(Pg), ufl.grad(v_g))*self.dx
        a_g -= self.indicator*(Pg/(Pg - self.P_gw) - Pg)*v_g*self.dx

        a_s = ufl.dot(self.K_l*(lm_l__bar*ufl.grad(Pg) + D*ufl.grad(s)), ufl.grad(v_s)) * self.dx
        a_s -= v_s*lm_l__bar*dot(self.K_l*ufl.grad(Pg), self.n_y)*self.dGt
        a_s += self.P_gw*v_s*self.indicator/(Pg - self.P_gw)*self.dx
        l_s = self.indicator*self.P_gw*v_s*self.dx

        snes_problem = NonlinearPDE_SNESProblem(a_g + a_s - l_s,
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
        lm_l__bar, D = self.get_lmlbar_and_D(s)
        Pg_x_lmg = Pg*lm_g(s, self.b, self.m)
        Ug = -Pg_x_lmg*self.K_g*ufl.grad(Pg)
        Ul = -self.K_l*(lm_l__bar*ufl.grad(Pg) + D*ufl.grad(s))
        self.Eg = assemble_scalar(form(ufl.dot(Ug, self.n_y)*self.dGt))
        gas_going_in = assemble_scalar(form(
            self.indicator*(Pg/(Pg - self.P_gw) - Pg)*self.dx
        ))
        self.Eg -= gas_going_in
        self.Eg /= gas_going_in
        Ulin = assemble_scalar(form(ufl.dot(Ul, self.n_y)*self.dGt))
        self.El = Ulin
        self.El -= assemble_scalar(form(ufl.dot(Ul, self.n_y)*self.dGb))
        self.El += assemble_scalar(form(
            self.indicator*(self.P_gw/(Pg - self.P_gw) - self.P_gw)*self.dx
        ))
        self.El /= Ulin

    def compute_stream_info(self, s, Pg, k_l,
                            k_g, L, h, p_f, l_x,
                            mu_g, mu_l):
        lm_l__bar, D = self.get_lmlbar_and_D(s)

        k_g = as_matrix(k_g)
        L = as_matrix(L)
        k_l = as_matrix(k_l)

        Vg = ufl.dot(
            lm_g(s, self.b, self.m)*k_g*L*ufl.grad(Pg), self.n_y
        )
        Vl = ufl.dot(
            k_l*L*(lm_l__bar*ufl.grad(Pg) + D*ufl.grad(s)),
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
