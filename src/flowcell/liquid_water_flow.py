"""Liquid-water-only flow model used for reduced convergence studies."""

import numpy as np
from petsc4py import PETSc
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx import default_real_type
from dolfinx.fem.petsc import LinearProblem
import ufl
from basix.ufl import element, mixed_element


class LiquidWater:
    def __init__(self, N: int, P_w: float = 0.5, P_out: float = 0.1,
                 Kl_xx=1., Kl_yy=1., flow_along_y_direction=True,
                 k: int = 1):
        self.mesh = mesh.create_unit_square(
            MPI.COMM_WORLD, N, N, cell_type=mesh.CellType.quadrilateral)

        self.flow_along_y_direction = flow_along_y_direction

        K_linv = PETSc.ScalarType(((1 / Kl_xx, 0), (0, 1 / Kl_yy)))
        self.K_linv = fem.Constant(self.mesh, K_linv)
        self.P_w = fem.Constant(self.mesh, default_real_type(P_w))
        self.P_out = fem.Constant(self.mesh, default_real_type(P_out))

        H_el = element("RT", self.mesh.basix_cell(), k,
                       dtype=default_real_type)
        Q_el = element("DG", self.mesh.basix_cell(), k - 1,
                       dtype=default_real_type)
        V_el = mixed_element([H_el, Q_el])
        self.V = fem.functionspace(self.mesh, V_el)

        self.n_x = ufl.unit_vector(0, 2)
        self.n_y = ufl.unit_vector(1, 2)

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
            facets = mesh.locate_entities(self.mesh, fdim, locator)
            facet_indices.append(facets)
            facet_markers.append(np.full_like(facets, marker))
        facet_indices = np.hstack(facet_indices).astype(np.int32)
        facet_markers = np.hstack(facet_markers).astype(np.int32)
        sorted_facets = np.argsort(facet_indices)
        facet_tag = mesh.meshtags(
            self.mesh, fdim,
            facet_indices[sorted_facets],
            facet_markers[sorted_facets]
        )
        ds = ufl.Measure("ds", domain=self.mesh, subdomain_data=facet_tag)
        self.dGb = ds(1)
        self.dGt = ds(2)
        self.dGl = ds(3)
        self.dGr = ds(4)

    def assemble(self, petsc_options=None):
        if petsc_options is None:
            petsc_options = {
                "ksp_type": "preonly",
                "ksp_monitor": None,
                "ksp_converged_reason": None,
                "pc_type": "qr",
                # "pc_factor_mat_solver_type": "mumps",
                }
        self.initialize_boundaries()
        (U, p) = ufl.TrialFunctions(self.V)
        (tau, q) = ufl.TestFunctions(self.V)

        a = ufl.dot(ufl.dot(self.K_linv, U), tau) * ufl.dx
        b_1 = p*ufl.div(tau)*ufl.dx
        b_2 = q*ufl.div(U)*ufl.dx

        if self.flow_along_y_direction:
            L = self.P_w*ufl.dot(tau, self.n_y)*self.dGb
            L -= self.P_out*ufl.dot(tau, self.n_y)*self.dGt
        else:
            L = self.P_w*ufl.dot(tau, self.n_x)*self.dGl
            L -= self.P_out*ufl.dot(tau, self.n_x)*self.dGr

        V0 = self.V.sub(0)
        fdim = self.mesh.topology.dim - 1
        H, _ = V0.collapse()
        if self.flow_along_y_direction:
            facets = mesh.locate_entities_boundary(
                self.mesh, fdim,
                lambda x: np.logical_or(self.on_left(x), self.on_right(x))
            )
        else:
            facets = mesh.locate_entities_boundary(
                self.mesh, fdim,
                lambda x: np.logical_or(self.on_bottom(x), self.on_top(x))
            )
        dofs_wall = fem.locate_dofs_topological((V0, H), fdim, facets)

        def f1(x):
            values = np.zeros((2, x.shape[1]))
            values[1, :] = np.sin(5 * x[0])
            return values

        f_h1 = fem.Function(H)
        f_h1.interpolate(lambda x: np.zeros((2, x.shape[1])))
        bc = fem.dirichletbc(f_h1, dofs_wall, V0)

        self.problem = LinearProblem(
            a - b_1 + b_2, L, bcs=[bc], petsc_options=petsc_options)

    def calculate_exit_flowrate(self, U):
        n = self.n_y if self.flow_along_y_direction else self.n_x
        dG = self.dGt if self.flow_along_y_direction else self.dGr

        result = fem.assemble_scalar(fem.form(ufl.dot(U, n)*dG))

        Kinv_dot_n = 1./self.K_linv.value[1, 1] if self.flow_along_y_direction else 1./self.K_linv.value[0, 0]
        estimation = Kinv_dot_n * (self.P_w.value - self.P_out.value)
        print(result, estimation)

        return result
