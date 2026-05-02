"""Legacy gas-only model retained for historical reference."""

import numpy as np
from petsc4py import PETSc
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx import default_real_type
from dolfinx.fem.petsc import LinearProblem
import ufl
from basix.ufl import element, mixed_element
from flowcell_1d.flow_cell import make_gmsh_structured, make_gmsh_unstructured
from flowcell_1d.paths import MESH_ARTIFACTS_DIR


class VaporOnly:
    def __init__(self, N: int, P_out: float = 0.1,
                 Kg_xx=1., Kg_yy=1., k: int = 1, structured=False,
                 varphi=0.10, num_refinements=0, mesh_output_dir=None):
        """Note: flow is always along y direction"""

        # mesh
        self.varphi = varphi
        mesh_output_dir = mesh_output_dir if mesh_output_dir is not None else MESH_ARTIFACTS_DIR
        if structured:
            int1 = int(N*varphi)
            assert abs(int1 - N*varphi) < np.finfo(float).eps, "phi/N inconsistent"
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_structured(N, output_dir=mesh_output_dir)
        else:
            (self.mesh, self.ct,
             self.ft, self.markers, self.h) = make_gmsh_unstructured(
                 N,
                 varphi,
                 r=1.3,
                 num_refinements=num_refinements,
                 output_dir=mesh_output_dir,
             )

        H_el = element("RT", self.mesh.basix_cell(), k,
                       dtype=default_real_type)
        Q_el = element("DG", self.mesh.basix_cell(), k - 1,
                       dtype=default_real_type)
        Q2_el = element("DG", self.mesh.basix_cell(), k - 1,
                        dtype=default_real_type, shape=(2,))
        V_el = mixed_element([Q_el, Q2_el, H_el])
        self.V = fem.functionspace(self.mesh, V_el)
        self.Q = fem.functionspace(self.mesh, Q_el)

        self.n_x = ufl.unit_vector(0, 2)
        self.n_y = ufl.unit_vector(1, 2)
        self.dx = ufl.Measure("dx", domain=self.mesh, subdomain_data=self.ct)
        ds = ufl.Measure("ds", domain=self.mesh, subdomain_data=self.ft)
        self.dGt = ds(self.markers['top'])
        self.dGr = ds(self.markers['right'])
        self.dGb = ds(self.markers['bottom'])
        self.dGl = ds(self.markers['left'])

        # define constants
        K_g = PETSc.ScalarType(((Kg_xx, 0), (0, Kg_yy)))
        self.K_g = fem.Constant(self.mesh, K_g)
        self.P_out = fem.Constant(self.mesh, default_real_type(P_out))

        # discontinuous flux
        def in_active_region(x):
            return x[1] <= self.varphi

        def in_impermeable_region(x):
            return x[1] >= self.varphi

        self.indicator = fem.Function(fem.functionspace(self.mesh, ("DG", 0)))
        cells_active = mesh.locate_entities(
            self.mesh, self.mesh.topology.dim, in_active_region)
        cells_inactive = mesh.locate_entities(
            self.mesh, self.mesh.topology.dim, in_impermeable_region)

        self.indicator.x.array[cells_active] = np.full_like(
            cells_active, 1.0, dtype=default_real_type
            )
        self.indicator.x.array[cells_inactive] = np.full_like(
            cells_inactive, 0.0, dtype=default_real_type
            )

        # Set up initial guess
        self.Pg_old = fem.Function(self.Q)
        self.Pg_old.interpolate(lambda x: self.P_out + 0.1*(1. - x[1]))

    def assemble(self, petsc_options=None):
        if petsc_options is None:
            petsc_options = {
                "ksp_type": "preonly",
                "ksp_monitor": None,
                "ksp_converged_reason": None,
                "pc_type": "qr",
                # "pc_factor_mat_solver_type": "mumps",
                }

        def b_(p_, v_, U_):
            return p_*ufl.div(U_)*ufl.dx - ufl.dot(v_, U_)*ufl.dx

        (Pg, V, U) = ufl.TrialFunctions(self.V)
        (p, v, tau) = ufl.TestFunctions(self.V)

        a = self.indicator*Pg*p*ufl.dx
        a += ufl.dot(self.Pg_old*ufl.dot(self.K_g, V), v) * ufl.dx
        b = b_(p, v, U)
        b_t = b_(Pg, V, tau)

        F = self.indicator*p*ufl.dx
        G = self.P_out*ufl.dot(tau, self.n_y)*self.dGt

        V2 = self.V.sub(2)
        fdim = self.mesh.topology.dim - 1
        H, _ = V2.collapse()

        facets_left = self.ft.find(self.markers['left'])
        facets_bottom = self.ft.find(self.markers['bottom'])
        facets_right = self.ft.find(self.markers['right'])
        facets_lbr = np.array(sorted(
            facets_left.tolist()
            + facets_bottom.tolist()
            + facets_right.tolist()
        ))

        dofs_wall = fem.locate_dofs_topological((V2, H), fdim, facets_lbr)

        f_h1 = fem.Function(H)
        f_h1.interpolate(lambda x: np.zeros((2, x.shape[1])))
        bc = fem.dirichletbc(f_h1, dofs_wall, V2)

        self.problem = LinearProblem(
            a + b + b_t, F + G, bcs=[bc], petsc_options=petsc_options)

    def calculate_exit_flowrate(self, U, lx, ly, pi, pf):
        n = self.n_y
        dG = self.dGt
        # Uy = fem.ufl.dot(U, n)

        result = fem.assemble_scalar(fem.form(ufl.dot(U, n)*dG))

        return result*lx*ly*pi*pf  # mol/s

    def calculate_bottom_pressure(self, P):
        dG = self.dGb
        return fem.assemble_scalar(fem.form(P*dG))

    def solve(self, tol=1e-8, max_iter=100):
        """Solve the flow problem."""
        V_Q, subset_Pg = self.V.sub(0).collapse()

        dPg = fem.Function(self.Q)
        dPg2 = fem.form(dPg*dPg*ufl.dx)

        error = 100.
        self.num_iter = 0

        while (error > tol) and (max_iter > self.num_iter):
            solution = self.problem.solve()
            Pg, V, U = solution.split()

            dPg.x.array[:] = Pg.x.array[subset_Pg] - self.Pg_old.x.array[:]
            error = np.sqrt(fem.assemble_scalar(dPg2))
            self.num_iter += 1

            if MPI.COMM_WORLD.rank == 0:
                print(f"Error: {error:.4e}, Iteration: {self.num_iter}")

            self.Pg_old.x.array[:] += dPg.x.array[:]

        return solution
