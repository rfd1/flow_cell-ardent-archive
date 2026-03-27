"""Test hand-coaded Gateaux derivative of a function.
This is a test for the hand-coded Gateaux derivative of a function.
Compare to ufl.derivative"""


import numpy as np
from dolfinx.fem.petsc import create_matrix, assemble_matrix
from dolfinx.fem import functionspace
from dolfinx import fem
from dolfinx import default_scalar_type
import ufl
from mpi4py import MPI
from dolfinx import mesh


def get_scipy_csr_from_petsc(petsc_mat):
    """
    Convert a PETSc matrix to a scipy.sparse.csr_matrix.
    Parameters
    ----------
    petsc_mat : PETSc.Mat
        The PETSc matrix to convert.
    Returns
    -------
    scipy.sparse.csr_matrix
        The converted scipy sparse matrix.
    """
    import scipy.sparse as sp

    # Get the CSR data from the PETSc matrix
    indptr, indices, data = petsc_mat.getValuesCSR()

    # Get the dimensions of the PETSc matrix
    m, n = petsc_mat.getSize()

    return sp.csr_matrix((data, indices, indptr), shape=(m, n))


def test_linear():
    domain = mesh.create_unit_interval(MPI.COMM_WORLD, 10)
    V = functionspace(domain, ("Lagrange", 1))

    u = fem.Function(V)
    f = fem.Constant(domain, default_scalar_type(-6))
    u.x.array[:] = 1.0  # Set initial guess

    v = ufl.TestFunction(V)

    F = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx - f * v * ufl.dx
    du = ufl.TrialFunction(V)
    derivative = fem.form(ufl.derivative(F, u, du))
    J1 = create_matrix(derivative)

    u2 = ufl.TrialFunction(V)
    a2 = ufl.inner(ufl.grad(u2), ufl.grad(v)) * ufl.dx
    a2_form = fem.form(a2)
    J2 = create_matrix(a2_form)

    # assemble the Jacobian matrices
    J1.zeroEntries()
    assemble_matrix(J1, fem.form(derivative))
    J1.assemble()
    J2.zeroEntries()
    assemble_matrix(J2, a2_form)
    J2.assemble()

    J1_scipy = get_scipy_csr_from_petsc(J1)
    J2_scipy = get_scipy_csr_from_petsc(J2)
    np.testing.assert_array_almost_equal(
        J1_scipy.data, J2_scipy.data, decimal=20, verbose=True)


def test_nonlinear():
    domain = mesh.create_unit_interval(MPI.COMM_WORLD, 10)
    V = functionspace(domain, ("Lagrange", 1))

    u = fem.Function(V)
    f = fem.Constant(domain, default_scalar_type(-6))
    u.x.array[:] = 1.0  # Set initial guess

    v = ufl.TestFunction(V)

    F = ufl.inner(u*ufl.grad(u), ufl.grad(v)) * ufl.dx - f * v * ufl.dx
    du = ufl.TrialFunction(V)
    derivative = fem.form(ufl.derivative(F, u, du))
    J1 = create_matrix(derivative)

    u2 = ufl.TrialFunction(V)
    a2 = ufl.inner(u2*ufl.grad(u) + u*ufl.grad(u2), ufl.grad(v)) * ufl.dx
    a2_form = fem.form(a2)
    J2 = create_matrix(a2_form)

    # assemble the Jacobian matrices
    J1.zeroEntries()
    assemble_matrix(J1, fem.form(derivative))
    J1.assemble()
    J2.zeroEntries()
    assemble_matrix(J2, a2_form)
    J2.assemble()

    J1_scipy = get_scipy_csr_from_petsc(J1)
    J2_scipy = get_scipy_csr_from_petsc(J2)
    np.testing.assert_array_almost_equal(
        J1_scipy.data, J2_scipy.data, decimal=20, verbose=True)


if __name__ == "__main__":
    test_linear()
    test_nonlinear()
