"""Unit tests for interpolation-based error helpers."""

from flowcell_1d.error import error_L2nodal_refined
import numpy as np
from dolfinx.mesh import create_unit_square, CellType
from dolfinx.fem import functionspace, Function
from mpi4py import MPI


def _test_nodal(cell_type=CellType.triangle, k=1):
    msh1 = create_unit_square(MPI.COMM_WORLD, 2, 2, cell_type=cell_type)
    msh2 = create_unit_square(MPI.COMM_WORLD, 4, 4, cell_type=cell_type)
    V1 = functionspace(msh1, ("CG", k))
    V2 = functionspace(msh2, ("CG", k))

    u = Function(V1)
    v = Function(V2)
    u.interpolate(lambda x: x[0] * x[1])
    v.interpolate(lambda x: x[0] * x[1])

    E = error_L2nodal_refined(u, v, ord=None)
    assert E < np.sqrt(np.finfo(np.float64).eps), "Error = {},  too large".format(E)
    E = error_L2nodal_refined(u, v, ord=np.inf)
    assert E < np.sqrt(np.finfo(np.float64).eps), "Error = {},  too large".format(E)


def test_nodal():
    _test_nodal(CellType.triangle, 1)
    _test_nodal(CellType.quadrilateral, 1)
    _test_nodal(CellType.triangle, 2)
    _test_nodal(CellType.quadrilateral, 2)


if __name__ == "__main__":
    test_nodal()
