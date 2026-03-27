#!/usr/bin/env python3
"""Validate that the active DOLFINx/PETSc runtime is truly float64."""

from __future__ import annotations

import argparse
import sys

import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc

import basix.ufl
import dolfinx
from dolfinx import fem, mesh


def _dtype_name(dtype) -> str:
    return np.dtype(dtype).name


def _assert_float64_runtime() -> None:
    checks = {
        "PETSc.ScalarType": PETSc.ScalarType,
        "PETSc.RealType": PETSc.RealType,
        "dolfinx.default_scalar_type": dolfinx.default_scalar_type,
        "dolfinx.default_real_type": dolfinx.default_real_type,
    }
    mismatches = {
        name: _dtype_name(dtype)
        for name, dtype in checks.items()
        if np.dtype(dtype) != np.dtype(np.float64)
    }
    if mismatches:
        message = ", ".join(f"{name}={value}" for name, value in sorted(mismatches.items()))
        raise RuntimeError(f"Expected a float64 DOLFINx/PETSc runtime, but found {message}")


def _probe_multiphenics_matrix() -> None:
    import multiphenicsx.fem
    import multiphenicsx.fem.petsc

    coordinate_element = basix.ufl.element(
        "Lagrange",
        "triangle",
        1,
        shape=(2,),
        dtype=np.float64,
    )
    domain = ufl.Mesh(coordinate_element)
    coordinates = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cells = np.array([[0, 1, 2]], dtype=np.int64)
    msh = mesh.create_mesh(MPI.COMM_SELF, cells, domain, coordinates)
    space = fem.functionspace(msh, ("DG", 0))
    dofs = np.arange(
        space.dofmap.index_map.size_local + space.dofmap.index_map.num_ghosts,
        dtype=np.int32,
    )
    restriction = multiphenicsx.fem.DofMapRestriction(space.dofmap, dofs)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    form = fem.form(ufl.inner(trial, test) * ufl.dx, dtype=np.float64)
    matrix = multiphenicsx.fem.petsc.create_matrix(
        [[form]],
        kind="mpi",
        restriction=([restriction], [restriction]),
    )
    matrix.zeroEntries()
    multiphenicsx.fem.petsc.assemble_matrix(
        matrix,
        [[form]],
        [],
        restriction=([restriction], [restriction]),
    )
    matrix.assemble()
    if matrix.getSize() != (1, 1):
        raise RuntimeError(f"Unexpected multiphenics probe matrix shape: {matrix.getSize()}")
    if matrix.norm() <= 0.0:
        raise RuntimeError("Multiphenics probe matrix assembled to zero unexpectedly")
    matrix.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-multiphenicsx",
        action="store_true",
        help="Also verify that multiphenicsx can create and assemble a float64 monolithic matrix.",
    )
    args = parser.parse_args()

    _assert_float64_runtime()
    print("PETSc.ScalarType", _dtype_name(PETSc.ScalarType))
    print("PETSc.RealType", _dtype_name(PETSc.RealType))
    print("dolfinx.default_scalar_type", _dtype_name(dolfinx.default_scalar_type))
    print("dolfinx.default_real_type", _dtype_name(dolfinx.default_real_type))

    if args.with_multiphenicsx:
        _probe_multiphenics_matrix()
        print("multiphenicsx.create_matrix probe ok")

    return 0


if __name__ == "__main__":
    sys.exit(main())
