"""Experimental manufactured checks for the DOLFINx/multiphenicsx spike."""

from __future__ import annotations

import numpy as np
import pytest
import ufl

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("multiphenicsx")
pytest.importorskip("petsc4py")

import multiphenicsx.fem
import multiphenicsx.fem.petsc
from mpi4py import MPI

from dolfinx import fem, mesh

from flowcell.memo_backend.experimental_multiphenicsx import (
    solve_manufactured_level_multiphenicsx,
)
from flowcell.memo_backend.manufactured import solve_manufactured_level


_PRIMARY_Q_FIELDS = ("P", "S", "V_G", "V_S", "T")
_ALL_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")


def _all_dof_restriction(space: fem.FunctionSpace) -> multiphenicsx.fem.DofMapRestriction:
    dofmap = space.dofmap
    dofs = np.arange(dofmap.index_map.size_local + dofmap.index_map.num_ghosts, dtype=np.int32)
    return multiphenicsx.fem.DofMapRestriction(dofmap, dofs)


def test_multiphenicsx_float64_block_matrix_creation_smoke() -> None:
    msh = mesh.create_unit_square(MPI.COMM_SELF, 2, 2, cell_type=mesh.CellType.triangle, dtype=np.float64)
    pressure_space = fem.functionspace(msh, ("DG", 0))
    flux_space = fem.functionspace(msh, ("RT", 1))

    p_trial = ufl.TrialFunction(pressure_space)
    p_test = ufl.TestFunction(pressure_space)
    u_trial = ufl.TrialFunction(flux_space)
    u_test = ufl.TestFunction(flux_space)

    forms = fem.form(
        [
            [p_trial * p_test * ufl.dx, p_test * ufl.div(u_trial) * ufl.dx],
            [p_trial * ufl.div(u_test) * ufl.dx, ufl.inner(u_trial, u_test) * ufl.dx],
        ],
        dtype=np.float64,
    )
    restrictions = [_all_dof_restriction(pressure_space), _all_dof_restriction(flux_space)]

    matrix = multiphenicsx.fem.petsc.create_matrix(
        forms,
        kind="mpi",
        restriction=(restrictions, restrictions),
    )
    matrix.zeroEntries()
    multiphenicsx.fem.petsc.assemble_matrix(
        matrix,
        forms,
        [],
        restriction=(restrictions, restrictions),
    )
    matrix.assemble()

    assert matrix.getSize()[0] > 0
    assert matrix.getSize()[1] > 0
    matrix.destroy()


def test_experimental_multiphenicsx_single_level_smoke(tmp_path) -> None:
    level = solve_manufactured_level_multiphenicsx(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        mesh_output_dir=tmp_path / "experimental-d0-r0",
    )

    assert level.residual_norm < 1.0e-10
    assert level.linear_solve_diagnostics.get("linear_backend_used") == "experimental_multiphenicsx"
    assert level.linear_solve_diagnostics.get("matrix_storage") == "numpy_dense"
    assert level.linear_solve_diagnostics.get("bulk_assembly") == "dolfinx_mixed_csr"
    assert level.linear_solve_diagnostics.get("dense_fallback_used") is False
    for field_name in _ALL_FIELDS:
        assert np.isfinite(level.errors[field_name])


@pytest.mark.slow
def test_experimental_multiphenicsx_refinement_reduces_primary_q_errors(tmp_path) -> None:
    coarse = solve_manufactured_level_multiphenicsx(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        mesh_output_dir=tmp_path / "coarse",
    )
    fine = solve_manufactured_level_multiphenicsx(
        N=1,
        d=0,
        varphi=0.1,
        refinement=1,
        mesh_output_dir=tmp_path / "fine",
    )

    assert coarse.residual_norm < 1.0e-10
    assert fine.residual_norm < 1.0e-10
    for field_name in _PRIMARY_Q_FIELDS:
        assert fine.errors[field_name] < coarse.errors[field_name]
    for field_name in _ALL_FIELDS:
        assert np.isfinite(coarse.errors[field_name])
        assert np.isfinite(fine.errors[field_name])


@pytest.mark.xfail(reason="experimental mixed-CSR formulation does not yet match dense memo parity")
def test_experimental_multiphenicsx_dense_parity_single_level(tmp_path) -> None:
    experimental = solve_manufactured_level_multiphenicsx(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        mesh_output_dir=tmp_path / "experimental",
    )
    reference = solve_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / "reference",
    )

    np.testing.assert_allclose(experimental.q, reference.q, rtol=1.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(experimental.w, reference.w, rtol=1.0e-9, atol=1.0e-9)
