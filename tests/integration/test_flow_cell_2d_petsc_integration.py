"""Integration coverage for the memo-exact 2D PETSc solver."""

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.flow_cell_2d_petsc import FlowCellPETSc2D, Parameters


def _scaled_kwargs() -> dict:
    params = Parameters()
    params.scale()
    return params.make_kwargs()


def _make_solver(tmp_path, *, d: int, nu_fixed: float) -> FlowCellPETSc2D:
    return FlowCellPETSc2D(
        N=1,
        d=d,
        structured=False,
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=nu_fixed,
        max_it=40,
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        mesh_output_dir=tmp_path,
        **_scaled_kwargs(),
    )


@pytest.mark.slow
def test_small_d0_problem_converges_to_a_low_residual_state(tmp_path):
    solver = _make_solver(tmp_path / "d0", d=0, nu_fixed=1.0e-3)
    q0 = solver._make_initial_q_guess()
    initial_residual = float(np.linalg.norm(solver.residual_array(q0)))
    state = solver.solve_iteratively()
    final_residual = float(np.linalg.norm(solver.residual_array()))

    assert len(solver.iteration_history) > 0
    assert solver._state_is_admissible(solver.vector_from_state(state))
    assert final_residual < 0.05 * initial_residual
    assert final_residual < 10.0
    assert np.isfinite(solver.Ug_out)
    assert np.isfinite(solver.Ul_out)
    assert np.isfinite(solver.s_out)
    assert np.isfinite(solver.Eg_mixed)
    assert np.isfinite(solver.El_mixed)
    assert np.isfinite(solver.Eg_mixed_bot)


@pytest.mark.slow
def test_small_d1_problem_reduces_the_reduced_residual(tmp_path):
    solver = _make_solver(tmp_path / "d1", d=1, nu_fixed=1.0e-2)
    q0 = solver._make_initial_q_guess()
    initial_residual = float(np.linalg.norm(solver.residual_array(q0)))
    state = solver.solve_iteratively()
    final_residual = float(np.linalg.norm(solver.residual_array()))

    assert len(solver.iteration_history) > 0
    assert solver._state_is_admissible(solver.vector_from_state(state))
    assert final_residual < 0.5 * initial_residual
    assert np.isfinite(solver.Ug_out)
    assert np.isfinite(solver.Ul_out)
    assert np.isfinite(solver.s_out)
