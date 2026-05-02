"""Integration coverage for the memo-exact 2D PETSc solver."""

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell_2d.flow_cell_2d_petsc import FlowCellPETSc2D, MemoParameters


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


@pytest.fixture(autouse=True)
def _force_reference_implementation_backend(monkeypatch) -> None:
    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "reference")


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
    q0 = solver.vector_from_state(solver.make_initial_state())
    initial_residual = float(np.linalg.norm(solver.residual_array(q0)))
    state = solver.solve()
    final_residual = float(np.linalg.norm(solver.residual_array()))
    observables = solver.outlet_observables(state)
    diagnostics = solver.solver_diagnostics(state)

    assert len(solver.iteration_history) > 0
    assert solver.state_is_admissible(solver.vector_from_state(state))
    assert final_residual < 0.05 * initial_residual
    assert final_residual < 10.0
    assert np.isfinite(observables.ug_out)
    assert np.isfinite(observables.ul_out)
    assert np.isfinite(observables.s_out)
    assert np.isfinite(solver.Eg_mixed)
    assert np.isfinite(solver.El_mixed)
    assert np.isfinite(solver.Eg_mixed_bot)
    assert diagnostics["backend"] == "memo_reference_petsc2d"
    assert diagnostics["iteration_count"] == len(solver.iteration_history)
    assert "default_liquid_margin" in diagnostics
    assert "effective_liquid_margin" in diagnostics


@pytest.mark.slow
def test_small_d1_problem_reduces_the_reduced_residual(tmp_path):
    solver = _make_solver(tmp_path / "d1", d=1, nu_fixed=1.0e-2)
    q0 = solver.vector_from_state(solver.make_initial_state())
    initial_residual = float(np.linalg.norm(solver.residual_array(q0)))
    state = solver.solve()
    final_residual = float(np.linalg.norm(solver.residual_array()))
    observables = solver.outlet_observables(state)

    assert len(solver.iteration_history) > 0
    assert solver.state_is_admissible(solver.vector_from_state(state))
    assert final_residual < 0.5 * initial_residual
    assert np.isfinite(observables.ug_out)
    assert np.isfinite(observables.ul_out)
    assert np.isfinite(observables.s_out)
