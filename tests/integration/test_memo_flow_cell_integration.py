"""Integration tests for the public memo solver."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.flow_cell_2d_petsc import FlowCellPETSc2D
from flowcell.memo_flow_cell import MemoFlowCell, MemoIterationControls, MemoParameters


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


def _controls() -> MemoIterationControls:
    return MemoIterationControls(
        parameter_update="auto",
        sigma_theta=0.9,
        rho=0.5,
        theta_initial=0.0,
        theta_increment=0.2,
        mu_min=0.0,
        nu_min=1.0e-10,
        min_alpha=2.0 ** -16,
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        max_it=40,
    )


@pytest.mark.slow
@pytest.mark.parametrize("d", [0, 1])
def test_public_memo_solver_converges_and_reports_diagnostics(tmp_path, d: int) -> None:
    solver = MemoFlowCell(N=1, d=d, controls=_controls(), mesh_output_dir=tmp_path / f"d{d}", **_scaled_kwargs())
    solver.assemble()
    state = solver.solve()
    observables = solver.outlet_observables(state)
    diagnostics = solver.solver_diagnostics(state)

    assert len(solver.iteration_history) > 0
    assert np.isfinite(observables.ug_out)
    assert np.isfinite(observables.ul_out)
    assert np.isfinite(observables.s_out)
    assert diagnostics.final_residual >= 0.0
    assert len(diagnostics.residual_history) == len(solver.iteration_history)
    assert len(diagnostics.accepted_step_lengths) == len(solver.iteration_history)
    assert "default_liquid_margin" in solver.iteration_history[-1]
    assert "effective_liquid_margin" in solver.iteration_history[-1]
    assert "mu_activated" in solver.iteration_history[-1]
    assert "linear_backend_used" in solver.iteration_history[-1]
    assert "linear_ksp_reason_name" in solver.iteration_history[-1]
    assert "termination_criterion" in solver.iteration_history[-1]
    assert "residual_converged" in solver.iteration_history[-1]
    assert "step_converged" in solver.iteration_history[-1]
    assert solver.iteration_history[-1]["linearization"] in {"full_newton", "memo_fallback"}
    assert diagnostics.used_full_newton == diagnostics.fallback_to_full_newton
    assert diagnostics.used_memo_fallback == diagnostics.fallback_to_memo
    if solver.iteration_history[-1]["linearization"] == "full_newton":
        assert solver.iteration_history[-1]["theta"] == pytest.approx(1.0)


@pytest.mark.slow
def test_public_solver_matches_internal_reference_on_small_case(tmp_path) -> None:
    controls = _controls()
    public_solver = MemoFlowCell(N=1, d=0, controls=controls, mesh_output_dir=tmp_path / "public", **_scaled_kwargs())
    reference_solver = FlowCellPETSc2D(
        N=1,
        d=0,
        parameter_update="auto",
        sigma_theta=0.9,
        rho=0.5,
        theta_initial=0.0,
        theta_increment=0.2,
        mu_min=0.0,
        nu_min=1.0e-10,
        min_alpha=2.0 ** -16,
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        max_it=40,
        mesh_output_dir=tmp_path / "reference",
        **_scaled_kwargs(),
    )

    public_solver.assemble()
    public_state = public_solver.solve()
    reference_state = reference_solver.solve()

    np.testing.assert_allclose(public_state.P, reference_state.P)
    np.testing.assert_allclose(public_state.S, reference_state.S)
    np.testing.assert_allclose(public_state.V_G, reference_state.V_G)
    np.testing.assert_allclose(public_state.V_S, reference_state.V_S)
    public_observables = public_solver.outlet_observables(public_state)
    reference_observables = reference_solver.outlet_observables(reference_state)
    assert public_observables.ug_out == pytest.approx(reference_observables.ug_out)
    assert public_observables.ul_out == pytest.approx(reference_observables.ul_out)
    assert public_observables.s_out == pytest.approx(reference_observables.s_out)


@pytest.mark.slow
def test_public_solver_supports_refinement_transfer(tmp_path) -> None:
    controls = _controls()
    coarse_solver = MemoFlowCell(
        N=1,
        d=0,
        controls=controls,
        num_refinements=0,
        mesh_output_dir=tmp_path / "coarse",
        **_scaled_kwargs(),
    )
    fine_solver = MemoFlowCell(
        N=1,
        d=0,
        controls=controls,
        num_refinements=1,
        mesh_output_dir=tmp_path / "fine",
        **_scaled_kwargs(),
    )

    coarse_solver.assemble()
    coarse_state = coarse_solver.solve()
    assert np.isfinite(coarse_state.U_G).all()
    assert np.isfinite(coarse_state.U_L).all()

    fine_solver.assemble()
    transferred = fine_solver.transfer_state_from(coarse_solver, coarse_state)
    assert np.isfinite(transferred.U_G).all()
    assert np.isfinite(transferred.U_L).all()
    fine_state = fine_solver.solve(initial_state=transferred)
    assert np.isfinite(fine_state.U_G).all()
    assert np.isfinite(fine_state.U_L).all()
    observables = fine_solver.outlet_observables(fine_state)

    assert np.isfinite(observables.ug_out)
    assert np.isfinite(observables.ul_out)
    assert np.isfinite(observables.s_out)
