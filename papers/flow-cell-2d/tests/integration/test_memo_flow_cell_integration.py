"""Integration tests for the public memo solver."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell_2d.flow_cell_2d_petsc import FlowCellPETSc2D
from flowcell_2d.memo_backend.runtime import available_sparse_factor_solvers
from flowcell_2d.memo_flow_cell import (
    MemoFlowCell,
    MemoIterationControls,
    MemoParameters,
    build_iterative_fieldsplit_petsc_options,
)


_ALL_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")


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


def _assert_float_matches_reference(experimental_value, reference_value, *, rtol: float = 1.0e-8, atol: float = 1.0e-8) -> None:
    reference_float = float(reference_value)
    experimental_float = float(experimental_value)
    if np.isnan(reference_float):
        assert np.isnan(experimental_float)
        return
    assert experimental_float == pytest.approx(reference_float, rel=rtol, abs=atol)


def _assert_public_state_matches_reference(reference_state, experimental_state) -> None:
    for field in _ALL_FIELDS:
        np.testing.assert_allclose(
            getattr(experimental_state, field),
            getattr(reference_state, field),
            rtol=1.0e-7,
            atol=2.0e-7,
        )


def _assert_public_observables_match_reference(reference_solver, experimental_solver, reference_state, experimental_state) -> None:
    reference_observables = reference_solver.outlet_observables(reference_state)
    experimental_observables = experimental_solver.outlet_observables(experimental_state)
    for key in ("ug_out", "ul_out", "s_out", "eg_mixed", "el_mixed", "eg_mixed_bot"):
        _assert_float_matches_reference(
            getattr(experimental_observables, key),
            getattr(reference_observables, key),
        )


def _assert_public_iteration_history_matches_reference(reference_solver, experimental_solver) -> None:
    assert len(experimental_solver.iteration_history) == len(reference_solver.iteration_history)
    for experimental_entry, reference_entry in zip(
        experimental_solver.iteration_history,
        reference_solver.iteration_history,
        strict=True,
    ):
        for key in ("implementation_backend", "linear_backend_used", "linear_ksp_reason_name"):
            assert key in reference_entry
            assert key in experimental_entry

        assert reference_entry["implementation_backend"] == "reference"
        assert experimental_entry["implementation_backend"] == "multiphenicsx"
        assert experimental_entry["linear_backend_used"] in {"dense", "sparse"}

        for key in (
            "iteration",
            "linearization",
            "termination_criterion",
            "stop_reason",
            "rejections",
            "armijo_satisfied",
            "residual_converged",
            "step_converged",
        ):
            assert experimental_entry[key] == reference_entry[key]

        for key in (
            "theta",
            "theta_requested",
            "mu",
            "nu",
            "alpha",
            "fnorm_before",
            "fnorm_after",
            "step_norm",
            "state_norm",
            "step_threshold",
            "linear_step_norm",
            "linear_w_norm",
        ):
            _assert_float_matches_reference(
                experimental_entry[key],
                reference_entry[key],
                rtol=1.0e-7,
                atol=1.0e-7,
            )


def _assert_public_adaptive_history_matches_reference(reference_solver, experimental_solver) -> None:
    assert len(experimental_solver.adaptive_iteration_history) == len(reference_solver.adaptive_iteration_history)
    for experimental_entry, reference_entry in zip(
        experimental_solver.adaptive_iteration_history,
        reference_solver.adaptive_iteration_history,
        strict=True,
    ):
        for key in ("implementation_backend", "linear_backend_used", "linear_ksp_reason_name"):
            assert (key in experimental_entry) == (key in reference_entry)

        if "implementation_backend" in reference_entry:
            assert reference_entry["implementation_backend"] == "reference"
            assert experimental_entry["implementation_backend"] == "multiphenicsx"
        if "linear_backend_used" in reference_entry:
            assert experimental_entry["linear_backend_used"] in {"dense", "sparse"}

        for key in ("iteration", "rejection", "accepted", "admissible", "linearization", "armijo_satisfied"):
            assert experimental_entry[key] == reference_entry[key]

        for key in ("alpha", "residual", "theta", "mu", "nu"):
            _assert_float_matches_reference(
                experimental_entry[key],
                reference_entry[key],
                rtol=1.0e-7,
                atol=1.0e-7,
            )


def _assert_public_diagnostics_match_reference(reference_solver, experimental_solver, reference_state, experimental_state) -> None:
    reference_diagnostics = reference_solver.solver_diagnostics(reference_state)
    experimental_diagnostics = experimental_solver.solver_diagnostics(experimental_state)

    assert reference_diagnostics.implementation_backend == "reference"
    assert experimental_diagnostics.implementation_backend == "multiphenicsx"
    _assert_float_matches_reference(experimental_diagnostics.final_residual, reference_diagnostics.final_residual)
    assert experimental_diagnostics.used_full_newton == reference_diagnostics.used_full_newton
    assert experimental_diagnostics.used_memo_fallback == reference_diagnostics.used_memo_fallback
    assert len(experimental_diagnostics.residual_history) == len(reference_diagnostics.residual_history)
    assert len(experimental_diagnostics.accepted_step_lengths) == len(reference_diagnostics.accepted_step_lengths)
    assert len(experimental_diagnostics.line_search_rejections) == len(reference_diagnostics.line_search_rejections)
    assert len(experimental_diagnostics.raw_iteration_history) == len(reference_diagnostics.raw_iteration_history)
    assert len(experimental_diagnostics.raw_line_search_history) == len(reference_diagnostics.raw_line_search_history)

    for experimental_value, reference_value in zip(
        experimental_diagnostics.residual_history,
        reference_diagnostics.residual_history,
        strict=True,
    ):
        _assert_float_matches_reference(experimental_value, reference_value, rtol=1.0e-7, atol=1.0e-7)
    for experimental_value, reference_value in zip(
        experimental_diagnostics.accepted_step_lengths,
        reference_diagnostics.accepted_step_lengths,
        strict=True,
    ):
        _assert_float_matches_reference(experimental_value, reference_value, rtol=1.0e-7, atol=1.0e-7)
    assert experimental_diagnostics.line_search_rejections == reference_diagnostics.line_search_rejections


def _assert_public_solver_matches_reference(reference_solver, experimental_solver, reference_state, experimental_state) -> None:
    _assert_public_state_matches_reference(reference_state, experimental_state)
    _assert_public_observables_match_reference(reference_solver, experimental_solver, reference_state, experimental_state)
    _assert_public_diagnostics_match_reference(reference_solver, experimental_solver, reference_state, experimental_state)
    _assert_public_iteration_history_matches_reference(reference_solver, experimental_solver)
    _assert_public_adaptive_history_matches_reference(reference_solver, experimental_solver)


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
    assert diagnostics.implementation_backend == "multiphenicsx"
    assert diagnostics.final_residual >= 0.0
    assert len(diagnostics.residual_history) == len(solver.iteration_history)
    assert len(diagnostics.accepted_step_lengths) == len(solver.iteration_history)
    assert "default_liquid_margin" in solver.iteration_history[-1]
    assert "effective_liquid_margin" in solver.iteration_history[-1]
    assert "mu_activated" in solver.iteration_history[-1]
    assert solver.iteration_history[-1]["implementation_backend"] == "multiphenicsx"
    assert "linear_backend_used" in solver.iteration_history[-1]
    assert "linear_ksp_reason_name" in solver.iteration_history[-1]
    assert "termination_criterion" in solver.iteration_history[-1]
    assert "residual_converged" in solver.iteration_history[-1]
    assert "step_converged" in solver.iteration_history[-1]
    assert solver.iteration_history[-1]["linearization"] in {"full_newton", "memo_fallback"}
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
@pytest.mark.parametrize("d", [0, 1])
def test_public_solver_multiphenics_matches_reference_on_small_case(tmp_path, monkeypatch, d: int) -> None:
    pytest.importorskip("multiphenicsx")

    controls = _controls()
    direct_backend = "sparse" if available_sparse_factor_solvers() else "dense"
    monkeypatch.setenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", direct_backend)
    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "reference")
    reference_solver = MemoFlowCell(
        N=1,
        d=d,
        controls=controls,
        mesh_output_dir=tmp_path / f"reference-d{d}",
        **_scaled_kwargs(),
    )

    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "multiphenicsx")
    experimental_solver = MemoFlowCell(
        N=1,
        d=d,
        controls=controls,
        mesh_output_dir=tmp_path / f"multiphenics-d{d}",
        **_scaled_kwargs(),
    )

    reference_solver.assemble()
    experimental_solver.assemble()
    reference_state = reference_solver.solve()
    experimental_state = experimental_solver.solve()

    assert experimental_solver.validation_backend.memo_requested_implementation_backend == "multiphenicsx"
    _assert_public_solver_matches_reference(reference_solver, experimental_solver, reference_state, experimental_state)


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


@pytest.mark.slow
@pytest.mark.parametrize(
    ("d", "expected_strategy", "expected_retry_used"),
    [
        (0, "gmres_fieldsplit_schur", False),
        (1, "gmres_lu_shifted_pmat_retry", True),
    ],
)
def test_public_solver_supports_live_iterative_backend_and_reports_preconditioner_diagnostics(
    tmp_path,
    d: int,
    expected_strategy: str,
    expected_retry_used: bool,
) -> None:
    pytest.importorskip("multiphenicsx")

    solver = MemoFlowCell(
        N=1,
        d=d,
        controls=_controls(),
        mesh_output_dir=tmp_path / f"iterative-d{d}",
        implementation_backend="multiphenicsx",
        linear_solver_backend="iterative",
        petsc_options=build_iterative_fieldsplit_petsc_options(preset="q-jacobi-w-ilu"),
        **_scaled_kwargs(),
    )

    solver.assemble()
    state = solver.solve()
    diagnostics = solver.solver_diagnostics(state)
    final = solver.iteration_history[-1]

    assert solver.requested_implementation_backend == "multiphenicsx"
    assert solver.requested_linear_solver_backend == "iterative"
    assert diagnostics.implementation_backend == "multiphenicsx"
    assert final["linear_backend_used"] == "iterative"
    assert final["linear_iterative_strategy"] == expected_strategy
    assert final["linear_solve_retry_used"] is expected_retry_used
    assert "linear_ksp_iterations" in final
    if expected_retry_used:
        assert final["linear_preconditioner_diagonal_shift"] == pytest.approx(1.0e-6)
        assert final["linear_first_attempt_strategy"] == "gmres_fieldsplit_schur"
        assert final["linear_first_attempt_fieldsplit_layout"] == "native_qw_general_is"
    else:
        assert final["linear_fieldsplit_layout"] == "native_qw_general_is"
