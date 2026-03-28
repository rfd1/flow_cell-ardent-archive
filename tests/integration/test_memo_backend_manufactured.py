"""Manufactured convergence checks for the memo backend benchmarks."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.memo_backend.manufactured import (
    _admissible_q_blend,
    _attempt_nonlinear_manufactured_stage,
    _background_q,
    _configure_nonlinear_manufactured_solver,
    _make_solver,
    _nonlinear_exact_solution,
    _project_exact_initial_state,
    _q_only_state,
    run_manufactured_convergence_study,
    solve_manufactured_level,
    solve_nonlinear_manufactured_level,
)
from flowcell.memo_backend.runtime import available_sparse_factor_solvers


_PRIMARY_FIELDS = ("P", "S", "V_G", "V_S", "T")
_ALL_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")
_OVERNIGHT_ENABLED = os.environ.get("FLOWCELL_RUN_OVERNIGHT", "").strip().lower() in {"1", "true", "yes"}
# The reduced three-level ladder is a deterministic smoke benchmark on coarse
# unstructured meshes. These guards should stay comfortably positive, but they
# do not track the asymptotic rates as tightly as the fuller overnight ladder.
_RATE_LOWER_BOUNDS = {
    0: {
        "P": 0.5,
        "S": 1.0,
        "V_G": 0.6,
        "V_S": 0.4,
        "T": 1.0,
        "U_G": 0.4,
        "U_L": 0.7,
    },
    1: {
        "P": 2.0,
        "S": 2.0,
        "V_G": 1.5,
        "V_S": 1.5,
        "T": 2.0,
        "U_G": 1.2,
        "U_L": 1.25,
    },
}


def _assert_full_newton_only(level) -> None:
    assert len(level.solver.iteration_history) >= 1
    assert all(entry["linearization"] == "full_newton" for entry in level.solver.iteration_history)
    assert not any(entry["linearization"] == "memo_fallback" for entry in level.solver.iteration_history)


def test_manufactured_frozen_linearized_refinement_reduces_primary_errors(tmp_path) -> None:
    coarse = solve_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        mesh_output_dir=tmp_path / "coarse",
    )
    fine = solve_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=1,
        mesh_output_dir=tmp_path / "fine",
    )

    assert coarse.residual_norm < 1.0e-10
    assert fine.residual_norm < 1.0e-10
    for field_name in _PRIMARY_FIELDS:
        assert fine.errors[field_name] < coarse.errors[field_name]
    for field_name in _ALL_FIELDS:
        assert np.isfinite(coarse.errors[field_name])
        assert np.isfinite(fine.errors[field_name])


def test_manufactured_dispatches_to_staged_multiphenics_backend(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "multiphenicsx")

    level = solve_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / "multiphenics-dense-d0-r0",
    )

    assert level.linear_solve_diagnostics.get("petsc_scalar_type") == "float64"
    assert level.residual_norm < 1.0e-10
    assert level.linear_solve_diagnostics.get("implementation_backend") == "multiphenicsx"
    assert level.linear_solve_diagnostics.get("linear_backend_used") == "dense"
    for field_name in _ALL_FIELDS:
        assert np.isfinite(level.errors[field_name])


@pytest.mark.skip(reason="reduced nonlinear manufactured continuation is currently deferred")
def test_manufactured_full_newton_single_level_smoke(tmp_path) -> None:
    level = solve_nonlinear_manufactured_level(
        N=1,
        d=1,
        varphi=0.1,
        refinement=0,
        mesh_output_dir=tmp_path / "nonlinear-d1-r0",
    )

    assert level.residual_norm < 1.0e-10
    _assert_full_newton_only(level)
    for field_name in _ALL_FIELDS:
        assert np.isfinite(level.errors[field_name])


def test_multiphenics_nonlinear_manufactured_is_not_yet_enabled(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "multiphenicsx")

    with pytest.raises(NotImplementedError, match="Nonlinear manufactured solves are currently deferred"):
        solve_nonlinear_manufactured_level(
            N=1,
            d=0,
            varphi=0.1,
            refinement=0,
            mesh_output_dir=tmp_path / "multiphenics-nonlinear-d0-r0",
        )


def test_nonlinear_manufactured_failed_stage_records_exception_and_restores_state(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "reference")
    solver = _make_solver(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        mesh_output_dir=tmp_path / "nonlinear-stage-history",
    )
    exact = _nonlinear_exact_solution(solver)
    rhs_q = _configure_nonlinear_manufactured_solver(
        solver,
        exact,
        allow_dense_fallback=True,
        residual_tol=1.0e-10,
        max_it=40,
    )
    _, exact_initial_q = _project_exact_initial_state(solver, exact)
    background_q = _background_q(solver)
    seed_q = _admissible_q_blend(
        solver,
        exact_initial_q,
        background_q=background_q,
    )

    solver.current_q = background_q.copy()
    solver.current_w = np.zeros(solver.num_w_dofs, dtype=float)
    solver.memo_q_source_vector = np.zeros_like(rhs_q)
    solver.memo_manufactured_source_scale = 0.0

    state, summary = _attempt_nonlinear_manufactured_stage(
        solver,
        initial_guess=_q_only_state(solver, seed_q),
        source_q=rhs_q,
        source_scale=1.0,
        stage_kind="exception_probe",
    )

    assert state is None
    assert summary["accepted"] is False
    assert summary["stop_reason"] == "exception"
    assert summary["exception"]
    np.testing.assert_allclose(solver.current_q, background_q)
    np.testing.assert_allclose(solver.current_w, np.zeros(solver.num_w_dofs, dtype=float))
    np.testing.assert_allclose(solver.memo_q_source_vector, np.zeros_like(rhs_q))
    assert solver.memo_manufactured_source_scale == pytest.approx(0.0)


@pytest.mark.slow
@pytest.mark.parametrize("d", [0, 1])
def test_manufactured_frozen_linearized_convergence_rates_are_positive(tmp_path, d: int) -> None:
    # Keep the benchmark deterministic by using the dense manufactured path on a
    # small refinement ladder that still shows the asymptotic trend.
    study = run_manufactured_convergence_study(
        N=1,
        d=d,
        varphi=0.1,
        refinements=range(0, 3),
        mesh_output_dir=tmp_path / f"d{d}",
    )

    assert len(study.levels) == 3
    for field_name in _ALL_FIELDS:
        assert np.all(np.isfinite(study.errors[field_name]))
        assert np.isfinite(study.slopes[field_name])
        assert np.isfinite(study.slope_errors[field_name])
        assert study.slopes[field_name] > _RATE_LOWER_BOUNDS[d][field_name]


@pytest.mark.skip(reason="reduced nonlinear manufactured continuation is currently deferred")
@pytest.mark.slow
def test_manufactured_full_newton_finer_level_smoke(tmp_path) -> None:
    level = solve_nonlinear_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=2,
        mesh_output_dir=tmp_path / "nonlinear-d0-r2",
    )

    assert level.residual_norm < 1.0e-10
    _assert_full_newton_only(level)
    for field_name in _ALL_FIELDS:
        assert np.isfinite(level.errors[field_name])


@pytest.mark.overnight
@pytest.mark.skipif(
    not _OVERNIGHT_ENABLED,
    reason="set FLOWCELL_RUN_OVERNIGHT=1 to run the sparse full-ladder manufactured benchmark",
)
@pytest.mark.parametrize("d", [0, 1])
def test_manufactured_frozen_linearized_sparse_full_ladder_rates(tmp_path, d: int) -> None:
    if not available_sparse_factor_solvers():
        pytest.skip("No supported PETSc sparse factor solver is available")

    study = run_manufactured_convergence_study(
        N=2,
        d=d,
        varphi=0.1,
        refinements=range(0, 4),
        linear_solver_backend="sparse",
        allow_dense_fallback=False,
        mesh_output_dir=tmp_path / f"sparse-d{d}",
    )

    assert len(study.levels) == 4
    for level in study.levels:
        assert level.residual_norm < 1.0e-8
        assert level.linear_solve_diagnostics.get("linear_backend_used") == "sparse"
    for field_name in _ALL_FIELDS:
        assert np.all(np.isfinite(study.errors[field_name]))
        assert np.isfinite(study.slopes[field_name])
        assert np.isfinite(study.slope_errors[field_name])
        assert study.errors[field_name][-1] < study.errors[field_name][0]
        assert study.slopes[field_name] > 0.0


@pytest.mark.slow
def test_manufactured_frozen_linearized_iterative_single_level(tmp_path, monkeypatch) -> None:
    """Verify the iterative (GMRES + fieldsplit) backend produces a correct
    manufactured solution on a single coarse mesh level."""

    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "reference")
    level = solve_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="iterative",
        mesh_output_dir=tmp_path / "iterative-d0-r0",
    )

    assert level.residual_norm < 1.0e-8
    assert level.linear_solve_diagnostics.get("linear_backend_used") == "iterative"
    for field_name in _ALL_FIELDS:
        assert np.isfinite(level.errors[field_name])


@pytest.mark.slow
def test_manufactured_iterative_refinement_reduces_errors(tmp_path, monkeypatch) -> None:
    """Verify that mesh refinement under the iterative backend reduces errors,
    confirming convergence behaviour matches the direct-solver path."""

    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "reference")
    coarse = solve_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="iterative",
        mesh_output_dir=tmp_path / "iterative-coarse",
    )
    fine = solve_manufactured_level(
        N=1,
        d=0,
        varphi=0.1,
        refinement=1,
        linear_solver_backend="iterative",
        mesh_output_dir=tmp_path / "iterative-fine",
    )

    assert coarse.residual_norm < 1.0e-8
    assert fine.residual_norm < 1.0e-8
    for field_name in _PRIMARY_FIELDS:
        assert fine.errors[field_name] < coarse.errors[field_name]
