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
from petsc4py import PETSc

from dolfinx import fem, mesh

import flowcell_2d.memo_backend.solve as memo_solve_module
from flowcell_2d.flow_cell_2d_petsc import FlowCellPETSc2D
from flowcell_2d.memo_backend.experimental_multiphenicsx import (
    _active_indicator,
    _block_layouts,
    _build_d0_reference_alignment,
    _build_frozen_bulk_variational_problem,
    _build_spaces,
    _experimental_rhs,
    _experimental_matrix,
    _float64_mesh,
    _mixed_space,
    _reference_to_dolfinx_cell_map,
    _reference_ordered_matrix_d0,
    _build_trace_submesh,
    solve_manufactured_level_multiphenicsx,
)
from flowcell_2d.memo_backend.manufactured import (
    _admissible_q_blend,
    _assemble_manufactured_q_rhs,
    _configure_nonlinear_manufactured_solver,
    _background_q,
    _frozen_exact_solution,
    _make_solver as _make_manufactured_solver,
    _nonlinear_exact_solution,
    _project_exact_initial_state,
    _resolve_frozen_iteration_parameters,
    solve_manufactured_level,
)
from flowcell_2d.memo_backend.assembly import assemble_saddle_system, assemble_saddle_system_dense, solve_linear_system
from flowcell_2d.memo_backend.constitutive import compute_parameter_estimates
from flowcell_2d.memo_backend.live_multiphenicsx import (
    assemble_exact_full_newton_saddle_system_multiphenicsx,
    assemble_exact_full_newton_saddle_system_multiphenicsx_d0,
    assemble_saddle_system_multiphenicsx,
    assemble_saddle_system_multiphenicsx_d0,
)
from flowcell_2d.memo_backend.model import IterationParameters
from flowcell_2d.memo_backend.runtime import available_sparse_factor_solvers
from flowcell_2d.memo_backend.solve import (
    _attempt_linearized_step,
    _dense_saddle_factory_for_current_implementation,
    _parameter_update_diagnostics,
    _solve_current_implementation,
)
from flowcell_2d.memo_flow_cell import MemoParameters


_PRIMARY_Q_FIELDS = ("P", "S", "V_G", "V_S", "T")
_ALL_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")
_STRICT_RESIDUAL_TOLERANCE = 1.0e-10
_STRICT_COEFFICIENT_PARITY_RTOL = 1.0e-9
_STRICT_COEFFICIENT_PARITY_ATOL = 1.0e-9
_FALLBACK_TRIGGER_SEED = 3
_FALLBACK_TRIGGER_CANDIDATE_RANK = 11
_ITERATIVE_FIELDSPLIT_SOLVER_OPTIONS = {
    "fieldsplit_0_pc_type": "jacobi",
    "fieldsplit_1_pc_type": "ilu",
}


def _assert_float64_runtime(level) -> None:
    assert level.linear_solve_diagnostics.get("petsc_scalar_type") == "float64"


def _scaled_live_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


def _make_solver(*args, **kwargs):
    solver = _make_manufactured_solver(*args, **kwargs)
    solver.memo_requested_implementation_backend = "reference"
    return solver


def _make_live_solver(
    *,
    d: int,
    linear_solver_backend: str,
    num_refinements: int = 0,
    mesh_output_dir,
    petsc_options: dict[str, object] | None = None,
) -> FlowCellPETSc2D:
    solver = FlowCellPETSc2D(
        N=1,
        d=d,
        varphi=0.1,
        structured=False,
        num_refinements=num_refinements,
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
        mesh_output_dir=mesh_output_dir,
        **_scaled_live_kwargs(),
    )
    solver.memo_requested_implementation_backend = "reference"
    if linear_solver_backend == "dense":
        solver.memo_linear_solver_backend = "dense"
        solver.memo_factor_solver_type = None
        solver.memo_sparse_factor_solver_candidates = ()
    elif linear_solver_backend == "sparse":
        sparse_candidates = available_sparse_factor_solvers()
        if not sparse_candidates:
            raise RuntimeError(
                "Sparse live parity benchmark requested, but no supported PETSc factor solver is available."
            )
        solver.memo_linear_solver_backend = "sparse"
        solver.memo_factor_solver_type = sparse_candidates[0]
        solver.memo_sparse_factor_solver_candidates = sparse_candidates
    elif linear_solver_backend == "iterative":
        solver.memo_linear_solver_backend = "iterative"
        solver.memo_factor_solver_type = None
        solver.memo_sparse_factor_solver_candidates = ()
    else:
        raise ValueError(f"Unsupported live parity linear_solver_backend={linear_solver_backend!r}")
    if petsc_options is not None:
        solver.petsc_options = dict(petsc_options)
    solver.memo_allow_dense_fallback = False
    return solver


def _all_dof_restriction(space: fem.FunctionSpace) -> multiphenicsx.fem.DofMapRestriction:
    dofmap = space.dofmap
    dofs = np.arange(dofmap.index_map.size_local + dofmap.index_map.num_ghosts, dtype=np.int32)
    return multiphenicsx.fem.DofMapRestriction(dofmap, dofs)


def _perturbed_admissible_q(solver) -> np.ndarray:
    q = solver.vector_from_state(solver.make_initial_state())
    q[solver.q_layout.P] += 2.0e-2
    q[solver.q_layout.S] = np.clip(
        q[solver.q_layout.S] - 1.5e-2,
        solver.saturation_floor + 1.0e-3,
        1.0 - solver.saturation_floor - 1.0e-3,
    )
    q[solver.q_layout.T] = np.clip(
        q[solver.q_layout.T] - 1.0e-2,
        solver.saturation_floor + 1.0e-3,
        1.0 - solver.saturation_floor - 1.0e-3,
    )
    q[solver.q_layout.V_G] *= 0.9
    q[solver.q_layout.V_S.start : solver.q_layout.V_S.stop : 2] += 1.0e-2
    q[solver.q_layout.V_S.start + 1 : solver.q_layout.V_S.stop : 2] -= 5.0e-3
    assert solver.state_is_admissible(q)
    return q


def _assert_linearized_step_matches_reference(
    reference_step,
    experimental_step,
    *,
    rtol: float = 1.0e-9,
    atol: float = 1.0e-9,
) -> None:
    assert experimental_step.accepted is reference_step.accepted
    assert experimental_step.armijo_satisfied is reference_step.armijo_satisfied
    assert experimental_step.rejection == reference_step.rejection
    np.testing.assert_allclose(experimental_step.solution, reference_step.solution, rtol=rtol, atol=atol)
    np.testing.assert_allclose(experimental_step.delta_q, reference_step.delta_q, rtol=rtol, atol=atol)
    np.testing.assert_allclose(experimental_step.linear_w, reference_step.linear_w, rtol=rtol, atol=atol)
    assert experimental_step.alpha == pytest.approx(reference_step.alpha, rel=rtol, abs=atol)
    assert experimental_step.new_residual == pytest.approx(reference_step.new_residual, rel=rtol, abs=atol)
    if reference_step.q_new is None:
        assert experimental_step.q_new is None
    else:
        assert experimental_step.q_new is not None
        np.testing.assert_allclose(experimental_step.q_new, reference_step.q_new, rtol=rtol, atol=atol)


def _assert_native_iterative_diagnostics(
    diagnostics: dict[str, object],
    *,
    retry_used: bool,
    strategy: str,
) -> None:
    assert diagnostics.get("linear_backend_used") == "iterative"
    assert diagnostics.get("linear_iterative_strategy") == strategy
    assert diagnostics.get("linear_solve_retry_used") is retry_used
    assert diagnostics.get("dense_fallback_used") is False
    assert diagnostics.get("matrix_storage") == "petsc_aij_native_reduced"
    assert diagnostics.get("linear_operator_ordering") == "multiphenicsx_reduced"
    assert diagnostics.get("linear_solution_ordering") == "reference_projected_from_multiphenicsx_reduced"
    assert diagnostics.get("native_split_layout") == "native_qw_general_is"
    if retry_used:
        assert diagnostics.get("linear_preconditioner_diagonal_shift") == pytest.approx(1.0e-6)
        assert diagnostics.get("linear_first_attempt_strategy") == "gmres_fieldsplit_schur"
        assert diagnostics.get("linear_first_attempt_fieldsplit_layout") == "native_qw_general_is"
        first_attempt_reason = diagnostics.get("linear_first_attempt_ksp_reason")
        assert first_attempt_reason is not None
        assert int(first_attempt_reason) <= 0
        assert diagnostics.get("linear_first_attempt_ksp_iterations") is not None
    else:
        assert diagnostics.get("linear_fieldsplit_layout") == "native_qw_general_is"


def _assert_state_matches_reference(
    reference_state,
    experimental_state,
    *,
    rtol: float = 1.0e-7,
    atol: float = 2.0e-7,
) -> None:
    for field in _ALL_FIELDS:
        np.testing.assert_allclose(
            getattr(experimental_state, field),
            getattr(reference_state, field),
            rtol=rtol,
            atol=atol,
        )


def _assert_float_matches_reference(experimental_value, reference_value, *, rtol: float = 1.0e-8, atol: float = 1.0e-8) -> None:
    reference_float = float(reference_value)
    experimental_float = float(experimental_value)
    if np.isnan(reference_float):
        assert np.isnan(experimental_float)
        return
    assert experimental_float == pytest.approx(reference_float, rel=rtol, abs=atol)


def _assert_observables_match_reference(reference_solver, experimental_solver, reference_state, experimental_state) -> None:
    reference_observables = reference_solver.outlet_observables(reference_state)
    experimental_observables = experimental_solver.outlet_observables(experimental_state)
    for key in ("ug_out", "ul_out", "s_out", "eg_mixed", "el_mixed", "eg_mixed_bot"):
        _assert_float_matches_reference(
            getattr(experimental_observables, key),
            getattr(reference_observables, key),
        )


def _assert_diagnostics_match_reference(reference_solver, experimental_solver, reference_state, experimental_state) -> None:
    reference_diagnostics = reference_solver.solver_diagnostics(reference_state)
    experimental_diagnostics = experimental_solver.solver_diagnostics(experimental_state)
    required_diagnostics = {
        "final_residual",
        "implementation_backend",
        "linear_backend_used",
        "linear_factor_solver_used",
        "linear_solve_retry_used",
        "linear_ksp_reason_name",
        "termination_criterion",
        "termination_reason",
        "iteration_count",
        "adaptive_iteration_count",
        "used_full_newton",
        "used_memo_fallback",
        "ug_out",
        "ul_out",
        "s_out",
        "eg_mixed",
        "el_mixed",
        "eg_mixed_bot",
    }
    assert required_diagnostics.issubset(reference_diagnostics)
    assert required_diagnostics.issubset(experimental_diagnostics)
    assert reference_diagnostics["implementation_backend"] == "reference"
    assert experimental_diagnostics["implementation_backend"] == "multiphenicsx"
    assert reference_diagnostics["linear_backend_used"] == "dense"
    assert experimental_diagnostics["linear_backend_used"] == "sparse"

    for key in ("final_residual", "ug_out", "ul_out", "s_out", "eg_mixed", "el_mixed", "eg_mixed_bot"):
        _assert_float_matches_reference(experimental_diagnostics[key], reference_diagnostics[key])

    for key in (
        "termination_criterion",
        "termination_reason",
        "iteration_count",
        "adaptive_iteration_count",
        "used_full_newton",
        "used_memo_fallback",
    ):
        assert experimental_diagnostics[key] == reference_diagnostics[key]


def _assert_iteration_history_matches_reference(reference_solver, experimental_solver) -> None:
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
        assert reference_entry["linear_backend_used"] == "dense"
        assert experimental_entry["linear_backend_used"] == "sparse"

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


def _assert_adaptive_history_matches_reference(reference_solver, experimental_solver) -> None:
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
            assert reference_entry["linear_backend_used"] == "dense"
            assert experimental_entry["linear_backend_used"] == "sparse"

        for key in ("iteration", "rejection", "accepted", "admissible", "linearization", "armijo_satisfied"):
            assert experimental_entry[key] == reference_entry[key]

        for key in ("alpha", "residual", "theta", "mu", "nu"):
            _assert_float_matches_reference(
                experimental_entry[key],
                reference_entry[key],
                rtol=1.0e-7,
                atol=1.0e-7,
            )


def _assert_live_solve_matches_reference(reference_solver, experimental_solver, reference_state, experimental_state) -> None:
    _assert_state_matches_reference(reference_state, experimental_state)
    _assert_observables_match_reference(reference_solver, experimental_solver, reference_state, experimental_state)
    _assert_diagnostics_match_reference(reference_solver, experimental_solver, reference_state, experimental_state)
    _assert_iteration_history_matches_reference(reference_solver, experimental_solver)
    _assert_adaptive_history_matches_reference(reference_solver, experimental_solver)


def _run_linearized_step(
    solver,
    q: np.ndarray,
    params: IterationParameters,
    *,
    linearization: str,
):
    residual_norm = float(np.linalg.norm(solver.residual_array(q)))
    return _attempt_linearized_step(
        solver,
        q.copy(),
        residual_norm,
        iteration=0,
        params=params,
        linearization=linearization,
    )


def _fallback_trigger_candidate_q(solver) -> np.ndarray:
    if int(solver.d) != 0:
        raise NotImplementedError("The staged fallback-trigger live solve helper is currently pinned to d=0.")

    rng = np.random.default_rng(_FALLBACK_TRIGGER_SEED)
    q_default = solver.vector_from_state(solver.make_initial_state())
    ranked: list[tuple[float, np.ndarray]] = []

    for _ in range(300):
        target = q_default.copy()
        target[solver.q_layout.P] += rng.normal(0.0, 0.4, size=target[solver.q_layout.P].shape)
        target[solver.q_layout.S] = rng.uniform(
            solver.saturation_floor + 1.0e-4,
            0.15,
            size=target[solver.q_layout.S].shape,
        )
        target[solver.q_layout.T] = rng.uniform(
            solver.saturation_floor + 1.0e-4,
            0.15,
            size=target[solver.q_layout.T].shape,
        )
        target[solver.q_layout.V_G] += rng.normal(0.0, 0.7, size=target[solver.q_layout.V_G].shape)
        target[solver.q_layout.V_S] += rng.normal(0.0, 0.4, size=target[solver.q_layout.V_S].shape)

        alpha = 1.0
        q_candidate = None
        while alpha > 1.0e-8:
            blended = q_default + alpha * (target - q_default)
            if solver.state_is_admissible(blended):
                q_candidate = blended
                break
            alpha *= 0.5
        if q_candidate is None:
            continue

        diagnostics = _parameter_update_diagnostics(
            compute_parameter_estimates(solver, q_candidate),
            theta=0.2,
            mu=0.0,
            nu=solver.nu_min,
            rho=solver.rho,
            sigma_theta=solver.sigma_theta,
            theta_previous=solver.theta_initial,
            theta_increment=solver.theta_increment,
        )
        ranked.append((float(diagnostics["full_newton_liquid_margin"]), q_candidate.copy()))

    ranked.sort(key=lambda item: item[0])
    if len(ranked) <= _FALLBACK_TRIGGER_CANDIDATE_RANK:
        raise RuntimeError("Could not build the deterministic staged fallback-trigger candidate state.")
    return ranked[_FALLBACK_TRIGGER_CANDIDATE_RANK][1].copy()


def _staged_fallback_trigger_parameter_update(solver, q, estimates, theta_previous) -> dict[str, float]:
    iteration = len(solver.iteration_history)
    if iteration == 0:
        solver.min_alpha = 0.25
        return {"theta": 0.1, "mu": 0.0, "nu": 1.0e-10}
    solver.min_alpha = 2.0 ** -16
    return {"theta": 1.0, "mu": 0.0, "nu": 1.0e-10}


def _staged_d1_fallback_trigger_parameter_update(solver, q, estimates, theta_previous) -> dict[str, float]:
    if len(solver.iteration_history) == 0:
        return {"theta": 0.95, "mu": 0.0, "nu": 1.0e-10}
    return {"theta": 1.0, "mu": 0.0, "nu": 1.0e-10}


def _patched_d1_fallback_backtracking_search(original_backtracking_search):
    def _patched(
        solver,
        q: np.ndarray,
        delta_q: np.ndarray,
        residual_norm: float,
        *,
        iteration: int,
        params: IterationParameters,
        linearization: str,
        parameter_diagnostics: dict[str, float | bool] | None = None,
    ):
        original_min_alpha = solver.min_alpha
        try:
            if iteration == 0 and linearization == "full_newton":
                solver.min_alpha = 0.35
            elif iteration == 0 and linearization == "memo_fallback":
                solver.min_alpha = 2.0 ** -16
            return original_backtracking_search(
                solver,
                q,
                delta_q,
                residual_norm,
                iteration=iteration,
                params=params,
                linearization=linearization,
                parameter_diagnostics=parameter_diagnostics,
            )
        finally:
            solver.min_alpha = original_min_alpha

    return _patched


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_solve_sparse_matches_reference_on_small_case(tmp_path, d: int) -> None:
    reference_solver = _make_live_solver(
        d=d,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-solve-reference-d{d}",
    )
    experimental_solver = _make_live_solver(
        d=d,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / f"live-solve-experimental-d{d}",
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    reference_state = _solve_current_implementation(reference_solver)
    experimental_state = _solve_current_implementation(experimental_solver)

    _assert_live_solve_matches_reference(reference_solver, experimental_solver, reference_state, experimental_state)


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_solve_sparse_matches_reference_from_perturbed_admissible_initial_state(
    tmp_path,
    d: int,
) -> None:
    reference_solver = _make_live_solver(
        d=d,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-perturbed-reference-d{d}",
    )
    experimental_solver = _make_live_solver(
        d=d,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / f"live-perturbed-experimental-d{d}",
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    initial_q = _perturbed_admissible_q(reference_solver)
    reference_initial_state = reference_solver.state_from_q_vector(initial_q)
    experimental_initial_state = experimental_solver.state_from_q_vector(initial_q)

    reference_state = _solve_current_implementation(reference_solver, initial_guess=reference_initial_state)
    experimental_state = _solve_current_implementation(experimental_solver, initial_guess=experimental_initial_state)

    _assert_live_solve_matches_reference(reference_solver, experimental_solver, reference_state, experimental_state)


def test_experimental_live_solve_sparse_matches_reference_with_accepted_memo_fallback_iteration(tmp_path) -> None:
    reference_solver = _make_live_solver(
        d=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / "live-fallback-reference-d0",
    )
    experimental_solver = _make_live_solver(
        d=0,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / "live-fallback-experimental-d0",
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    for solver in (reference_solver, experimental_solver):
        solver.parameter_update = _staged_fallback_trigger_parameter_update

    reference_solver.assemble()
    experimental_solver.assemble()
    initial_q = _fallback_trigger_candidate_q(reference_solver)
    reference_initial_state = reference_solver.state_from_q_vector(initial_q)
    experimental_initial_state = experimental_solver.state_from_q_vector(initial_q)

    reference_state = _solve_current_implementation(reference_solver, initial_guess=reference_initial_state)
    experimental_state = _solve_current_implementation(experimental_solver, initial_guess=experimental_initial_state)

    _assert_live_solve_matches_reference(reference_solver, experimental_solver, reference_state, experimental_state)
    assert reference_solver.iteration_history[0]["linearization"] == "memo_fallback"
    assert experimental_solver.iteration_history[0]["linearization"] == "memo_fallback"
    assert reference_solver.iteration_history[0]["theta_requested"] == pytest.approx(0.1)
    assert experimental_solver.iteration_history[0]["theta_requested"] == pytest.approx(0.1)
    assert reference_solver.iteration_history[0]["alpha"] == pytest.approx(
        experimental_solver.iteration_history[0]["alpha"],
        rel=1.0e-9,
        abs=1.0e-9,
    )


def test_experimental_live_solve_sparse_matches_reference_with_accepted_memo_fallback_iteration_d1(
    tmp_path,
    monkeypatch,
) -> None:
    reference_solver = _make_live_solver(
        d=1,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / "live-fallback-reference-d1",
    )
    experimental_solver = _make_live_solver(
        d=1,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / "live-fallback-experimental-d1",
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    for solver in (reference_solver, experimental_solver):
        solver.parameter_update = _staged_d1_fallback_trigger_parameter_update

    monkeypatch.setattr(
        memo_solve_module,
        "backtracking_search",
        _patched_d1_fallback_backtracking_search(memo_solve_module.backtracking_search),
    )

    reference_state = _solve_current_implementation(reference_solver)
    experimental_state = _solve_current_implementation(experimental_solver)

    _assert_live_solve_matches_reference(reference_solver, experimental_solver, reference_state, experimental_state)
    assert reference_solver.iteration_history[0]["linearization"] == "memo_fallback"
    assert experimental_solver.iteration_history[0]["linearization"] == "memo_fallback"
    assert reference_solver.iteration_history[0]["theta_requested"] == pytest.approx(0.95)
    assert experimental_solver.iteration_history[0]["theta_requested"] == pytest.approx(0.95)
    assert reference_solver.iteration_history[0]["alpha"] == pytest.approx(
        experimental_solver.iteration_history[0]["alpha"],
        rel=1.0e-9,
        abs=1.0e-9,
    )


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_solve_sparse_matches_reference_after_refinement_transfer(tmp_path, d: int) -> None:
    coarse_reference_solver = _make_live_solver(
        d=d,
        linear_solver_backend="dense",
        num_refinements=0,
        mesh_output_dir=tmp_path / f"transfer-coarse-reference-d{d}",
    )
    coarse_experimental_solver = _make_live_solver(
        d=d,
        linear_solver_backend="sparse",
        num_refinements=0,
        mesh_output_dir=tmp_path / f"transfer-coarse-experimental-d{d}",
    )
    coarse_experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    coarse_reference_state = _solve_current_implementation(coarse_reference_solver)
    coarse_experimental_state = _solve_current_implementation(coarse_experimental_solver)
    _assert_live_solve_matches_reference(
        coarse_reference_solver,
        coarse_experimental_solver,
        coarse_reference_state,
        coarse_experimental_state,
    )

    fine_reference_solver = _make_live_solver(
        d=d,
        linear_solver_backend="dense",
        num_refinements=1,
        mesh_output_dir=tmp_path / f"transfer-fine-reference-d{d}",
    )
    fine_experimental_solver = _make_live_solver(
        d=d,
        linear_solver_backend="sparse",
        num_refinements=1,
        mesh_output_dir=tmp_path / f"transfer-fine-experimental-d{d}",
    )
    fine_experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    fine_reference_solver.assemble()
    fine_experimental_solver.assemble()
    transferred_reference = fine_reference_solver.transfer_state_from(coarse_reference_solver, coarse_reference_state)
    transferred_experimental = fine_experimental_solver.transfer_state_from(
        coarse_experimental_solver,
        coarse_experimental_state,
    )
    _assert_state_matches_reference(transferred_reference, transferred_experimental)

    fine_reference_state = _solve_current_implementation(fine_reference_solver, initial_guess=transferred_reference)
    fine_experimental_state = _solve_current_implementation(
        fine_experimental_solver,
        initial_guess=transferred_experimental,
    )
    _assert_live_solve_matches_reference(
        fine_reference_solver,
        fine_experimental_solver,
        fine_reference_state,
        fine_experimental_state,
    )


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_nonlinear_manufactured_live_saddle_matches_reference_after_context_rebuild(tmp_path, d: int) -> None:
    solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"nonlinear-context-d{d}",
    )

    # Prime the cached context with the default memo constitutive family first.
    default_q = _perturbed_admissible_q(solver)
    default_params = IterationParameters(theta=0.35, mu=7.5e-2, nu=5.0e-2)
    assemble_saddle_system_multiphenicsx(solver, default_q, default_params)

    exact = _nonlinear_exact_solution(solver)
    _configure_nonlinear_manufactured_solver(
        solver,
        exact,
        allow_dense_fallback=True,
        residual_tol=1.0e-10,
        max_it=40,
    )
    _, exact_initial_q = _project_exact_initial_state(solver, exact)
    q = _admissible_q_blend(
        solver,
        exact_initial_q,
        background_q=_background_q(solver),
    )

    experimental_matrix, experimental_rhs = assemble_saddle_system_multiphenicsx(
        solver,
        q,
        default_params,
    )
    reference_matrix, reference_rhs = assemble_saddle_system_dense(solver, q, default_params)

    np.testing.assert_allclose(experimental_matrix, reference_matrix, rtol=1.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(experimental_rhs, reference_rhs, rtol=1.0e-9, atol=1.0e-9)


def test_multiphenicsx_float64_block_matrix_creation_smoke() -> None:
    if np.dtype(PETSc.ScalarType) != np.dtype(np.float64):
        pytest.skip("Float64 multiphenics matrix smoke test requires a true float64 PETSc runtime")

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


def test_experimental_scalar_manufactured_rhs_matches_reference_after_cell_reordering(tmp_path) -> None:
    solver = _make_solver(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / "rhs-cell-map",
    )
    msh = _float64_mesh(solver)
    reference_to_dolfinx_cells = _reference_to_dolfinx_cell_map(solver, msh)
    inverse_cell_map = np.empty_like(reference_to_dolfinx_cells)
    inverse_cell_map[reference_to_dolfinx_cells] = np.arange(reference_to_dolfinx_cells.size, dtype=np.int32)

    spaces, kept_dofs, restrictions = _build_spaces(solver, msh)
    layouts, _ = _block_layouts(spaces, kept_dofs, restrictions)
    active_indicator = _active_indicator(solver, msh, reference_to_dolfinx_cells)
    mixed_space = _mixed_space(solver, msh)
    params = _resolve_frozen_iteration_parameters(solver)
    problem = _build_frozen_bulk_variational_problem(solver, mixed_space, active_indicator, params=params)

    experimental_rhs = _experimental_rhs(problem, layouts)
    reference_rhs = _assemble_manufactured_q_rhs(solver, _frozen_exact_solution(solver))

    np.testing.assert_allclose(
        experimental_rhs[layouts["P"].solution_slice()][inverse_cell_map],
        reference_rhs[solver.q_layout.P],
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        experimental_rhs[layouts["S"].solution_slice()][inverse_cell_map],
        reference_rhs[solver.q_layout.S],
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_experimental_reference_ordered_operator_matches_reference(tmp_path) -> None:
    solver = _make_solver(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / "operator-alignment",
    )
    msh = _float64_mesh(solver)
    reference_to_dolfinx_cells = _reference_to_dolfinx_cell_map(solver, msh)
    spaces, kept_dofs, restrictions = _build_spaces(solver, msh)
    layouts, t_offset = _block_layouts(spaces, kept_dofs, restrictions)
    trace_data = _build_trace_submesh(solver, msh, t_offset)
    active_indicator = _active_indicator(solver, msh, reference_to_dolfinx_cells)
    mixed_space = _mixed_space(solver, msh)
    params = _resolve_frozen_iteration_parameters(solver)
    problem = _build_frozen_bulk_variational_problem(solver, mixed_space, active_indicator, params=params)

    experimental_matrix, _ = _experimental_matrix(
        solver,
        msh,
        spaces,
        mixed_space,
        problem.jacobian_form,
        layouts,
        trace_data,
        params=params,
    )
    alignment = _build_d0_reference_alignment(
        solver,
        msh,
        spaces,
        layouts,
        trace_data,
        reference_to_dolfinx_cells,
    )
    aligned_matrix = _reference_ordered_matrix_d0(
        experimental_matrix,
        solver,
        layouts,
        trace_data,
        alignment,
    )
    frozen_params = _resolve_frozen_iteration_parameters(solver)
    reference_matrix, _ = assemble_saddle_system_dense(solver, _background_q(solver), frozen_params)

    reference_blocks = {
        "P": solver.q_layout.P,
        "S": solver.q_layout.S,
        "V_G": solver.q_layout.V_G,
        "V_S": solver.q_layout.V_S,
        "T": solver.q_layout.T,
        "U_G": slice(solver.num_q_dofs + solver.w_layout.U_G.start, solver.num_q_dofs + solver.w_layout.U_G.stop),
        "U_L": slice(solver.num_q_dofs + solver.w_layout.U_L.start, solver.num_q_dofs + solver.w_layout.U_L.stop),
    }
    mismatches: dict[tuple[str, str], float] = {}
    for row_name, row_slice in reference_blocks.items():
        for col_name, col_slice in reference_blocks.items():
            diff = aligned_matrix[row_slice, col_slice] - reference_matrix[row_slice, col_slice]
            block_max = float(np.max(np.abs(diff))) if diff.size else 0.0
            if block_max > 1.0e-10:
                mismatches[(row_name, col_name)] = block_max

    assert mismatches == {}


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_exact_saddle_matches_reference_initial_state(tmp_path, d: int) -> None:
    solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-initial-d{d}",
    )
    q = solver.vector_from_state(solver.make_initial_state())
    params = IterationParameters(theta=1.0, mu=0.0, nu=0.0)

    experimental_matrix, experimental_rhs = assemble_exact_full_newton_saddle_system_multiphenicsx(
        solver,
        q,
        params,
    )
    reference_matrix, reference_rhs = assemble_saddle_system_dense(solver, q, params)

    np.testing.assert_allclose(experimental_matrix, reference_matrix, rtol=1.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(experimental_rhs, reference_rhs, rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_exact_saddle_matches_reference_with_regularization(tmp_path, d: int) -> None:
    solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-regularized-d{d}",
    )
    q = _perturbed_admissible_q(solver)
    params = IterationParameters(theta=1.0, mu=7.5e-2, nu=5.0e-2)

    experimental_matrix, experimental_rhs = assemble_exact_full_newton_saddle_system_multiphenicsx(
        solver,
        q,
        params,
    )
    reference_matrix, reference_rhs = assemble_saddle_system_dense(solver, q, params)

    np.testing.assert_allclose(experimental_matrix, reference_matrix, rtol=1.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(experimental_rhs, reference_rhs, rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_generic_saddle_matches_reference_with_theta_less_than_one(tmp_path, d: int) -> None:
    solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-generic-theta-d{d}",
    )
    q = _perturbed_admissible_q(solver)
    params = IterationParameters(theta=0.35, mu=7.5e-2, nu=5.0e-2)

    experimental_matrix, experimental_rhs = assemble_saddle_system_multiphenicsx(
        solver,
        q,
        params,
    )
    reference_matrix, reference_rhs = assemble_saddle_system_dense(solver, q, params)

    np.testing.assert_allclose(experimental_matrix, reference_matrix, rtol=1.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(experimental_rhs, reference_rhs, rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_saddle_dispatch_matches_reference_dense_operator_path(tmp_path, d: int) -> None:
    solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-dispatch-dense-d{d}",
    )
    solver.memo_requested_implementation_backend = "multiphenicsx"

    q = _perturbed_admissible_q(solver)
    params = IterationParameters(theta=0.35, mu=7.5e-2, nu=5.0e-2)

    experimental_matrix, experimental_rhs = assemble_saddle_system(solver, q, params)
    reference_matrix, reference_rhs = assemble_saddle_system_dense(solver, q, params)

    np.testing.assert_allclose(experimental_matrix, reference_matrix, rtol=1.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(experimental_rhs, reference_rhs, rtol=1.0e-9, atol=1.0e-9)
    assert solver.memo_implementation_backend == "multiphenicsx"


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_saddle_dispatch_sparse_matches_reference_operator_path(tmp_path, d: int) -> None:
    solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-dispatch-sparse-d{d}",
    )
    solver.memo_requested_implementation_backend = "multiphenicsx"
    solver.memo_linear_solver_backend = "sparse"

    q = _perturbed_admissible_q(solver)
    params = IterationParameters(theta=0.35, mu=7.5e-2, nu=5.0e-2)

    experimental_matrix, experimental_rhs = assemble_saddle_system(solver, q, params)
    reference_matrix, reference_rhs = assemble_saddle_system_dense(solver, q, params)
    native_metadata = getattr(solver, "_memo_multiphenicsx_native_linear_solve_metadata", None)

    assert native_metadata is not None
    assert experimental_matrix.getType().lower() == "seqaij"
    assert experimental_matrix.getSize() == reference_matrix.shape
    assert experimental_rhs.shape == reference_rhs.shape
    np.testing.assert_allclose(native_metadata.reference_rhs, reference_rhs, rtol=1.0e-9, atol=1.0e-9)
    assert native_metadata.q_indices.shape == (solver.num_q_dofs,)
    assert native_metadata.w_indices.shape == (solver.num_w_dofs,)
    assert not np.array_equal(native_metadata.q_indices, np.arange(solver.num_q_dofs, dtype=np.int32))


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_sparse_direct_solve_projects_native_solution_to_reference(tmp_path, d: int) -> None:
    reference_solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-native-solve-reference-d{d}",
    )
    experimental_solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / f"live-native-solve-experimental-d{d}",
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    q = _perturbed_admissible_q(reference_solver)
    params = IterationParameters(theta=0.35, mu=7.5e-2, nu=5.0e-2)

    reference_matrix, reference_rhs = assemble_saddle_system_dense(reference_solver, q, params)
    reference_solution = solve_linear_system(reference_solver, reference_matrix, reference_rhs)

    experimental_matrix, experimental_rhs = assemble_saddle_system(experimental_solver, q, params)
    experimental_solution = solve_linear_system(experimental_solver, experimental_matrix, experimental_rhs)

    np.testing.assert_allclose(experimental_solution, reference_solution, rtol=1.0e-9, atol=1.0e-9)
    assert experimental_solver.latest_linear_solve_diagnostics.get("matrix_storage") == "petsc_aij_native_reduced"
    assert experimental_solver.latest_linear_solve_diagnostics.get("linear_operator_ordering") == "multiphenicsx_reduced"
    assert (
        experimental_solver.latest_linear_solve_diagnostics.get("linear_solution_ordering")
        == "reference_projected_from_multiphenicsx_reduced"
    )
    assert experimental_solver.latest_linear_solve_diagnostics.get("native_split_layout") == "native_qw_general_is"


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_sparse_linear_step_matches_reference_full_newton(tmp_path, d: int) -> None:
    reference_solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-step-reference-full-newton-d{d}",
    )
    experimental_solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / f"live-step-experimental-full-newton-d{d}",
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    q = reference_solver.vector_from_state(reference_solver.make_initial_state())
    params = IterationParameters(theta=1.0, mu=0.0, nu=0.0)

    reference_step = _run_linearized_step(reference_solver, q, params, linearization="full_newton")
    experimental_step = _run_linearized_step(experimental_solver, q, params, linearization="full_newton")

    _assert_linearized_step_matches_reference(reference_step, experimental_step, rtol=1.0e-6, atol=1.0e-7)
    assert reference_step.accepted is True
    assert experimental_step.accepted is True
    assert reference_step.linear_solve_diagnostics.get("implementation_backend") == "reference"
    assert experimental_step.linear_solve_diagnostics.get("implementation_backend") == "multiphenicsx"
    assert reference_step.linear_solve_diagnostics.get("linear_backend_used") == "dense"
    assert experimental_step.linear_solve_diagnostics.get("linear_backend_used") == "sparse"
    assert experimental_step.linear_solve_diagnostics.get("matrix_storage") == "petsc_aij_native_reduced"
    assert experimental_step.linear_solve_diagnostics.get("linear_operator_ordering") == "multiphenicsx_reduced"
    assert (
        experimental_step.linear_solve_diagnostics.get("linear_solution_ordering")
        == "reference_projected_from_multiphenicsx_reduced"
    )


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_sparse_linear_step_matches_reference_memo_fallback(tmp_path, d: int) -> None:
    reference_solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-step-reference-fallback-d{d}",
    )
    experimental_solver = _make_solver(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / f"live-step-experimental-fallback-d{d}",
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    q = _perturbed_admissible_q(reference_solver)
    params = IterationParameters(theta=0.35, mu=7.5e-2, nu=5.0e-2)

    reference_step = _run_linearized_step(reference_solver, q, params, linearization="memo_fallback")
    experimental_step = _run_linearized_step(experimental_solver, q, params, linearization="memo_fallback")

    _assert_linearized_step_matches_reference(reference_step, experimental_step)
    assert reference_step.accepted is True
    assert experimental_step.accepted is True
    assert reference_step.linear_solve_diagnostics.get("implementation_backend") == "reference"
    assert experimental_step.linear_solve_diagnostics.get("implementation_backend") == "multiphenicsx"
    assert reference_step.linear_solve_diagnostics.get("linear_backend_used") == "dense"
    assert experimental_step.linear_solve_diagnostics.get("linear_backend_used") == "sparse"
    assert experimental_step.linear_solve_diagnostics.get("matrix_storage") == "petsc_aij_native_reduced"
    assert experimental_step.linear_solve_diagnostics.get("linear_operator_ordering") == "multiphenicsx_reduced"
    assert (
        experimental_step.linear_solve_diagnostics.get("linear_solution_ordering")
        == "reference_projected_from_multiphenicsx_reduced"
    )


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_live_sparse_path_disables_dense_fallback_factory(tmp_path, d: int) -> None:
    solver = _make_live_solver(
        d=d,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / f"live-no-dense-fallback-d{d}",
    )
    solver.memo_requested_implementation_backend = "multiphenicsx"

    q = _perturbed_admissible_q(solver)
    params = IterationParameters(theta=1.0, mu=0.0, nu=0.0)

    assert _dense_saddle_factory_for_current_implementation(solver, q, params) is None


@pytest.mark.parametrize(
    ("d", "expected_strategy", "expected_retry_used"),
    [
        (0, "gmres_fieldsplit_schur", False),
        (1, "gmres_lu_shifted_pmat_retry", True),
    ],
)
def test_experimental_live_iterative_fieldsplit_solve_projects_native_solution_to_reference(
    tmp_path,
    d: int,
    expected_strategy: str,
    expected_retry_used: bool,
) -> None:
    reference_solver = _make_live_solver(
        d=d,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-native-solve-reference-iterative-d{d}",
    )
    experimental_solver = _make_live_solver(
        d=d,
        linear_solver_backend="iterative",
        mesh_output_dir=tmp_path / f"live-native-solve-experimental-iterative-d{d}",
        petsc_options=_ITERATIVE_FIELDSPLIT_SOLVER_OPTIONS,
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    q = _perturbed_admissible_q(reference_solver)
    params = IterationParameters(theta=1.0, mu=0.0, nu=0.0)

    reference_matrix, reference_rhs = assemble_saddle_system_dense(reference_solver, q, params)
    reference_solution = solve_linear_system(reference_solver, reference_matrix, reference_rhs)

    experimental_matrix, experimental_rhs = assemble_saddle_system(experimental_solver, q, params)
    experimental_solution = solve_linear_system(experimental_solver, experimental_matrix, experimental_rhs)

    np.testing.assert_allclose(experimental_solution, reference_solution, rtol=1.0e-8, atol=1.0e-8)
    _assert_native_iterative_diagnostics(
        experimental_solver.latest_linear_solve_diagnostics,
        retry_used=expected_retry_used,
        strategy=expected_strategy,
    )


@pytest.mark.parametrize(
    ("d", "expected_strategy", "expected_retry_used"),
    [
        (0, "gmres_fieldsplit_schur", False),
        (1, "gmres_lu_shifted_pmat_retry", True),
    ],
)
def test_experimental_live_iterative_fieldsplit_linear_step_matches_reference_full_newton(
    tmp_path,
    d: int,
    expected_strategy: str,
    expected_retry_used: bool,
) -> None:
    reference_solver = _make_live_solver(
        d=d,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-step-reference-iterative-full-newton-d{d}",
    )
    experimental_solver = _make_live_solver(
        d=d,
        linear_solver_backend="iterative",
        mesh_output_dir=tmp_path / f"live-step-experimental-iterative-full-newton-d{d}",
        petsc_options=_ITERATIVE_FIELDSPLIT_SOLVER_OPTIONS,
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    q = _perturbed_admissible_q(reference_solver)
    params = IterationParameters(theta=1.0, mu=0.0, nu=0.0)

    reference_step = _run_linearized_step(reference_solver, q, params, linearization="full_newton")
    experimental_step = _run_linearized_step(experimental_solver, q, params, linearization="full_newton")

    _assert_linearized_step_matches_reference(reference_step, experimental_step, rtol=1.0e-6, atol=1.0e-7)
    assert experimental_step.linear_solve_diagnostics.get("implementation_backend") == "multiphenicsx"
    _assert_native_iterative_diagnostics(
        experimental_step.linear_solve_diagnostics,
        retry_used=expected_retry_used,
        strategy=expected_strategy,
    )


@pytest.mark.parametrize(
    ("d", "expected_strategy", "expected_retry_used"),
    [
        (0, "gmres_fieldsplit_schur", False),
        (1, "gmres_lu_shifted_pmat_retry", True),
    ],
)
def test_experimental_live_iterative_fieldsplit_linear_step_matches_reference_memo_fallback(
    tmp_path,
    d: int,
    expected_strategy: str,
    expected_retry_used: bool,
) -> None:
    reference_solver = _make_live_solver(
        d=d,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"live-step-reference-iterative-fallback-d{d}",
    )
    experimental_solver = _make_live_solver(
        d=d,
        linear_solver_backend="iterative",
        mesh_output_dir=tmp_path / f"live-step-experimental-iterative-fallback-d{d}",
        petsc_options=_ITERATIVE_FIELDSPLIT_SOLVER_OPTIONS,
    )
    experimental_solver.memo_requested_implementation_backend = "multiphenicsx"

    q = _perturbed_admissible_q(reference_solver)
    params = IterationParameters(theta=0.35, mu=7.5e-2, nu=5.0e-2)

    reference_step = _run_linearized_step(reference_solver, q, params, linearization="memo_fallback")
    experimental_step = _run_linearized_step(experimental_solver, q, params, linearization="memo_fallback")

    _assert_linearized_step_matches_reference(reference_step, experimental_step, rtol=1.0e-6, atol=1.0e-7)
    assert experimental_step.linear_solve_diagnostics.get("implementation_backend") == "multiphenicsx"
    _assert_native_iterative_diagnostics(
        experimental_step.linear_solve_diagnostics,
        retry_used=expected_retry_used,
        strategy=expected_strategy,
    )


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_multiphenicsx_single_level_smoke(tmp_path, d: int) -> None:
    level = solve_manufactured_level_multiphenicsx(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"experimental-d{d}-r0",
    )

    _assert_float64_runtime(level)
    assert level.residual_norm < _STRICT_RESIDUAL_TOLERANCE
    assert level.linear_solve_diagnostics.get("implementation_backend") == "multiphenicsx"
    assert level.linear_solve_diagnostics.get("linear_backend_used") == "dense"
    assert level.linear_solve_diagnostics.get("matrix_storage") == "petsc_dense_from_mixed_csr"
    assert level.linear_solve_diagnostics.get("factor_solver_type") == "petsc_lu"
    assert level.linear_solve_diagnostics.get("ksp_reason", 0) > 0
    assert level.linear_solve_diagnostics.get("bulk_assembly") == "dolfinx_mixed_csr"
    assert level.linear_solve_diagnostics.get("trace_assembly") == "dolfinx_submesh_forms"
    assert level.linear_solve_diagnostics.get("dense_fallback_used") is False
    for field_name in _ALL_FIELDS:
        assert np.isfinite(level.errors[field_name])


def test_experimental_multiphenicsx_sparse_single_level_smoke(tmp_path) -> None:
    level = solve_manufactured_level_multiphenicsx(
        N=1,
        d=0,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="sparse",
        mesh_output_dir=tmp_path / "experimental-sparse-d0-r0",
    )

    _assert_float64_runtime(level)
    assert level.residual_norm < _STRICT_RESIDUAL_TOLERANCE
    assert level.linear_solve_diagnostics.get("implementation_backend") == "multiphenicsx"
    assert level.linear_solve_diagnostics.get("linear_backend_used") == "sparse"
    assert level.linear_solve_diagnostics.get("linear_factor_solver_used") is not None
    assert level.linear_solve_diagnostics.get("matrix_storage") == "petsc_aij_from_dense_spike"
    assert level.linear_solve_diagnostics.get("dense_fallback_used") is False


@pytest.mark.slow
@pytest.mark.parametrize("d", [0, 1])
def test_experimental_multiphenicsx_refinement_reduces_primary_q_errors(tmp_path, d: int) -> None:
    coarse = solve_manufactured_level_multiphenicsx(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"coarse-d{d}",
    )
    fine = solve_manufactured_level_multiphenicsx(
        N=1,
        d=d,
        varphi=0.1,
        refinement=1,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"fine-d{d}",
    )

    _assert_float64_runtime(coarse)
    _assert_float64_runtime(fine)
    assert coarse.residual_norm < _STRICT_RESIDUAL_TOLERANCE
    assert fine.residual_norm < _STRICT_RESIDUAL_TOLERANCE
    for field_name in _PRIMARY_Q_FIELDS:
        assert fine.errors[field_name] < coarse.errors[field_name]
    for field_name in _ALL_FIELDS:
        assert np.isfinite(coarse.errors[field_name])
        assert np.isfinite(fine.errors[field_name])


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_multiphenicsx_dense_parity_single_level(tmp_path, d: int) -> None:
    experimental = solve_manufactured_level_multiphenicsx(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"experimental-d{d}",
    )
    reference = solve_manufactured_level(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"reference-d{d}",
    )

    _assert_float64_runtime(experimental)
    np.testing.assert_allclose(
        experimental.q,
        reference.q,
        rtol=_STRICT_COEFFICIENT_PARITY_RTOL,
        atol=_STRICT_COEFFICIENT_PARITY_ATOL,
    )
    np.testing.assert_allclose(
        experimental.w,
        reference.w,
        rtol=_STRICT_COEFFICIENT_PARITY_RTOL,
        atol=_STRICT_COEFFICIENT_PARITY_ATOL,
    )


@pytest.mark.parametrize("d", [0, 1])
def test_experimental_multiphenicsx_dense_error_parity_single_level(tmp_path, d: int) -> None:
    experimental = solve_manufactured_level_multiphenicsx(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"experimental-errors-d{d}",
    )
    reference = solve_manufactured_level(
        N=1,
        d=d,
        varphi=0.1,
        refinement=0,
        linear_solver_backend="dense",
        mesh_output_dir=tmp_path / f"reference-errors-d{d}",
    )

    for field_name in _ALL_FIELDS:
        np.testing.assert_allclose(
            experimental.errors[field_name],
            reference.errors[field_name],
            rtol=1.0e-1,
            atol=2.0e-1,
        )
