"""Integration tests for memo backend acceleration hooks."""

from __future__ import annotations

import csv
import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")
from petsc4py import PETSc

import flowcell_2d.memo_backend.assembly as memo_assembly
from flowcell_2d.memo_backend.assembly import (
    assemble_a_L_matrix,
    assemble_a_N_matrix,
    assemble_linearized_q_matrix,
    assemble_nonlinear_q_vector,
    assemble_saddle_system,
    assemble_saddle_system_dense,
    assemble_trace_regularization,
    solve_linear_system,
)
from flowcell_2d.memo_backend.constitutive import compute_parameter_estimates
from flowcell_2d.memo_backend.model import IterationParameters
from flowcell_2d.memo_backend.solve import fraction_to_boundary_scale
from flowcell_2d.memo_backend.runtime import (
    resolve_implementation_backend,
    resolve_kernel_backend,
    resolve_linear_solver_backend,
)
from flowcell_2d.memo_flow_cell import MemoFlowCell, MemoIterationControls, MemoParameters


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


def _controls(*, nu_fixed: float = 1.0e-3) -> MemoIterationControls:
    return MemoIterationControls(
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=nu_fixed,
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        max_it=40,
    )


def _build_solver(
    tmp_path: Path,
    *,
    backend: str,
    linear_backend: str = "dense",
    N: int = 1,
    d: int = 0,
    nu_fixed: float = 1.0e-3,
) -> MemoFlowCell:
    os.environ["FLOWCELL_MEMO_KERNEL_BACKEND"] = backend
    os.environ["FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND"] = linear_backend
    solver = MemoFlowCell(
        N=N,
        d=d,
        controls=_controls(nu_fixed=nu_fixed),
        mesh_output_dir=tmp_path / f"{backend}-{linear_backend}-N{N}-d{d}",
        **_scaled_kwargs(),
    )
    solver.validation_backend.memo_requested_implementation_backend = "reference"
    solver.validation_backend.memo_allow_dense_fallback = True
    return solver


def _assert_estimates_close(lhs, rhs) -> None:
    for field in lhs.__dataclass_fields__:
        assert getattr(lhs, field) == pytest.approx(getattr(rhs, field), rel=1.0e-7, abs=1.0e-10)


def _auto_controls() -> MemoIterationControls:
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


def _first_linear_step(backend) -> tuple[np.ndarray, float, dict[str, float | int | str | bool | None]]:
    backend.assemble()
    q = backend.vector_from_state(backend.make_initial_state())
    params = backend.select_iteration_parameters(q, theta_previous=backend.theta_initial)
    saddle, rhs = assemble_saddle_system(backend, q, params)
    dense_fallback_factory = None
    if isinstance(saddle, PETSc.Mat):
        dense_fallback_factory = lambda: assemble_saddle_system_dense(backend, q, params)[0]
    solution = solve_linear_system(backend, saddle, rhs, dense_fallback_factory=dense_fallback_factory)
    delta_q = solution[: backend.num_q_dofs]
    alpha = fraction_to_boundary_scale(backend, q, delta_q)
    return delta_q, alpha, dict(backend.latest_linear_solve_diagnostics or {})


def _mock_linear_solve_attempts(
    monkeypatch: pytest.MonkeyPatch,
    scripted_results: dict[tuple[str, str | None, int], tuple[bool, bool, str | None]],
) -> list[tuple[str, str | None, int]]:
    attempts: list[tuple[str, str | None, int]] = []

    def _fake_solve_with_petsc_ksp(
        solver,
        matrix,
        rhs: np.ndarray,
        *,
        backend: str,
        factor_solver: str | None,
        retry_used: bool,
        use_solver_storage: bool,
        ignore_user_factor_override: bool,
        attempt_index: int,
    ) -> tuple[bool, np.ndarray, dict[str, float | int | str | bool | None]]:
        del matrix, rhs, use_solver_storage, ignore_user_factor_override
        key = (backend, factor_solver, attempt_index)
        attempts.append(key)
        if key not in scripted_results:
            raise AssertionError(f"Unexpected linear solve attempt {key!r}")
        success, expected_retry_used, expected_factor_solver = scripted_results[key]
        assert retry_used is expected_retry_used
        assert factor_solver == expected_factor_solver
        diagnostics = {
            "linear_backend_used": backend,
            "linear_factor_solver_used": factor_solver,
            "linear_solve_retry_used": retry_used,
            "linear_ksp_reason": 1 if success else -1,
            "linear_ksp_reason_name": "CONVERGED_RTOL" if success else "DIVERGED_PC_FAILED",
        }
        return success, np.zeros(solver.num_dofs, dtype=float), diagnostics

    monkeypatch.setattr(memo_assembly, "_solve_with_petsc_ksp", _fake_solve_with_petsc_ksp)
    return attempts


@pytest.mark.slow
@pytest.mark.parametrize("d", [0, 1])
def test_native_backend_matches_python_local_assembly_routines(tmp_path, d: int) -> None:
    pytest.importorskip("flowcell_2d._memo_kernels")

    python_solver = _build_solver(tmp_path, backend="python", linear_backend="dense", d=d)
    native_solver = _build_solver(tmp_path, backend="native", linear_backend="dense", d=d)

    python_backend = python_solver.validation_backend
    native_backend = native_solver.validation_backend
    python_backend.assemble()
    native_backend.assemble()

    python_q = python_backend.vector_from_state(python_backend.make_initial_state())
    native_q = native_backend.vector_from_state(native_backend.make_initial_state())
    np.testing.assert_allclose(native_q, python_q)

    np.testing.assert_allclose(
        assemble_nonlinear_q_vector(native_backend, native_q),
        assemble_nonlinear_q_vector(python_backend, python_q),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        assemble_a_N_matrix(native_backend, native_q),
        assemble_a_N_matrix(python_backend, python_q),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        assemble_a_L_matrix(native_backend, native_q),
        assemble_a_L_matrix(python_backend, python_q),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        assemble_trace_regularization(native_backend, 1.0e-3),
        assemble_trace_regularization(python_backend, 1.0e-3),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    _assert_estimates_close(
        compute_parameter_estimates(native_backend, native_q),
        compute_parameter_estimates(python_backend, python_q),
    )


@pytest.mark.slow
def test_native_backend_matches_python_small_case(tmp_path) -> None:
    pytest.importorskip("flowcell_2d._memo_kernels")

    python_solver = _build_solver(tmp_path, backend="python", linear_backend="dense")
    native_solver = _build_solver(tmp_path, backend="native", linear_backend="dense")

    python_solver.assemble()
    native_solver.assemble()

    python_state = python_solver.solve()
    native_state = native_solver.solve()

    np.testing.assert_allclose(native_state.P, python_state.P, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(native_state.S, python_state.S, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(native_state.V_G, python_state.V_G, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(native_state.V_S, python_state.V_S, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(native_state.T, python_state.T, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(native_state.U_G, python_state.U_G, rtol=5.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(native_state.U_L, python_state.U_L, rtol=5.0e-6, atol=1.0e-9)

    native_observables = native_solver.outlet_observables(native_state)
    python_observables = python_solver.outlet_observables(python_state)
    assert native_observables.ug_out == pytest.approx(python_observables.ug_out, rel=1.0e-6, abs=1.0e-9)
    assert native_observables.ul_out == pytest.approx(python_observables.ul_out, rel=1.0e-6, abs=1.0e-9)
    assert native_observables.s_out == pytest.approx(python_observables.s_out, rel=1.0e-6, abs=1.0e-9)
    assert native_solver.validation_backend.memo_kernel_backend == "native"
    assert python_solver.validation_backend.memo_kernel_backend == "python"


@pytest.mark.slow
def test_sparse_linear_backend_matches_dense_small_case(tmp_path) -> None:
    dense_solver = _build_solver(tmp_path, backend="python", linear_backend="dense")
    sparse_solver = _build_solver(tmp_path, backend="python", linear_backend="sparse")

    dense_solver.assemble()
    sparse_solver.assemble()

    dense_state = dense_solver.solve()
    sparse_state = sparse_solver.solve()

    np.testing.assert_allclose(sparse_state.P, dense_state.P, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(sparse_state.S, dense_state.S, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(sparse_state.V_G, dense_state.V_G, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(sparse_state.V_S, dense_state.V_S, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(sparse_state.T, dense_state.T, rtol=1.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(sparse_state.U_G, dense_state.U_G, rtol=5.0e-6, atol=1.0e-9)
    np.testing.assert_allclose(sparse_state.U_L, dense_state.U_L, rtol=5.0e-6, atol=1.0e-9)

    sparse_observables = sparse_solver.outlet_observables(sparse_state)
    dense_observables = dense_solver.outlet_observables(dense_state)
    assert sparse_observables.ug_out == pytest.approx(dense_observables.ug_out, rel=1.0e-6, abs=1.0e-9)
    assert sparse_observables.ul_out == pytest.approx(dense_observables.ul_out, rel=1.0e-6, abs=1.0e-9)
    assert sparse_observables.s_out == pytest.approx(dense_observables.s_out, rel=1.0e-6, abs=1.0e-9)
    assert sparse_solver.validation_backend.memo_linear_solver_backend == "sparse"
    assert sparse_solver.validation_backend.memo_factor_solver_type in {"mumps", "superlu_dist"}
    assert dense_solver.validation_backend.memo_linear_solver_backend == "dense"


@pytest.mark.slow
def test_sparse_direct_top_left_block_matches_dense_linearization(tmp_path) -> None:
    pytest.importorskip("flowcell_2d._memo_kernels")

    solver = _build_solver(tmp_path, backend="native", linear_backend="sparse")
    backend = solver.validation_backend
    backend.assemble()

    q = backend.vector_from_state(backend.make_initial_state())
    params = IterationParameters(theta=1.0, mu=0.0, nu=1.0e-3)
    dense_top_left = assemble_linearized_q_matrix(backend, q, params)
    matrix, _ = assemble_saddle_system(backend, q, params)
    rows = np.arange(backend.num_q_dofs, dtype=np.int32)
    sparse_top_left = matrix.getValues(rows, rows)

    scalar_eps = float(np.finfo(PETSc.ScalarType).eps)
    np.testing.assert_allclose(
        sparse_top_left,
        dense_top_left,
        rtol=50.0 * scalar_eps,
        atol=1000.0 * scalar_eps,
    )


def test_runtime_defaults_prefer_native_and_sparse(monkeypatch) -> None:
    pytest.importorskip("flowcell_2d._memo_kernels")

    monkeypatch.delenv("FLOWCELL_MEMO_KERNEL_BACKEND", raising=False)
    monkeypatch.delenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", raising=False)
    monkeypatch.delenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", raising=False)

    implementation_backend = resolve_implementation_backend()
    kernel_backend, native_module = resolve_kernel_backend()
    linear_backend, factor_solver = resolve_linear_solver_backend()

    assert implementation_backend == "multiphenicsx"
    assert kernel_backend == "native"
    assert native_module is not None
    assert linear_backend == "sparse"
    assert factor_solver == "mumps"


@pytest.mark.slow
def test_default_sparse_runtime_returns_finite_first_step_on_higher_order_refined_case(tmp_path, monkeypatch) -> None:
    pytest.importorskip("flowcell_2d._memo_kernels")

    monkeypatch.delenv("FLOWCELL_MEMO_KERNEL_BACKEND", raising=False)
    monkeypatch.delenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", raising=False)

    solver = MemoFlowCell(
        N=4,
        d=1,
        num_refinements=1,
        controls=_auto_controls(),
        mesh_output_dir=tmp_path / "default-higher-order",
        **_scaled_kwargs(),
    )
    solver.validation_backend.memo_requested_implementation_backend = "reference"
    solver.validation_backend.memo_allow_dense_fallback = True
    delta_q, alpha, diagnostics = _first_linear_step(solver.validation_backend)

    assert np.isfinite(delta_q).all()
    assert alpha > 0.0
    assert diagnostics["linear_backend_used"] == "sparse"
    assert diagnostics["linear_factor_solver_used"] in solver.validation_backend.memo_sparse_factor_solver_candidates
    if diagnostics["linear_solve_retry_used"]:
        assert diagnostics["linear_factor_solver_used"] != solver.validation_backend.memo_sparse_factor_solver_candidates[0]


@pytest.mark.slow
def test_sparse_runtime_retries_from_mumps_to_superlu_dist_on_reproducer(tmp_path, monkeypatch) -> None:
    solver = MemoFlowCell(
        N=4,
        d=1,
        num_refinements=1,
        controls=_auto_controls(),
        mesh_output_dir=tmp_path / "mumps-retry",
        **_scaled_kwargs(),
    )
    backend = solver.validation_backend
    backend.memo_requested_implementation_backend = "reference"
    backend.memo_allow_dense_fallback = True
    backend.memo_sparse_factor_solver_candidates = ("mumps", "superlu_dist")
    attempts = _mock_linear_solve_attempts(
        monkeypatch,
        {
            ("sparse", "mumps", 0): (False, False, "mumps"),
            ("sparse", "superlu_dist", 1): (True, True, "superlu_dist"),
        },
    )

    delta_q, alpha, diagnostics = _first_linear_step(backend)

    assert np.isfinite(delta_q).all()
    assert alpha > 0.0
    assert diagnostics["linear_backend_used"] == "sparse"
    assert diagnostics["linear_factor_solver_used"] == "superlu_dist"
    assert diagnostics["linear_solve_retry_used"] is True
    assert attempts == [("sparse", "mumps", 0), ("sparse", "superlu_dist", 1)]


@pytest.mark.slow
def test_dense_qr_fallback_is_used_when_sparse_factor_candidates_fail(tmp_path, monkeypatch) -> None:
    solver = MemoFlowCell(
        N=4,
        d=1,
        num_refinements=1,
        controls=_auto_controls(),
        mesh_output_dir=tmp_path / "dense-fallback",
        **_scaled_kwargs(),
    )
    backend = solver.validation_backend
    backend.memo_requested_implementation_backend = "reference"
    backend.memo_allow_dense_fallback = True
    backend.memo_sparse_factor_solver_candidates = ("mumps",)
    attempts = _mock_linear_solve_attempts(
        monkeypatch,
        {
            ("sparse", "mumps", 0): (False, False, "mumps"),
            ("dense", None, 1): (True, True, None),
        },
    )

    delta_q, alpha, diagnostics = _first_linear_step(backend)

    assert np.isfinite(delta_q).all()
    assert alpha > 0.0
    assert diagnostics["linear_backend_used"] == "dense"
    assert diagnostics["linear_factor_solver_used"] is None
    assert diagnostics["linear_solve_retry_used"] is True
    assert diagnostics["dense_fallback_used"] is True
    assert diagnostics["linear_backend_requested"] == "sparse"
    assert diagnostics["linear_retry_backend_used"] == "sparse"
    assert diagnostics["linear_retry_factor_solver_used"] == "mumps"
    assert diagnostics["linear_retry_ksp_reason_name"] == "DIVERGED_PC_FAILED"
    assert attempts == [("sparse", "mumps", 0), ("dense", None, 1)]


@pytest.mark.slow
def test_field_errors_use_direct_fine_quadrature_not_transfer_path(tmp_path, monkeypatch) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")

    def _unexpected_transfer(*_args, **_kwargs):
        raise AssertionError("_field_errors should not call the transfer path")

    monkeypatch.setattr(module, "_transfer_to_reference", _unexpected_transfer)

    coarse = _build_solver(tmp_path, backend="native", linear_backend="sparse", N=1)
    fine = _build_solver(tmp_path, backend="native", linear_backend="sparse", N=2)

    coarse_state = coarse.make_initial_state()
    floor = coarse.validation_backend.saturation_floor
    coarse_state.S[:] = floor * 1.1
    coarse_state.T[:] = floor * 1.1
    fine_state = fine.make_initial_state()

    report = module._field_errors(coarse, coarse_state, fine, fine_state)

    assert isinstance(report, module.FieldErrorReport)
    for metric in (*report.q_fields.values(), *report.w_fields.values(), report.q_total, report.w_total):
        assert np.isfinite(metric.absolute)
        assert np.isfinite(metric.reference)
        assert metric.absolute >= 0.0
        assert metric.reference >= 0.0


@pytest.mark.slow
def test_public_transfer_state_from_recenters_near_boundary_state(tmp_path) -> None:
    coarse = _build_solver(tmp_path, backend="native", linear_backend="sparse", N=1)
    fine = _build_solver(tmp_path, backend="native", linear_backend="sparse", N=2)

    source_state = coarse.make_initial_state()
    floor = coarse.validation_backend.saturation_floor
    source_state.S[:] = floor * 1.1
    source_state.T[:] = floor * 1.1

    exact = fine.validation_backend.transfer_state_exact_from(coarse.validation_backend, source_state)
    wrapped = fine.transfer_state_from(coarse, source_state)

    q_exact = fine.validation_backend.vector_from_state(exact)
    q_wrapped = fine.validation_backend.vector_from_state(wrapped)
    q_default = fine.validation_backend.vector_from_state(fine.make_initial_state())

    assert fine.validation_backend.state_is_admissible(q_wrapped)
    assert not np.allclose(q_wrapped, q_exact)
    assert np.isfinite(wrapped.U_G).all()
    assert np.isfinite(wrapped.U_L).all()
    observables = fine.outlet_observables(wrapped)
    assert np.isfinite(observables.ug_out)
    assert np.isfinite(observables.ul_out)
    assert np.isfinite(observables.s_out)

    delta = q_exact - q_default
    changed = np.abs(delta) > 1.0e-12
    assert np.any(changed)
    alpha = float(np.median((q_wrapped[changed] - q_default[changed]) / delta[changed]))
    np.testing.assert_allclose(
        q_wrapped[changed],
        q_default[changed] + alpha * delta[changed],
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert 0.0 < alpha < 1.0


@pytest.mark.slow
def test_native_backend_matches_python_reduced_convergence_csv(tmp_path, monkeypatch) -> None:
    pytest.importorskip("flowcell_2d._memo_kernels")

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")
    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path)
    # N=2 is the smallest ladder that converges reliably for both kernel
    # backends in this environment while still exercising a true coarse/fine
    # error report.
    N = 2

    monkeypatch.setenv("FLOWCELL_MEMO_KERNEL_BACKEND", "python")
    monkeypatch.delenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", raising=False)
    python_csv = Path(
        module.write_convergence_csv(
            N=N,
            k=1,
            varphi=0.1,
            num_refinements_min=0,
            num_refinements_max=1,
        )
    )
    python_data = np.genfromtxt(python_csv, delimiter=",", names=True)

    monkeypatch.setenv("FLOWCELL_MEMO_KERNEL_BACKEND", "native")
    monkeypatch.delenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", raising=False)
    native_csv = Path(
        module.write_convergence_csv(
            N=N,
            k=1,
            varphi=0.1,
            num_refinements_min=0,
            num_refinements_max=1,
        )
    )

    native_data = np.genfromtxt(native_csv, delimiter=",", names=True)

    assert python_data.dtype.names == native_data.dtype.names
    for name in python_data.dtype.names:
        np.testing.assert_allclose(native_data[name], python_data[name], rtol=1.0e-6, atol=1.0e-8)


@pytest.mark.slow
def test_default_runtime_reduced_convergence_csv_completes_on_stable_ladder(tmp_path, monkeypatch) -> None:
    pytest.importorskip("flowcell_2d._memo_kernels")

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")

    monkeypatch.delenv("FLOWCELL_MEMO_KERNEL_BACKEND", raising=False)
    monkeypatch.delenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", raising=False)
    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path)

    csv_path = Path(
        module.write_convergence_csv(
            N=2,
            k=1,
            varphi=0.1,
            num_refinements_min=0,
            num_refinements_max=1,
        )
    )
    data = np.genfromtxt(csv_path, delimiter=",", names=True)

    assert csv_path.exists()
    assert np.isfinite(np.atleast_1d(data["P"])).all()
    assert np.isfinite(np.atleast_1d(data["Vg"])).all()


def test_manufactured_script_smoke_writes_policy_traceable_sidecars(tmp_path, monkeypatch) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_memo_manufactured_convergence")

    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path / "simulations")
    monkeypatch.setattr(module, "MESH_DIR", tmp_path / "meshes")

    common_kwargs = {
        "kind": "frozen",
        "N": 1,
        "k": 1,
        "varphi": 0.1,
        "refinement_min": 0,
        "refinement_max": 0,
        "rate_fit_count": 1,
        "implementation_backend": "reference",
        "linear_backend": "dense",
        "iterative_preconditioner_preset": module.DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
        "iterative_q_pc_type": None,
        "iterative_w_pc_type": None,
        "factor_solver_type": None,
    }
    auto_csv, auto_rates = module.write_manufactured_convergence_csv(
        **common_kwargs,
        policy=module.DEFAULT_SOLVER_POLICY,
        nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
    )
    exact_csv, exact_rates = module.write_manufactured_convergence_csv(
        **common_kwargs,
        policy=module.EXACT_NEWTON_NU_ONLY_POLICY,
        nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
    )

    assert auto_csv.name != exact_csv.name
    assert (
        module._solver_policy_suffix(
            policy=module.DEFAULT_SOLVER_POLICY,
            nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
        )
        in auto_csv.name
    )
    assert (
        module._solver_policy_suffix(
            policy=module.EXACT_NEWTON_NU_ONLY_POLICY,
            nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
        )
        in exact_csv.name
    )
    assert auto_csv.exists()
    assert auto_rates.exists()
    assert exact_csv.exists()
    assert exact_rates.exists()

    manufactured_outputs = (
        auto_csv,
        exact_csv,
    )
    for csv_path in manufactured_outputs:
        diagnostics_path = csv_path.with_name(f"{csv_path.stem}{module.DIAGNOSTICS_SUFFIX}")
        iteration_history_path = csv_path.with_name(f"{csv_path.stem}{module.ITERATION_HISTORY_SUFFIX}")
        field_errors_path = csv_path.with_name(f"{csv_path.stem}{module.FIELD_ERRORS_SUFFIX}")
        stability_path = csv_path.with_name(f"{csv_path.stem}{module.STABILITY_CERTIFICATE_SUFFIX}")
        assert diagnostics_path.exists()
        assert iteration_history_path.exists()
        assert field_errors_path.exists()
        assert stability_path.exists()
        with diagnostics_path.open(newline="", encoding="utf-8") as handle:
            diagnostics_reader = csv.DictReader(handle)
            diagnostics_rows = list(diagnostics_reader)
            diagnostics_header = diagnostics_reader.fieldnames or []
        with iteration_history_path.open(newline="", encoding="utf-8") as handle:
            iteration_reader = csv.DictReader(handle)
            iteration_rows = list(iteration_reader)
            iteration_header = iteration_reader.fieldnames or []
        with field_errors_path.open(newline="", encoding="utf-8") as handle:
            field_error_reader = csv.DictReader(handle)
            field_error_rows = list(field_error_reader)
            field_error_header = field_error_reader.fieldnames or []
        with stability_path.open(newline="", encoding="utf-8") as handle:
            stability_reader = csv.DictReader(handle)
            stability_rows = list(stability_reader)
            stability_header = stability_reader.fieldnames or []

        assert diagnostics_rows
        assert iteration_rows
        assert field_error_rows
        assert stability_rows
        for header in (diagnostics_header, iteration_header, field_error_header):
            assert "policy_name" in header
            assert "theta_requested" in header
            assert "theta_applied" in header
            assert "nu_requested" in header
            assert "nu_applied" in header
        assert "certificate_kind" in stability_header
        assert "restricted_coercivity_lambda_min" in stability_header
        assert "certificate_passed" in stability_header
        assert "localized_bad_actors" in stability_header
        assert "witness_localization" in stability_header
        assert "wall_clock_seconds" in diagnostics_header
        assert "resident_memory_mb" in diagnostics_header
        assert "resident_memory_delta_mb" in diagnostics_header
        assert "memory_peak_proxy_mb" in diagnostics_header


def test_manufactured_script_smoke_records_runtime_and_memory_diagnostics(tmp_path, monkeypatch) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_memo_manufactured_convergence")

    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path / "simulations")
    monkeypatch.setattr(module, "MESH_DIR", tmp_path / "meshes")

    csv_path, _ = module.write_manufactured_convergence_csv(
        kind="frozen",
        N=1,
        k=1,
        varphi=0.1,
        refinement_min=0,
        refinement_max=0,
        rate_fit_count=1,
        implementation_backend="reference",
        linear_backend="dense",
        iterative_preconditioner_preset=module.DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
        iterative_q_pc_type=None,
        iterative_w_pc_type=None,
        factor_solver_type=None,
        policy=module.DEFAULT_SOLVER_POLICY,
        nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
    )

    diagnostics_path = csv_path.with_name(f"{csv_path.stem}{module.DIAGNOSTICS_SUFFIX}")
    with diagnostics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["implementation_backend_requested"] == "reference"
    assert rows[0]["linear_backend_requested"] == "dense"
    assert float(rows[0]["wall_clock_seconds"]) >= 0.0
    assert float(rows[0]["resident_memory_mb"]) >= 0.0
    assert float(rows[0]["resident_memory_delta_mb"]) >= 0.0
    assert float(rows[0]["memory_peak_proxy_mb"]) >= 0.0


def test_manufactured_script_smoke_writes_gate3_scorecard(tmp_path, monkeypatch) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_memo_manufactured_convergence")

    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path / "simulations")
    monkeypatch.setattr(module, "MESH_DIR", tmp_path / "meshes")

    csv_path, _ = module.write_manufactured_convergence_csv(
        kind="frozen",
        N=1,
        k=1,
        varphi=0.1,
        refinement_min=0,
        refinement_max=0,
        rate_fit_count=1,
        implementation_backend="reference",
        linear_backend="dense",
        iterative_preconditioner_preset=module.DEFAULT_ITERATIVE_PRECONDITIONER_PRESET,
        iterative_q_pc_type=None,
        iterative_w_pc_type=None,
        factor_solver_type=None,
        policy=module.DEFAULT_SOLVER_POLICY,
        nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
    )

    scorecard_path = csv_path.with_name(f"{csv_path.stem}{module.SCORECARD_SUFFIX}")
    with scorecard_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = reader.fieldnames or []

    assert scorecard_path.exists()
    assert len(rows) == 1
    assert set(module.COMMON_SCORECARD_COLUMNS).issubset(header)
    assert rows[0]["policy_name"] == module.DEFAULT_SOLVER_POLICY
    assert rows[0]["problem_suite"] == "memo-manufactured-frozen"


def test_unstructured_script_smoke_writes_policy_traceable_sidecars(tmp_path, monkeypatch) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")

    monkeypatch.setenv("FLOWCELL_MEMO_KERNEL_BACKEND", "python")
    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path / "simulations")
    runtime_request = module.RuntimeRequest(implementation_backend="reference", linear_backend="dense")

    auto_csv = Path(
        module.write_convergence_csv(
            N=1,
            k=1,
            varphi=0.1,
            num_refinements_min=0,
            num_refinements_max=0,
            policy=module.DEFAULT_SOLVER_POLICY,
            nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
            runtime_request=runtime_request,
        )
    )
    exact_csv = Path(
        module.write_convergence_csv(
            N=1,
            k=1,
            varphi=0.1,
            num_refinements_min=0,
            num_refinements_max=0,
            policy=module.EXACT_NEWTON_NU_ONLY_POLICY,
            nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
            runtime_request=runtime_request,
        )
    )

    assert auto_csv.name != exact_csv.name
    assert (
        module._solver_policy_suffix(
            policy=module.DEFAULT_SOLVER_POLICY,
            nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
        )
        in auto_csv.name
    )
    assert (
        module._solver_policy_suffix(
            policy=module.EXACT_NEWTON_NU_ONLY_POLICY,
            nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
        )
        in exact_csv.name
    )
    for csv_path in (auto_csv, exact_csv):
        diagnostics_path = csv_path.with_name(f"{csv_path.stem}{module.DIAGNOSTICS_SUFFIX}")
        iteration_history_path = csv_path.with_name(f"{csv_path.stem}{module.ITERATION_HISTORY_SUFFIX}")
        field_errors_path = csv_path.with_name(f"{csv_path.stem}{module.FIELD_ERRORS_SUFFIX}")
        assert diagnostics_path.exists()
        assert iteration_history_path.exists()
        assert field_errors_path.exists()
        with diagnostics_path.open(newline="", encoding="utf-8") as handle:
            diagnostics_reader = csv.DictReader(handle)
            diagnostics_rows = list(diagnostics_reader)
            diagnostics_header = diagnostics_reader.fieldnames or []
        with iteration_history_path.open(newline="", encoding="utf-8") as handle:
            iteration_reader = csv.DictReader(handle)
            iteration_rows = list(iteration_reader)
            iteration_header = iteration_reader.fieldnames or []
        with field_errors_path.open(newline="", encoding="utf-8") as handle:
            field_error_header = csv.DictReader(handle).fieldnames or []
        assert diagnostics_rows
        assert iteration_rows
        assert diagnostics_rows[0]["implementation_backend_requested"] == "reference"
        assert diagnostics_rows[0]["linear_backend_requested"] == "dense"
        for header in (diagnostics_header, iteration_header, field_error_header):
            assert "policy_name" in header
            assert "theta_requested" in header
            assert "theta_applied" in header
            assert "nu_requested" in header
            assert "nu_applied" in header
        assert "wall_clock_seconds" in diagnostics_header
        assert "resident_memory_mb" in diagnostics_header
        assert "resident_memory_delta_mb" in diagnostics_header
        assert "memory_peak_proxy_mb" in diagnostics_header


def test_unstructured_script_smoke_writes_gate3_scorecard(tmp_path, monkeypatch) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")

    monkeypatch.setenv("FLOWCELL_MEMO_KERNEL_BACKEND", "python")
    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path / "simulations")
    runtime_request = module.RuntimeRequest(implementation_backend="reference", linear_backend="dense")

    csv_path = Path(
        module.write_convergence_csv(
            N=1,
            k=1,
            varphi=0.1,
            num_refinements_min=0,
            num_refinements_max=0,
            policy=module.DEFAULT_SOLVER_POLICY,
            nu_fixed=module.DEFAULT_EXACT_NEWTON_NU_ONLY,
            runtime_request=runtime_request,
        )
    )

    scorecard_path = csv_path.with_name(f"{csv_path.stem}{module.SCORECARD_SUFFIX}")
    with scorecard_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = reader.fieldnames or []

    assert scorecard_path.exists()
    assert len(rows) == 1
    assert set(module.COMMON_SCORECARD_COLUMNS).issubset(header)
    assert rows[0]["policy_name"] == module.DEFAULT_SOLVER_POLICY
    assert rows[0]["problem_suite"] == "unstructured-flow-cell"
