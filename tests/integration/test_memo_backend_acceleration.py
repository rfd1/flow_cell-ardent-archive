"""Integration tests for memo backend acceleration hooks."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.memo_backend.assembly import (
    assemble_a_L_matrix,
    assemble_a_N_matrix,
    assemble_linearized_q_matrix,
    assemble_nonlinear_q_vector,
    assemble_saddle_system,
    assemble_trace_regularization,
)
from flowcell.memo_backend.constitutive import compute_parameter_estimates
from flowcell.memo_backend.model import IterationParameters
from flowcell.memo_backend.runtime import resolve_kernel_backend, resolve_linear_solver_backend
from flowcell.memo_flow_cell import MemoFlowCell, MemoIterationControls, MemoParameters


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
    return MemoFlowCell(
        N=N,
        d=d,
        controls=_controls(nu_fixed=nu_fixed),
        mesh_output_dir=tmp_path / f"{backend}-{linear_backend}-N{N}-d{d}",
        **_scaled_kwargs(),
    )


def _assert_estimates_close(lhs, rhs) -> None:
    for field in lhs.__dataclass_fields__:
        assert getattr(lhs, field) == pytest.approx(getattr(rhs, field), rel=1.0e-7, abs=1.0e-10)


@pytest.mark.slow
@pytest.mark.parametrize("d", [0, 1])
def test_native_backend_matches_python_local_assembly_routines(tmp_path, d: int) -> None:
    pytest.importorskip("flowcell._memo_kernels")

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
    pytest.importorskip("flowcell._memo_kernels")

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
    pytest.importorskip("flowcell._memo_kernels")

    solver = _build_solver(tmp_path, backend="native", linear_backend="sparse")
    backend = solver.validation_backend
    backend.assemble()

    q = backend.vector_from_state(backend.make_initial_state())
    params = IterationParameters(theta=1.0, mu=0.0, nu=1.0e-3)
    dense_top_left = assemble_linearized_q_matrix(backend, q, params)
    matrix, _ = assemble_saddle_system(backend, q, params)
    rows = np.arange(backend.num_q_dofs, dtype=np.int32)
    sparse_top_left = matrix.getValues(rows, rows)

    np.testing.assert_allclose(sparse_top_left, dense_top_left, rtol=1.0e-10, atol=1.0e-12)


def test_runtime_defaults_prefer_native_and_sparse(monkeypatch) -> None:
    pytest.importorskip("flowcell._memo_kernels")

    monkeypatch.delenv("FLOWCELL_MEMO_KERNEL_BACKEND", raising=False)
    monkeypatch.delenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", raising=False)

    kernel_backend, native_module = resolve_kernel_backend()
    linear_backend, factor_solver = resolve_linear_solver_backend()

    assert kernel_backend == "native"
    assert native_module is not None
    assert linear_backend == "sparse"
    assert factor_solver in {"mumps", "superlu_dist"}


@pytest.mark.slow
def test_field_errors_use_exact_backend_transfer_not_public_recentered_path(tmp_path) -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")

    coarse = _build_solver(tmp_path, backend="native", linear_backend="sparse", N=1)
    fine = _build_solver(tmp_path, backend="native", linear_backend="sparse", N=2)

    coarse_state = coarse.make_initial_state()
    floor = coarse.validation_backend.saturation_floor
    coarse_state.S[:] = floor * 1.1
    coarse_state.T[:] = floor * 1.1
    fine_state = fine.make_initial_state()

    exact = fine.validation_backend.transfer_state_exact_from(coarse.validation_backend, coarse_state)
    wrapped = fine.transfer_state_from(coarse, coarse_state)
    exact_errors = module._field_errors(coarse, coarse_state, fine, fine_state)

    manual_exact_errors = {}
    for field_name in ("P", "S", "V_G", "V_S", "T"):
        diff = getattr(exact, field_name) - getattr(fine_state, field_name)
        manual_exact_errors[field_name] = module._q_block_norm(fine.validation_backend, field_name, diff)
    for field_name in ("U_G", "U_L"):
        diff = getattr(exact, field_name) - getattr(fine_state, field_name)
        manual_exact_errors[field_name] = module._w_block_norm(fine.validation_backend, field_name, diff)

    wrapped_errors = {}
    for field_name in ("P", "S", "V_G", "V_S", "T"):
        diff = getattr(wrapped, field_name) - getattr(fine_state, field_name)
        wrapped_errors[field_name] = module._q_block_norm(fine.validation_backend, field_name, diff)
    for field_name in ("U_G", "U_L"):
        diff = getattr(wrapped, field_name) - getattr(fine_state, field_name)
        wrapped_errors[field_name] = module._w_block_norm(fine.validation_backend, field_name, diff)

    for field_name, value in exact_errors.items():
        assert value == pytest.approx(manual_exact_errors[field_name], rel=1.0e-12, abs=1.0e-12)

    assert any(abs(exact_errors[field] - wrapped_errors[field]) > 1.0e-10 for field in exact_errors)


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
    pytest.importorskip("flowcell._memo_kernels")

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")
    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path)

    monkeypatch.setenv("FLOWCELL_MEMO_KERNEL_BACKEND", "python")
    monkeypatch.setenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", "dense")
    python_csv = Path(
        module.write_convergence_csv(
            N=1,
            k=1,
            varphi=0.1,
            num_refinements_min=0,
            num_refinements_max=1,
        )
    )
    python_data = np.genfromtxt(python_csv, delimiter=",", names=True)

    monkeypatch.setenv("FLOWCELL_MEMO_KERNEL_BACKEND", "native")
    monkeypatch.setenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", "dense")
    native_csv = Path(
        module.write_convergence_csv(
            N=1,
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
