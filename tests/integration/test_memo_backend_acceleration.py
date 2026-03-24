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
    assemble_nonlinear_q_vector,
    assemble_trace_regularization,
)
from flowcell.memo_backend.constitutive import compute_parameter_estimates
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


def _build_solver(tmp_path: Path, *, backend: str, d: int = 0, nu_fixed: float = 1.0e-3) -> MemoFlowCell:
    os.environ["FLOWCELL_MEMO_KERNEL_BACKEND"] = backend
    return MemoFlowCell(
        N=1,
        d=d,
        controls=_controls(nu_fixed=nu_fixed),
        mesh_output_dir=tmp_path / backend,
        **_scaled_kwargs(),
    )


def _assert_estimates_close(lhs, rhs) -> None:
    for field in lhs.__dataclass_fields__:
        assert getattr(lhs, field) == pytest.approx(getattr(rhs, field), rel=1.0e-7, abs=1.0e-10)


@pytest.mark.slow
@pytest.mark.parametrize("d", [0, 1])
def test_native_backend_matches_python_local_assembly_routines(tmp_path, d: int) -> None:
    pytest.importorskip("flowcell._memo_kernels")

    python_solver = _build_solver(tmp_path, backend="python", d=d)
    native_solver = _build_solver(tmp_path, backend="native", d=d)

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

    python_solver = _build_solver(tmp_path, backend="python")
    native_solver = _build_solver(tmp_path, backend="native")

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
def test_native_backend_matches_python_reduced_convergence_csv(tmp_path, monkeypatch) -> None:
    pytest.importorskip("flowcell._memo_kernels")

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    module = importlib.import_module("run_flow_cell_unstructured_convergence")
    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path)

    monkeypatch.setenv("FLOWCELL_MEMO_KERNEL_BACKEND", "python")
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
