"""Unit tests for the public memo solver surface."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.flow_cell_2d_petsc import FlowCellPETSc2D
from flowcell.memo_backend.solve import _termination_status
from flowcell.memo_flow_cell import (
    MemoFlowCell,
    MemoIterationControls,
    MemoParameters,
    MemoState,
    build_iterative_fieldsplit_petsc_options,
)


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


def _load_module(module_name: str, relative_path: str):
    path = Path(__file__).resolve().parents[2] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_memo_parameters_expose_scaled_2d_coefficients() -> None:
    params = MemoParameters()
    params.scale()
    kwargs = params.make_kwargs()

    assert kwargs["K_G"].shape == (2, 2)
    assert kwargs["K_L"].shape == (2, 2)
    assert kwargs["P_in"] > kwargs["P_out"]
    assert kwargs["P_gw"] > 0.0


def test_memo_iteration_controls_export_solver_kwargs() -> None:
    controls = MemoIterationControls(
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=1.0e-3,
        termination_criterion="residual_and_step",
    )
    kwargs = controls.solver_kwargs()

    assert kwargs["theta_fixed"] == 1.0
    assert kwargs["mu_fixed"] == 0.0
    assert kwargs["nu_fixed"] == 1.0e-3
    assert kwargs["termination_criterion"] == "residual_and_step"


def test_termination_status_supports_study_quality_modes() -> None:
    class DummySolver:
        def __init__(self, termination_criterion: str) -> None:
            self.termination_criterion = termination_criterion
            self.residual_tol = 1.0e-3
            self.step_tol = 1.0e-2

    assert _termination_status(
        DummySolver("residual_or_step"),
        residual_norm=1.0,
        step_norm=1.0e-4,
        state_norm=1.0,
    ) == (True, "step", False, True)
    assert _termination_status(
        DummySolver("residual_and_step"),
        residual_norm=1.0,
        step_norm=1.0e-4,
        state_norm=1.0,
    ) == (False, None, False, True)
    assert _termination_status(
        DummySolver("residual_only"),
        residual_norm=1.0e-4,
        step_norm=1.0,
        state_norm=1.0,
    ) == (True, "residual", True, False)


def test_make_initial_state_matches_reference_layout(tmp_path) -> None:
    controls = MemoIterationControls(parameter_update="fixed", theta_fixed=1.0, mu_fixed=0.0, nu_fixed=1.0e-3)
    solver = MemoFlowCell(N=1, d=0, controls=controls, mesh_output_dir=tmp_path, **_scaled_kwargs())
    state = solver.make_initial_state()

    assert isinstance(state, MemoState)
    assert state.P.ndim == 1
    assert state.S.ndim == 1
    assert state.V_G.ndim == 1
    assert state.U_G.ndim == 1
    assert np.all(state.P > solver.validation_backend.P_gw)
    assert np.all(state.S > 0.0)
    assert np.all(state.T > 0.0)


def test_public_wrapper_matches_internal_reference_initial_state(tmp_path) -> None:
    controls = MemoIterationControls(parameter_update="fixed", theta_fixed=1.0, mu_fixed=0.0, nu_fixed=1.0e-3)
    public_solver = MemoFlowCell(N=1, d=0, controls=controls, mesh_output_dir=tmp_path / "public", **_scaled_kwargs())
    reference_solver = FlowCellPETSc2D(
        N=1,
        d=0,
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=1.0e-3,
        mesh_output_dir=tmp_path / "reference",
        **_scaled_kwargs(),
    )

    public_state = public_solver.make_initial_state()
    reference_state = reference_solver.make_initial_state()

    np.testing.assert_allclose(public_state.P, reference_state.P)
    np.testing.assert_allclose(public_state.S, reference_state.S)
    np.testing.assert_allclose(public_state.V_G, reference_state.V_G)
    np.testing.assert_allclose(public_state.V_S, reference_state.V_S)


def test_public_solver_exposes_explicit_live_iterative_runtime_configuration(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "reference")
    monkeypatch.setenv("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND", "dense")
    controls = MemoIterationControls(parameter_update="fixed", theta_fixed=1.0, mu_fixed=0.0, nu_fixed=1.0e-3)
    solver = MemoFlowCell(
        N=1,
        d=0,
        controls=controls,
        mesh_output_dir=tmp_path / "multiphenics-live",
        implementation_backend="multiphenicsx",
        linear_solver_backend="iterative",
        petsc_options=build_iterative_fieldsplit_petsc_options(preset="q-jacobi-w-ilu"),
        **_scaled_kwargs(),
    )

    assert solver.validation_backend.memo_implementation_backend == "reference"
    assert solver.validation_backend.memo_requested_implementation_backend == "multiphenicsx"
    assert solver.validation_backend.memo_linear_solver_backend == "iterative"
    assert solver.requested_implementation_backend == "multiphenicsx"
    assert solver.requested_linear_solver_backend == "iterative"
    assert solver.petsc_options["fieldsplit_0_pc_type"] == "jacobi"
    assert solver.petsc_options["fieldsplit_1_pc_type"] == "ilu"


def test_active_paper_scripts_use_theory_guided_auto_controls() -> None:
    convergence = _load_module("test_convergence_script", "scripts/run_flow_cell_unstructured_convergence.py")
    compare = _load_module("test_compare_run_script", "research/experiments/compare_to_flow_cell/run.py")
    fit = _load_module("test_fit_script", "research/experiments/compare_to_flow_cell/fit_two_phase_results.py")

    convergence_controls = convergence._controls(residual_tol=1.0e-3, step_tol=1.0e-2, max_it=40)
    compare_controls = compare._controls()
    fit_controls = fit._controls()

    for controls in (convergence_controls, compare_controls, fit_controls):
        assert controls.parameter_update == "auto"
        assert controls.sigma_theta == pytest.approx(0.9)
        assert controls.rho == pytest.approx(0.5)
        assert controls.theta_initial == pytest.approx(0.0)
        assert controls.theta_increment == pytest.approx(0.2)
        assert controls.mu_min == pytest.approx(0.0)
        assert controls.nu_min == pytest.approx(1.0e-10)
        assert controls.min_alpha == pytest.approx(2.0 ** -16)

    assert convergence_controls.termination_criterion == "residual_and_step"


def test_convergence_script_supports_exact_newton_nu_only_policy() -> None:
    convergence = _load_module("test_convergence_script_nu_only", "scripts/run_flow_cell_unstructured_convergence.py")

    controls = convergence._controls(
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        max_it=40,
        policy=convergence.EXACT_NEWTON_NU_ONLY_POLICY,
        nu_fixed=2.5e-4,
    )

    assert controls.parameter_update == "fixed"
    assert controls.theta_fixed == pytest.approx(1.0)
    assert controls.mu_fixed == pytest.approx(0.0)
    assert controls.nu_fixed == pytest.approx(2.5e-4)
    assert controls.termination_criterion == "residual_and_step"


@pytest.mark.parametrize(
    ("policy", "theta", "mu", "nu"),
    [
        ("exact-newton-nu-1e-2", 1.0, 0.0, 1.0e-2),
        ("exact-newton-nu-1e-3", 1.0, 0.0, 1.0e-3),
        ("exact-newton-nu-1e-4", 1.0, 0.0, 1.0e-4),
        ("exact-newton-mu-nu", 1.0, 1.0e-2, 1.0e-3),
        ("memo-theta-nu", 0.5, 0.0, 1.0e-3),
        ("stress-unregularized", 1.0, 0.0, 0.0),
    ],
)
def test_convergence_script_supports_gate3_fixed_policy_table(policy: str, theta: float, mu: float, nu: float) -> None:
    convergence = _load_module(f"test_convergence_script_{policy}", "scripts/run_flow_cell_unstructured_convergence.py")

    controls = convergence._controls(
        residual_tol=1.0e-3,
        step_tol=1.0e-2,
        max_it=40,
        policy=policy,
    )

    assert controls.parameter_update == "fixed"
    assert controls.theta_fixed == pytest.approx(theta)
    assert controls.mu_fixed == pytest.approx(mu)
    assert controls.nu_fixed == pytest.approx(nu)
    assert controls.termination_criterion == "residual_and_step"


def test_convergence_script_roundtrips_cached_state(tmp_path) -> None:
    convergence = _load_module("test_convergence_state_cache_script", "scripts/run_flow_cell_unstructured_convergence.py")
    path = tmp_path / "state-r0.npz"
    state = MemoState(
        P=np.array([1.0, 2.0]),
        S=np.array([0.1, 0.2]),
        V_G=np.array([3.0, 4.0, 5.0]),
        V_S=np.array([6.0, 7.0]),
        T=np.array([0.9]),
        U_G=np.array([8.0, 9.0]),
        U_L=np.array([10.0, 11.0]),
    )

    convergence._save_state(path, state)
    loaded = convergence._load_state(path)

    np.testing.assert_allclose(loaded.P, state.P)
    np.testing.assert_allclose(loaded.S, state.S)
    np.testing.assert_allclose(loaded.V_G, state.V_G)
    np.testing.assert_allclose(loaded.V_S, state.V_S)
    np.testing.assert_allclose(loaded.T, state.T)
    np.testing.assert_allclose(loaded.U_G, state.U_G)
    np.testing.assert_allclose(loaded.U_L, state.U_L)


def test_convergence_script_writes_diagnostics_sidecars(tmp_path) -> None:
    convergence = _load_module("test_convergence_diag_script", "scripts/run_flow_cell_unstructured_convergence.py")

    class FakeSolver:
        def __init__(self) -> None:
            self.h = 0.125
            self.num_dofs = 42
            self.adaptive_iteration_history = [{}, {}, {}, {}, {}]
            self.iteration_history = [
                {
                    "iteration": 0,
                    "linearization": "full_newton",
                    "theta": 1.0,
                    "theta_requested": 0.2,
                    "mu": 0.0,
                    "nu": 1.0e-3,
                    "alpha": 0.5,
                    "fnorm_before": 10.0,
                    "fnorm_after": 5.0,
                    "step_norm": 1.0,
                    "rejections": 2,
                    "armijo_satisfied": True,
                    "residual_converged": False,
                    "step_converged": False,
                    "stop_reason": None,
                    "linear_backend_used": "sparse",
                    "linear_factor_solver_used": "mumps",
                    "linear_ksp_reason_name": "CONVERGED_ITS",
                    "linear_solve_retry_used": False,
                },
                {
                    "iteration": 1,
                    "linearization": "memo_fallback",
                    "theta": 0.1,
                    "theta_requested": 0.1,
                    "mu": 0.0,
                    "nu": 0.0,
                    "alpha": 0.25,
                    "fnorm_before": 5.0,
                    "fnorm_after": 1.0e-6,
                    "step_norm": 1.0e-4,
                    "rejections": 1,
                    "armijo_satisfied": True,
                    "residual_converged": True,
                    "step_converged": True,
                    "stop_reason": "residual_and_step",
                    "linear_backend_used": "dense",
                    "linear_factor_solver_used": "",
                    "linear_ksp_reason_name": "CONVERGED_ITS",
                    "linear_solve_retry_used": True,
                },
            ]

        def solver_diagnostics(self, _state):
            class Controls:
                theta = 1.0
                mu = 0.0
                nu = 0.0

            class Outlet:
                ug_out = 1.0
                ul_out = 2.0
                s_out = 0.7
                eg_mixed = 0.01
                el_mixed = 0.02
                eg_mixed_bot = 0.03

            return {
                "controls": Controls(),
                "outlet_observables": Outlet(),
                "final_residual": 1.0e-6,
                "used_full_newton": True,
                "used_memo_fallback": True,
                "fallback_to_full_newton": True,
                "fallback_to_memo": True,
                "termination_reason": "residual_and_step",
            }

    solved_levels = [
        convergence.SolvedLevel(
            refinement=0,
            solver=FakeSolver(),
            state=None,
            performance_diagnostics={
                "wall_clock_seconds": 1.25,
                "resident_memory_mb": 256.0,
                "resident_memory_delta_mb": 12.5,
                "memory_peak_proxy_mb": 260.0,
            },
        )
    ]
    base_path = tmp_path / "output-flowcell-phi=0.10-k=1-unstructured"
    summary_file, iteration_file = convergence._write_diagnostics_sidecars(
        base_path=base_path,
        solved_levels=solved_levels,
        runtime_request=convergence.RuntimeRequest(
            implementation_backend="multiphenicsx",
            linear_backend="iterative",
            iterative_preconditioner_preset="q-jacobi-w-ilu",
        ),
        policy=convergence.DEFAULT_SOLVER_POLICY,
    )

    with Path(summary_file).open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    with Path(iteration_file).open(newline="", encoding="utf-8") as handle:
        iteration_rows = list(csv.DictReader(handle))

    assert Path(summary_file).name.endswith(convergence.DIAGNOSTICS_SUFFIX)
    assert Path(iteration_file).name.endswith(convergence.ITERATION_HISTORY_SUFFIX)
    assert len(summary_rows) == 1
    assert summary_rows[0]["policy_name"] == convergence.DEFAULT_SOLVER_POLICY
    assert summary_rows[0]["implementation_backend_requested"] == "multiphenicsx"
    assert summary_rows[0]["linear_backend_requested"] == "iterative"
    assert summary_rows[0]["iterative_fieldsplit_0_pc_type_requested"] == "jacobi"
    assert summary_rows[0]["iterative_fieldsplit_1_pc_type_requested"] == "ilu"
    assert summary_rows[0]["wall_clock_seconds"] == "1.25"
    assert summary_rows[0]["resident_memory_mb"] == "256.0"
    assert summary_rows[0]["resident_memory_delta_mb"] == "12.5"
    assert summary_rows[0]["memory_peak_proxy_mb"] == "260.0"
    assert summary_rows[0]["parameter_update_requested"] == "auto"
    assert summary_rows[0]["theta_applied"] == "1.0"
    assert summary_rows[0]["mu_requested"] == "0.0"
    assert summary_rows[0]["nu_requested"] == "0.0"
    assert summary_rows[0]["used_full_newton"] == "True"
    assert summary_rows[0]["used_memo_fallback"] == "True"
    assert summary_rows[0]["fallback_to_full_newton"] == "True"
    assert summary_rows[0]["fallback_to_memo"] == "True"
    assert summary_rows[0]["final_linearization"] == "memo_fallback"
    assert summary_rows[0]["final_linear_backend_used"] == "dense"
    assert summary_rows[0]["final_linear_solve_retry_used"] == "True"
    assert len(iteration_rows) == 2
    assert iteration_rows[0]["policy_name"] == convergence.DEFAULT_SOLVER_POLICY
    assert iteration_rows[0]["parameter_update_requested"] == "auto"
    assert iteration_rows[0]["linearization"] == "full_newton"
    assert iteration_rows[1]["theta_applied"] == "0.1"
    assert iteration_rows[1]["linearization"] == "memo_fallback"
    assert iteration_rows[1]["linear_ksp_reason_name"] == "CONVERGED_ITS"


def test_convergence_script_writes_field_error_sidecar(tmp_path) -> None:
    convergence = _load_module("test_convergence_error_script", "scripts/run_flow_cell_unstructured_convergence.py")

    report = convergence.FieldErrorReport(
        q_fields={
            "P": convergence.FieldErrorMetric(absolute=1.0, reference=2.0),
            "S": convergence.FieldErrorMetric(absolute=3.0, reference=4.0),
            "V_G": convergence.FieldErrorMetric(absolute=5.0, reference=6.0),
            "V_S": convergence.FieldErrorMetric(absolute=7.0, reference=8.0),
            "T": convergence.FieldErrorMetric(absolute=9.0, reference=10.0),
        },
        w_fields={
            "U_G": convergence.FieldErrorMetric(absolute=11.0, reference=12.0),
            "U_L": convergence.FieldErrorMetric(absolute=13.0, reference=14.0),
        },
        q_total=convergence.FieldErrorMetric(absolute=15.0, reference=16.0),
        w_total=convergence.FieldErrorMetric(absolute=17.0, reference=18.0),
    )

    class FakeSolver:
        h = 0.125
        num_dofs = 42
        iteration_history = []

        @staticmethod
        def solver_diagnostics(_state):
            class Controls:
                theta = 1.0
                mu = 0.0
                nu = 1.0e-3

            return {"controls": Controls()}

    reference = convergence.SolvedLevel(refinement=2, solver=FakeSolver(), state=None)
    solved = convergence.SolvedLevel(refinement=0, solver=FakeSolver(), state=None)

    file_name = convergence._write_field_error_sidecar(
        base_path=tmp_path / "output-flowcell-phi=0.10-k=1-unstructured",
        reference=reference,
        reports=[(solved, report)],
        policy=convergence.EXACT_NEWTON_NU_ONLY_POLICY,
    )

    with Path(file_name).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["policy_name"] == convergence.EXACT_NEWTON_NU_ONLY_POLICY
    assert rows[0]["reference_refinement"] == "2"
    assert rows[0]["q_total_abs"] == "15.0"
    assert rows[0]["P_rel"] == "0.5"
    assert float(rows[0]["U_L_rel"]) == pytest.approx(13.0 / 14.0)


def _fake_convergence_backend():
    class FakeBackend:
        def __init__(self) -> None:
            self.volume_points = np.array([[1.0 / 3.0, 1.0 / 3.0]], dtype=float)
            self.trace_points = np.array([[0.5]], dtype=float)
            self.trace_weights_ref = np.array([1.0], dtype=float)
            vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
            self.cell_data = [
                SimpleNamespace(
                    vertices=vertices,
                    volume_weights=np.array([0.5], dtype=float),
                )
            ]
            self.mesh = SimpleNamespace(
                coordinates=vertices,
                edges=np.array([[0, 1]], dtype=np.int32),
                outlet_edges=np.array([0], dtype=np.int32),
            )

        @staticmethod
        def evaluate_scalar_field(coeffs: np.ndarray, point: np.ndarray) -> float:
            return float(coeffs[0] + coeffs[1] * point[0] + coeffs[2] * point[1])

        @staticmethod
        def evaluate_vector_dg_field(coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    coeffs[0] + coeffs[1] * point[0],
                    coeffs[2] + coeffs[3] * point[1],
                ],
                dtype=float,
            )

        @staticmethod
        def evaluate_rt_field(coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    coeffs[0] + coeffs[1] * point[0],
                    coeffs[2] + coeffs[3] * point[1],
                ],
                dtype=float,
            )

        @staticmethod
        def evaluate_wall_rt_field(coeffs: np.ndarray, point: np.ndarray) -> np.ndarray:
            return np.array(
                [
                    coeffs[0] + coeffs[1] * point[0],
                    coeffs[2] + coeffs[3] * point[1],
                ],
                dtype=float,
            )

        @staticmethod
        def evaluate_trace_field(coeffs: np.ndarray, x_coord: float) -> float:
            return float(coeffs[0] + coeffs[1] * x_coord)

    return FakeBackend()


def test_convergence_scalar_quadrature_helper_measures_volume_l2() -> None:
    convergence = _load_module("test_convergence_scalar_helper_script", "scripts/run_flow_cell_unstructured_convergence.py")
    backend = _fake_convergence_backend()

    metric = convergence._volume_field_metric(
        backend,
        np.array([1.0, 0.0, 0.0], dtype=float),
        backend,
        np.array([2.0, 0.0, 0.0], dtype=float),
        convergence._sample_scalar_field,
    )

    assert metric.absolute == pytest.approx(np.sqrt(0.5))
    assert metric.reference == pytest.approx(np.sqrt(2.0))


def test_convergence_vector_dg_quadrature_helper_measures_volume_l2() -> None:
    convergence = _load_module("test_convergence_vector_helper_script", "scripts/run_flow_cell_unstructured_convergence.py")
    backend = _fake_convergence_backend()

    metric = convergence._volume_field_metric(
        backend,
        np.array([1.0, 0.0, 1.0, 0.0], dtype=float),
        backend,
        np.array([2.0, 0.0, 3.0, 0.0], dtype=float),
        convergence._sample_vector_dg_field,
    )

    assert metric.absolute == pytest.approx(np.sqrt(2.5))
    assert metric.reference == pytest.approx(np.sqrt(6.5))


def test_convergence_rt_quadrature_helper_measures_volume_l2() -> None:
    convergence = _load_module("test_convergence_rt_helper_script", "scripts/run_flow_cell_unstructured_convergence.py")
    backend = _fake_convergence_backend()

    metric = convergence._volume_field_metric(
        backend,
        np.array([1.0, 0.0, 0.5, 0.0], dtype=float),
        backend,
        np.array([3.0, 0.0, 1.5, 0.0], dtype=float),
        convergence._sample_rt_field,
    )

    assert metric.absolute == pytest.approx(np.sqrt(2.5))
    assert metric.reference == pytest.approx(np.sqrt(5.625))


def test_convergence_wall_rt_quadrature_helper_measures_volume_l2() -> None:
    convergence = _load_module("test_convergence_wall_helper_script", "scripts/run_flow_cell_unstructured_convergence.py")
    backend = _fake_convergence_backend()

    metric = convergence._volume_field_metric(
        backend,
        np.array([2.0, 0.0, 1.0, 0.0], dtype=float),
        backend,
        np.array([5.0, 0.0, 5.0, 0.0], dtype=float),
        convergence._sample_wall_rt_field,
    )

    assert metric.absolute == pytest.approx(np.sqrt(12.5))
    assert metric.reference == pytest.approx(5.0)


def test_convergence_trace_quadrature_helper_measures_edge_l2() -> None:
    convergence = _load_module("test_convergence_trace_helper_script", "scripts/run_flow_cell_unstructured_convergence.py")
    backend = _fake_convergence_backend()

    metric = convergence._trace_field_metric(
        backend,
        np.array([1.0, 0.0], dtype=float),
        backend,
        np.array([3.0, 0.0], dtype=float),
    )

    assert metric.absolute == pytest.approx(2.0)
    assert metric.reference == pytest.approx(3.0)
