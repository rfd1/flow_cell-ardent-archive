"""Focused tests for the legacy 1D convergence driver."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gmsh")
pytest.importorskip("multiphenicsx")
pytest.importorskip("petsc4py")


def _load_module(module_name: str, relative_path: str):
    path = Path(__file__).resolve().parents[2] / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_solve_level_forwards_initial_guess_to_solver(monkeypatch) -> None:
    module = _load_module(
        "test_run_flow_cell_1d_convergence_solve_level",
        "scripts/run_flow_cell_1d_convergence.py",
    )

    class DummyParameters:
        def scale(self) -> None:
            self.scaled = True

        def make_kwargs(self) -> dict:
            return {"dummy": 42}

    class DummyFlowCell:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.assembled = False
            self.received_initial_guess = None

        def assemble(self) -> None:
            self.assembled = True

        def solve_iteratively(self, initial_guess=None):
            self.received_initial_guess = initial_guess
            return ("dummy-solution",)

    monkeypatch.setattr(module, "Parameters", DummyParameters)
    monkeypatch.setattr(module, "FlowCell", DummyFlowCell)

    initial_guess = ("prior-state",)
    solver, solution = module._solve_level(
        refinement=4,
        N=8,
        k=2,
        varphi=0.1,
        initial_guess=initial_guess,
        lambda_g_b=-0.25,
        cgw_gradient_model="neglected",
        enforce_trace_bounds=True,
    )

    assert solver.assembled is True
    assert solver.received_initial_guess is initial_guess
    assert solution == ("dummy-solution",)
    assert solver.kwargs == {
        "N": 8,
        "num_refinements": 4,
        "k": 2,
        "varphi": 0.1,
        "structured": False,
        "sigma_min_diagnostics": False,
        "banach_certificate_diagnostics": False,
        "sigma_min_method": "auto",
        "sigma_min_dense_max_dofs": 2048,
        "sigma_min_dense_max_bytes": 256 * 1024**2,
        "sigma_min_tol": 1.0e-10,
        "sigma_min_max_it": 1000,
        "formulation": "kirchhoff",
        "kirchhoff_inverse_surrogate": "dense-table-tangent",
        "gas_mobility": "capped-raw-vgm",
        "liquid_mobility": "vgm",
        "liquid_power": 2.0,
        "gas_power": 2.0,
        "raw_vgm_b": -0.18,
        "raw_vgm_cap_s_c": 0.15,
        "lambda_g_b": -0.25,
        "gas_alpha": 0.5,
        "gas_chi": 0.0,
        "gas_m": 0.59,
        "capillary_model": "vgm",
        "capillary_bc_beta": 0.0,
        "cgw_gradient_model": "neglected",
        "enforce_trace_bounds": True,
        "dummy": 42,
    }


def test_flow_cell_solver_options_increase_mumps_workspace() -> None:
    module = _load_module(
        "test_run_flow_cell_1d_convergence_solver_options",
        "scripts/run_flow_cell_1d_convergence.py",
    )

    solver = object.__new__(module.FlowCell)
    options = module.FlowCell._solver_options(solver, "bt", max_it=7)

    assert options["pc_factor_mat_solver_type"] == "mumps"
    assert options["mat_mumps_icntl_14"] == 100
    assert options["snes_max_it"] == 7


def test_solve_level_retries_numeric_factorization_failures_with_tiny_mass_shift(monkeypatch) -> None:
    module = _load_module(
        "test_run_flow_cell_1d_convergence_retry",
        "scripts/run_flow_cell_1d_convergence.py",
    )

    class DummyPETScError(Exception):
        pass

    class DummyParameters:
        def scale(self) -> None:
            self.scaled = True

        def make_kwargs(self) -> dict:
            return {"dummy": 42}

    class DummyFlowCell:
        instances: list["DummyFlowCell"] = []

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.assembled = False
            self.received_initial_guess = None
            DummyFlowCell.instances.append(self)

        def assemble(self) -> None:
            self.assembled = True

        def solve_iteratively(self, initial_guess=None):
            self.received_initial_guess = initial_guess
            if self.kwargs.get("jacobian_mass_shift", 0.0) == 0.0:
                raise DummyPETScError(
                    "error code 76\nMatFactorNumeric_MUMPS()\n"
                    "MUMPS error in numerical factorization: INFOG(1)=-10, INFO(2)=63\n"
                    "Numerically singular matrix, or zero pivot encountered."
                )
            return ("retry-solution",)

    monkeypatch.setattr(module, "Parameters", DummyParameters)
    monkeypatch.setattr(module, "FlowCell", DummyFlowCell)
    monkeypatch.setattr(module.PETSc, "Error", DummyPETScError)

    initial_guess = ("prior-state",)
    solver, solution = module._solve_level(
        refinement=4,
        N=8,
        k=3,
        varphi=0.1,
        initial_guess=initial_guess,
    )

    assert len(DummyFlowCell.instances) == 2
    assert DummyFlowCell.instances[0].received_initial_guess is initial_guess
    assert DummyFlowCell.instances[1].received_initial_guess is initial_guess
    assert DummyFlowCell.instances[1].kwargs["jacobian_mass_shift"] == pytest.approx(
        module.NUMERIC_FACTORIZATION_RETRY_JACOBIAN_SHIFT
    )
    assert solver is DummyFlowCell.instances[1]
    assert solution == ("retry-solution",)


def test_solve_level_does_not_retry_mumps_workspace_failures(monkeypatch) -> None:
    module = _load_module(
        "test_run_flow_cell_1d_convergence_workspace_no_retry",
        "scripts/run_flow_cell_1d_convergence.py",
    )

    class DummyPETScError(Exception):
        pass

    class DummyParameters:
        def scale(self) -> None:
            self.scaled = True

        def make_kwargs(self) -> dict:
            return {"dummy": 42}

    class DummyFlowCell:
        instances: list["DummyFlowCell"] = []

        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            DummyFlowCell.instances.append(self)

        def assemble(self) -> None:
            pass

        def solve_iteratively(self, initial_guess=None):
            raise DummyPETScError(
                "error code 76\nMatFactorNumeric_MUMPS()\n"
                "MUMPS error in numerical factorization: INFOG(1)=-9, INFO(2)=63"
            )

    monkeypatch.setattr(module, "Parameters", DummyParameters)
    monkeypatch.setattr(module, "FlowCell", DummyFlowCell)
    monkeypatch.setattr(module.PETSc, "Error", DummyPETScError)

    with pytest.raises(DummyPETScError, match=r"INFOG\(1\)=-9"):
        module._solve_level(refinement=4, N=8, k=3, varphi=0.1)

    assert len(DummyFlowCell.instances) == 1


def test_build_convergence_rows_solves_coarse_to_fine_and_uses_adjacent_reference(monkeypatch) -> None:
    module = _load_module(
        "test_run_flow_cell_1d_convergence_rows",
        "scripts/run_flow_cell_1d_convergence.py",
    )

    solve_calls: list[tuple[int, object | None]] = []
    solution_by_refinement: dict[int, tuple] = {}

    class DummyFunction:
        def __init__(self, function_space) -> None:
            self.function_space = function_space
            self.x = SimpleNamespace(array=np.zeros(1, dtype=float))

    class DummyIndexMap:
        def __init__(self, size_global: int) -> None:
            self.size_global = size_global

    class DummyDofMap:
        def __init__(self, size_global: int) -> None:
            self.index_map = DummyIndexMap(size_global)

    class DummyFunctionSpace:
        def __init__(self, size_global: int) -> None:
            self.dofmap = DummyDofMap(size_global)

    class DummyField:
        def __init__(self, label: str, refinement: int) -> None:
            self.label = label
            self.refinement = refinement
            self.function_space = DummyFunctionSpace(100 + refinement)
            values = [0.0, 0.0, float(refinement)] if label == "Theta" else [float(refinement)]
            self.x = SimpleNamespace(array=np.array(values, dtype=float))

    class DummySolver:
        def __init__(self, refinement: int) -> None:
            self.refinement = refinement
            self.h = 0.5 ** refinement
            self.V_Ug = DummyFunctionSpace(200 + refinement)
            self.Eg_mixed = np.nan
            self.El_mixed = np.nan
            self.Eg_mixed_bot = np.nan
            self.dofs_V_Theta = np.array([2], dtype=np.int32)

        def get_mass_balance_error_mixed(self, Ul, Ug, P) -> None:
            del Ul, Ug, P
            self.Eg_mixed = 10.0 + self.refinement
            self.El_mixed = 20.0 + self.refinement
            self.Eg_mixed_bot = 30.0 + self.refinement

        def outlet_observables(self, solution):
            del solution
            return SimpleNamespace(
                ug_out=1.0 + self.refinement,
                ul_out=2.0 + self.refinement,
                nn_out=100.0 + self.refinement,
                nw_out=200.0 + 2.0 * self.refinement,
                s_out=0.7 + 0.01 * self.refinement,
                eg_mixed=10.0 + self.refinement,
                el_mixed=20.0 + self.refinement,
                eg_mixed_bot=30.0 + self.refinement,
            )

        def _recover_saturation_numeric(self, P_values, Pi_values):
            del P_values
            return np.asarray(Pi_values, dtype=float)

        def _recover_trace_saturation_numeric(self, theta_values):
            return np.asarray(theta_values, dtype=float)

    def fake_solve_level(
        *,
        refinement: int,
        N: int,
        k: int,
        varphi: float,
        initial_guess=None,
        **_unused,
    ):
        del N, k, varphi
        solve_calls.append((refinement, initial_guess))
        solver = DummySolver(refinement)
        solution = tuple(
            DummyField(label, refinement)
            for label in ("P", "Vp", "Ug", "Pi", "Vpi", "Ul", "Theta")
        )
        solution_by_refinement[refinement] = solution
        return solver, solution

    def fake_error_l2(u, ref):
        return float(u.refinement * 100 + getattr(ref, "refinement", -1))

    def fake_error_h1(u, ref):
        reference_refinement = getattr(ref, "refinement", 0)
        if reference_refinement == 0:
            return float(u.refinement * 1000)
        return float(u.refinement * 1000 + reference_refinement)

    monkeypatch.setattr(module, "_solve_level", fake_solve_level)
    monkeypatch.setattr(module, "Function", DummyFunction)
    monkeypatch.setattr(module, "error_L2_refined", fake_error_l2)
    monkeypatch.setattr(module, "error_H1_refined", fake_error_h1)

    rows, sigma_rows = module.build_convergence_rows(
        N=8,
        k=1,
        varphi=0.1,
        refinement_min=3,
        refinement_max=5,
    )
    assert sigma_rows == []

    assert [refinement for refinement, _ in solve_calls] == [3, 4, 5]
    assert solve_calls[0][1] is None
    assert solve_calls[1][1] is solution_by_refinement[3]
    assert solve_calls[2][1] is solution_by_refinement[4]

    assert [row["refinement"] for row in rows] == [3, 4]
    assert rows[0]["comparison_refinement"] == 4
    assert rows[1]["comparison_refinement"] == 5
    assert rows[0]["error_mode"] == "adjacent-level"
    assert rows[1]["error_mode"] == "adjacent-level"
    assert rows[0]["gas_mobility"] == "capped-raw-vgm"
    assert rows[0]["liquid_mobility"] == "vgm"
    assert rows[0]["liquid_power"] == pytest.approx(2.0)
    assert rows[0]["gas_power"] == pytest.approx(2.0)
    assert rows[0]["kirchhoff_inverse_surrogate"] == "dense-table-tangent"
    assert rows[0]["P"] == pytest.approx(304.0)
    assert rows[1]["P"] == pytest.approx(405.0)
    assert rows[0]["dUg"] == pytest.approx(3004.0)
    assert rows[1]["dUl"] == pytest.approx(4005.0)
    assert rows[0]["Ul_norm"] == pytest.approx(3000.0)
    assert rows[1]["Ul_norm"] == pytest.approx(4000.0)
    assert rows[0]["Nv"] == 103
    assert rows[1]["Nv"] == 104
    assert rows[0]["lambda_g_b"] == pytest.approx(-0.1)
    assert rows[0]["raw_vgm_b"] == pytest.approx(-0.18)
    assert rows[0]["raw_vgm_cap_s_c"] == pytest.approx(0.15)
    assert rows[0]["gas_m"] == pytest.approx(0.59)
    assert rows[0]["capillary_model"] == "vgm"
    assert rows[0]["capillary_bc_beta"] == pytest.approx(0.0)
    assert rows[1]["ug_out"] == pytest.approx(5.0)
    assert rows[1]["ul_out"] == pytest.approx(6.0)
    assert rows[1]["NN_out"] == pytest.approx(104.0)
    assert rows[1]["NW_out"] == pytest.approx(208.0)
    assert rows[0]["E_NN_out"] == pytest.approx(1.0)
    assert rows[0]["E_NW_out"] == pytest.approx(2.0)
    assert rows[1]["E_NN_out"] == pytest.approx(1.0)
    assert rows[1]["E_NW_out"] == pytest.approx(2.0)
    assert rows[1]["s_out"] == pytest.approx(0.74)
    assert rows[1]["s_min"] == pytest.approx(4.0)
    assert rows[1]["s_max"] == pytest.approx(4.0)
    assert rows[1]["s_trace"] == pytest.approx(4.0)
    assert rows[1]["s_trace_active_min"] == pytest.approx(4.0)
    assert rows[1]["s_trace_active_max"] == pytest.approx(4.0)
    assert rows[1]["s_trace_active_mean"] == pytest.approx(4.0)
    assert rows[1]["s_trace_full_mean_legacy"] == pytest.approx(4.0 / 3.0)
    assert rows[1]["bulk_recovery_clip_low_margin"] == pytest.approx(4.0)
    assert rows[1]["trace_recovery_clip_low_margin"] == pytest.approx(4.0)
    assert rows[1]["recovery_clip_low_margin"] == pytest.approx(4.0)
    assert rows[1]["bulk_recovery_clip_high_margin"] == pytest.approx(-3.0)
    assert rows[1]["trace_recovery_clip_high_margin"] == pytest.approx(-3.0)
    assert rows[1]["recovery_clip_high_margin"] == pytest.approx(-3.0)
    assert rows[0]["E_MBG"] == pytest.approx(13.0)
    assert rows[1]["E_MBL"] == pytest.approx(24.0)
    assert rows[1]["E_Ugbot"] == pytest.approx(34.0)


def test_build_convergence_rows_can_still_use_fixed_reference_diagnostics(monkeypatch) -> None:
    module = _load_module(
        "test_run_flow_cell_1d_convergence_rows_fixed_reference",
        "scripts/run_flow_cell_1d_convergence.py",
    )

    solve_calls: list[tuple[int, object | None]] = []

    class DummyFunction:
        def __init__(self, function_space) -> None:
            self.function_space = function_space
            self.x = SimpleNamespace(array=np.zeros(1, dtype=float))

    class DummyIndexMap:
        def __init__(self, size_global: int) -> None:
            self.size_global = size_global

    class DummyDofMap:
        def __init__(self, size_global: int) -> None:
            self.index_map = DummyIndexMap(size_global)

    class DummyFunctionSpace:
        def __init__(self, size_global: int) -> None:
            self.dofmap = DummyDofMap(size_global)

    class DummyField:
        def __init__(self, label: str, refinement: int) -> None:
            self.label = label
            self.refinement = refinement
            self.function_space = DummyFunctionSpace(100 + refinement)
            self.x = SimpleNamespace(array=np.array([float(refinement)], dtype=float))

    class DummySolver:
        def __init__(self, refinement: int) -> None:
            self.refinement = refinement
            self.h = 0.5 ** refinement
            self.V_Ug = DummyFunctionSpace(200 + refinement)
            self.Eg_mixed = np.nan
            self.El_mixed = np.nan
            self.Eg_mixed_bot = np.nan

        def get_mass_balance_error_mixed(self, Ul, Ug, P) -> None:
            del Ul, Ug, P
            self.Eg_mixed = 10.0 + self.refinement
            self.El_mixed = 20.0 + self.refinement
            self.Eg_mixed_bot = 30.0 + self.refinement

        def outlet_observables(self, solution):
            del solution
            return SimpleNamespace(
                ug_out=1.0 + self.refinement,
                ul_out=2.0 + self.refinement,
                nn_out=100.0 + self.refinement,
                nw_out=200.0 + 2.0 * self.refinement,
                s_out=0.7 + 0.01 * self.refinement,
                eg_mixed=10.0 + self.refinement,
                el_mixed=20.0 + self.refinement,
                eg_mixed_bot=30.0 + self.refinement,
            )

        def _recover_saturation_numeric(self, P_values, Pi_values):
            del P_values
            return np.asarray(Pi_values, dtype=float)

        def _recover_trace_saturation_numeric(self, theta_values):
            return np.asarray(theta_values, dtype=float)

    def fake_solve_level(
        *,
        refinement: int,
        N: int,
        k: int,
        varphi: float,
        initial_guess=None,
        **_unused,
    ):
        del N, k, varphi
        solve_calls.append((refinement, initial_guess))
        solver = DummySolver(refinement)
        solution = tuple(
            DummyField(label, refinement)
            for label in ("P", "Vp", "Ug", "Pi", "Vpi", "Ul", "Theta")
        )
        return solver, solution

    def fake_error_l2(u, ref):
        return float(u.refinement * 100 + getattr(ref, "refinement", -1))

    def fake_error_h1(u, ref):
        reference_refinement = getattr(ref, "refinement", 0)
        if reference_refinement == 0:
            return float(u.refinement * 1000)
        return float(u.refinement * 1000 + reference_refinement)

    monkeypatch.setattr(module, "_solve_level", fake_solve_level)
    monkeypatch.setattr(module, "Function", DummyFunction)
    monkeypatch.setattr(module, "error_L2_refined", fake_error_l2)
    monkeypatch.setattr(module, "error_H1_refined", fake_error_h1)

    rows, sigma_rows = module.build_convergence_rows(
        N=8,
        k=1,
        varphi=0.1,
        refinement_min=3,
        refinement_max=5,
        error_mode="fixed-reference",
    )
    assert sigma_rows == []

    assert [refinement for refinement, _ in solve_calls] == [3, 4, 5]
    assert [row["comparison_refinement"] for row in rows] == [5, 5]
    assert [row["error_mode"] for row in rows] == ["fixed-reference", "fixed-reference"]
    assert rows[0]["P"] == pytest.approx(305.0)
    assert rows[1]["P"] == pytest.approx(405.0)
    assert rows[0]["E_NN_out"] == pytest.approx(2.0)
    assert rows[0]["E_NW_out"] == pytest.approx(4.0)
    assert rows[1]["E_NN_out"] == pytest.approx(1.0)
    assert rows[1]["E_NW_out"] == pytest.approx(2.0)


def test_build_convergence_rows_writes_sigma_traces_and_summary(monkeypatch, tmp_path) -> None:
    module = _load_module(
        "test_run_flow_cell_1d_convergence_sigma_rows",
        "scripts/run_flow_cell_1d_convergence.py",
    )

    class DummyFunction:
        def __init__(self, function_space) -> None:
            self.function_space = function_space
            self.x = SimpleNamespace(array=np.zeros(1, dtype=float))

    class DummyIndexMap:
        def __init__(self, size_global: int) -> None:
            self.size_global = size_global

    class DummyDofMap:
        def __init__(self, size_global: int) -> None:
            self.index_map = DummyIndexMap(size_global)

    class DummyFunctionSpace:
        def __init__(self, size_global: int) -> None:
            self.dofmap = DummyDofMap(size_global)

    class DummyField:
        def __init__(self, refinement: int) -> None:
            self.refinement = refinement
            self.function_space = DummyFunctionSpace(100 + refinement)
            self.x = SimpleNamespace(array=np.array([float(refinement)], dtype=float))

    class DummyStarResult:
        value = 0.25
        epsilon_threshold = 1.0e-12

        def as_dict(self, prefix="linearized_sigma_min_star"):
            return {
                prefix: self.value,
                f"{prefix}_method": "dense_svd",
                f"{prefix}_epsilon_threshold": self.epsilon_threshold,
            }

    class DummySolver:
        def __init__(self, refinement: int, record_sigma: bool) -> None:
            self.refinement = refinement
            self.h = 0.5 ** refinement
            self.V_Ug = DummyFunctionSpace(200 + refinement)
            self.Eg_mixed = 0.0
            self.El_mixed = 0.0
            self.Eg_mixed_bot = 0.0
            self.iteration_history = [{}, {}]
            if record_sigma:
                self.linearized_sigma_min_results = [
                    {
                        "linearized_sigma_min": 0.3,
                        "linearized_sigma_min_method": "dense_svd",
                        "linearized_sigma_min_epsilon_threshold": 1.0e-12,
                        "linearized_sigma_min_role": "newton_iterate",
                    },
                    {
                        "linearized_sigma_min": 0.25,
                        "linearized_sigma_min_method": "dense_svd",
                        "linearized_sigma_min_epsilon_threshold": 1.0e-12,
                        "linearized_sigma_min_role": "converged",
                    },
                ]
                self.linearized_sigma_min_star_result = DummyStarResult()
            else:
                self.linearized_sigma_min_results = []
                self.linearized_sigma_min_star_result = None

        def get_mass_balance_error_mixed(self, Ul, Ug, P) -> None:
            del Ul, Ug, P

        def outlet_observables(self, solution):
            del solution
            return SimpleNamespace(
                ug_out=1.0 + self.refinement,
                ul_out=2.0 + self.refinement,
                nn_out=100.0 + self.refinement,
                nw_out=200.0 + 2.0 * self.refinement,
                s_out=0.7 + 0.01 * self.refinement,
                eg_mixed=self.Eg_mixed,
                el_mixed=self.El_mixed,
                eg_mixed_bot=self.Eg_mixed_bot,
            )

        def _recover_saturation_numeric(self, P_values, Pi_values):
            del P_values
            return np.asarray(Pi_values, dtype=float)

        def _recover_trace_saturation_numeric(self, theta_values):
            return np.asarray(theta_values, dtype=float)

    solve_calls: list[tuple[int, bool]] = []

    def fake_solve_level(
        *,
        refinement: int,
        N: int,
        k: int,
        varphi: float,
        initial_guess=None,
        sigma_min_diagnostics=False,
        **_unused,
    ):
        del N, k, varphi, initial_guess
        solve_calls.append((refinement, sigma_min_diagnostics))
        solver = DummySolver(refinement, record_sigma=sigma_min_diagnostics)
        solution = tuple(DummyField(refinement) for _ in range(7))
        return solver, solution

    monkeypatch.setattr(module, "SIMULATION_DIR", tmp_path)
    monkeypatch.setattr(module, "_solve_level", fake_solve_level)
    monkeypatch.setattr(module, "Function", DummyFunction)
    monkeypatch.setattr(module, "error_L2_refined", lambda u, ref: 0.0)
    monkeypatch.setattr(module, "error_H1_refined", lambda u, ref: 0.0)

    rows, sigma_rows = module.build_convergence_rows(
        N=8,
        k=1,
        varphi=0.1,
        refinement_min=3,
        refinement_max=5,
        sigma_min_diagnostics=True,
        sigma_min_refinement_max=4,
        sigma_run_label="test",
    )

    assert [call[1] for call in solve_calls] == [True, True, False]
    assert [row["refinement"] for row in rows] == [3, 4]
    assert [row["r"] for row in sigma_rows] == [3, 4]
    assert sigma_rows[0]["min_k_sigma_min"] == pytest.approx(0.25)
    assert sigma_rows[0]["sigma_min_star"] == pytest.approx(0.25)
    assert len(list(tmp_path.glob("sigma-min-trace-*.csv"))) == 2
