"""Slow integration tests for the full stabilized flow-cell solve path."""

import os

import numpy as np
import pytest

pytest.importorskip("multiphenicsx")

from dolfinx.fem import Function  # noqa: E402
from flowcell_1d.flow_cell import FlowCell, Parameters  # noqa: E402


os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def test_default_initial_guess_preserves_legacy_flux_seed():
    params = Parameters()
    flow_cell = FlowCell(
        N=2,
        k=1,
        structured=False,
        **params.make_kwargs(),
    )
    state = (
        Function(flow_cell.V_P),
        Function(flow_cell.V_Vg),
        Function(flow_cell.V_Ug),
        Function(flow_cell.V_s),
        Function(flow_cell.V_Vs),
        Function(flow_cell.V_Ul),
        Function(flow_cell.V_R),
    )

    flow_cell._initialize_solution_guess(state)
    P, Vp, Ug, Pi, Vpi, Ul, Theta = state
    recovered_saturation = flow_cell._recover_saturation_numeric(P.x.array, Pi.x.array)
    expected_theta = flow_cell.P_atm.value + flow_cell.kirchhoff.phi_numeric(0.699)
    expected_gradient_seed = 0.1 * flow_cell.P_feed.value
    expected_ul = (
        flow_cell.K_yy.value
        * flow_cell.kirchhoff.water_mobility_numeric(0.999 - 0.3 * Ul.function_space.tabulate_dof_coordinates()[:, 1])
        * expected_gradient_seed
    )

    assert np.allclose(Vp.x.array, expected_gradient_seed)
    assert np.allclose(Ug.x.array, 0.0)
    assert np.allclose(Vpi.x.array, expected_gradient_seed)
    expected_saturation = 0.999 - 0.3 * P.function_space.tabulate_dof_coordinates()[:, 1]
    assert np.allclose(recovered_saturation, expected_saturation, atol=1e-3)
    assert np.allclose(Ul.x.array, expected_ul)
    assert np.allclose(Theta.x.array, expected_theta)


@pytest.mark.slow
def test_flow_cell_stabilized_smoke():
    params = Parameters()
    flow_cell = FlowCell(
        N=2,
        k=1,
        structured=False,
        parameter_update="fixed",
        theta_fixed=0.5,
        mu_fixed=0.0,
        nu_fixed=1.0e-4,
        **params.make_kwargs(),
    )
    flow_cell.assemble()
    solution = flow_cell.solve_iteratively()

    assert flow_cell.problem._snes.getConvergedReason() > 0
    fnorms, _ = flow_cell.problem._snes.getConvergenceHistory()
    assert fnorms[-1] < 1.0e-6
    controls = flow_cell.current_iteration_controls()
    diagnostics = flow_cell.solver_diagnostics(solution)
    recovered_saturation = flow_cell.recover_saturation_field(solution)
    assert controls.theta == pytest.approx(1.0)
    assert flow_cell.latest_requested_parameters is not None
    assert flow_cell.latest_requested_parameters.theta == pytest.approx(0.5)
    assert diagnostics["backend"] == "dolfinx_multiphenicsx"
    assert diagnostics["nu"] >= 1.0e-4
    assert diagnostics["theta_requested"] == pytest.approx(0.5)
    assert np.min(recovered_saturation.x.array) >= flow_cell.saturation_floor
    assert np.isfinite(diagnostics["s_out"])


@pytest.mark.slow
def test_adaptive_outlet_regularization_history():
    params = Parameters()
    flow_cell = FlowCell(
        N=3,
        k=1,
        structured=False,
        parameter_update="fixed",
        theta_fixed=1.0,
        mu_fixed=0.0,
        nu_fixed=1.0e-4,
        **params.make_kwargs(),
    )
    flow_cell.assemble()
    flow_cell.solve_iteratively()

    assert len(flow_cell.adaptive_iteration_history) > 0
    assert all(entry["accepted"] for entry in flow_cell.adaptive_iteration_history)
    assert flow_cell.adaptive_iteration_history[0]["eta_shift"] >= 1.0e-4
    assert flow_cell.adaptive_iteration_history[0]["epsilon_shift"] >= 0.0
    assert all("theta" in entry and "mu" in entry and "nu" in entry for entry in flow_cell.adaptive_iteration_history)
    assert flow_cell.problem._snes.getConvergedReason() > 0
