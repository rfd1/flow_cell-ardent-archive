"""Slow integration tests for the full stabilized flow-cell solve path."""

import os

import pytest

pytest.importorskip("multiphenicsx")

from flowcell.flow_cell import FlowCell, Parameters  # noqa: E402


os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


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
    assert controls.theta == pytest.approx(1.0)
    assert flow_cell.latest_requested_parameters is not None
    assert flow_cell.latest_requested_parameters.theta == pytest.approx(0.5)
    assert diagnostics["backend"] == "dolfinx_multiphenicsx"
    assert diagnostics["nu"] >= 1.0e-4
    assert diagnostics["theta_requested"] == pytest.approx(0.5)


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
