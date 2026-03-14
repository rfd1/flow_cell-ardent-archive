"""Slow integration tests for the full stabilized flow-cell solve path."""

import os

import pytest

from flowcell.flow_cell import FlowCell, Parameters


os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


@pytest.mark.slow
def test_flow_cell_stabilized_smoke():
    params = Parameters()
    flow_cell = FlowCell(
        N=2,
        k=1,
        structured=False,
        boundary_stabilization_delta=1.0e-4,
        **params.make_kwargs(),
    )
    flow_cell.assemble()
    flow_cell.solve_iteratively()

    assert flow_cell.problem._snes.getConvergedReason() > 0
    fnorms, _ = flow_cell.problem._snes.getConvergenceHistory()
    assert fnorms[-1] < 1.0e-6


@pytest.mark.slow
def test_adaptive_outlet_regularization_history():
    params = Parameters()
    flow_cell = FlowCell(
        N=3,
        k=1,
        structured=False,
        boundary_stabilization_delta=1.0e-4,
        **params.make_kwargs(),
    )
    flow_cell.assemble()
    flow_cell.solve_iteratively()

    assert len(flow_cell.adaptive_iteration_history) > 0
    assert all(entry["accepted"] for entry in flow_cell.adaptive_iteration_history)
    assert flow_cell.adaptive_iteration_history[0]["eta_shift"] >= 1.0e-4
    assert flow_cell.adaptive_iteration_history[0]["epsilon_shift"] >= 0.0
    assert flow_cell.problem._snes.getConvergedReason() > 0
