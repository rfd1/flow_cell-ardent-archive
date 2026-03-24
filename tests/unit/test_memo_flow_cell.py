"""Unit tests for the public memo solver surface."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.flow_cell_2d_petsc import FlowCellPETSc2D
from flowcell.memo_flow_cell import (
    MemoFlowCell,
    MemoIterationControls,
    MemoParameters,
    MemoState,
)


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


def test_memo_parameters_expose_scaled_2d_coefficients() -> None:
    params = MemoParameters()
    params.scale()
    kwargs = params.make_kwargs()

    assert kwargs["K_G"].shape == (2, 2)
    assert kwargs["K_L"].shape == (2, 2)
    assert kwargs["P_in"] > kwargs["P_out"]
    assert kwargs["P_gw"] > 0.0


def test_memo_iteration_controls_export_solver_kwargs() -> None:
    controls = MemoIterationControls(theta_fixed=1.0, mu_fixed=0.0, nu_fixed=1.0e-3)
    kwargs = controls.solver_kwargs()

    assert kwargs["theta_fixed"] == 1.0
    assert kwargs["mu_fixed"] == 0.0
    assert kwargs["nu_fixed"] == 1.0e-3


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
