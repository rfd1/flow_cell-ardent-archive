"""Unit tests for localized memo stability diagnostics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell_2d.flow_cell_2d_petsc import FlowCellPETSc2D, IterationParameters, MemoParameters
from flowcell_2d.memo_backend.constitutive import compute_localized_parameter_estimates, compute_parameter_estimates
import flowcell_2d.memo_backend.stability as memo_stability
from flowcell_2d.memo_backend.model import LocalizedParameterEstimates, ParameterEstimates


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


def _dummy_localized_estimates() -> LocalizedParameterEstimates:
    return LocalizedParameterEstimates(
        global_estimates=ParameterEstimates(
            gamma_G=4.0,
            gamma_S=3.0,
            B_G=1.0,
            B_S=0.5,
            eta_T=0.0,
            M_GP=0.0,
            M_GS=0.0,
            M_LS=0.0,
            M_LG=0.0,
            M_F=0.0,
            M_Gamma=0.0,
            C_Gdiv=1.0,
            C_Ldiv=1.0,
            C_LGamma=1.0,
            C_Z0=1.0,
        ),
        cells=(),
        outlet_edges=(),
    )


def test_localized_parameter_estimates_collapse_to_existing_scalar_summary(tmp_path) -> None:
    solver = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())
    q = solver.vector_from_state(solver.make_initial_state())

    scalar = compute_parameter_estimates(solver, q)
    localized = compute_localized_parameter_estimates(solver, q)

    assert localized.cells
    assert localized.outlet_edges
    for field in scalar.__dataclass_fields__:
        assert getattr(localized.collapsed(), field) == pytest.approx(
            getattr(scalar, field),
            rel=1.0e-10,
            abs=1.0e-12,
        )


def test_restricted_coercivity_helper_on_small_synthetic_constrained_system(monkeypatch) -> None:
    solver = SimpleNamespace(
        B=np.asarray([[1.0, 0.0, 0.0]], dtype=float),
        M_q=np.eye(3, dtype=float),
        M_q_gamma=np.eye(3, dtype=float),
        q_layout=SimpleNamespace(P=slice(0, 0), S=slice(0, 0), V_G=slice(0, 0), V_S=slice(0, 0), T=slice(0, 0)),
        rho=0.5,
        sigma_theta=0.9,
        theta_initial=0.0,
        theta_increment=0.2,
        cell_data=(),
        mesh=SimpleNamespace(cell_edges=(), edge_boundary_labels={}),
    )
    params = IterationParameters(theta=1.0, mu=0.0, nu=1.0e-3)
    hessian = np.diag([2.0, 1.0, 3.0]).astype(float)
    monkeypatch.setattr(memo_stability, "assemble_linearized_q_matrix", lambda *_args, **_kwargs: hessian)

    certificate = memo_stability.compute_discrete_stability_certificate(
        solver,
        np.zeros(3, dtype=float),
        params,
        localized_estimates=_dummy_localized_estimates(),
    )

    assert certificate.certificate_passed is True
    assert certificate.restricted_coercivity_lambda_min == pytest.approx(1.0)
    assert certificate.restricted_inverse_bound == pytest.approx(1.0)
    assert certificate.nullspace_dimension == 2
    assert certificate.witness_constraint_residual_norm == pytest.approx(0.0, abs=1.0e-10)


def test_restricted_coercivity_helper_detects_negative_restricted_mode(monkeypatch) -> None:
    solver = SimpleNamespace(
        B=np.asarray([[1.0, 0.0, 0.0]], dtype=float),
        M_q=np.eye(3, dtype=float),
        M_q_gamma=np.eye(3, dtype=float),
        q_layout=SimpleNamespace(P=slice(0, 0), S=slice(0, 0), V_G=slice(0, 0), V_S=slice(0, 0), T=slice(0, 0)),
        rho=0.5,
        sigma_theta=0.9,
        theta_initial=0.0,
        theta_increment=0.2,
        cell_data=(),
        mesh=SimpleNamespace(cell_edges=(), edge_boundary_labels={}),
    )
    params = IterationParameters(theta=1.0, mu=0.0, nu=1.0e-3)
    hessian = np.diag([2.0, -0.5, 3.0]).astype(float)
    monkeypatch.setattr(memo_stability, "assemble_linearized_q_matrix", lambda *_args, **_kwargs: hessian)

    certificate = memo_stability.compute_discrete_stability_certificate(
        solver,
        np.zeros(3, dtype=float),
        params,
        localized_estimates=_dummy_localized_estimates(),
    )

    assert certificate.certificate_passed is False
    assert certificate.restricted_coercivity_lambda_min == pytest.approx(-0.5)
