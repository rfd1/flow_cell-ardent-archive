"""Unit tests for the memo-exact 2D PETSc solver."""

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell_2d.flow_cell_2d_petsc import FlowCellPETSc2D, IterationParameters, MemoParameters
from flowcell_2d.memo_backend.model import ParameterEstimates
from flowcell_2d.memo_backend.solve import (
    _assemble_gateaux_fallback_system,
    _barycentric_coordinates,
    _locate_points_in_source_mesh,
    _theory_guided_parameter_update,
    _transfer_state_from_pointwise,
    _triangle_reference_points,
    find_cell,
)
from flowcell_2d.memo_backend.spaces import (
    _offset_masked_dofs,
    _estimate_discrete_constants_batched_values,
    _estimate_discrete_constants_reference_values,
)


@pytest.fixture(autouse=True)
def _force_reference_implementation_backend(monkeypatch) -> None:
    monkeypatch.setenv("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND", "reference")


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


def _sample_estimates(**overrides) -> ParameterEstimates:
    defaults = {
        "gamma_G": 6.0,
        "gamma_S": 5.0,
        "B_G": 1.0,
        "B_S": 1.0,
        "eta_T": 1.0,
        "M_GP": 0.0,
        "M_GS": 0.0,
        "M_LS": 0.0,
        "M_LG": 0.0,
        "M_F": 0.0,
        "M_Gamma": 2.0,
        "C_Gdiv": 1.0,
        "C_Ldiv": 1.0,
        "C_LGamma": 2.0,
        "C_Z0": 1.0,
    }
    defaults.update(overrides)
    return ParameterEstimates(**defaults)


@pytest.mark.parametrize(
    ("d", "scalar_dim", "trace_dim", "rt_dim"),
    [(0, 1, 1, 3), (1, 3, 2, 8)],
)
def test_space_layouts_and_trace_maps_follow_manuscript_order(d, scalar_dim, trace_dim, rt_dim, tmp_path):
    solver = FlowCellPETSc2D(N=1, d=d, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())

    assert solver.scalar_dim == scalar_dim
    assert solver.trace_dim == trace_dim
    assert solver.rt_dim == rt_dim
    assert solver.q_layout.P.start == 0
    assert solver.q_layout.P.stop == solver.q_layout.S.start
    assert solver.q_layout.S.stop == solver.q_layout.V_G.start
    assert solver.q_layout.V_G.stop == solver.q_layout.V_S.start
    assert solver.q_layout.V_S.stop == solver.q_layout.T.start
    assert solver.num_rt_outletzero_dofs <= solver.num_rt_wall_dofs <= solver.num_rt_full_dofs
    assert solver.space_dimensions["T"] == len(solver.mesh.outlet_edges) * trace_dim

    for edge in solver.mesh.outlet_edges:
        trace_dofs = solver.trace_local_dofs(int(edge))
        assert trace_dofs.shape == (trace_dim,)
        assert np.all(trace_dofs >= 0)


def test_offset_masked_dofs_preserves_sentinels() -> None:
    dofs = np.asarray([0, 2, -1, 5, -1], dtype=np.int32)

    shifted = _offset_masked_dofs(dofs, 12)

    np.testing.assert_array_equal(shifted, np.asarray([12, 14, -1, 17, -1], dtype=np.int32))


@pytest.mark.parametrize("d", [0, 1])
def test_exact_gateaux_matches_finite_difference(d, tmp_path):
    solver = FlowCellPETSc2D(N=1, d=d, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())
    q = solver.vector_from_state(solver.make_initial_state())

    analytic = solver.assemble_gateaux_matrix(q)
    finite_difference = solver.assemble_gateaux_matrix_fd(q)

    relative_error = np.linalg.norm(analytic - finite_difference) / max(np.linalg.norm(finite_difference), 1.0)
    assert relative_error < 1.0e-6


def test_gateaux_fallback_system_uses_exact_newton_jacobian_without_regularization(tmp_path):
    solver = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())
    q = solver.vector_from_state(solver.make_initial_state())

    saddle, rhs = _assemble_gateaux_fallback_system(solver, q)
    gateaux = solver.assemble_gateaux_matrix(q)

    np.testing.assert_allclose(saddle[: solver.num_q_dofs, : solver.num_q_dofs], gateaux)
    np.testing.assert_allclose(saddle[: solver.num_q_dofs, solver.num_q_dofs :], solver.B.T)
    np.testing.assert_allclose(saddle[solver.num_q_dofs :, : solver.num_q_dofs], solver.B)
    assert rhs.shape == (solver.num_dofs,)


def test_parameter_update_modes_cover_auto_and_fixed(tmp_path):
    auto_solver = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path / "auto", **_scaled_kwargs())
    q = auto_solver.vector_from_state(auto_solver.make_initial_state())
    auto_params = auto_solver.select_iteration_parameters(q, theta_previous=0.0)
    auto_controls = auto_solver.current_iteration_controls()

    assert 0.0 <= auto_params.theta <= 1.0
    assert auto_params.mu >= auto_solver.mu_min
    assert auto_params.nu >= auto_solver.nu_min
    assert auto_solver.latest_estimates is not None
    assert auto_solver.latest_parameter_diagnostics is not None
    assert "default_liquid_margin" in auto_solver.latest_parameter_diagnostics
    assert "effective_liquid_margin" in auto_solver.latest_parameter_diagnostics
    assert "mu_activated" in auto_solver.latest_parameter_diagnostics
    assert "mu_saturated" in auto_solver.latest_parameter_diagnostics
    assert auto_controls.theta == pytest.approx(auto_params.theta)
    assert auto_controls.mu == pytest.approx(auto_params.mu)
    assert auto_controls.nu == pytest.approx(auto_params.nu)

    fixed_solver = FlowCellPETSc2D(
        N=1,
        d=0,
        structured=False,
        parameter_update="fixed",
        theta_fixed=0.7,
        mu_fixed=1.0e-3,
        nu_fixed=2.0e-2,
        mesh_output_dir=tmp_path / "fixed",
        **_scaled_kwargs(),
    )
    fixed_q = fixed_solver.vector_from_state(fixed_solver.make_initial_state())
    fixed_params = fixed_solver.select_iteration_parameters(fixed_q, theta_previous=0.0)

    assert fixed_params == IterationParameters(theta=0.7, mu=1.0e-3, nu=2.0e-2)


def test_theory_guided_update_keeps_mu_zero_when_default_margin_is_positive():
    estimates = _sample_estimates(gamma_G=10.0, gamma_S=6.0, B_G=1.0, B_S=1.0, eta_T=1.0, M_Gamma=2.0, C_LGamma=2.0)

    params, diagnostics = _theory_guided_parameter_update(
        estimates,
        sigma_theta=0.9,
        rho=0.5,
        theta_previous=0.0,
        theta_increment=0.2,
        mu_min=0.0,
        nu_min=1.0e-10,
    )

    assert diagnostics["default_liquid_margin"] == pytest.approx(2.0)
    assert diagnostics["effective_liquid_margin"] == pytest.approx(2.0)
    assert diagnostics["full_newton_liquid_margin"] == pytest.approx(1.0)
    assert diagnostics["mu_activated"] is False
    assert diagnostics["nu_sizing_theta"] == pytest.approx(1.0)
    assert diagnostics["nu_targets_full_newton"] is True
    assert params.mu == pytest.approx(0.0)
    assert params.theta == pytest.approx(0.2)
    assert params.nu == pytest.approx(8.0)


def test_theory_guided_update_activates_minimal_mu_when_default_margin_fails():
    estimates = _sample_estimates(gamma_G=10.0, gamma_S=0.3, B_G=1.0, B_S=1.0, eta_T=1.0, M_Gamma=2.0, C_LGamma=1.0)

    params, diagnostics = _theory_guided_parameter_update(
        estimates,
        sigma_theta=0.9,
        rho=0.5,
        theta_previous=0.0,
        theta_increment=1.0,
        mu_min=0.0,
        nu_min=1.0e-10,
    )

    assert diagnostics["default_liquid_margin"] == pytest.approx(-0.7)
    assert diagnostics["effective_liquid_margin"] == pytest.approx(1.0e-12, abs=1.0e-15)
    assert diagnostics["mu_activated"] is True
    assert diagnostics["mu_saturated"] is False
    assert params.mu == pytest.approx(0.7, rel=1.0e-10, abs=1.0e-12)


def test_theory_guided_update_uses_effective_liquid_margin_for_theta_cap():
    estimates = _sample_estimates(gamma_G=10.0, gamma_S=3.0, B_G=1.0, B_S=2.0, eta_T=1.0, M_Gamma=2.0, C_LGamma=2.0)

    params, diagnostics = _theory_guided_parameter_update(
        estimates,
        sigma_theta=0.9,
        rho=0.5,
        theta_previous=0.0,
        theta_increment=1.0,
        mu_min=0.0,
        nu_min=1.0e-10,
        mu_fixed=0.5,
    )

    assert diagnostics["effective_liquid_margin"] == pytest.approx(1.0)
    assert diagnostics["theta_bound_s"] == pytest.approx(0.45)
    assert params.theta == pytest.approx(0.45)


def test_theory_guided_update_sizes_nu_against_full_newton_attempt():
    estimates = _sample_estimates(gamma_G=10.0, gamma_S=6.0, B_G=1.0, B_S=1.0, eta_T=1.0, M_Gamma=3.0, C_LGamma=2.0)

    params, diagnostics = _theory_guided_parameter_update(
        estimates,
        sigma_theta=0.9,
        rho=0.5,
        theta_previous=0.0,
        theta_increment=0.2,
        mu_min=0.0,
        nu_min=1.0e-10,
    )

    requested_theta_nu = (params.theta * estimates.M_Gamma) ** 2 * estimates.C_LGamma**2 / (
        4.0 * 0.5 * max(diagnostics["m_S_theta_safe"], 1.0e-12)
    )

    assert params.theta == pytest.approx(0.2)
    assert diagnostics["full_newton_liquid_margin"] == pytest.approx(1.0)
    assert diagnostics["nu_sizing_theta"] == pytest.approx(1.0)
    assert diagnostics["nu_targets_full_newton"] is True
    assert params.nu == pytest.approx(18.0)
    assert params.nu > requested_theta_nu


def test_theory_guided_update_respects_fixed_overrides():
    estimates = _sample_estimates()

    params, diagnostics = _theory_guided_parameter_update(
        estimates,
        sigma_theta=0.9,
        rho=0.5,
        theta_previous=0.0,
        theta_increment=0.2,
        mu_min=0.0,
        nu_min=1.0e-10,
        theta_fixed=0.7,
        mu_fixed=1.0e-3,
        nu_fixed=2.0e-2,
    )

    assert params == IterationParameters(theta=0.7, mu=1.0e-3, nu=2.0e-2)
    assert diagnostics["mu_activated"] is True


@pytest.mark.parametrize("d", [0, 1])
def test_batched_discrete_constants_match_reference_implementation(d, tmp_path):
    solver = FlowCellPETSc2D(N=1, d=d, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())

    reference = np.array(_estimate_discrete_constants_reference_values(solver))
    batched = np.array(_estimate_discrete_constants_batched_values(solver))
    current = np.array([solver.C_Gdiv, solver.C_Ldiv, solver.C_LGamma, solver.C_Z0])

    np.testing.assert_allclose(batched, reference, rtol=1.0e-10, atol=1.0e-12)
    np.testing.assert_allclose(current, batched, rtol=1.0e-10, atol=1.0e-12)


def test_outlet_observables_can_be_evaluated_on_an_explicit_state(tmp_path):
    solver = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())
    state = solver.make_initial_state()
    observables = solver.outlet_observables(state)

    assert np.isfinite(observables.ug_out)
    assert np.isfinite(observables.ul_out)
    assert np.isfinite(observables.s_out)


def test_initial_flux_guesses_follow_legacy_1d_profile(tmp_path):
    solver = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())
    state = solver.make_initial_state()
    first_cell_vertices = solver.mesh.coordinates[solver.mesh.cells[0]]
    point = first_cell_vertices.mean(axis=0)

    vg_value = solver.evaluate_rt_field(state.V_G, point)
    vs_value = solver.evaluate_vector_dg_field(state.V_S, point)

    np.testing.assert_allclose(vg_value, np.array([0.0, solver.P_in - solver.P_out]), rtol=1.0e-8, atol=1.0e-10)
    np.testing.assert_allclose(vs_value, np.array([0.0, 0.3]), rtol=1.0e-12, atol=1.0e-12)


def test_state_transfer_from_coarse_to_fine_preserves_admissibility(tmp_path):
    coarse = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path / "coarse", **_scaled_kwargs())
    fine = FlowCellPETSc2D(N=2, d=0, structured=False, mesh_output_dir=tmp_path / "fine", **_scaled_kwargs())

    source_state = coarse.make_initial_state()
    transferred = fine.transfer_state_from(coarse, source_state)
    q = fine.vector_from_state(transferred)
    point = np.array([0.4, 0.4], dtype=float)

    assert fine.state_is_admissible(q)
    assert abs(
        fine.evaluate_scalar_field(transferred.P, point) - coarse.evaluate_scalar_field(source_state.P, point)
    ) < 5.0e-2


@pytest.mark.parametrize("d", [0, 1])
def test_cached_exact_state_transfer_matches_pointwise_reference(tmp_path, d: int):
    coarse = FlowCellPETSc2D(N=1, d=d, structured=False, mesh_output_dir=tmp_path / "coarse", **_scaled_kwargs())
    fine = FlowCellPETSc2D(N=2, d=d, structured=False, mesh_output_dir=tmp_path / "fine", **_scaled_kwargs())

    source_state = coarse.make_initial_state()
    pointwise = _transfer_state_from_pointwise(fine, coarse, source_state)
    cached = fine.transfer_state_exact_from(coarse, source_state)

    assert len(fine._transfer_plan_cache) == 1
    for field_name in ("P", "S", "V_G", "V_S", "T", "U_G", "U_L"):
        np.testing.assert_allclose(
            getattr(cached, field_name),
            getattr(pointwise, field_name),
            rtol=1.0e-12,
            atol=1.0e-12,
        )


@pytest.mark.parametrize("d", [0, 1])
def test_batched_locator_matches_scalar_reference_path(tmp_path, d: int):
    coarse = FlowCellPETSc2D(N=1, d=d, structured=False, mesh_output_dir=tmp_path / "coarse", **_scaled_kwargs())
    fine = FlowCellPETSc2D(N=2, d=d, structured=False, mesh_output_dir=tmp_path / "fine", **_scaled_kwargs())

    points = []
    for data in fine.cell_data:
        points.append(_triangle_reference_points(data.vertices, fine.scalar_element.points))
        points.append(_triangle_reference_points(data.vertices, fine.rt_element.points))
    stacked_points = np.vstack(points)

    cells, bary, xi_eta = _locate_points_in_source_mesh(coarse, stacked_points)
    for point_index, point in enumerate(stacked_points):
        expected_cell = find_cell(coarse, point)
        expected_vertices = coarse.mesh.coordinates[coarse.mesh.cells[expected_cell]]
        expected_bary = _barycentric_coordinates(expected_vertices, point)

        assert cells[point_index] == expected_cell
        np.testing.assert_allclose(bary[point_index], expected_bary, rtol=1.0e-12, atol=1.0e-12)
        np.testing.assert_allclose(xi_eta[point_index], expected_bary[1:], rtol=1.0e-12, atol=1.0e-12)
