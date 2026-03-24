"""Unit tests for the memo-exact 2D PETSc solver."""

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.flow_cell_2d_petsc import FlowCellPETSc2D, IterationParameters, MemoParameters


def _scaled_kwargs() -> dict:
    params = MemoParameters()
    params.scale()
    return params.make_kwargs()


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


@pytest.mark.parametrize("d", [0, 1])
def test_exact_gateaux_matches_finite_difference(d, tmp_path):
    solver = FlowCellPETSc2D(N=1, d=d, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())
    q = solver.vector_from_state(solver.make_initial_state())

    analytic = solver.assemble_gateaux_matrix(q)
    finite_difference = solver.assemble_gateaux_matrix_fd(q)

    relative_error = np.linalg.norm(analytic - finite_difference) / max(np.linalg.norm(finite_difference), 1.0)
    assert relative_error < 1.0e-6


def test_parameter_update_modes_cover_auto_and_fixed(tmp_path):
    auto_solver = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path / "auto", **_scaled_kwargs())
    q = auto_solver.vector_from_state(auto_solver.make_initial_state())
    auto_params = auto_solver.select_iteration_parameters(q, theta_previous=0.0)
    auto_controls = auto_solver.current_iteration_controls()

    assert 0.0 <= auto_params.theta <= 1.0
    assert auto_params.mu >= auto_solver.mu_min
    assert auto_params.nu >= auto_solver.nu_min
    assert auto_solver.latest_estimates is not None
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


def test_outlet_observables_can_be_evaluated_on_an_explicit_state(tmp_path):
    solver = FlowCellPETSc2D(N=1, d=0, structured=False, mesh_output_dir=tmp_path, **_scaled_kwargs())
    state = solver.make_initial_state()
    observables = solver.outlet_observables(state)

    assert np.isfinite(observables.ug_out)
    assert np.isfinite(observables.ul_out)
    assert np.isfinite(observables.s_out)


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
