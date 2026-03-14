"""Integration tests for the PETSc-backed 1D flow-cell solver."""

import numpy as np
import pytest

from flowcell.flow_cell_mesh import make_unstructured_vertices
from flowcell.flow_cell_petsc import FlowCellPETSc1D, Parameters


def _make_solver(
    N: int = 4,
    k: int = 1,
    boundary_stabilization_delta: float = 1.0e-2,
    velocity_h1_regularization_epsilon: float = 0.0,
    jacobian_mass_shift: float = 0.0,
    enable_fraction_to_boundary: bool = True,
    enforce_cone_constraints: bool = False,
    enforce_saturation_upper_bound: bool = False,
) -> FlowCellPETSc1D:
    params = Parameters()
    params.scale()
    return FlowCellPETSc1D(
        N=N,
        k=k,
        structured=False,
        boundary_stabilization_delta=boundary_stabilization_delta,
        velocity_h1_regularization_epsilon=velocity_h1_regularization_epsilon,
        jacobian_mass_shift=jacobian_mass_shift,
        enable_fraction_to_boundary=enable_fraction_to_boundary,
        enforce_cone_constraints=enforce_cone_constraints,
        enforce_saturation_upper_bound=enforce_saturation_upper_bound,
        **params.make_kwargs(),
    )


def test_hand_jacobian_matches_finite_difference():
    solver = _make_solver(N=2, k=1, boundary_stabilization_delta=0.0)
    x = solver._make_initial_guess()

    residual = np.zeros(solver.num_dofs, dtype=float)
    jacobian = np.zeros((solver.num_dofs, solver.num_dofs), dtype=float)
    solver._assemble_system(x, residual=residual, jacobian=jacobian)

    rng = np.random.default_rng(0)
    direction = rng.standard_normal(solver.num_dofs)
    direction /= np.linalg.norm(direction)
    eps = 1.0e-7

    rp = np.zeros_like(residual)
    rm = np.zeros_like(residual)
    solver._assemble_system(x + eps * direction, residual=rp, jacobian=None)
    solver._assemble_system(x - eps * direction, residual=rm, jacobian=None)
    fd = (rp - rm) / (2.0 * eps)

    rel_error = np.linalg.norm(fd - jacobian @ direction) / np.linalg.norm(fd)
    assert rel_error < 1.0e-6


def test_boundary_stabilization_is_jacobian_only():
    delta = 1.0e-2
    solver = _make_solver(N=2, k=1, boundary_stabilization_delta=delta)
    x = solver._make_initial_guess()

    residual = np.zeros(solver.num_dofs, dtype=float)
    jacobian = np.zeros((solver.num_dofs, solver.num_dofs), dtype=float)
    solver._assemble_system(x, residual=residual, jacobian=jacobian)

    solver_unstabilized = _make_solver(N=2, k=1, boundary_stabilization_delta=0.0)
    residual_unstabilized = np.zeros(solver_unstabilized.num_dofs, dtype=float)
    jacobian_unstabilized = np.zeros((solver_unstabilized.num_dofs, solver_unstabilized.num_dofs), dtype=float)
    solver_unstabilized._assemble_system(
        x,
        residual=residual_unstabilized,
        jacobian=jacobian_unstabilized,
    )

    np.testing.assert_allclose(residual, residual_unstabilized)
    expected_jacobian = jacobian_unstabilized.copy()
    outlet = solver.layout.Vg.stop - 1
    expected_jacobian[outlet, outlet] += delta
    np.testing.assert_allclose(jacobian, expected_jacobian)


def test_velocity_h1_regularization_is_jacobian_only():
    epsilon = 1.0e-2
    solver = _make_solver(
        N=2,
        k=1,
        boundary_stabilization_delta=0.0,
        velocity_h1_regularization_epsilon=epsilon,
    )
    x = solver._make_initial_guess()

    residual = np.zeros(solver.num_dofs, dtype=float)
    jacobian = np.zeros((solver.num_dofs, solver.num_dofs), dtype=float)
    solver._assemble_system(x, residual=residual, jacobian=jacobian)

    solver_unstabilized = _make_solver(N=2, k=1, boundary_stabilization_delta=0.0)
    residual_unstabilized = np.zeros(solver_unstabilized.num_dofs, dtype=float)
    jacobian_unstabilized = np.zeros((solver_unstabilized.num_dofs, solver_unstabilized.num_dofs), dtype=float)
    solver_unstabilized._assemble_system(
        x,
        residual=residual_unstabilized,
        jacobian=jacobian_unstabilized,
    )

    np.testing.assert_allclose(residual, residual_unstabilized)
    diff = jacobian - jacobian_unstabilized
    vg = solver.layout.Vg
    off_block = diff.copy()
    off_block[: vg.start, :] = 0.0
    off_block[vg.stop :, :] = 0.0
    off_block[:, : vg.start] = 0.0
    off_block[:, vg.stop :] = 0.0
    np.testing.assert_allclose(diff - off_block, 0.0)
    np.testing.assert_allclose(diff, diff.T, atol=1.0e-12)

    rng = np.random.default_rng(1)
    z = np.zeros(solver.num_dofs, dtype=float)
    z[vg] = rng.standard_normal(vg.stop - vg.start)
    assert float(z @ diff @ z) > 0.0


def test_mass_shift_is_jacobian_only():
    shift = 1.0e-3
    solver = _make_solver(
        N=2,
        k=1,
        boundary_stabilization_delta=0.0,
        jacobian_mass_shift=shift,
    )
    x = solver._make_initial_guess()

    residual = np.zeros(solver.num_dofs, dtype=float)
    jacobian = np.zeros((solver.num_dofs, solver.num_dofs), dtype=float)
    solver._assemble_system(x, residual=residual, jacobian=jacobian)

    solver_unstabilized = _make_solver(N=2, k=1, boundary_stabilization_delta=0.0)
    residual_unstabilized = np.zeros(solver_unstabilized.num_dofs, dtype=float)
    jacobian_unstabilized = np.zeros((solver_unstabilized.num_dofs, solver_unstabilized.num_dofs), dtype=float)
    solver_unstabilized._assemble_system(
        x,
        residual=residual_unstabilized,
        jacobian=jacobian_unstabilized,
    )

    np.testing.assert_allclose(residual, residual_unstabilized)
    diff = jacobian - jacobian_unstabilized
    expected_zero = diff.copy()
    for block in (solver.layout.P, solver.layout.Vg, solver.layout.s, solver.layout.Vs, solver.layout.T):
        expected_zero[block, block] = 0.0
    np.testing.assert_allclose(expected_zero, 0.0, atol=1.0e-12)


def test_fraction_to_boundary_scales_step_to_preserve_bounds():
    solver = _make_solver(
        N=2,
        k=1,
        enforce_cone_constraints=True,
        enforce_saturation_upper_bound=True,
    )
    x = solver._make_initial_guess()
    step = np.zeros_like(x)
    step[solver.layout.P] = -(x[solver.layout.P] - (solver.P_gw + solver.pressure_floor)) * 2.0
    step[solver.layout.s] = 1.0
    step[solver.layout.Vg] = -(x[solver.layout.Vg] + 1.0)

    alpha = solver._fraction_to_boundary_scale(x, step)
    candidate = x + alpha * step

    assert alpha < 1.0
    assert solver._state_is_admissible(candidate)


def test_vertices_match_shared_mesh_helper():
    solver = _make_solver(N=3, k=1)
    expected = make_unstructured_vertices(N=3, phi=solver.varphi, num_refinements=0)
    np.testing.assert_allclose(solver.vertices, expected)


@pytest.mark.slow
def test_snes_solves_small_problem():
    solver = _make_solver(N=4, k=1)
    P, Vg, Ug, s, Vs, Ul, T = solver.solve_iteratively()

    assert solver.snes is not None
    assert solver.snes.getConvergedReason() > 0
    assert len(solver.iteration_history) > 0
    assert np.linalg.norm(solver.residual_array()) < 1.0e-6
    assert np.min(P) > solver.P_gw
    assert 0.0 < T < 1.0
    assert np.min(s) > 0.0
    assert np.max(s) < 1.1
    assert np.max(np.abs(Vg)) > 0.0
    assert np.max(np.abs(Vs)) > 0.0
    assert np.max(np.abs(Ug)) > 0.0
    assert np.max(np.abs(Ul)) > 0.0
    assert np.min(s) > 0.0
