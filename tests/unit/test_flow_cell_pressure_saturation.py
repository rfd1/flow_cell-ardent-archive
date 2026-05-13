"""Smoke tests for the pressure-saturation (P, s) variational branch."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh")
pytest.importorskip("multiphenicsx")
pytest.importorskip("petsc4py")
from dolfinx.fem import Function, assemble_scalar, form

SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d.kirchhoff_transform import DENSE_TABLE_TANGENT_INVERSE_SURROGATE


def test_parameters_use_outlet_pressure_reference() -> None:
    params = Parameters()
    params.scale()

    assert params.p_ref == pytest.approx(params.p_atm)
    assert params.P_feed == pytest.approx(10.52641535483958)
    assert params.K_yy == pytest.approx(5.701603974682519)
    assert params.P_w == pytest.approx(3.721832958525594)
    assert params.P_atm == pytest.approx(1.0)
    assert params.P_gw == pytest.approx(0.03458887914673194)
    assert params.R == pytest.approx(0.0977053791380622)
    assert params.v == pytest.approx(24.07614246994489)
    assert params.make_kwargs()["P_feed"] == pytest.approx(params.P_feed)


def _make_solver(
    *,
    formulation: str,
    gas_mobility: str,
    cgw_gradient_model: str = "full",
    **kwargs,
) -> FlowCell:
    params = Parameters()
    params.scale()
    return FlowCell(
        N=4,
        k=1,
        varphi=0.10,
        structured=False,
        num_refinements=0,
        formulation=formulation,
        gas_mobility=gas_mobility,
        cgw_gradient_model=cgw_gradient_model,
        **kwargs,
        **params.make_kwargs(),
    )


def test_constructor_validates_formulation() -> None:
    params = Parameters()
    params.scale()
    with pytest.raises(ValueError, match="formulation"):
        FlowCell(N=4, k=1, varphi=0.10, formulation="bogus", **params.make_kwargs())


def test_constructor_validates_gas_mobility() -> None:
    params = Parameters()
    params.scale()
    with pytest.raises(ValueError, match="gas_mobility"):
        FlowCell(N=4, k=1, varphi=0.10, gas_mobility="bogus", **params.make_kwargs())


def test_constructor_validates_lambda_g_b() -> None:
    params = Parameters()
    params.scale()
    with pytest.raises(ValueError, match="lambda_g_b"):
        FlowCell(N=4, k=1, varphi=0.10, lambda_g_b=-1.0, **params.make_kwargs())


def test_constructor_normalizes_corey_alias_to_rational() -> None:
    params = Parameters()
    params.scale()
    solver = FlowCell(
        N=4,
        k=1,
        varphi=0.10,
        formulation="pressure-saturation",
        gas_mobility="corey",
        **params.make_kwargs(),
    )
    assert solver.gas_mobility == "rational"


def test_kirchhoff_constructor_rejects_non_manuscript_gas_mobility() -> None:
    params = Parameters()
    params.scale()
    with pytest.raises(ValueError, match="manuscript Kirchhoff transform"):
        FlowCell(
            N=4,
            k=1,
            varphi=0.10,
            formulation="kirchhoff",
            gas_mobility="corey",
            **params.make_kwargs(),
        )


def test_constructor_validates_cgw_gradient_model() -> None:
    params = Parameters()
    params.scale()
    with pytest.raises(ValueError, match="cgw_gradient_model"):
        FlowCell(N=4, k=1, varphi=0.10, cgw_gradient_model="bogus", **params.make_kwargs())


def _space_family_degree_discontinuity(space) -> tuple[str, int, bool]:
    element = space.ufl_element()
    return str(element.family_name), int(element.degree), bool(element.discontinuous)


def test_active_1d_spaces_match_manuscript_pairing() -> None:
    params = Parameters()
    params.scale()
    solver = FlowCell(N=4, k=3, varphi=0.10, **params.make_kwargs())

    pressure_family, pressure_degree, pressure_discontinuous = (
        _space_family_degree_discontinuity(solver.V_P)
    )
    pi_family, pi_degree, pi_discontinuous = _space_family_degree_discontinuity(solver.V_Pi)
    vp_family, vp_degree, vp_discontinuous = _space_family_degree_discontinuity(solver.V_Vp)
    vpi_family, vpi_degree, vpi_discontinuous = _space_family_degree_discontinuity(solver.V_Vpi)
    ug_family, ug_degree, ug_discontinuous = _space_family_degree_discontinuity(solver.V_Ug)
    ul_family, ul_degree, ul_discontinuous = _space_family_degree_discontinuity(solver.V_Ul)

    assert pressure_family == "P"
    assert pressure_discontinuous
    assert pressure_degree == 2
    assert pi_family == "P"
    assert pi_discontinuous
    assert pi_degree == 2
    assert vp_family == "P"
    assert vp_discontinuous
    assert vp_degree == 3
    assert vpi_family == "P"
    assert vpi_discontinuous
    assert vpi_degree == 3
    assert ug_family == "P"
    assert not ug_discontinuous
    assert ug_degree == 3
    assert ul_family == "P"
    assert not ul_discontinuous
    assert ul_degree == 3
    assert solver.V_Vg is solver.V_Vp
    assert solver.V_Vs is solver.V_Vpi


def test_pressure_saturation_residual_has_seven_blocks() -> None:
    solver = _make_solver(formulation="pressure-saturation", gas_mobility="corey")
    F, u = solver.express_in_variational_form()
    assert len(F) == 7
    assert len(u) == 7


def test_default_kirchhoff_uses_dense_inverse_anchor_fields() -> None:
    solver = _make_solver(formulation="kirchhoff", gas_mobility="capped-raw-vgm")

    assert solver.kirchhoff_inverse_surrogate == DENSE_TABLE_TANGENT_INVERSE_SURROGATE
    assert solver.kirchhoff_inverse_tangent_degree == 8
    assert solver.z0_bulk is not None
    assert solver.s0_bulk is not None
    assert solver.psi_prime0_bulk is not None
    assert solver.z0_trace is not None
    assert solver.s0_trace is not None
    assert solver.psi_prime0_trace is not None


def test_default_kirchhoff_form_does_not_use_spline_ufl() -> None:
    solver = _make_solver(formulation="kirchhoff", gas_mobility="capped-raw-vgm")
    assert solver.kirchhoff is not None

    def fail_psi_ufl(_z):
        raise AssertionError("dense-table tangent mode should not build psi_ufl")

    solver.kirchhoff.psi_ufl = fail_psi_ufl
    F, u = solver.express_in_variational_form()

    assert len(F) == 7
    assert len(u) == 7


def test_kirchhoff_inverse_anchor_update_is_finite_and_admissible() -> None:
    solver = _make_solver(formulation="kirchhoff", gas_mobility="capped-raw-vgm")
    _, u = solver.express_in_variational_form()
    solver._initialize_solution_guess(u)
    solver._update_inverse_linearization(u)

    for field in (solver.s0_bulk, solver.s0_trace):
        assert field is not None
        assert np.all(np.isfinite(field.x.array))
        assert np.min(field.x.array) >= solver.saturation_floor
        assert np.max(field.x.array) <= 1.0
    for field in (solver.psi_prime0_bulk, solver.psi_prime0_trace):
        assert field is not None
        assert np.all(np.isfinite(field.x.array))
        assert np.min(field.x.array) > 0.0


def test_pressure_saturation_recover_helpers_are_identity() -> None:
    import numpy as np

    solver = _make_solver(formulation="pressure-saturation", gas_mobility="corey")
    s_values = np.array([0.1, 0.5, 0.9])
    P_values = np.array([0.2, 0.2, 0.2])
    recovered = solver._recover_saturation_numeric(P_values, s_values)
    assert np.allclose(recovered, s_values)
    trace = solver._recover_trace_saturation_numeric(np.array([0.7]))
    assert np.allclose(trace, [0.7])


def test_trace_state_margins_ignore_inactive_theta_dofs() -> None:
    import numpy as np
    from types import SimpleNamespace

    solver = object.__new__(FlowCell)
    solver.formulation = "pressure-saturation"
    solver.dofs_V_Theta = np.array([2], dtype=np.int32)
    solver.P_gw = SimpleNamespace(value=0.0)
    solver.saturation_floor = 1.0e-8
    solver.enforce_saturation_upper_bound = False
    solver.enforce_cone_constraints = False

    def field(values):
        return SimpleNamespace(x=SimpleNamespace(array=np.asarray(values, dtype=float)))

    u = (
        field([1.0]),
        field([0.0]),
        field([0.0]),
        field([0.82]),
        field([0.0]),
        field([0.0]),
        field([0.0, 0.0, 0.82]),
    )
    margins = FlowCell._state_margins_from_fields(solver, u)

    assert margins["trace_min"] == pytest.approx(0.82)
    assert margins["trace_transform_gap_min"] == pytest.approx(0.82 - solver.saturation_floor)


def test_neglected_cgw_water_source_has_expected_sign() -> None:
    import numpy as np

    full_solver = _make_solver(
        formulation="pressure-saturation",
        gas_mobility="vgm",
        cgw_gradient_model="full",
    )
    neglected_solver = _make_solver(
        formulation="pressure-saturation",
        gas_mobility="vgm",
        cgw_gradient_model="neglected",
    )

    P_full = Function(full_solver.V_P)
    P_neglected = Function(neglected_solver.V_P)
    P_full.interpolate(lambda x: np.full_like(x[1], 0.2))
    P_neglected.interpolate(lambda x: np.full_like(x[1], 0.2))

    full_source = assemble_scalar(form(
        full_solver.get_cgw_gradient_neglected_water_source(P_full)
        * full_solver.dx_active
    ))
    neglected_source = assemble_scalar(form(
        neglected_solver.get_cgw_gradient_neglected_water_source(P_neglected)
        * neglected_solver.dx_active
    ))

    assert full_source == pytest.approx(0.0)
    assert neglected_source > 0.0


def test_neglected_cgw_water_source_uses_feed_pressure_factor() -> None:
    import numpy as np

    solver = _make_solver(
        formulation="pressure-saturation",
        gas_mobility="vgm",
        cgw_gradient_model="neglected",
    )

    P = Function(solver.V_P)
    P.interpolate(lambda x: np.full_like(x[1], 0.2))
    scaled_source = assemble_scalar(form(
        solver.get_cgw_gradient_neglected_water_source(P) * solver.dx_active
    ))

    solver.P_feed.value = 1.0
    feed_scaled_source = assemble_scalar(form(
        solver.get_cgw_gradient_neglected_water_source(P) * solver.dx_active
    ))

    assert scaled_source > 10.0 * feed_scaled_source


@pytest.mark.parametrize(
    "formulation,gas_mobility,cgw_gradient_model",
    [
        ("kirchhoff", "capped-raw-vgm", "full"),
        ("pressure-saturation", "corey", "full"),
        ("pressure-saturation", "vgm", "full"),
        ("pressure-saturation", "vgm", "neglected"),
    ],
)
def test_solver_converges_at_minimal_mesh(
    formulation: str,
    gas_mobility: str,
    cgw_gradient_model: str,
) -> None:
    solver = _make_solver(
        formulation=formulation,
        gas_mobility=gas_mobility,
        cgw_gradient_model=cgw_gradient_model,
    )
    solver.assemble()
    solution = solver.solve_iteratively()
    obs = solver.outlet_observables(solution)
    assert 0.0 < obs.s_out <= 1.0
    assert obs.ug_out > 0.0
    assert obs.ul_out > 0.0
    assert obs.nn_out is not None and obs.nn_out > 0.0
    assert obs.nw_out is not None and obs.nw_out > 0.0
