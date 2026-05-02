"""Unit tests for the active 1D Kirchhoff inverse surrogate."""

from __future__ import annotations

import numpy as np

from flowcell_1d.kirchhoff_transform import KirchhoffTransform


def _transform(cgw_gradient_model: str = "full") -> KirchhoffTransform:
    return KirchhoffTransform(
        a=0.5,
        b=-0.1,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        cgw_gradient_model=cgw_gradient_model,
    )


def test_phi_is_strictly_increasing_on_dense_grid() -> None:
    transform = _transform()
    phi = transform.table.phi_grid
    assert np.all(np.diff(phi) > 0.0)
    assert phi[0] < 0.0
    assert phi[-1] == 0.0


def test_psi_is_monotone_on_tabulated_interval() -> None:
    transform = _transform()
    z = np.linspace(transform.phi_floor, transform.phi_top, 2000)
    saturation = transform.psi_numeric(z)
    assert np.all(np.diff(saturation) >= 0.0)
    assert saturation[0] >= transform.saturation_floor
    assert saturation[-1] <= 1.0


def test_psi_inverts_phi_to_table_accuracy() -> None:
    transform = _transform()
    saturation = np.geomspace(transform.saturation_floor, 1.0, 2000)
    phi = transform.phi_numeric(saturation)
    recovered = transform.psi_numeric(phi)
    np.testing.assert_allclose(recovered, saturation, atol=2.0e-4, rtol=0.0)


def test_psi_prime_matches_numerical_differentiation() -> None:
    transform = _transform()
    saturation = np.linspace(0.1, 0.95, 200)
    z = transform.phi_numeric(saturation)
    eps = 1.0e-5
    forward = transform.psi_numeric(z + eps)
    backward = transform.psi_numeric(z - eps)
    numerical = (forward - backward) / (2.0 * eps)
    analytic = transform.psi_prime_numeric(z)
    np.testing.assert_allclose(analytic, numerical, atol=1.0e-2, rtol=5.0e-2)


def test_neglected_cgw_mobility_removes_gas_water_gradient_term() -> None:
    full = _transform("full")
    neglected = _transform("neglected")
    saturation = np.linspace(0.1, 0.9, 11)

    full_mobility = full.water_mobility_numeric(saturation)
    neglected_mobility = neglected.water_mobility_numeric(saturation)
    expected_difference = full.p_gw * full.lambda_g_numeric(saturation)

    np.testing.assert_allclose(full_mobility - neglected_mobility, expected_difference)
    np.testing.assert_allclose(
        neglected_mobility,
        neglected.nu * neglected.lambda_l_numeric(saturation),
    )


def test_neglected_cgw_ufl_knots_resolve_high_saturation_range() -> None:
    transform = _transform("neglected")
    saturation = np.linspace(0.3, 1.0, 500)
    phi = transform.phi_numeric(saturation)

    recovered = np.interp(
        phi,
        transform.table.ufl_phi_knots,
        transform.table.ufl_s_knots,
    )

    np.testing.assert_allclose(recovered, saturation, atol=5.0e-4, rtol=0.0)
