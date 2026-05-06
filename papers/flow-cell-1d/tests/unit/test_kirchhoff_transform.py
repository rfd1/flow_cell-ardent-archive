"""Unit tests for the active 1D Kirchhoff inverse surrogate."""

from __future__ import annotations

import numpy as np
import pytest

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


@pytest.mark.parametrize("gas_mobility", ["rational", "vgm", "vgm-tail"])
def test_full_gradient_endpoint_certificate_is_optional_and_finite(gas_mobility: str) -> None:
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility=gas_mobility,
        cgw_gradient_model="full",
    )
    certificate = transform.endpoint_certificate

    assert not transform.require_finite_endpoint
    assert not certificate.finite_endpoint_required
    assert certificate.finite_endpoint
    assert not certificate.compact_surrogate_only
    assert certificate.low_saturation_exponent > -1.0
    assert certificate.gas_mobility_at_zero == pytest.approx(1.0)


def test_neglected_cgw_endpoint_is_compact_surrogate_only() -> None:
    transform = _transform("neglected")
    certificate = transform.endpoint_certificate

    assert not transform.require_finite_endpoint
    assert not certificate.finite_endpoint_required
    assert not certificate.finite_endpoint
    assert certificate.compact_surrogate_only

    with pytest.raises(ValueError, match="compact-surrogate"):
        KirchhoffTransform(
            a=0.5,
            b=-0.1,
            m=0.59,
            R=0.0089,
            p_gw=0.0033,
            nu=1.0,
            saturation_floor=1.0e-8,
            cgw_gradient_model="neglected",
            require_finite_endpoint=True,
        )


def test_finite_endpoint_gate_rejects_nonfinite_global_endpoint_when_requested() -> None:
    with pytest.raises(ValueError, match="P_gw"):
        KirchhoffTransform(
            a=0.5,
            b=-0.1,
            m=0.59,
            R=0.0089,
            p_gw=0.0,
            nu=1.0,
            saturation_floor=1.0e-8,
            cgw_gradient_model="full",
            require_finite_endpoint=True,
        )


def test_phi_is_strictly_increasing_on_dense_grid() -> None:
    transform = _transform()
    phi = transform.table.phi_grid
    assert np.all(np.diff(phi) > 0.0)
    assert phi[0] < 0.0
    assert phi[-1] == 0.0


def test_legacy_linear_inverse_uses_si_compatible_piecewise_convention() -> None:
    transform = KirchhoffTransform(
        a=0.5,
        b=-0.1,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        cgw_gradient_model="full",
        inverse_surrogate="legacy-linear",
    )
    z = np.linspace(transform.phi_floor, transform.phi_top, 200)
    expected = np.interp(z, transform.table.phi_grid, transform.table.saturation_grid)

    assert transform.ufl_knot_count == 97
    assert not transform._uses_log_coordinate()
    np.testing.assert_allclose(transform.psi_numeric(z), expected)


def test_invalid_kirchhoff_inverse_surrogate_is_rejected() -> None:
    with pytest.raises(ValueError, match="inverse_surrogate"):
        KirchhoffTransform(
            a=0.5,
            b=-0.1,
            m=0.59,
            R=0.0089,
            p_gw=0.0033,
            nu=1.0,
            saturation_floor=1.0e-8,
            inverse_surrogate="bogus",
        )


def test_psi_is_monotone_on_tabulated_interval() -> None:
    transform = _transform()
    z = np.linspace(transform.phi_floor, transform.phi_top, 2000)
    saturation = transform.psi_numeric(z)
    assert np.all(np.diff(saturation) >= 0.0)
    assert saturation[0] >= transform.saturation_floor
    assert saturation[-1] <= 1.0


def test_psi_inverts_phi_to_table_accuracy() -> None:
    transform = _transform()
    saturation = np.geomspace(transform.saturation_floor, 1.0, 4000)
    phi = transform.phi_numeric(saturation)
    recovered = transform.psi_numeric(phi)
    np.testing.assert_allclose(recovered, saturation, atol=8.0e-4, rtol=0.0)


@pytest.mark.parametrize("capillary_model", ["leverett-j", "shifted-brooks-corey"])
def test_kirchhoff_transform_accepts_finite_slope_capillary_variants(capillary_model: str) -> None:
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        m_g=0.25,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility="vgm-m-linear",
        capillary_model=capillary_model,
        capillary_bc_beta=0.5,
    )

    assert np.all(np.diff(transform.table.phi_grid) > 0.0)
    assert transform.spline_certificate.min_derivative >= -transform.spline_certificate_tolerance
    saturation = np.linspace(0.05, 0.99, 50)
    assert float(np.min(transform.diffusion_numeric(saturation))) > 0.0


def test_kirchhoff_transform_accepts_power_law_mobilities() -> None:
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility="power-law",
        liquid_mobility="power-law",
        liquid_power=2.0,
        gas_power=2.0,
        capillary_model="leverett-j",
    )

    assert np.all(np.diff(transform.table.phi_grid) > 0.0)
    assert transform.endpoint_certificate.low_saturation_exponent == pytest.approx(2.0)
    saturation = np.linspace(0.05, 0.99, 50)
    assert float(np.min(transform.lambda_l_numeric(saturation))) > 0.0
    assert float(np.min(transform.lambda_g_numeric(saturation))) > 0.0
    assert float(np.min(transform.diffusion_numeric(saturation))) > 0.0


def test_psi_spline_certificate_is_checked_at_construction() -> None:
    transform = _transform()
    certificate = transform.spline_certificate

    assert certificate.min_derivative >= -transform.spline_certificate_tolerance
    assert (
        certificate.min_saturation
        >= transform.saturation_floor - transform.spline_certificate_tolerance
    )
    assert certificate.max_saturation <= 1.0 + transform.spline_certificate_tolerance
    assert certificate.max_value_jump <= transform.spline_certificate_tolerance
    assert certificate.max_first_derivative_jump <= transform.spline_certificate_tolerance


def test_bad_psi_spline_certificate_is_rejected() -> None:
    phi_knots = np.array([0.0, 1.0, 2.0])
    coefficients = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [-1.0, 1.0],
            [1.0, 0.0],
        ]
    )

    with pytest.raises(ValueError, match="pre-simulation monotonicity"):
        KirchhoffTransform._certify_inverse_spline(
            phi_knots,
            phi_knots,
            coefficients,
            saturation_floor=0.0,
            tolerance=1.0e-10,
        )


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


def test_psi_spline_is_c2_at_knots() -> None:
    transform = _transform()
    coordinate_knots = transform.table.ufl_coordinate_knots
    coefficients = transform.table.ufl_spline_coefficients
    value_jumps = []
    first_jumps = []
    second_jumps = []

    for knot_index in range(1, len(coordinate_knots) - 1):
        left = knot_index - 1
        right = knot_index
        left_width = coordinate_knots[knot_index] - coordinate_knots[knot_index - 1]
        value_jumps.append(
            abs(
                KirchhoffTransform._evaluate_interval_polynomial(
                    coefficients,
                    left,
                    left_width,
                    derivative=0,
                )
                - KirchhoffTransform._evaluate_interval_polynomial(
                    coefficients,
                    right,
                    0.0,
                    derivative=0,
                )
            )
        )
        first_jumps.append(
            abs(
                KirchhoffTransform._evaluate_interval_polynomial(
                    coefficients,
                    left,
                    left_width,
                    derivative=1,
                )
                - KirchhoffTransform._evaluate_interval_polynomial(
                    coefficients,
                    right,
                    0.0,
                    derivative=1,
                )
            )
        )
        second_jumps.append(
            abs(
                KirchhoffTransform._evaluate_interval_polynomial(
                    coefficients,
                    left,
                    left_width,
                    derivative=2,
                )
                - KirchhoffTransform._evaluate_interval_polynomial(
                    coefficients,
                    right,
                    0.0,
                    derivative=2,
                )
            )
        )

    assert max(value_jumps) <= transform.spline_certificate_tolerance
    assert max(first_jumps) <= transform.spline_certificate_tolerance
    assert max(second_jumps) <= 1.0e-6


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


def test_rational_gas_mobility_is_monotone_nonnegative_for_sweep_values() -> None:
    saturation = np.linspace(0.0, 1.0, 2001)
    for rational_b in (-0.5, -0.25, -0.1, 0.0, 0.25):
        transform = _transform()
        transform.corey_b = rational_b
        mobility = transform.lambda_g_numeric(saturation)
        assert np.min(mobility) >= -1.0e-14
        assert np.max(mobility) <= 1.0 + 1.0e-14
        assert np.all(np.diff(mobility) <= 1.0e-14)


def test_rational_b_must_keep_mobility_finite() -> None:
    with pytest.raises(ValueError, match="rational gas mobility"):
        KirchhoffTransform(
            a=0.5,
            b=-0.1,
            m=0.59,
            R=0.0089,
            p_gw=0.0033,
            nu=1.0,
            saturation_floor=1.0e-8,
            corey_b=-1.0,
        )


def test_corey_alias_matches_rational_gas_mobility() -> None:
    saturation = np.linspace(0.0, 1.0, 2001)
    rational = KirchhoffTransform(
        a=0.5,
        b=-0.1,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility="rational",
        corey_b=-0.25,
    )
    alias = KirchhoffTransform(
        a=0.5,
        b=-0.1,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility="corey",
        corey_b=-0.25,
    )
    np.testing.assert_allclose(
        rational.lambda_g_numeric(saturation),
        alias.lambda_g_numeric(saturation),
    )


def test_vgm_tail_gas_mobility_is_monotone_nonnegative_and_endpoint_correct() -> None:
    saturation = np.linspace(0.0, 1.0, 5001)
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility="vgm-tail",
    )
    mobility = transform.lambda_g_numeric(saturation)
    assert np.min(mobility) >= -1.0e-14
    assert mobility[0] == pytest.approx(1.0)
    assert mobility[-1] == pytest.approx(0.0)
    assert np.all(np.diff(mobility) <= 1.0e-12)


def test_capped_raw_vgm_gas_mobility_is_monotone_and_endpoint_correct() -> None:
    saturation = np.linspace(0.0, 1.0, 5001)
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility="capped-raw-vgm",
        raw_vgm_b=-0.18,
        raw_vgm_cap_s_c=0.15,
    )
    mobility = transform.lambda_g_numeric(saturation)

    assert transform.endpoint_certificate.gas_mobility_at_zero == pytest.approx(1.0)
    assert np.min(mobility) >= -1.0e-14
    assert np.max(mobility) <= 1.0 + 1.0e-14
    assert mobility[0] == pytest.approx(1.0)
    assert mobility[-1] == pytest.approx(0.0)
    assert np.all(np.diff(mobility) <= 1.0e-12)


def test_neglected_cgw_ufl_knots_resolve_high_saturation_range() -> None:
    transform = _transform("neglected")
    saturation = np.linspace(0.3, 1.0, 500)
    phi = transform.phi_numeric(saturation)
    recovered = transform.psi_numeric(phi)

    np.testing.assert_allclose(recovered, saturation, atol=5.0e-4, rtol=0.0)
