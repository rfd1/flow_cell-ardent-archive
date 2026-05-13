"""Unit tests for the manuscript Kirchhoff inverse surrogate."""

from __future__ import annotations

import numpy as np
import pytest
import ufl

from flowcell_1d.kirchhoff_transform import (
    C2_SPLINE_INVERSE_SURROGATE,
    DEFAULT_DENSE_TABLE_SIZE,
    DENSE_TABLE_TANGENT_INVERSE_SURROGATE,
    MANUSCRIPT_GAS_MOBILITY,
    MANUSCRIPT_INVERSE_SURROGATE,
    MANUSCRIPT_RAW_VGM_B,
    MANUSCRIPT_RAW_VGM_CAP_S_C,
    KirchhoffTransform,
    _cumulative_trapezoid,
)
from flowcell_1d.vgm_gas_tail import VGMGasTailSpec


def _transform(**kwargs) -> KirchhoffTransform:
    params = dict(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
    )
    params.update(kwargs)
    return KirchhoffTransform(
        **params,
    )


def test_defaults_are_the_manuscript_branch() -> None:
    transform = _transform()

    assert transform.gas_mobility == MANUSCRIPT_GAS_MOBILITY
    assert transform.inverse_surrogate == MANUSCRIPT_INVERSE_SURROGATE
    assert transform.inverse_surrogate == DENSE_TABLE_TANGENT_INVERSE_SURROGATE
    assert transform.table_size == DEFAULT_DENSE_TABLE_SIZE
    assert transform.cgw_gradient_model == "full"
    assert transform.raw_vgm_b == pytest.approx(MANUSCRIPT_RAW_VGM_B)
    assert transform.raw_vgm_cap_s_c == pytest.approx(MANUSCRIPT_RAW_VGM_CAP_S_C)
    assert transform._uses_log_coordinate()


def test_full_gradient_endpoint_certificate_is_finite() -> None:
    transform = _transform()
    certificate = transform.endpoint_certificate

    assert not transform.require_finite_endpoint
    assert not certificate.finite_endpoint_required
    assert certificate.finite_endpoint
    assert not certificate.compact_surrogate_only
    assert certificate.low_saturation_exponent > -1.0
    assert certificate.gas_mobility_at_zero == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"inverse_surrogate": "legacy-linear"}, "inverse_surrogate"),
        ({"cgw_gradient_model": "neglected"}, "cgw_gradient_model"),
        ({"gas_mobility": "rational"}, "gas_mobility"),
        ({"gas_mobility": "vgm-tail"}, "gas_mobility"),
        ({"liquid_mobility": "power-law"}, "liquid_mobility"),
        ({"capillary_model": "leverett-j"}, "capillary_model"),
        ({"gas_tail_spec": VGMGasTailSpec(family="quadratic-power")}, "gas_tail_spec"),
    ],
)
def test_non_manuscript_options_are_rejected(
    kwargs: dict[str, object],
    message: str,
) -> None:
    params = dict(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
    )
    params.update(kwargs)

    with pytest.raises(ValueError, match=message):
        KirchhoffTransform(**params)


def test_positive_parameter_checks_are_eager() -> None:
    with pytest.raises(ValueError, match="P_gw"):
        KirchhoffTransform(
            a=0.5,
            b=0.5,
            m=0.59,
            R=0.0089,
            p_gw=0.0,
            nu=1.0,
            saturation_floor=1.0e-8,
        )


def test_phi_table_is_strictly_increasing_after_duplicate_removal() -> None:
    transform = _transform()
    phi = transform.table.phi_grid

    assert np.all(np.isfinite(phi))
    assert np.all(np.diff(phi) > 0.0)
    assert phi[0] < 0.0
    assert phi[-1] == 0.0


def test_duplicate_phi_values_are_removed_from_dense_table() -> None:
    transform = _transform()
    saturation_grid = transform._dense_saturation_grid()
    phi_prime = transform.phi_derivative_numeric(saturation_grid)
    raw_phi = _cumulative_trapezoid(phi_prime, saturation_grid)
    raw_phi -= raw_phi[-1]

    assert len(np.unique(raw_phi)) < len(raw_phi)
    assert len(transform.table.phi_grid) == len(np.unique(raw_phi))
    assert len(transform.table.saturation_grid) == len(transform.table.phi_grid)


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

    np.testing.assert_allclose(recovered, saturation, atol=3.0e-6, rtol=0.0)


def test_psi_inverts_phi_to_high_saturation_table_accuracy() -> None:
    transform = _transform()
    saturation = np.geomspace(1.0e-4, 1.0, 4000)
    phi = transform.phi_numeric(saturation)
    recovered = transform.psi_numeric(phi)

    np.testing.assert_allclose(recovered, saturation, atol=2.0e-9, rtol=0.0)


def test_c2_spline_inverse_remains_available_for_comparisons() -> None:
    transform = _transform(inverse_surrogate=C2_SPLINE_INVERSE_SURROGATE)
    saturation = np.geomspace(transform.saturation_floor, 1.0, 4000)
    phi = transform.phi_numeric(saturation)
    recovered = transform.psi_numeric(phi)

    assert transform.inverse_surrogate == C2_SPLINE_INVERSE_SURROGATE
    np.testing.assert_allclose(recovered, saturation, atol=8.0e-4, rtol=0.0)


def test_psi_spline_certificate_is_checked_at_construction() -> None:
    transform = _transform(inverse_surrogate=C2_SPLINE_INVERSE_SURROGATE)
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
    transform = _transform(inverse_surrogate=C2_SPLINE_INVERSE_SURROGATE)
    saturation = np.linspace(0.1, 0.95, 200)
    z = transform.phi_numeric(saturation)
    eps = 1.0e-5
    forward = transform.psi_numeric(z + eps)
    backward = transform.psi_numeric(z - eps)
    numerical = (forward - backward) / (2.0 * eps)
    analytic = transform.psi_prime_numeric(z)

    np.testing.assert_allclose(analytic, numerical, atol=1.0e-2, rtol=5.0e-2)


def test_dense_psi_prime_uses_inverse_function_identity() -> None:
    transform = _transform()
    saturation = np.geomspace(1.0e-4, 1.0, 500)
    z = transform.phi_numeric(saturation)
    recovered = transform.psi_numeric(z)
    identity = transform.psi_prime_numeric(z) * transform.phi_derivative_numeric(recovered)

    np.testing.assert_allclose(identity, 1.0, atol=1.0e-12, rtol=1.0e-12)


def test_psi_second_is_finite_on_interior_interval() -> None:
    transform = _transform(inverse_surrogate=C2_SPLINE_INVERSE_SURROGATE)
    saturation = np.linspace(0.1, 0.95, 200)
    z = transform.phi_numeric(saturation)

    assert np.all(np.isfinite(transform.psi_second_numeric(z)))


def test_psi_spline_is_c2_at_knots() -> None:
    transform = _transform(inverse_surrogate=C2_SPLINE_INVERSE_SURROGATE)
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


def test_psi_ufl_expression_uses_stored_spline_data() -> None:
    transform = _transform(inverse_surrogate=C2_SPLINE_INVERSE_SURROGATE)
    z = ufl.variable(ufl.as_ufl(0.5 * (transform.phi_floor + transform.phi_top)))
    expr = transform.psi_ufl(z)

    assert expr is not None
    assert transform.table.ufl_spline_coefficients.shape[0] == 4
    assert transform.table.ufl_spline_coefficients.shape[1] == (
        len(transform.table.ufl_coordinate_knots) - 1
    )


def test_capped_raw_vgm_gas_mobility_is_monotone_and_endpoint_correct() -> None:
    transform = _transform()
    saturation = np.linspace(0.0, 1.0, 5001)
    mobility = transform.lambda_g_numeric(saturation)

    assert np.min(mobility) >= -1.0e-14
    assert np.max(mobility) <= 1.0 + 1.0e-14
    assert mobility[0] == pytest.approx(1.0)
    assert mobility[-1] == pytest.approx(0.0)
    assert np.all(np.diff(mobility) <= 1.0e-12)


def test_manuscript_liquid_mobility_and_diffusion_are_positive() -> None:
    transform = _transform()
    saturation = np.linspace(0.05, 0.99, 50)

    assert float(np.min(transform.lambda_l_numeric(saturation))) > 0.0
    assert float(np.min(transform.diffusion_numeric(saturation))) > 0.0
