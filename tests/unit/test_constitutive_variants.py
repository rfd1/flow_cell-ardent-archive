"""Unit tests for constitutive model-search variants."""

from __future__ import annotations

import numpy as np
import pytest

from flowcell_1d.constitutive_variants import (
    capillary_shape_prime_numeric,
    capped_raw_vgm_certificate,
    capped_raw_vgm_endpoint_theory,
    capped_raw_vgm_gas_mobility_derivative_numeric,
    capped_raw_vgm_gas_mobility_numeric,
    finite_slope_diffusion_numeric,
    power_law_gas_mobility_numeric,
    power_law_liquid_mobility_numeric,
    power_law_vgm_diffusion_numeric,
    raw_vgm_endpoint_theory,
    raw_vgm_gas_mobility_numeric,
    vgm_m_endpoint_theory,
    vgm_m_gas_numeric,
)
from flowcell_1d.van_genuchten_m import lm_l_below_cut


def test_vgm_m_quarter_has_linear_gas_endpoint() -> None:
    q, coefficient = vgm_m_endpoint_theory(m_g=0.25)

    assert q == pytest.approx(1.0)
    assert coefficient == pytest.approx(2.0)

    theta = np.geomspace(1.0e-8, 1.0e-4, 12)
    values = vgm_m_gas_numeric(1.0 - theta, m_g=0.25)
    np.testing.assert_allclose(values / theta, coefficient, rtol=5.0e-4)


def test_vgm_m_numeric_accepts_scalar_endpoints() -> None:
    assert float(vgm_m_gas_numeric(0.0, m_g=0.25)) == pytest.approx(1.0)
    assert float(vgm_m_gas_numeric(1.0, m_g=0.25)) == pytest.approx(0.0)


def test_linear_endpoint_vgm_m_keeps_endpoint_exponent_one_for_all_mg() -> None:
    for m_g in (0.25, 0.40, 0.59):
        q, _coefficient = vgm_m_endpoint_theory(m_g=m_g, linear_endpoint=True)
        assert q == pytest.approx(1.0)


def test_raw_vgm_negative_b_has_linear_endpoint_but_overshoots_globally() -> None:
    q, coefficient = raw_vgm_endpoint_theory(b=-0.18, m=0.59)

    assert q == pytest.approx(1.0)
    assert coefficient == pytest.approx(0.59 ** (-2.0 * 0.59))

    theta = np.geomspace(1.0e-8, 1.0e-4, 12)
    endpoint_values = raw_vgm_gas_mobility_numeric(1.0 - theta, b=-0.18, m=0.59)
    np.testing.assert_allclose(endpoint_values / theta, coefficient, rtol=5.0e-4)

    low_s = np.geomspace(1.0e-8, 1.0e-3, 20)
    low_values = raw_vgm_gas_mobility_numeric(low_s, b=-0.18, m=0.59)
    assert float(np.max(low_values)) > 1.0


def test_capped_raw_vgm_negative_b_is_bounded_monotone_and_c2() -> None:
    q, coefficient = capped_raw_vgm_endpoint_theory(b=-0.18, m=0.59, s_c=0.15)
    certificate = capped_raw_vgm_certificate(b=-0.18, m=0.59, s_c=0.15)

    assert q == pytest.approx(1.0)
    assert coefficient == pytest.approx(0.59 ** (-2.0 * 0.59))
    assert certificate.certificate_pass
    assert certificate.q_min == pytest.approx(2.0384137318953472)
    assert abs(certificate.splice_value_residual) <= 1.0e-12
    assert abs(certificate.splice_first_residual) <= 1.0e-12
    assert abs(certificate.splice_second_residual) <= 1.0e-12

    saturation = np.unique(
        np.concatenate(
            (
                np.linspace(0.0, 1.0, 10001),
                np.asarray([certificate.s_c]),
                1.0 - np.geomspace(1.0e-8, 1.0e-4, 12),
            )
        )
    )
    values = capped_raw_vgm_gas_mobility_numeric(saturation, b=-0.18, m=0.59, s_c=0.15)

    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.0)
    assert float(np.min(values)) >= -1.0e-14
    assert float(np.max(values)) <= 1.0 + 1.0e-14
    assert np.all(np.diff(values) <= 1.0e-12)

    theta = np.geomspace(1.0e-8, 1.0e-4, 12)
    endpoint_values = capped_raw_vgm_gas_mobility_numeric(
        1.0 - theta,
        b=-0.18,
        m=0.59,
        s_c=0.15,
    )
    np.testing.assert_allclose(endpoint_values / theta, coefficient, rtol=5.0e-4)

    cap_derivative = capped_raw_vgm_gas_mobility_derivative_numeric(
        np.asarray([0.0, 0.15]),
        b=-0.18,
        m=0.59,
        s_c=0.15,
    )
    assert cap_derivative[0] == pytest.approx(0.0)
    assert cap_derivative[1] == pytest.approx(certificate.raw_prime_sc)


def test_power_law_mobilities_have_corey_endpoints_and_monotonicity() -> None:
    saturation = np.linspace(0.0, 1.0, 2001)
    liquid = power_law_liquid_mobility_numeric(saturation, power=2.0)
    gas = power_law_gas_mobility_numeric(saturation, power=2.0)

    assert liquid[0] == pytest.approx(0.0)
    assert liquid[-1] == pytest.approx(1.0)
    assert gas[0] == pytest.approx(1.0)
    assert gas[-1] == pytest.approx(0.0)
    assert np.all(np.diff(liquid) >= -1.0e-14)
    assert np.all(np.diff(gas) <= 1.0e-14)


def test_power_law_vgm_diffusion_continuation_is_positive_near_full_saturation() -> None:
    saturation = np.unique(
        np.concatenate(
            (
                np.linspace(1.0e-8, 0.995, 1000, endpoint=True),
                1.0 - np.geomspace(1.0e-12, 5.0e-3, 200),
                np.array([1.0]),
            )
        )
    )
    diffusion = power_law_vgm_diffusion_numeric(
        saturation,
        liquid_power=2.0,
        R=0.0089,
        m=0.59,
    )

    assert np.all(np.isfinite(diffusion))
    assert float(np.min(diffusion)) > 0.0


@pytest.mark.parametrize("model", ["leverett-j", "shifted-brooks-corey"])
def test_finite_slope_capillary_diffusion_is_positive(model: str) -> None:
    saturation = np.linspace(1.0e-8, 1.0, 1001)
    lambda_l = lm_l_below_cut(np.clip(saturation, 1.0e-12, 1.0), 0.5, 0.59)
    diffusion = finite_slope_diffusion_numeric(
        saturation,
        lambda_l,
        R=0.0089,
        capillary_model=model,
        beta=0.5,
    )

    assert np.all(np.isfinite(diffusion))
    assert float(np.min(diffusion)) > 0.0


def test_leverett_j_derivative_is_finite_and_positive_near_full_saturation() -> None:
    theta = np.geomspace(1.0e-12, 1.0e-2, 50)
    derivative = capillary_shape_prime_numeric(theta, capillary_model="leverett-j")

    assert np.all(np.isfinite(derivative))
    assert float(np.min(derivative)) > 0.0
    assert derivative[0] == pytest.approx(1.417)
