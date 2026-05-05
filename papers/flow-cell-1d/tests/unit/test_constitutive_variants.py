"""Unit tests for constitutive model-search variants."""

from __future__ import annotations

import numpy as np
import pytest

from flowcell_1d.constitutive_variants import (
    capillary_shape_prime_numeric,
    finite_slope_diffusion_numeric,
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
