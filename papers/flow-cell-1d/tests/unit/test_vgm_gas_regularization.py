"""Unit tests for smooth VGM-derived gas mobility regularizations."""

from __future__ import annotations

import numpy as np
import pytest

from flowcell_1d.kirchhoff_transform import KirchhoffTransform
from flowcell_1d.vgm_gas_regularization import (
    endpoint_theory_alpha,
    endpoint_theory_chi,
    rational_gas_mobility_numeric,
    vgm_alpha_numeric,
    vgm_alpha_prime_numeric,
    vgm_alpha_second_numeric,
    vgm_chi_numeric,
    vgm_chi_prime_numeric,
    vgm_chi_second_numeric,
)


def _dense_grid() -> np.ndarray:
    return np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.99, 5000, endpoint=False),
                1.0 - np.geomspace(1.0e-12, 1.0e-2, 5000),
                np.asarray([1.0]),
            ]
        )
    )


@pytest.mark.parametrize("alpha", [0.5, 0.15, 0.0])
def test_alpha_regularization_shape_and_endpoint_values(alpha: float) -> None:
    grid = _dense_grid()
    values = vgm_alpha_numeric(grid, alpha=alpha, m=0.59)

    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.0)
    assert np.all(np.isfinite(values))
    assert float(np.min(values)) >= -1.0e-12
    assert float(np.max(values)) <= 1.0 + 1.0e-12
    assert float(np.max(np.diff(values))) <= 1.0e-10


@pytest.mark.parametrize("alpha", [-0.05, 1.0 - 2.0 * 0.59])
def test_negative_alpha_diagnostics_remain_finite_but_need_shape_screening(alpha: float) -> None:
    grid = _dense_grid()
    values = vgm_alpha_numeric(grid, alpha=alpha, m=0.59)

    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.0)
    assert np.all(np.isfinite(values))
    assert float(np.min(values)) >= -1.0e-12
    assert float(np.max(values)) > 1.0


@pytest.mark.parametrize("chi", [0.0, 0.025, 0.5, 0.95, 1.0])
def test_chi_regularization_shape_and_endpoint_values(chi: float) -> None:
    grid = _dense_grid()
    values = vgm_chi_numeric(grid, chi=chi, m=0.59)

    assert values[0] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.0)
    assert np.all(np.isfinite(values))
    assert float(np.min(values)) >= -1.0e-12
    assert float(np.max(values)) <= 1.0 + 1.0e-12
    assert float(np.max(np.diff(values))) <= 1.0e-10


@pytest.mark.parametrize(
    ("values", "first", "second", "kwargs"),
    [
        (vgm_alpha_numeric, vgm_alpha_prime_numeric, vgm_alpha_second_numeric, {"alpha": 0.15}),
        (vgm_chi_numeric, vgm_chi_prime_numeric, vgm_chi_second_numeric, {"chi": 0.5}),
    ],
)
def test_regularization_derivatives_match_finite_differences(
    values,
    first,
    second,
    kwargs: dict[str, float],
) -> None:
    saturation = np.linspace(0.05, 0.95, 25)
    eps = 1.0e-6
    forward = values(saturation + eps, m=0.59, **kwargs)
    center = values(saturation, m=0.59, **kwargs)
    backward = values(saturation - eps, m=0.59, **kwargs)
    numerical_first = (forward - backward) / (2.0 * eps)
    numerical_second = (forward - 2.0 * center + backward) / (eps * eps)

    np.testing.assert_allclose(first(saturation, m=0.59, **kwargs), numerical_first, rtol=2.0e-5, atol=2.0e-7)
    np.testing.assert_allclose(second(saturation, m=0.59, **kwargs), numerical_second, rtol=2.0e-3, atol=2.0e-4)


def test_chi_values_match_rational_endpoint_slopes() -> None:
    m = 0.59
    power = 2.0 * m - 0.5
    for b in (-0.1509125790, 0.25):
        chi = ((1.0 + b) * np.sqrt(m)) ** (1.0 / power)
        _q, coefficient = endpoint_theory_chi(chi=chi, m=m)
        assert coefficient == pytest.approx(1.0 + b)


@pytest.mark.parametrize(
    ("gas_mobility", "kwargs", "expected"),
    [
        ("vgm-alpha", {"gas_alpha": 0.0}, lambda s: vgm_alpha_numeric(s, alpha=0.0, m=0.59)),
        ("vgm-chi", {"gas_chi": 0.5}, lambda s: vgm_chi_numeric(s, chi=0.5, m=0.59)),
    ],
)
def test_kirchhoff_numeric_mobility_uses_regularized_models(
    gas_mobility: str,
    kwargs: dict[str, float],
    expected,
) -> None:
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility=gas_mobility,
        **kwargs,
    )
    saturation = np.linspace(0.0, 1.0, 31)
    np.testing.assert_allclose(transform.lambda_g_numeric(saturation), expected(saturation))


def test_alpha_endpoint_theory_matches_raw_special_case() -> None:
    q, coefficient = endpoint_theory_alpha(alpha=0.5, m=0.59)
    assert q == pytest.approx(1.68)
    assert coefficient == pytest.approx(0.59 ** (-1.18))
    assert rational_gas_mobility_numeric([0.0, 1.0], 0.25).tolist() == pytest.approx([1.0, 0.0])
