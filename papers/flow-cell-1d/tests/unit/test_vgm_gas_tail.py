"""Unit tests for endpoint-regularized VGM gas tails."""

from __future__ import annotations

import numpy as np
import pytest

from flowcell_1d.kirchhoff_transform import KirchhoffTransform
from flowcell_1d.van_genuchten_m import VGM_TAIL_Q, VGM_TAIL_SC_G, lm_g_vgm_tail
from flowcell_1d.vgm_gas_tail import (
    VGMGasTailSpec,
    certify_vgm_gas_tail_shape,
    raw_cut_data,
    tail_polynomial_coefficients,
    vgm_gas_tail_numeric,
    vgm_gas_tail_prime_numeric,
    vgm_gas_tail_second_numeric,
)


def _polyval(coeffs: np.ndarray, x: float) -> float:
    return float(np.polynomial.polynomial.polyval(x, coeffs))


def _polyder(coeffs: np.ndarray, order: int) -> np.ndarray:
    result = np.asarray(coeffs, dtype=float)
    for _ in range(order):
        result = np.polynomial.polynomial.polyder(result)
    return result


def test_one_piece_c2_quintic_satisfies_endpoint_constraints() -> None:
    spec = VGMGasTailSpec("one-piece-c2", s_c=0.97, g0=0.3)
    coeffs = tail_polynomial_coefficients(spec)
    dcoeffs = _polyder(coeffs, 1)
    ddcoeffs = _polyder(coeffs, 2)
    data = raw_cut_data(spec, b=0.5, m=0.59)

    assert _polyval(coeffs, 0.0) == pytest.approx(0.0)
    assert _polyval(dcoeffs, 0.0) == pytest.approx(spec.g0 * data["theta_c"])
    assert _polyval(ddcoeffs, 0.0) == pytest.approx(0.0)
    assert _polyval(coeffs, 1.0) == pytest.approx(data["L_c"])
    assert _polyval(dcoeffs, 1.0) == pytest.approx(data["D_c"] * data["theta_c"])
    assert _polyval(ddcoeffs, 1.0) == pytest.approx(
        data["H_c"] * data["theta_c"] * data["theta_c"]
    )


def test_linear_core_c2_quintic_satisfies_both_splice_constraints() -> None:
    spec = VGMGasTailSpec("linear-core-c2", s_c=0.97, eta=0.1, g0=0.3)
    coeffs = tail_polynomial_coefficients(spec)
    dcoeffs = _polyder(coeffs, 1)
    ddcoeffs = _polyder(coeffs, 2)
    data = raw_cut_data(spec, b=0.5, m=0.59)
    theta_l = spec.eta * data["theta_c"]
    delta = data["theta_c"] - theta_l

    assert _polyval(coeffs, 0.0) == pytest.approx(spec.g0 * theta_l)
    assert _polyval(dcoeffs, 0.0) == pytest.approx(spec.g0 * delta)
    assert _polyval(ddcoeffs, 0.0) == pytest.approx(0.0)
    assert _polyval(coeffs, 1.0) == pytest.approx(data["L_c"])
    assert _polyval(dcoeffs, 1.0) == pytest.approx(data["D_c"] * delta)
    assert _polyval(ddcoeffs, 1.0) == pytest.approx(data["H_c"] * delta * delta)


def test_quadratic_power_preserves_old_vgm_tail_diagnostic() -> None:
    spec = VGMGasTailSpec("quadratic-power", s_c=VGM_TAIL_SC_G, q=VGM_TAIL_Q)
    saturation = np.linspace(0.0, 1.0, 1001)

    np.testing.assert_allclose(
        vgm_gas_tail_numeric(saturation, spec),
        lm_g_vgm_tail(saturation, 0.5, 0.59, sc_g=VGM_TAIL_SC_G, q=VGM_TAIL_Q),
        rtol=0.0,
        atol=0.0,
    )


def test_candidate_labels_encode_tail_parameters() -> None:
    specs = [
        VGMGasTailSpec("linear-core-c2", s_c=0.995, eta=0.005, g0=0.1),
        VGMGasTailSpec("linear-core-c2", s_c=0.995, eta=0.01, g0=0.1),
        VGMGasTailSpec("linear-core-c2", s_c=0.995, eta=0.005, g0=0.2),
        VGMGasTailSpec("one-piece-c2", s_c=0.995, g0=0.1),
    ]

    labels = [spec.label for spec in specs]
    assert len(labels) == len(set(labels))


def test_shape_certificate_accepts_monotone_linear_core_candidate() -> None:
    spec = VGMGasTailSpec("linear-core-c2", s_c=0.97, eta=0.1, g0=0.3)
    certificate = certify_vgm_gas_tail_shape(spec)

    assert certificate.shape_pass
    assert certificate.min_lambda >= -1.0e-12
    assert certificate.min_minus_dlambda_ds >= -1.0e-12
    assert certificate.max_splice_value_error <= 1.0e-12
    assert certificate.max_splice_first_derivative_error <= 1.0e-10
    assert certificate.max_splice_second_derivative_error <= 1.0e-8


def test_shape_certificate_rejects_nonmonotone_endpoint_tail() -> None:
    spec = VGMGasTailSpec("one-piece-c2", s_c=0.995, g0=1.25)
    certificate = certify_vgm_gas_tail_shape(spec)

    assert not certificate.shape_pass
    assert "nonmonotone" in certificate.failure_reason


def test_tail_derivatives_match_finite_differences_in_transition() -> None:
    spec = VGMGasTailSpec("linear-core-c2", s_c=0.97, eta=0.1, g0=0.3)
    saturation = np.linspace(0.971, 0.995, 30)
    eps = 1.0e-6
    forward = vgm_gas_tail_numeric(saturation + eps, spec)
    backward = vgm_gas_tail_numeric(saturation - eps, spec)
    numerical_first = (forward - backward) / (2.0 * eps)
    numerical_second = (
        forward - 2.0 * vgm_gas_tail_numeric(saturation, spec) + backward
    ) / (eps * eps)

    np.testing.assert_allclose(
        vgm_gas_tail_prime_numeric(saturation, spec),
        numerical_first,
        atol=2.0e-8,
        rtol=2.0e-6,
    )
    np.testing.assert_allclose(
        vgm_gas_tail_second_numeric(saturation, spec),
        numerical_second,
        atol=4.0e-4,
        rtol=4.0e-4,
    )


def test_kirchhoff_numeric_gas_mobility_uses_same_tail_spec() -> None:
    spec = VGMGasTailSpec("linear-core-c2", s_c=0.97, eta=0.1, g0=0.3)
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        gas_mobility="vgm-endpoint-tail",
        gas_tail_spec=spec,
        table_size=513,
        ufl_knot_count=17,
    )
    saturation = np.linspace(0.0, 1.0, 101)

    np.testing.assert_allclose(
        transform.lambda_g_numeric(saturation),
        vgm_gas_tail_numeric(saturation, spec),
        rtol=0.0,
        atol=0.0,
    )
