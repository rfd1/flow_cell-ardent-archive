"""Regression coverage for the exposed VGM regularization curvatures M1/M2."""

from __future__ import annotations

import numpy as np
import pytest

from flowcell_1d.kirchhoff_transform import KirchhoffTransform
from flowcell_1d.van_genuchten_m import VGM_Expressions


# First coefficients (ascending order) of the frozen manuscript
# continuations at the historical defaults sc=0.995, M1=5000, M2=10000.
# A silent change to any default fails these literal checks loudly.
FROZEN_PS_LEADING = [-3.0445852290422186e+07, 1.2196805249183589e+08]
FROZEN_QS_LEADING = [-199629.61640469835, 603796.0366693923]
FROZEN_RS_LEADING = [0.8730150138971141, 0.7980393941022763]


def _second_derivative_at_one(coeffs_ascending: np.ndarray) -> float:
    return float(np.polyval(np.polyder(coeffs_ascending[::-1], m=2), 1.0))


def test_no_arg_construction_reproduces_frozen_coefficients() -> None:
    reference = VGM_Expressions(M1=5000.0, M2=10000.0)
    default = VGM_Expressions()

    for name in (
        "ps_coeffs_ascending",
        "qs_coeffs_ascending",
        "rs_coeffs_ascending",
    ):
        assert np.array_equal(getattr(default, name), getattr(reference, name))
    assert default.M1 == pytest.approx(5000.0)
    assert default.M2 == pytest.approx(10000.0)

    assert default.ps_coeffs_ascending[:2] == pytest.approx(
        FROZEN_PS_LEADING, rel=1.0e-9
    )
    assert default.qs_coeffs_ascending[:2] == pytest.approx(
        FROZEN_QS_LEADING, rel=1.0e-9
    )
    assert default.rs_coeffs_ascending[:2] == pytest.approx(
        FROZEN_RS_LEADING, rel=1.0e-9
    )


def test_m1_m2_overrides_change_coefficients_and_preserve_constraints() -> None:
    default = VGM_Expressions()
    override = VGM_Expressions(M1=7000.0, M2=12000.0)

    assert not np.allclose(override.get_coeffs_lml(), default.get_coeffs_lml())
    assert not np.allclose(
        override.get_coeffs_negativelmlpcp(),
        default.get_coeffs_negativelmlpcp(),
    )

    cases = ((default, 5000.0, 10000.0), (override, 7000.0, 12000.0))
    for vgm, m1, m2 in cases:
        # lambda_L(1) = 1 (up to the conditioning of the quartic solve).
        assert np.polyval(vgm.ps_coeffs_ascending[::-1], 1.0) == pytest.approx(
            1.0, abs=1.0e-6
        )
        # Imposed endpoint curvatures: lambda_L''(1) = M1, D''(1) = M2.
        assert _second_derivative_at_one(
            vgm.ps_coeffs_ascending
        ) == pytest.approx(m1, rel=1.0e-8)
        assert _second_derivative_at_one(
            vgm.qs_coeffs_ascending
        ) == pytest.approx(m2, rel=1.0e-8)


def test_junction_curvatures_at_defaults() -> None:
    vgm = VGM_Expressions()
    lml_curvature, diffusion_curvature = vgm.junction_curvatures()

    assert lml_curvature == pytest.approx(1204.075, rel=1.0e-6)
    assert diffusion_curvature == pytest.approx(3862.507, rel=1.0e-6)


def test_kirchhoff_transform_threads_vgm_regularization_parameters() -> None:
    transform = KirchhoffTransform(
        a=0.5,
        b=0.5,
        m=0.59,
        R=0.0089,
        p_gw=0.0033,
        nu=1.0,
        saturation_floor=1.0e-8,
        vgm_sc=0.995,
        vgm_m1=6000.0,
        vgm_m2=11000.0,
    )

    assert transform.vgm.sc == pytest.approx(0.995)
    assert transform.vgm.M1 == pytest.approx(6000.0)
    assert transform.vgm.M2 == pytest.approx(11000.0)
