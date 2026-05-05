"""Smooth VGM-derived gas-mobility regularizations."""

from __future__ import annotations

import numpy as np
import ufl


DEFAULT_VGM_M = 0.59
DEFAULT_ALPHA = 0.5
DEFAULT_CHI = 0.0


def _as_array(saturation: np.ndarray | float) -> np.ndarray:
    return np.asarray(saturation, dtype=float)


def stable_vgm_A_numeric(
    saturation: np.ndarray | float,
    *,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    """Return ``A(s)=1-s^(1/m)`` with stable high-saturation cancellation."""
    values = _as_array(saturation)
    theta = 1.0 - values
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return -np.expm1((1.0 / float(m)) * np.log1p(-theta))


def stable_vgm_C_numeric(
    saturation: np.ndarray | float,
    *,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    """Return ``C(s)=A(s)/(1-s)``, continued by ``1/m`` at ``s=1``."""
    values = _as_array(saturation)
    theta = 1.0 - values
    A = stable_vgm_A_numeric(values, m=m)
    r = 1.0 / float(m)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = A / theta
    small = np.abs(theta) <= 1.0e-8
    if np.any(small):
        t = theta[small]
        C[small] = (
            r
            - 0.5 * r * (r - 1.0) * t
            + r * (r - 1.0) * (r - 2.0) * t * t / 6.0
        )
    return C


def _endpoint_power_value(theta: np.ndarray, exponent: float) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return theta ** float(exponent)


def vgm_alpha_numeric(
    saturation: np.ndarray | float,
    *,
    alpha: float = DEFAULT_ALPHA,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = _as_array(saturation)
    theta = 1.0 - values
    exponent = 2.0 * float(m) + float(alpha)
    C = stable_vgm_C_numeric(values, m=m)
    return _endpoint_power_value(theta, exponent) * C ** (2.0 * float(m))


def vgm_chi_numeric(
    saturation: np.ndarray | float,
    *,
    chi: float = DEFAULT_CHI,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = _as_array(saturation)
    theta = 1.0 - values
    C = stable_vgm_C_numeric(values, m=m)
    A = theta * C
    power = 2.0 * float(m) - 0.5
    B = float(chi) + (1.0 - float(chi)) * A
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return theta * np.sqrt(C) * B ** power


def rational_gas_mobility_numeric(saturation: np.ndarray | float, b: float) -> np.ndarray:
    values = _as_array(saturation)
    one_minus_s = 1.0 - values
    return (1.0 + float(b)) * one_minus_s / (1.0 + float(b) * one_minus_s)


def _A_derivatives(
    saturation: np.ndarray | float,
    *,
    m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = _as_array(saturation)
    r = 1.0 / float(m)
    A = stable_vgm_A_numeric(values, m=m)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        A1 = -r * values ** (r - 1.0)
        A2 = -r * (r - 1.0) * values ** (r - 2.0)
    return A, A1, A2


def vgm_alpha_prime_numeric(
    saturation: np.ndarray | float,
    *,
    alpha: float = DEFAULT_ALPHA,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = _as_array(saturation)
    theta = 1.0 - values
    A, A1, _A2 = _A_derivatives(values, m=m)
    mobility = vgm_alpha_numeric(values, alpha=alpha, m=m)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_derivative = -float(alpha) / theta + 2.0 * float(m) * A1 / A
        return mobility * log_derivative


def vgm_alpha_second_numeric(
    saturation: np.ndarray | float,
    *,
    alpha: float = DEFAULT_ALPHA,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = _as_array(saturation)
    theta = 1.0 - values
    A, A1, A2 = _A_derivatives(values, m=m)
    mobility = vgm_alpha_numeric(values, alpha=alpha, m=m)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_derivative = -float(alpha) / theta + 2.0 * float(m) * A1 / A
        log_second = (
            -float(alpha) / (theta * theta)
            + 2.0 * float(m) * (A2 / A - (A1 / A) ** 2)
        )
        return mobility * (log_derivative * log_derivative + log_second)


def vgm_chi_prime_numeric(
    saturation: np.ndarray | float,
    *,
    chi: float = DEFAULT_CHI,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = _as_array(saturation)
    theta = 1.0 - values
    A, A1, _A2 = _A_derivatives(values, m=m)
    mobility = vgm_chi_numeric(values, chi=chi, m=m)
    power = 2.0 * float(m) - 0.5
    B = float(chi) + (1.0 - float(chi)) * A
    B1 = (1.0 - float(chi)) * A1
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_derivative = -0.5 / theta + 0.5 * A1 / A + power * B1 / B
        return mobility * log_derivative


def vgm_chi_second_numeric(
    saturation: np.ndarray | float,
    *,
    chi: float = DEFAULT_CHI,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = _as_array(saturation)
    theta = 1.0 - values
    A, A1, A2 = _A_derivatives(values, m=m)
    mobility = vgm_chi_numeric(values, chi=chi, m=m)
    power = 2.0 * float(m) - 0.5
    B = float(chi) + (1.0 - float(chi)) * A
    B1 = (1.0 - float(chi)) * A1
    B2 = (1.0 - float(chi)) * A2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_derivative = -0.5 / theta + 0.5 * A1 / A + power * B1 / B
        log_second = (
            -0.5 / (theta * theta)
            + 0.5 * (A2 / A - (A1 / A) ** 2)
            + power * (B2 / B - (B1 / B) ** 2)
        )
        return mobility * (log_derivative * log_derivative + log_second)


def _vgm_C_ufl(s, *, m: float):
    theta = 1.0 - s
    r = 1.0 / float(m)
    A_exact = 1.0 - s ** r
    C_exact = A_exact / theta
    C_series = r - 0.5 * r * (r - 1.0) * theta + r * (r - 1.0) * (r - 2.0) * theta * theta / 6.0
    return ufl.conditional(ufl.le(theta, 1.0e-6), C_series, C_exact)


def vgm_alpha_ufl(s, *, alpha: float = DEFAULT_ALPHA, m: float = DEFAULT_VGM_M):
    theta = 1.0 - s
    C = _vgm_C_ufl(s, m=m)
    endpoint_exponent = 2.0 * float(m) + float(alpha)
    return theta ** endpoint_exponent * C ** (2.0 * float(m))


def vgm_chi_ufl(s, *, chi: float = DEFAULT_CHI, m: float = DEFAULT_VGM_M):
    theta = 1.0 - s
    C = _vgm_C_ufl(s, m=m)
    A = theta * C
    power = 2.0 * float(m) - 0.5
    B = float(chi) + (1.0 - float(chi)) * A
    return theta * C ** 0.5 * B ** power


def endpoint_theory_alpha(*, alpha: float, m: float = DEFAULT_VGM_M) -> tuple[float, float]:
    return 2.0 * float(m) + float(alpha), float(m) ** (-2.0 * float(m))


def endpoint_theory_chi(*, chi: float, m: float = DEFAULT_VGM_M) -> tuple[float, float]:
    if float(chi) <= 0.0:
        return 2.0 * float(m) + 0.5, float(m) ** (-2.0 * float(m))
    return 1.0, float(chi) ** (2.0 * float(m) - 0.5) / np.sqrt(float(m))
