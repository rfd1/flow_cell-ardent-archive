"""Constitutive-law variants for flow-cell model selection studies."""

from __future__ import annotations

import numpy as np
import ufl


DEFAULT_GAS_M = 0.59
DEFAULT_CAPILLARY_BC_BETA = 0.0

CAPILLARY_MODELS = (
    "vgm",
    "leverett-j",
    "shifted-brooks-corey",
)

FINITE_SLOPE_CAPILLARY_MODELS = frozenset(
    {
        "leverett-j",
        "shifted-brooks-corey",
    }
)


def normalize_capillary_model(capillary_model: str) -> str:
    token = str(capillary_model).strip().lower().replace("_", "-")
    aliases = {
        "leverett": "leverett-j",
        "leverett-udell": "leverett-j",
        "j": "leverett-j",
        "j-function": "leverett-j",
        "brooks-corey": "shifted-brooks-corey",
        "shifted-bc": "shifted-brooks-corey",
    }
    return aliases.get(token, token)


def validate_capillary_model(capillary_model: str) -> str:
    model = normalize_capillary_model(capillary_model)
    if model not in CAPILLARY_MODELS:
        raise ValueError(
            f"capillary_model must be one of {CAPILLARY_MODELS}, got {capillary_model!r}"
        )
    return model


def _as_array(values: np.ndarray | float) -> np.ndarray:
    return np.asarray(values, dtype=float)


def stable_vgm_C_numeric(
    saturation: np.ndarray | float,
    *,
    m: float,
) -> np.ndarray:
    """Return ``(1 - s^(1/m))/(1 - s)`` continued at ``s=1``."""
    values = _as_array(saturation)
    theta = 1.0 - values
    r = 1.0 / float(m)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        A = -np.expm1(r * np.log1p(-theta))
        C = A / theta
    small = np.abs(theta) <= 1.0e-8
    if np.any(small):
        series = (
            r
            - 0.5 * r * (r - 1.0) * theta
            + r * (r - 1.0) * (r - 2.0) * theta * theta / 6.0
        )
        C = np.where(small, series, C)
    return C


def _vgm_C_ufl(saturation, *, m: float):
    theta = 1.0 - saturation
    r = 1.0 / float(m)
    exact = (1.0 - saturation**r) / theta
    series = r - 0.5 * r * (r - 1.0) * theta + r * (r - 1.0) * (r - 2.0) * theta * theta / 6.0
    return ufl.conditional(ufl.le(theta, 1.0e-6), series, exact)


def vgm_m_gas_numeric(
    saturation: np.ndarray | float,
    *,
    m_g: float,
    b: float = 0.5,
    linear_endpoint: bool = False,
) -> np.ndarray:
    """VGM-derived gas mobility with a separate gas-shape exponent."""
    values = _as_array(saturation)
    theta = np.maximum(1.0 - values, 0.0)
    C = stable_vgm_C_numeric(values, m=m_g)
    endpoint_power = 1.0 if linear_endpoint else float(b) + 2.0 * float(m_g)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return theta**endpoint_power * C ** (2.0 * float(m_g))


def vgm_m_gas_ufl(
    saturation,
    *,
    m_g: float,
    b: float = 0.5,
    linear_endpoint: bool = False,
):
    theta = 1.0 - saturation
    C = _vgm_C_ufl(saturation, m=m_g)
    endpoint_power = 1.0 if linear_endpoint else float(b) + 2.0 * float(m_g)
    return theta**endpoint_power * C ** (2.0 * float(m_g))


def vgm_m_endpoint_theory(
    *,
    m_g: float,
    b: float = 0.5,
    linear_endpoint: bool = False,
) -> tuple[float, float]:
    exponent = 1.0 if linear_endpoint else float(b) + 2.0 * float(m_g)
    coefficient = float(m_g) ** (-2.0 * float(m_g))
    return float(exponent), float(coefficient)


def capillary_shape_numeric(
    theta: np.ndarray | float,
    *,
    capillary_model: str,
    beta: float = DEFAULT_CAPILLARY_BC_BETA,
) -> np.ndarray:
    model = validate_capillary_model(capillary_model)
    values = _as_array(theta)
    if model == "leverett-j":
        return 1.417 * values - 2.120 * values * values + 1.263 * values * values * values
    if model == "shifted-brooks-corey":
        beta_value = float(beta)
        return values * (1.0 + beta_value * values) / (1.0 + beta_value)
    raise ValueError("VGM capillary shape is handled by van_genuchten_m")


def capillary_shape_prime_numeric(
    theta: np.ndarray | float,
    *,
    capillary_model: str,
    beta: float = DEFAULT_CAPILLARY_BC_BETA,
) -> np.ndarray:
    model = validate_capillary_model(capillary_model)
    values = _as_array(theta)
    if model == "leverett-j":
        return 1.417 - 4.240 * values + 3.789 * values * values
    if model == "shifted-brooks-corey":
        beta_value = float(beta)
        return (1.0 + 2.0 * beta_value * values) / (1.0 + beta_value)
    raise ValueError("VGM capillary derivative is handled by van_genuchten_m")


def capillary_shape_second_numeric(
    theta: np.ndarray | float,
    *,
    capillary_model: str,
    beta: float = DEFAULT_CAPILLARY_BC_BETA,
) -> np.ndarray:
    model = validate_capillary_model(capillary_model)
    values = _as_array(theta)
    if model == "leverett-j":
        return -4.240 + 7.578 * values
    if model == "shifted-brooks-corey":
        return np.full_like(values, 2.0 * float(beta) / (1.0 + float(beta)), dtype=float)
    raise ValueError("VGM capillary derivative is handled by van_genuchten_m")


def capillary_shape_prime_ufl(
    theta,
    *,
    capillary_model: str,
    beta: float = DEFAULT_CAPILLARY_BC_BETA,
):
    model = validate_capillary_model(capillary_model)
    if model == "leverett-j":
        return 1.417 - 4.240 * theta + 3.789 * theta * theta
    if model == "shifted-brooks-corey":
        beta_value = float(beta)
        return (1.0 + 2.0 * beta_value * theta) / (1.0 + beta_value)
    raise ValueError("VGM capillary derivative is handled by van_genuchten_m")


def capillary_shape_second_ufl(
    theta,
    *,
    capillary_model: str,
    beta: float = DEFAULT_CAPILLARY_BC_BETA,
):
    model = validate_capillary_model(capillary_model)
    if model == "leverett-j":
        return -4.240 + 7.578 * theta
    if model == "shifted-brooks-corey":
        return 2.0 * float(beta) / (1.0 + float(beta))
    raise ValueError("VGM capillary derivative is handled by van_genuchten_m")


def finite_slope_diffusion_numeric(
    saturation: np.ndarray | float,
    lambda_l: np.ndarray,
    *,
    R: float,
    capillary_model: str,
    beta: float = DEFAULT_CAPILLARY_BC_BETA,
) -> np.ndarray:
    theta = 1.0 - _as_array(saturation)
    return np.asarray(lambda_l, dtype=float) * float(R) * capillary_shape_prime_numeric(
        theta,
        capillary_model=capillary_model,
        beta=beta,
    )


def finite_slope_diffusion_ufl(
    saturation,
    lambda_l,
    *,
    R,
    capillary_model: str,
    beta: float = DEFAULT_CAPILLARY_BC_BETA,
):
    theta = 1.0 - saturation
    return lambda_l * R * capillary_shape_prime_ufl(
        theta,
        capillary_model=capillary_model,
        beta=beta,
    )
