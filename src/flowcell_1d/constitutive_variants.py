"""Constitutive-law variants for flow-cell model selection studies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import ufl

from flowcell_1d.van_genuchten_m import (
    p_c_prime_below_cut,
    p_c_primeprime_below_cut,
    p_c_prime3_below_cut,
)


DEFAULT_GAS_M = 0.59
DEFAULT_RAW_VGM_B = 0.5
DEFAULT_RAW_VGM_CAP_S_C = 0.15
DEFAULT_GAS_POWER = 2.0
DEFAULT_LIQUID_MOBILITY = "vgm"
DEFAULT_LIQUID_POWER = 2.0
DEFAULT_CAPILLARY_BC_BETA = 0.0
DEFAULT_POWER_LAW_VGM_DIFFUSION_ENDPOINT_SECOND_DERIVATIVE = 10000.0

LIQUID_MOBILITY_MODELS = (
    "vgm",
    "power-law",
)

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


@dataclass(frozen=True)
class CappedRawVGMCertificate:
    raw_vgm_b: float
    m: float
    s_c: float
    lambda_sc: float
    A: float
    raw_prime_sc: float
    raw_second_sc: float
    alpha: float
    beta: float
    cap_a: float
    cap_b: float
    cap_c: float
    q_min: float
    q_argmin: float
    certificate_pass: bool
    splice_value_residual: float
    splice_first_residual: float
    splice_second_residual: float


def normalize_liquid_mobility(liquid_mobility: str) -> str:
    token = str(liquid_mobility).strip().lower().replace("_", "-")
    aliases = {
        "power": "power-law",
        "powerlaw": "power-law",
        "corey": "power-law",
        "mualem-vgm": "vgm",
        "van-genuchten": "vgm",
        "van-genuchten-mualem": "vgm",
    }
    return aliases.get(token, token)


def validate_liquid_mobility(liquid_mobility: str) -> str:
    model = normalize_liquid_mobility(liquid_mobility)
    if model not in LIQUID_MOBILITY_MODELS:
        raise ValueError(
            f"liquid_mobility must be one of {LIQUID_MOBILITY_MODELS}, got {liquid_mobility!r}"
        )
    return model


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


def raw_vgm_gas_mobility_numeric(
    saturation: np.ndarray | float,
    *,
    b: float = DEFAULT_RAW_VGM_B,
    m: float = DEFAULT_GAS_M,
) -> np.ndarray:
    """Raw nonwetting VGM mobility without endpoint cutoff or continuation."""
    return vgm_m_gas_numeric(saturation, m_g=float(m), b=float(b), linear_endpoint=False)


def raw_vgm_gas_mobility_ufl(
    saturation,
    *,
    b: float = DEFAULT_RAW_VGM_B,
    m: float = DEFAULT_GAS_M,
):
    return vgm_m_gas_ufl(saturation, m_g=float(m), b=float(b), linear_endpoint=False)


def _validate_raw_vgm_parameters(*, b: float, m: float) -> tuple[float, float]:
    b_value = float(b)
    m_value = float(m)
    if not np.isfinite(b_value):
        raise ValueError(f"raw VGM b must be finite, got {b!r}")
    if not np.isfinite(m_value) or not 0.0 < m_value < 1.0:
        raise ValueError(f"raw VGM m must lie in (0, 1), got {m!r}")
    return b_value, m_value


def _validate_raw_vgm_cap_parameters(
    *,
    b: float,
    m: float,
    s_c: float,
) -> tuple[float, float, float]:
    b_value, m_value = _validate_raw_vgm_parameters(b=b, m=m)
    s_c_value = float(s_c)
    if not np.isfinite(s_c_value) or not 0.0 < s_c_value < 1.0:
        raise ValueError(f"raw VGM cap s_c must lie in (0, 1), got {s_c!r}")
    return b_value, m_value, s_c_value


def raw_vgm_gas_mobility_derivatives_numeric(
    saturation: np.ndarray | float,
    *,
    b: float = DEFAULT_RAW_VGM_B,
    m: float = DEFAULT_GAS_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Return first and second derivatives of raw VGM gas mobility."""
    b_value, m_value = _validate_raw_vgm_parameters(b=b, m=m)
    values = _as_array(saturation)
    r = 1.0 / m_value
    theta = 1.0 - values
    raw = raw_vgm_gas_mobility_numeric(values, b=b_value, m=m_value)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        W = 1.0 - values**r
        L1 = -b_value / theta - 2.0 * m_value * r * values ** (r - 1.0) / W
        L2 = (
            -b_value / (theta * theta)
            - 2.0
            * m_value
            * r
            * ((r - 1.0) * values ** (r - 2.0) * W + r * values ** (2.0 * r - 2.0))
            / (W * W)
        )
        first = raw * L1
        second = raw * (L1 * L1 + L2)
    return np.asarray(first, dtype=float), np.asarray(second, dtype=float)


def capped_raw_vgm_certificate(
    *,
    b: float = -0.18,
    m: float = DEFAULT_GAS_M,
    s_c: float = DEFAULT_RAW_VGM_CAP_S_C,
    tolerance: float = 1.0e-12,
) -> CappedRawVGMCertificate:
    """Return the dry-end C2 cap coefficients and monotonicity certificate."""
    b_value, m_value, s_c_value = _validate_raw_vgm_cap_parameters(b=b, m=m, s_c=s_c)
    lambda_sc = float(raw_vgm_gas_mobility_numeric(s_c_value, b=b_value, m=m_value))
    raw_prime_sc = float(
        raw_vgm_gas_mobility_derivatives_numeric(s_c_value, b=b_value, m=m_value)[0]
    )
    raw_second_sc = float(
        raw_vgm_gas_mobility_derivatives_numeric(s_c_value, b=b_value, m=m_value)[1]
    )
    A = 1.0 - lambda_sc
    if not np.isfinite(A) or A <= 0.0:
        raise ValueError(
            "raw VGM cap requires lambda_raw(s_c) below one; "
            f"lambda_raw({s_c_value:g})={lambda_sc:.16g}"
        )
    if not (np.isfinite(raw_prime_sc) and np.isfinite(raw_second_sc)):
        raise ValueError("raw VGM splice derivatives must be finite at s_c")

    alpha = -s_c_value * raw_prime_sc / A
    beta = -s_c_value * s_c_value * raw_second_sc / A
    cap_a = 10.0 - 4.0 * alpha + 0.5 * beta
    cap_b = 7.0 * alpha - beta - 15.0
    cap_c = 0.5 * beta - 3.0 * alpha + 6.0

    q_candidates = [(0.0, 3.0 * cap_a), (1.0, 3.0 * cap_a + 4.0 * cap_b + 5.0 * cap_c)]
    if abs(cap_c) > 0.0:
        x_star = -4.0 * cap_b / (10.0 * cap_c)
        if 0.0 <= x_star <= 1.0:
            q_candidates.append(
                (x_star, 3.0 * cap_a + 4.0 * cap_b * x_star + 5.0 * cap_c * x_star * x_star)
            )
    q_argmin, q_min = min(q_candidates, key=lambda item: item[1])

    h_1 = cap_a + cap_b + cap_c
    h_prime_1 = 3.0 * cap_a + 4.0 * cap_b + 5.0 * cap_c
    h_second_1 = 6.0 * cap_a + 12.0 * cap_b + 20.0 * cap_c
    splice_value_residual = 1.0 - A * h_1 - lambda_sc
    splice_first_residual = -A * h_prime_1 / s_c_value - raw_prime_sc
    splice_second_residual = -A * h_second_1 / (s_c_value * s_c_value) - raw_second_sc
    certificate_pass = bool(
        np.isfinite(q_min)
        and q_min >= -float(tolerance)
        and max(
            abs(splice_value_residual),
            abs(splice_first_residual),
            abs(splice_second_residual),
        )
        <= 100.0 * float(tolerance)
    )
    return CappedRawVGMCertificate(
        raw_vgm_b=b_value,
        m=m_value,
        s_c=s_c_value,
        lambda_sc=lambda_sc,
        A=A,
        raw_prime_sc=raw_prime_sc,
        raw_second_sc=raw_second_sc,
        alpha=float(alpha),
        beta=float(beta),
        cap_a=float(cap_a),
        cap_b=float(cap_b),
        cap_c=float(cap_c),
        q_min=float(q_min),
        q_argmin=float(q_argmin),
        certificate_pass=certificate_pass,
        splice_value_residual=float(splice_value_residual),
        splice_first_residual=float(splice_first_residual),
        splice_second_residual=float(splice_second_residual),
    )


def capped_raw_vgm_gas_mobility_numeric(
    saturation: np.ndarray | float,
    *,
    b: float = -0.18,
    m: float = DEFAULT_GAS_M,
    s_c: float = DEFAULT_RAW_VGM_CAP_S_C,
) -> np.ndarray:
    """Raw VGM gas mobility with a local C2 monotone dry-end cap."""
    certificate = capped_raw_vgm_certificate(b=b, m=m, s_c=s_c)
    values = _as_array(saturation)
    x = values / certificate.s_c
    h = certificate.cap_a * x**3 + certificate.cap_b * x**4 + certificate.cap_c * x**5
    capped = 1.0 - certificate.A * h
    raw = raw_vgm_gas_mobility_numeric(values, b=certificate.raw_vgm_b, m=certificate.m)
    return np.where(values <= certificate.s_c, capped, raw)


def capped_raw_vgm_gas_mobility_derivative_numeric(
    saturation: np.ndarray | float,
    *,
    b: float = -0.18,
    m: float = DEFAULT_GAS_M,
    s_c: float = DEFAULT_RAW_VGM_CAP_S_C,
) -> np.ndarray:
    """Return the first derivative of the capped raw VGM gas mobility."""
    certificate = capped_raw_vgm_certificate(b=b, m=m, s_c=s_c)
    values = _as_array(saturation)
    x = values / certificate.s_c
    h_prime = 3.0 * certificate.cap_a * x**2 + 4.0 * certificate.cap_b * x**3 + 5.0 * certificate.cap_c * x**4
    capped_prime = -certificate.A * h_prime / certificate.s_c
    raw_prime, _raw_second = raw_vgm_gas_mobility_derivatives_numeric(
        values,
        b=certificate.raw_vgm_b,
        m=certificate.m,
    )
    return np.where(values <= certificate.s_c, capped_prime, raw_prime)


def capped_raw_vgm_gas_mobility_ufl(
    saturation,
    *,
    b: float = -0.18,
    m: float = DEFAULT_GAS_M,
    s_c: float = DEFAULT_RAW_VGM_CAP_S_C,
):
    certificate = capped_raw_vgm_certificate(b=b, m=m, s_c=s_c)
    x = saturation / certificate.s_c
    h = certificate.cap_a * x**3 + certificate.cap_b * x**4 + certificate.cap_c * x**5
    capped = 1.0 - certificate.A * h
    raw = raw_vgm_gas_mobility_ufl(saturation, b=certificate.raw_vgm_b, m=certificate.m)
    return ufl.conditional(ufl.le(saturation, certificate.s_c), capped, raw)


def raw_vgm_endpoint_theory(
    *,
    b: float = DEFAULT_RAW_VGM_B,
    m: float = DEFAULT_GAS_M,
) -> tuple[float, float]:
    return vgm_m_endpoint_theory(m_g=float(m), b=float(b), linear_endpoint=False)


def capped_raw_vgm_endpoint_theory(
    *,
    b: float = -0.18,
    m: float = DEFAULT_GAS_M,
    s_c: float = DEFAULT_RAW_VGM_CAP_S_C,
) -> tuple[float, float]:
    _validate_raw_vgm_cap_parameters(b=b, m=m, s_c=s_c)
    return raw_vgm_endpoint_theory(b=b, m=m)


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


def _validate_positive_power(name: str, value: float) -> float:
    power = float(value)
    if not np.isfinite(power) or power <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return power


def power_law_liquid_mobility_numeric(
    saturation: np.ndarray | float,
    *,
    power: float = DEFAULT_LIQUID_POWER,
) -> np.ndarray:
    exponent = _validate_positive_power("liquid power", power)
    values = np.maximum(_as_array(saturation), 0.0)
    return values**exponent


def power_law_liquid_mobility_ufl(
    saturation,
    *,
    power: float = DEFAULT_LIQUID_POWER,
):
    exponent = _validate_positive_power("liquid power", power)
    return saturation**exponent


def power_law_liquid_mobility_prime_ufl(
    saturation,
    *,
    power: float = DEFAULT_LIQUID_POWER,
):
    exponent = _validate_positive_power("liquid power", power)
    return exponent * saturation ** (exponent - 1.0)


def power_law_gas_mobility_numeric(
    saturation: np.ndarray | float,
    *,
    power: float = DEFAULT_GAS_POWER,
) -> np.ndarray:
    exponent = _validate_positive_power("gas power", power)
    theta = np.maximum(1.0 - _as_array(saturation), 0.0)
    return theta**exponent


def power_law_gas_mobility_ufl(
    saturation,
    *,
    power: float = DEFAULT_GAS_POWER,
):
    exponent = _validate_positive_power("gas power", power)
    return (1.0 - saturation) ** exponent


def _power_law_vgm_diffusion_below_cut(
    saturation: np.ndarray | float,
    *,
    liquid_power: float = DEFAULT_LIQUID_POWER,
    R: float,
    m: float,
) -> np.ndarray:
    values = _as_array(saturation)
    lambda_l = power_law_liquid_mobility_numeric(values, power=liquid_power)
    return -lambda_l * p_c_prime_below_cut(values, float(R), float(m))


def _power_law_vgm_diffusion_prime_below_cut(
    saturation: np.ndarray | float,
    *,
    liquid_power: float = DEFAULT_LIQUID_POWER,
    R: float,
    m: float,
) -> np.ndarray:
    n = _validate_positive_power("liquid power", liquid_power)
    values = _as_array(saturation)
    lambda_l = values**n
    lambda_l_prime = n * values ** (n - 1.0)
    return -(
        lambda_l_prime * p_c_prime_below_cut(values, float(R), float(m))
        + lambda_l * p_c_primeprime_below_cut(values, float(R), float(m))
    )


def _power_law_vgm_diffusion_second_below_cut(
    saturation: np.ndarray | float,
    *,
    liquid_power: float = DEFAULT_LIQUID_POWER,
    R: float,
    m: float,
) -> np.ndarray:
    n = _validate_positive_power("liquid power", liquid_power)
    values = _as_array(saturation)
    lambda_l = values**n
    lambda_l_prime = n * values ** (n - 1.0)
    lambda_l_second = n * (n - 1.0) * values ** (n - 2.0)
    return -(
        lambda_l_second * p_c_prime_below_cut(values, float(R), float(m))
        + 2.0 * lambda_l_prime * p_c_primeprime_below_cut(values, float(R), float(m))
        + lambda_l * p_c_prime3_below_cut(values, float(R), float(m))
    )


def power_law_vgm_diffusion_coefficients(
    *,
    liquid_power: float = DEFAULT_LIQUID_POWER,
    R: float,
    m: float,
    sc: float = 0.995,
    endpoint_second_derivative: float = DEFAULT_POWER_LAW_VGM_DIFFUSION_ENDPOINT_SECOND_DERIVATIVE,
) -> np.ndarray:
    cutoff = float(sc)
    if not 0.0 < cutoff < 1.0:
        raise ValueError(f"sc must lie in (0, 1), got {sc!r}")
    sc2 = cutoff * cutoff
    sc3 = sc2 * cutoff
    system = np.array(
        [
            [1.0, cutoff, sc2, sc3],
            [0.0, 1.0, 2.0 * cutoff, 3.0 * sc2],
            [0.0, 0.0, 2.0, 6.0 * cutoff],
            [0.0, 0.0, 2.0, 6.0],
        ],
        dtype=float,
    )
    rhs = np.array(
        [
            float(
                _power_law_vgm_diffusion_below_cut(
                    cutoff,
                    liquid_power=liquid_power,
                    R=R,
                    m=m,
                )
            ),
            float(
                _power_law_vgm_diffusion_prime_below_cut(
                    cutoff,
                    liquid_power=liquid_power,
                    R=R,
                    m=m,
                )
            ),
            float(
                _power_law_vgm_diffusion_second_below_cut(
                    cutoff,
                    liquid_power=liquid_power,
                    R=R,
                    m=m,
                )
            ),
            float(endpoint_second_derivative),
        ],
        dtype=float,
    )
    return np.linalg.solve(system, rhs)


def _poly_eval_ascending_numeric(
    values: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray:
    result = np.zeros_like(values, dtype=float)
    for coefficient in reversed(np.asarray(coefficients, dtype=float)):
        result = result * values + float(coefficient)
    return result


def power_law_vgm_diffusion_numeric(
    saturation: np.ndarray | float,
    *,
    liquid_power: float = DEFAULT_LIQUID_POWER,
    R: float,
    m: float,
    sc: float = 0.995,
    coefficients: np.ndarray | None = None,
) -> np.ndarray:
    values = _as_array(saturation)
    cutoff = float(sc)
    coeffs = (
        power_law_vgm_diffusion_coefficients(
            liquid_power=liquid_power,
            R=R,
            m=m,
            sc=cutoff,
        )
        if coefficients is None
        else np.asarray(coefficients, dtype=float)
    )
    output = np.empty_like(values, dtype=float)
    below = values <= cutoff
    if np.any(below):
        safe = np.maximum(values[below], np.finfo(float).tiny)
        output[below] = _power_law_vgm_diffusion_below_cut(
            safe,
            liquid_power=liquid_power,
            R=R,
            m=m,
        )
    if np.any(~below):
        output[~below] = _poly_eval_ascending_numeric(values[~below], coeffs)
    return output


def _poly_eval_ascending_ufl(saturation, coefficients):
    result = 0.0
    for coefficient in reversed(coefficients):
        result = result * saturation + coefficient
    return result


def _poly_derivative_eval_ascending_ufl(saturation, coefficients):
    derivative_coefficients = [
        index * coefficient
        for index, coefficient in enumerate(coefficients)
        if index > 0
    ]
    if not derivative_coefficients:
        return 0.0
    return _poly_eval_ascending_ufl(saturation, list(derivative_coefficients))


def power_law_vgm_diffusion_ufl(
    saturation,
    *,
    liquid_power: float = DEFAULT_LIQUID_POWER,
    R,
    m,
    sc,
    coefficients,
):
    lambda_l = power_law_liquid_mobility_ufl(saturation, power=liquid_power)
    below = -lambda_l * p_c_prime_below_cut(saturation, R, m)
    above = _poly_eval_ascending_ufl(saturation, coefficients)
    return ufl.conditional(ufl.le(saturation, sc), below, above)


def power_law_vgm_diffusion_prime_ufl(
    saturation,
    *,
    liquid_power: float = DEFAULT_LIQUID_POWER,
    R,
    m,
    sc,
    coefficients,
):
    lambda_l = power_law_liquid_mobility_ufl(saturation, power=liquid_power)
    lambda_l_prime = power_law_liquid_mobility_prime_ufl(
        saturation,
        power=liquid_power,
    )
    below = -(
        lambda_l_prime * p_c_prime_below_cut(saturation, R, m)
        + lambda_l * p_c_primeprime_below_cut(saturation, R, m)
    )
    above = _poly_derivative_eval_ascending_ufl(saturation, coefficients)
    return ufl.conditional(ufl.le(saturation, sc), below, above)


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
