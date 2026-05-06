"""Endpoint-regularized VGM gas mobility helpers.

The active manuscript path now uses a dry-end capped raw-VGM gas mobility.
This module preserves a separate historical study path for VGM gas mobilities
whose endpoint near ``s = 1`` is replaced by a finite-slope C2 tail.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np
import ufl

from flowcell_1d.van_genuchten_m import (
    VGM_TAIL_Q,
    VGM_TAIL_SC_G,
    lm_g_below_cut,
    lm_g_power_tail,
    lm_g_prime_below_cut,
    lm_g_primeprime_below_cut,
    lm_g_vgm_tail,
)


DEFAULT_VGM_GAS_B = 0.5
DEFAULT_VGM_M = 0.59
SUPPORTED_VGM_GAS_TAIL_FAMILIES = (
    "quadratic-power",
    "one-piece-c2",
    "linear-core-c2",
)


def _float_token(value: float) -> str:
    text = f"{float(value):.10g}"
    return text.replace("-", "m").replace("+", "").replace(".", "p")


def safe_tail_label(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-=" else "-" for ch in text)


@dataclass(frozen=True)
class VGMGasTailSpec:
    """Specification for a VGM gas endpoint-tail variant."""

    family: str
    s_c: float = VGM_TAIL_SC_G
    eta: float | None = None
    g0: float | None = None
    q: float = VGM_TAIL_Q
    label: str | None = None

    def __post_init__(self) -> None:
        family = str(self.family)
        if family not in SUPPORTED_VGM_GAS_TAIL_FAMILIES:
            raise ValueError(
                f"Unsupported VGM gas tail family {family!r}; expected one of "
                f"{SUPPORTED_VGM_GAS_TAIL_FAMILIES}."
            )
        object.__setattr__(self, "family", family)
        object.__setattr__(self, "s_c", float(self.s_c))
        object.__setattr__(self, "q", float(self.q))
        if not 0.0 < self.s_c < 1.0:
            raise ValueError("s_c must lie in (0, 1)")
        if self.q <= 0.0:
            raise ValueError("q must be positive")
        if family in ("one-piece-c2", "linear-core-c2"):
            if self.g0 is None:
                raise ValueError(f"{family} requires g0")
            object.__setattr__(self, "g0", float(self.g0))
            if float(self.g0) <= 0.0:
                raise ValueError("g0 must be positive")
        elif self.g0 is not None:
            object.__setattr__(self, "g0", float(self.g0))
        if family == "linear-core-c2":
            if self.eta is None:
                raise ValueError("linear-core-c2 requires eta")
            object.__setattr__(self, "eta", float(self.eta))
            if not 0.0 < float(self.eta) < 1.0:
                raise ValueError("eta must lie in (0, 1)")
        elif self.eta is not None:
            object.__setattr__(self, "eta", float(self.eta))
        if self.label is None:
            object.__setattr__(self, "label", self.default_label())
        else:
            object.__setattr__(self, "label", safe_tail_label(str(self.label)))

    def default_label(self) -> str:
        parts = [self.family, f"sc={_float_token(self.s_c)}"]
        if self.eta is not None:
            parts.append(f"eta={_float_token(self.eta)}")
        if self.g0 is not None:
            parts.append(f"g0={_float_token(self.g0)}")
        if self.family == "quadratic-power" or not math.isclose(self.q, VGM_TAIL_Q):
            parts.append(f"q={_float_token(self.q)}")
        return safe_tail_label("-".join(parts))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def key(self) -> tuple[object, ...]:
        return (self.family, self.s_c, self.eta, self.g0, self.q, self.label)


@dataclass(frozen=True)
class VGMGasTailShapeCertificate:
    shape_pass: bool
    failure_reason: str
    min_lambda: float
    min_minus_dlambda_ds: float
    max_abs_d2lambda_ds2_tail: float
    lambda_at_zero: float
    lambda_at_one: float
    max_splice_value_error: float
    max_splice_first_derivative_error: float
    max_splice_second_derivative_error: float
    grid_size: int
    tail_grid_size: int


def vgm_gas_raw_numeric(
    saturation: np.ndarray | float,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = np.asarray(saturation, dtype=float)
    return np.asarray(lm_g_below_cut(values, float(b), float(m)), dtype=float)


def vgm_gas_raw_prime_numeric(
    saturation: np.ndarray | float,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = np.asarray(saturation, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(lm_g_prime_below_cut(values, float(b), float(m)), dtype=float)


def vgm_gas_raw_second_numeric(
    saturation: np.ndarray | float,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = np.asarray(saturation, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(lm_g_primeprime_below_cut(values, float(b), float(m)), dtype=float)


def _raw_vgm_ufl(s, *, b: float, m: float):
    return (1.0 - s) ** float(b) * (1.0 - s ** (1.0 / float(m))) ** (2.0 * float(m))


def raw_cut_data(spec: VGMGasTailSpec, *, b: float, m: float) -> dict[str, float]:
    s_c = float(spec.s_c)
    theta_c = 1.0 - s_c
    return {
        "s_c": s_c,
        "theta_c": theta_c,
        "L_c": float(lm_g_below_cut(s_c, b, m)),
        "D_c": float(-lm_g_prime_below_cut(s_c, b, m)),
        "H_c": float(lm_g_primeprime_below_cut(s_c, b, m)),
    }


def _quintic_coefficients(
    *,
    y0: float,
    dy0: float,
    ddy0: float,
    y1: float,
    dy1: float,
    ddy1: float,
) -> np.ndarray:
    coeffs = np.zeros(6, dtype=float)
    coeffs[0] = float(y0)
    coeffs[1] = float(dy0)
    coeffs[2] = 0.5 * float(ddy0)
    rhs = np.asarray(
        [
            float(y1) - np.sum(coeffs[:3]),
            float(dy1) - coeffs[1] - 2.0 * coeffs[2],
            float(ddy1) - 2.0 * coeffs[2],
        ],
        dtype=float,
    )
    system = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [3.0, 4.0, 5.0],
            [6.0, 12.0, 20.0],
        ],
        dtype=float,
    )
    coeffs[3:] = np.linalg.solve(system, rhs)
    return coeffs


def tail_polynomial_coefficients(
    spec: VGMGasTailSpec,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    data = raw_cut_data(spec, b=float(b), m=float(m))
    if spec.family == "one-piece-c2":
        return _quintic_coefficients(
            y0=0.0,
            dy0=float(spec.g0) * data["theta_c"],
            ddy0=0.0,
            y1=data["L_c"],
            dy1=data["D_c"] * data["theta_c"],
            ddy1=data["H_c"] * data["theta_c"] * data["theta_c"],
        )
    if spec.family == "linear-core-c2":
        theta_l = float(spec.eta) * data["theta_c"]
        delta = data["theta_c"] - theta_l
        return _quintic_coefficients(
            y0=float(spec.g0) * theta_l,
            dy0=float(spec.g0) * delta,
            ddy0=0.0,
            y1=data["L_c"],
            dy1=data["D_c"] * delta,
            ddy1=data["H_c"] * delta * delta,
        )
    raise ValueError(f"{spec.family!r} does not use a quintic Hermite polynomial")


def _polyval(coeffs: np.ndarray, x: np.ndarray | float) -> np.ndarray:
    return np.polynomial.polynomial.polyval(x, coeffs)


def _polyder_coeffs(coeffs: np.ndarray, order: int) -> np.ndarray:
    result = np.asarray(coeffs, dtype=float)
    for _ in range(order):
        if result.size <= 1:
            return np.zeros(1, dtype=float)
        result = np.asarray([idx * result[idx] for idx in range(1, result.size)], dtype=float)
    return result


def _poly_ufl(coeffs: Iterable[float], x):
    coeff_list = [float(value) for value in coeffs]
    expr = coeff_list[-1]
    for value in reversed(coeff_list[:-1]):
        expr = value + x * expr
    return expr


def vgm_gas_tail_numeric(
    saturation: np.ndarray | float,
    spec: VGMGasTailSpec,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = np.asarray(saturation, dtype=float)
    if spec.family == "quadratic-power":
        return np.asarray(
            lm_g_vgm_tail(values, float(b), float(m), sc_g=spec.s_c, q=spec.q),
            dtype=float,
        )

    output = vgm_gas_raw_numeric(values, b=b, m=m)
    data = raw_cut_data(spec, b=float(b), m=float(m))
    theta = 1.0 - values
    tail = values > spec.s_c
    if spec.family == "one-piece-c2":
        coeffs = tail_polynomial_coefficients(spec, b=b, m=m)
        output[tail] = _polyval(coeffs, theta[tail] / data["theta_c"])
        return output

    if spec.family == "linear-core-c2":
        coeffs = tail_polynomial_coefficients(spec, b=b, m=m)
        theta_l = float(spec.eta) * data["theta_c"]
        delta = data["theta_c"] - theta_l
        core = tail & (theta <= theta_l)
        transition = tail & (theta > theta_l)
        output[core] = float(spec.g0) * theta[core]
        output[transition] = _polyval(coeffs, (theta[transition] - theta_l) / delta)
        return output

    raise ValueError(f"Unsupported VGM gas tail family {spec.family!r}")


def vgm_gas_tail_prime_numeric(
    saturation: np.ndarray | float,
    spec: VGMGasTailSpec,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = np.asarray(saturation, dtype=float)
    output = np.empty_like(values, dtype=float)
    raw_mask = values <= spec.s_c
    if np.any(raw_mask):
        output[raw_mask] = vgm_gas_raw_prime_numeric(values[raw_mask], b=b, m=m)
    if spec.family == "quadratic-power":
        tail = values > spec.s_c
        if np.any(tail):
            data = raw_cut_data(spec, b=float(b), m=float(m))
            theta = 1.0 - values[tail]
            with np.errstate(divide="ignore", invalid="ignore"):
                output[tail] = (
                    -data["L_c"]
                    * spec.q
                    / data["theta_c"]
                    * (theta / data["theta_c"]) ** (spec.q - 1.0)
                )
        return output

    data = raw_cut_data(spec, b=float(b), m=float(m))
    theta = 1.0 - values
    tail = values > spec.s_c
    if spec.family == "one-piece-c2":
        dcoeffs = _polyder_coeffs(tail_polynomial_coefficients(spec, b=b, m=m), 1)
        output[tail] = -_polyval(dcoeffs, theta[tail] / data["theta_c"]) / data["theta_c"]
        return output

    if spec.family == "linear-core-c2":
        dcoeffs = _polyder_coeffs(tail_polynomial_coefficients(spec, b=b, m=m), 1)
        theta_l = float(spec.eta) * data["theta_c"]
        delta = data["theta_c"] - theta_l
        core = tail & (theta <= theta_l)
        transition = tail & (theta > theta_l)
        output[core] = -float(spec.g0)
        output[transition] = -_polyval(dcoeffs, (theta[transition] - theta_l) / delta) / delta
        return output

    raise ValueError(f"Unsupported VGM gas tail family {spec.family!r}")


def vgm_gas_tail_second_numeric(
    saturation: np.ndarray | float,
    spec: VGMGasTailSpec,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> np.ndarray:
    values = np.asarray(saturation, dtype=float)
    output = np.empty_like(values, dtype=float)
    raw_mask = values <= spec.s_c
    if np.any(raw_mask):
        output[raw_mask] = vgm_gas_raw_second_numeric(values[raw_mask], b=b, m=m)
    if spec.family == "quadratic-power":
        tail = values > spec.s_c
        if np.any(tail):
            data = raw_cut_data(spec, b=float(b), m=float(m))
            theta = 1.0 - values[tail]
            with np.errstate(divide="ignore", invalid="ignore"):
                output[tail] = (
                    data["L_c"]
                    * spec.q
                    * (spec.q - 1.0)
                    / (data["theta_c"] * data["theta_c"])
                    * (theta / data["theta_c"]) ** (spec.q - 2.0)
                )
        return output

    data = raw_cut_data(spec, b=float(b), m=float(m))
    theta = 1.0 - values
    tail = values > spec.s_c
    if spec.family == "one-piece-c2":
        ddcoeffs = _polyder_coeffs(tail_polynomial_coefficients(spec, b=b, m=m), 2)
        output[tail] = _polyval(ddcoeffs, theta[tail] / data["theta_c"]) / (
            data["theta_c"] * data["theta_c"]
        )
        return output

    if spec.family == "linear-core-c2":
        ddcoeffs = _polyder_coeffs(tail_polynomial_coefficients(spec, b=b, m=m), 2)
        theta_l = float(spec.eta) * data["theta_c"]
        delta = data["theta_c"] - theta_l
        core = tail & (theta <= theta_l)
        transition = tail & (theta > theta_l)
        output[core] = 0.0
        output[transition] = _polyval(ddcoeffs, (theta[transition] - theta_l) / delta) / (
            delta * delta
        )
        return output

    raise ValueError(f"Unsupported VGM gas tail family {spec.family!r}")


def vgm_gas_tail_ufl(s, spec: VGMGasTailSpec, *, b: float, m: float):
    """Return the UFL gas mobility matching :func:`vgm_gas_tail_numeric`."""
    raw = _raw_vgm_ufl(s, b=b, m=m)
    if spec.family == "quadratic-power":
        tail = lm_g_power_tail(s, float(b), float(m), sc_g=spec.s_c, q=spec.q)
        return ufl.conditional(ufl.le(s, float(spec.s_c)), raw, tail)

    data = raw_cut_data(spec, b=float(b), m=float(m))
    theta = 1.0 - s
    if spec.family == "one-piece-c2":
        x = theta / data["theta_c"]
        tail = _poly_ufl(tail_polynomial_coefficients(spec, b=b, m=m), x)
        return ufl.conditional(ufl.le(s, float(spec.s_c)), raw, tail)

    if spec.family == "linear-core-c2":
        theta_l = float(spec.eta) * data["theta_c"]
        delta = data["theta_c"] - theta_l
        x = (theta - theta_l) / delta
        transition = _poly_ufl(tail_polynomial_coefficients(spec, b=b, m=m), x)
        core = float(spec.g0) * theta
        tail = ufl.conditional(ufl.le(theta, theta_l), core, transition)
        return ufl.conditional(ufl.le(s, float(spec.s_c)), raw, tail)

    raise ValueError(f"Unsupported VGM gas tail family {spec.family!r}")


def splice_errors(
    spec: VGMGasTailSpec,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
) -> dict[str, float]:
    value_errors = []
    first_errors = []
    second_errors = []
    data = raw_cut_data(spec, b=float(b), m=float(m))
    raw_value = data["L_c"]
    raw_first_s = -data["D_c"]
    raw_second_s = data["H_c"]
    if spec.family == "quadratic-power":
        tail_value = data["L_c"]
        tail_first_s = -data["L_c"] * spec.q / data["theta_c"]
        tail_second_s = (
            data["L_c"] * spec.q * (spec.q - 1.0) / (data["theta_c"] * data["theta_c"])
        )
        value_errors.append(abs(raw_value - tail_value))
        first_errors.append(abs(raw_first_s - tail_first_s))
        second_errors.append(abs(raw_second_s - tail_second_s))
    elif spec.family == "one-piece-c2":
        coeffs = tail_polynomial_coefficients(spec, b=b, m=m)
        dcoeffs = _polyder_coeffs(coeffs, 1)
        ddcoeffs = _polyder_coeffs(coeffs, 2)
        tail_value = float(_polyval(coeffs, 1.0))
        tail_first_s = -float(_polyval(dcoeffs, 1.0)) / data["theta_c"]
        tail_second_s = float(_polyval(ddcoeffs, 1.0)) / (
            data["theta_c"] * data["theta_c"]
        )
        value_errors.append(abs(raw_value - tail_value))
        first_errors.append(abs(raw_first_s - tail_first_s))
        second_errors.append(abs(raw_second_s - tail_second_s))
    elif spec.family == "linear-core-c2":
        coeffs = tail_polynomial_coefficients(spec, b=b, m=m)
        dcoeffs = _polyder_coeffs(coeffs, 1)
        ddcoeffs = _polyder_coeffs(coeffs, 2)
        theta_l = float(spec.eta) * data["theta_c"]
        delta = data["theta_c"] - theta_l
        transition_value_sc = float(_polyval(coeffs, 1.0))
        transition_first_s_sc = -float(_polyval(dcoeffs, 1.0)) / delta
        transition_second_s_sc = float(_polyval(ddcoeffs, 1.0)) / (delta * delta)
        value_errors.append(abs(raw_value - transition_value_sc))
        first_errors.append(abs(raw_first_s - transition_first_s_sc))
        second_errors.append(abs(raw_second_s - transition_second_s_sc))
        core_value = float(spec.g0) * theta_l
        core_first_s = -float(spec.g0)
        core_second_s = 0.0
        transition_value_l = float(_polyval(coeffs, 0.0))
        transition_first_s_l = -float(_polyval(dcoeffs, 0.0)) / delta
        transition_second_s_l = float(_polyval(ddcoeffs, 0.0)) / (delta * delta)
        value_errors.append(abs(core_value - transition_value_l))
        first_errors.append(abs(core_first_s - transition_first_s_l))
        second_errors.append(abs(core_second_s - transition_second_s_l))
    else:
        raise ValueError(f"Unsupported VGM gas tail family {spec.family!r}")
    return {
        "max_splice_value_error": float(max(value_errors, default=0.0)),
        "max_splice_first_derivative_error": float(max(first_errors, default=0.0)),
        "max_splice_second_derivative_error": float(max(second_errors, default=0.0)),
    }


def dense_shape_grid(spec: VGMGasTailSpec, *, base_points: int = 20001) -> np.ndarray:
    base = np.linspace(0.0, 1.0, int(base_points))
    tail = np.linspace(float(spec.s_c), 1.0, max(int(base_points), 20001))
    points = [base, tail, np.asarray([float(spec.s_c), 1.0])]
    if spec.family == "linear-core-c2":
        theta_c = 1.0 - float(spec.s_c)
        theta_l = float(spec.eta) * theta_c
        s_l = 1.0 - theta_l
        points.append(np.asarray([s_l]))
        points.append(np.linspace(s_l, 1.0, 5001))
    return np.unique(np.concatenate(points))


def certify_vgm_gas_tail_shape(
    spec: VGMGasTailSpec,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
    base_points: int = 20001,
    require_c2: bool = True,
    tolerance: float = 1.0e-9,
) -> VGMGasTailShapeCertificate:
    grid = dense_shape_grid(spec, base_points=base_points)
    values = vgm_gas_tail_numeric(grid, spec, b=b, m=m)
    first = vgm_gas_tail_prime_numeric(grid, spec, b=b, m=m)
    second = vgm_gas_tail_second_numeric(grid, spec, b=b, m=m)
    minus_first = -first
    tail_mask = grid >= float(spec.s_c)
    errors = splice_errors(spec, b=b, m=m)
    lambda_at_zero = float(vgm_gas_tail_numeric(np.asarray([0.0]), spec, b=b, m=m)[0])
    lambda_at_one = float(vgm_gas_tail_numeric(np.asarray([1.0]), spec, b=b, m=m)[0])
    finite = (
        np.all(np.isfinite(values))
        and np.all(np.isfinite(first))
        and np.all(np.isfinite(second[tail_mask]))
    )
    failure_reasons: list[str] = []
    if not finite:
        failure_reasons.append("non-finite value or derivative")
    if not math.isclose(lambda_at_zero, 1.0, rel_tol=0.0, abs_tol=5.0e-10):
        failure_reasons.append(f"lambda(0)={lambda_at_zero:.6e}")
    if abs(lambda_at_one) > 5.0e-10:
        failure_reasons.append(f"lambda(1)={lambda_at_one:.6e}")
    if float(np.nanmin(values)) < -tolerance:
        failure_reasons.append("negative mobility")
    if float(np.nanmin(minus_first)) < -tolerance:
        failure_reasons.append("nonmonotone derivative")
    if np.max(np.diff(values)) > tolerance:
        failure_reasons.append("nonmonotone finite differences")
    if require_c2:
        if errors["max_splice_value_error"] > 1.0e-8:
            failure_reasons.append("C0 splice error")
        if errors["max_splice_first_derivative_error"] > 1.0e-6:
            failure_reasons.append("C1 splice error")
        if errors["max_splice_second_derivative_error"] > 1.0e-3:
            failure_reasons.append("C2 splice error")
    return VGMGasTailShapeCertificate(
        shape_pass=not failure_reasons,
        failure_reason="; ".join(failure_reasons),
        min_lambda=float(np.nanmin(values)),
        min_minus_dlambda_ds=float(np.nanmin(minus_first)),
        max_abs_d2lambda_ds2_tail=float(np.nanmax(np.abs(second[tail_mask]))),
        lambda_at_zero=lambda_at_zero,
        lambda_at_one=lambda_at_one,
        max_splice_value_error=errors["max_splice_value_error"],
        max_splice_first_derivative_error=errors["max_splice_first_derivative_error"],
        max_splice_second_derivative_error=errors["max_splice_second_derivative_error"],
        grid_size=int(grid.size),
        tail_grid_size=int(np.count_nonzero(tail_mask)),
    )


def rational_gas_mobility_numeric(saturation: np.ndarray | float, b: float) -> np.ndarray:
    values = np.asarray(saturation, dtype=float)
    one_minus_s = 1.0 - values
    return (1.0 + float(b)) * one_minus_s / (1.0 + float(b) * one_minus_s)


def l2_distance_to_raw_vgm(
    spec: VGMGasTailSpec,
    *,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
    points: int = 20001,
) -> float:
    grid = np.linspace(0.0, 1.0, int(points))
    diff = vgm_gas_tail_numeric(grid, spec, b=b, m=m) - vgm_gas_raw_numeric(grid, b=b, m=m)
    return float(np.sqrt(np.trapezoid(diff * diff, grid)))


def l2_distance_to_rational(
    spec: VGMGasTailSpec,
    *,
    rational_b: float,
    b: float = DEFAULT_VGM_GAS_B,
    m: float = DEFAULT_VGM_M,
    points: int = 20001,
) -> float:
    grid = np.linspace(0.0, 1.0, int(points))
    diff = vgm_gas_tail_numeric(grid, spec, b=b, m=m) - rational_gas_mobility_numeric(
        grid,
        rational_b,
    )
    return float(np.sqrt(np.trapezoid(diff * diff, grid)))
