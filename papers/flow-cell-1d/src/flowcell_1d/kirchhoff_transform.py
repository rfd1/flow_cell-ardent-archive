"""Kirchhoff transform helpers for the active 1D flow-cell workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
import ufl

from flowcell_1d.van_genuchten_m import (
    VGM_Expressions,
    VGM_TAIL_Q,
    VGM_TAIL_SC_G,
    lm_l_below_cut,
    lm_g_vgm_tail,
    p_c_prime_below_cut,
)
from flowcell_1d.legacy_1d_artifacts import normalize_gas_mobility
from flowcell_1d.vgm_gas_tail import VGMGasTailSpec, vgm_gas_tail_numeric
from flowcell_1d.vgm_gas_regularization import (
    DEFAULT_ALPHA,
    DEFAULT_CHI,
    vgm_alpha_numeric,
    vgm_chi_numeric,
)
from flowcell_1d.constitutive_variants import (
    CAPILLARY_MODELS,
    DEFAULT_CAPILLARY_BC_BETA,
    DEFAULT_GAS_POWER,
    DEFAULT_RAW_VGM_B,
    DEFAULT_RAW_VGM_CAP_S_C,
    DEFAULT_LIQUID_MOBILITY,
    DEFAULT_LIQUID_POWER,
    LIQUID_MOBILITY_MODELS,
    capped_raw_vgm_gas_mobility_numeric,
    finite_slope_diffusion_numeric,
    normalize_capillary_model,
    normalize_liquid_mobility,
    power_law_gas_mobility_numeric,
    power_law_liquid_mobility_numeric,
    power_law_vgm_diffusion_numeric,
    raw_vgm_gas_mobility_numeric,
    vgm_m_gas_numeric,
)


def _cumulative_trapezoid(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    deltas = np.diff(points)
    averages = 0.5 * (values[1:] + values[:-1])
    return np.concatenate(([0.0], np.cumsum(deltas * averages)))


def _as_ufl_scalar(value: float):
    return ufl.as_ufl(float(value))


@dataclass(frozen=True)
class KirchhoffInverseTable:
    """Precomputed inverse-table data for the active 1D transform."""

    saturation_grid: np.ndarray
    phi_grid: np.ndarray
    ufl_phi_knots: np.ndarray
    ufl_coordinate_knots: np.ndarray
    ufl_s_knots: np.ndarray
    ufl_spline_coefficients: np.ndarray


@dataclass(frozen=True)
class KirchhoffSplineCertificate:
    """Monotonicity and smoothness certificate for the inverse surrogate."""

    min_derivative: float
    min_saturation: float
    max_saturation: float
    max_value_jump: float
    max_first_derivative_jump: float
    max_second_derivative_jump: float


@dataclass(frozen=True)
class KirchhoffEndpointCertificate:
    """Low-saturation endpoint certificate for the exact Kirchhoff map."""

    finite_endpoint_required: bool
    finite_endpoint: bool
    compact_surrogate_only: bool
    low_saturation_exponent: float
    gas_mobility_at_zero: float
    message: str


class KirchhoffTransform:
    """Build and certify a monotone C2 UFL surrogate for ``Psi``."""

    INVERSE_SURROGATES = ("legacy-linear", "c2-spline")

    def __init__(
        self,
        *,
        a: float,
        b: float,
        m: float,
        m_g: float | None = None,
        R: float,
        p_gw: float,
        nu: float,
        saturation_floor: float,
        gas_mobility: str = "rational",
        liquid_mobility: str = DEFAULT_LIQUID_MOBILITY,
        liquid_power: float = DEFAULT_LIQUID_POWER,
        gas_power: float = DEFAULT_GAS_POWER,
        raw_vgm_b: float = DEFAULT_RAW_VGM_B,
        raw_vgm_cap_s_c: float = DEFAULT_RAW_VGM_CAP_S_C,
        cgw_gradient_model: str = "full",
        corey_b: float = -0.1,
        gas_tail_spec: VGMGasTailSpec | None = None,
        gas_alpha: float = DEFAULT_ALPHA,
        gas_chi: float = DEFAULT_CHI,
        capillary_model: str = "vgm",
        capillary_bc_beta: float = DEFAULT_CAPILLARY_BC_BETA,
        table_size: int = 4097,
        ufl_knot_count: int | None = None,
        z_cluster_power: int | None = None,
        log_coordinate_epsilon: float = 1.0e-10,
        log_coordinate_split: float = 0.3,
        log_coordinate_low_fraction: float = 0.75,
        spline_certificate_tolerance: float = 1.0e-10,
        require_finite_endpoint: bool | None = None,
        inverse_surrogate: str = "c2-spline",
    ) -> None:
        if table_size < 257:
            raise ValueError("table_size must be at least 257")
        if inverse_surrogate not in self.INVERSE_SURROGATES:
            raise ValueError(
                f"inverse_surrogate must be one of {self.INVERSE_SURROGATES}, "
                f"got {inverse_surrogate!r}"
            )
        if ufl_knot_count is None:
            ufl_knot_count = 97 if inverse_surrogate == "legacy-linear" else 65
        if z_cluster_power is None:
            z_cluster_power = 4 if inverse_surrogate == "legacy-linear" else 8
        if ufl_knot_count < 5:
            raise ValueError("ufl_knot_count must be at least 5")
        if not 0.0 < saturation_floor < 1.0:
            raise ValueError("saturation_floor must lie in (0, 1)")
        gas_mobility = normalize_gas_mobility(gas_mobility)
        if gas_mobility not in (
            "rational",
            "capped-raw-vgm",
            "raw-vgm",
            "vgm",
            "vgm-tail",
            "vgm-endpoint-tail",
            "vgm-alpha",
            "vgm-chi",
            "vgm-m",
            "vgm-m-linear",
            "power-law",
        ):
            raise ValueError(
                "gas_mobility must be 'rational', 'corey' (alias), "
                "'capped-raw-vgm', 'raw-vgm', 'vgm', 'vgm-tail', "
                "'vgm-endpoint-tail', 'vgm-alpha', 'vgm-chi', 'vgm-m', "
                "'vgm-m-linear', or 'power-law', "
                f"got {gas_mobility!r}"
            )
        liquid_mobility = normalize_liquid_mobility(liquid_mobility)
        if liquid_mobility not in LIQUID_MOBILITY_MODELS:
            raise ValueError(
                f"liquid_mobility must be one of {LIQUID_MOBILITY_MODELS}, "
                f"got {liquid_mobility!r}"
            )
        if not np.isfinite(float(liquid_power)) or float(liquid_power) <= 0.0:
            raise ValueError("liquid_power must be positive")
        if not np.isfinite(float(gas_power)) or float(gas_power) <= 0.0:
            raise ValueError("gas_power must be positive")
        if gas_mobility == "vgm-endpoint-tail" and gas_tail_spec is None:
            raise ValueError("gas_tail_spec is required when gas_mobility='vgm-endpoint-tail'")
        if gas_mobility != "vgm-endpoint-tail" and gas_tail_spec is not None:
            raise ValueError("gas_tail_spec is only used with gas_mobility='vgm-endpoint-tail'")
        if cgw_gradient_model not in ("full", "neglected"):
            raise ValueError(
                "cgw_gradient_model must be 'full' or 'neglected', "
                f"got {cgw_gradient_model!r}"
            )
        if corey_b <= -1.0:
            raise ValueError(
                "corey_b must be greater than -1 so rational gas mobility stays finite"
            )
        capillary_model = normalize_capillary_model(capillary_model)
        if capillary_model not in CAPILLARY_MODELS:
            raise ValueError(
                f"capillary_model must be one of {CAPILLARY_MODELS}, got {capillary_model!r}"
            )
        if capillary_model == "shifted-brooks-corey" and capillary_bc_beta <= -1.0:
            raise ValueError("capillary_bc_beta must be greater than -1")

        self.vgm = VGM_Expressions(a=a, b=b, m=m, R=R)
        self.m_g = float(m if m_g is None else m_g)
        if gas_mobility == "vgm-tail":
            self.vgm_gas = VGM_Expressions(a=a, b=b, m=self.m_g, R=R, sc_g=VGM_TAIL_SC_G, q=VGM_TAIL_Q)
        else:
            self.vgm_gas = VGM_Expressions(a=a, b=b, m=self.m_g, R=R)
        self.a = float(a)
        self.b = float(b)
        self.m = float(m)
        self.R = float(R)
        self.p_gw = float(p_gw)
        self.nu = float(nu)
        self.saturation_floor = float(saturation_floor)
        self.gas_mobility = gas_mobility
        self.liquid_mobility = liquid_mobility
        self.liquid_power = float(liquid_power)
        self.gas_power = float(gas_power)
        self.raw_vgm_b = float(raw_vgm_b)
        self.raw_vgm_cap_s_c = float(raw_vgm_cap_s_c)
        self.gas_tail_spec = gas_tail_spec
        self.cgw_gradient_model = cgw_gradient_model
        self.corey_b = float(corey_b)
        self.gas_alpha = float(gas_alpha)
        self.gas_chi = float(gas_chi)
        self.capillary_model = capillary_model
        self.capillary_bc_beta = float(capillary_bc_beta)
        self.table_size = int(table_size)
        self.ufl_knot_count = int(ufl_knot_count)
        if self.cgw_gradient_model == "neglected":
            self.ufl_knot_count = max(self.ufl_knot_count, 129)
        self.z_cluster_power = int(z_cluster_power)
        self.inverse_surrogate = inverse_surrogate
        self.log_coordinate_epsilon = float(log_coordinate_epsilon)
        self.log_coordinate_split = float(log_coordinate_split)
        self.log_coordinate_low_fraction = float(log_coordinate_low_fraction)
        self.spline_certificate_tolerance = float(spline_certificate_tolerance)
        self.require_finite_endpoint = False if require_finite_endpoint is None else bool(
            require_finite_endpoint
        )
        self.endpoint_certificate = self._certify_endpoint(
            require_finite_endpoint=self.require_finite_endpoint,
        )

        self.table = self._build_inverse_table()
        if self.inverse_surrogate == "c2-spline":
            self.spline_certificate = self._certify_inverse_spline(
                self.table.ufl_phi_knots,
                self.table.ufl_coordinate_knots,
                self.table.ufl_spline_coefficients,
                saturation_floor=self.saturation_floor,
                tolerance=self.spline_certificate_tolerance,
            )
        else:
            self.spline_certificate = self._legacy_linear_certificate(
                self.table.ufl_phi_knots,
                self.table.ufl_s_knots,
            )
        self.phi_floor = float(self.table.phi_grid[0])
        self.phi_top = 0.0
        self.phi_upper = float(self.phi_numeric(1.0 - self.saturation_floor))

    def _certify_endpoint(
        self,
        *,
        require_finite_endpoint: bool,
    ) -> KirchhoffEndpointCertificate:
        if self.cgw_gradient_model != "full":
            certificate = KirchhoffEndpointCertificate(
                finite_endpoint_required=require_finite_endpoint,
                finite_endpoint=False,
                compact_surrogate_only=True,
                low_saturation_exponent=float("nan"),
                gas_mobility_at_zero=float("nan"),
                message=(
                    "finite endpoint not certified for the compact "
                    f"{self.cgw_gradient_model!r} Kirchhoff surrogate"
                ),
            )
            if require_finite_endpoint:
                raise ValueError(
                    "Kirchhoff endpoint finiteness is required, but "
                    f"cgw_gradient_model={self.cgw_gradient_model!r} is a "
                    "compact-surrogate branch."
                )
            return certificate

        try:
            gas_mobility_at_zero = float(
                np.asarray(self.lambda_g_numeric(0.0), dtype=float).reshape(()).item()
            )
        except Exception:
            gas_mobility_at_zero = float("nan")
        if self.m == 0.0:
            low_saturation_exponent = float("nan")
        elif self.capillary_model == "vgm":
            if self.liquid_mobility == "power-law":
                low_saturation_exponent = self.liquid_power - 1.0 / self.m
            else:
                low_saturation_exponent = self.a + 1.0 / self.m
        elif self.liquid_mobility == "power-law":
            low_saturation_exponent = self.liquid_power
        else:
            low_saturation_exponent = self.a + 2.0 / self.m

        failures: list[str] = []
        if not np.isfinite(self.p_gw) or self.p_gw <= 0.0:
            failures.append("P_gw must be positive")
        if not np.isfinite(self.nu) or self.nu <= 0.0:
            failures.append("nu must be positive")
        if not np.isfinite(self.R) or self.R <= 0.0:
            failures.append("R must be positive")
        if not np.isfinite(gas_mobility_at_zero) or gas_mobility_at_zero <= 0.0:
            failures.append("lambda_g(0) must be finite and positive")
        if (
            not np.isfinite(low_saturation_exponent)
            or low_saturation_exponent <= -1.0
        ):
            failures.append("low-saturation transform exponent must exceed -1")

        finite_endpoint = not failures
        message = (
            "finite full-gradient Kirchhoff endpoint certified"
            if finite_endpoint
            else "; ".join(failures)
        )
        certificate = KirchhoffEndpointCertificate(
            finite_endpoint_required=require_finite_endpoint,
            finite_endpoint=finite_endpoint,
            compact_surrogate_only=False,
            low_saturation_exponent=float(low_saturation_exponent),
            gas_mobility_at_zero=float(gas_mobility_at_zero),
            message=message,
        )
        if require_finite_endpoint and not finite_endpoint:
            raise ValueError(
                "Kirchhoff endpoint finiteness assumption failed: "
                f"{certificate.message}"
            )
        return certificate

    def lambda_l_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        values = np.asarray(saturation, dtype=float)
        if self.liquid_mobility == "power-law":
            return np.asarray(
                power_law_liquid_mobility_numeric(values, power=self.liquid_power),
                dtype=float,
            )
        output = np.empty_like(values)
        mask = values <= self.vgm.sc
        safe = np.maximum(values[mask], self.saturation_floor)
        output[mask] = lm_l_below_cut(safe, self.a, self.m)
        output[~mask] = self.vgm.ps(values[~mask])
        return output

    def diffusion_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        values = np.asarray(saturation, dtype=float)
        if self.liquid_mobility == "power-law":
            output = power_law_vgm_diffusion_numeric(
                values,
                liquid_power=self.liquid_power,
                R=self.R,
                m=self.m,
                sc=self.vgm.sc,
            )
        else:
            output = np.empty_like(values)
            mask = values <= self.vgm.sc
            safe = np.maximum(values[mask], self.saturation_floor)
            output[mask] = -lm_l_below_cut(safe, self.a, self.m) * p_c_prime_below_cut(
                safe,
                self.R,
                self.m,
            )
            output[~mask] = self.vgm.qs(values[~mask])
        if self.capillary_model != "vgm":
            lambda_l = self.lambda_l_numeric(values)
            output = finite_slope_diffusion_numeric(
                values,
                lambda_l,
                R=self.R,
                capillary_model=self.capillary_model,
                beta=self.capillary_bc_beta,
            )
        return output

    def lambda_g_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        values = np.asarray(saturation, dtype=float)
        if self.gas_mobility == "vgm":
            return np.asarray(self.vgm_gas.lm_g(values), dtype=float)
        if self.gas_mobility == "vgm-tail":
            return np.asarray(
                lm_g_vgm_tail(values, self.b, self.m_g, sc_g=self.vgm_gas.sc_g, q=self.vgm_gas.q),
                dtype=float,
            )
        if self.gas_mobility == "vgm-endpoint-tail":
            return np.asarray(
                vgm_gas_tail_numeric(values, self.gas_tail_spec, b=self.b, m=self.m_g),
                dtype=float,
            )
        if self.gas_mobility == "vgm-alpha":
            return np.asarray(
                vgm_alpha_numeric(values, alpha=self.gas_alpha, m=self.m_g),
                dtype=float,
            )
        if self.gas_mobility == "vgm-chi":
            return np.asarray(
                vgm_chi_numeric(values, chi=self.gas_chi, m=self.m_g),
                dtype=float,
            )
        if self.gas_mobility == "vgm-m":
            return np.asarray(
                vgm_m_gas_numeric(values, m_g=self.m_g, b=self.b),
                dtype=float,
            )
        if self.gas_mobility == "vgm-m-linear":
            return np.asarray(
                vgm_m_gas_numeric(values, m_g=self.m_g, b=self.b, linear_endpoint=True),
                dtype=float,
            )
        if self.gas_mobility == "raw-vgm":
            return np.asarray(
                raw_vgm_gas_mobility_numeric(values, b=self.raw_vgm_b, m=self.m),
                dtype=float,
            )
        if self.gas_mobility == "capped-raw-vgm":
            return np.asarray(
                capped_raw_vgm_gas_mobility_numeric(
                    values,
                    b=self.raw_vgm_b,
                    m=self.m,
                    s_c=self.raw_vgm_cap_s_c,
                ),
                dtype=float,
            )
        if self.gas_mobility == "power-law":
            return np.asarray(
                power_law_gas_mobility_numeric(values, power=self.gas_power),
                dtype=float,
            )
        one_minus_s = 1.0 - values
        b = self.corey_b
        denom = 1.0 + b * one_minus_s
        return (1.0 + b) * one_minus_s / denom

    def water_mobility_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        saturation_values = np.asarray(saturation, dtype=float)
        liquid_mobility = self.nu * self.lambda_l_numeric(saturation_values)
        if self.cgw_gradient_model == "neglected":
            return liquid_mobility
        return self.p_gw * self.lambda_g_numeric(saturation_values) + liquid_mobility

    def transformed_diffusion_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        return self.nu * self.diffusion_numeric(saturation)

    def phi_derivative_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        saturation_values = np.asarray(saturation, dtype=float)
        return self.transformed_diffusion_numeric(saturation_values) / self.water_mobility_numeric(
            saturation_values
        )

    def phi_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        values = np.asarray(saturation, dtype=float)
        clipped = np.clip(values, self.saturation_floor, 1.0)
        return np.interp(clipped, self.table.saturation_grid, self.table.phi_grid)

    def psi_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        values = np.asarray(transformed_gap, dtype=float)
        clipped = np.clip(values, self.phi_floor, self.phi_top)
        if self.inverse_surrogate == "legacy-linear":
            return np.interp(clipped, self.table.phi_grid, self.table.saturation_grid)
        coordinate = self._coordinate_numeric(clipped)
        return self._evaluate_spline(coordinate, derivative=0)

    def psi_prime_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        if self.inverse_surrogate == "legacy-linear":
            saturation = self.psi_numeric(transformed_gap)
            return self.water_mobility_numeric(saturation) / self.transformed_diffusion_numeric(saturation)
        values = np.asarray(transformed_gap, dtype=float)
        clipped = np.clip(values, self.phi_floor, self.phi_top)
        coordinate = self._coordinate_numeric(clipped)
        first, _ = self._coordinate_derivatives_numeric(clipped)
        return self._evaluate_spline(coordinate, derivative=1) * first

    def psi_second_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        values = np.asarray(transformed_gap, dtype=float)
        clipped = np.clip(values, self.phi_floor, self.phi_top)
        coordinate = self._coordinate_numeric(clipped)
        first, second = self._coordinate_derivatives_numeric(clipped)
        spline_first = self._evaluate_spline(coordinate, derivative=1)
        spline_second = self._evaluate_spline(coordinate, derivative=2)
        return spline_second * first * first + spline_first * second

    def psi_ufl(self, transformed_gap):
        z = transformed_gap
        phi_knots = self.table.ufl_phi_knots
        if self.inverse_surrogate == "legacy-linear":
            s_knots = self.table.ufl_s_knots
            expr = _as_ufl_scalar(float(s_knots[-1]))
            for idx in range(len(phi_knots) - 2, -1, -1):
                z0 = float(phi_knots[idx])
                z1 = float(phi_knots[idx + 1])
                s0 = float(s_knots[idx])
                s1 = float(s_knots[idx + 1])
                slope = (s1 - s0) / (z1 - z0)
                segment = _as_ufl_scalar(s0) + _as_ufl_scalar(slope) * (
                    z - _as_ufl_scalar(z0)
                )
                expr = ufl.conditional(ufl.le(z, _as_ufl_scalar(z1)), segment, expr)
            expr = ufl.conditional(
                ufl.le(z, _as_ufl_scalar(float(phi_knots[0]))),
                _as_ufl_scalar(float(s_knots[0])),
                expr,
            )
            expr = ufl.conditional(
                ufl.ge(z, _as_ufl_scalar(float(phi_knots[-1]))),
                _as_ufl_scalar(float(s_knots[-1])),
                expr,
            )
            return expr

        coordinate_knots = self.table.ufl_coordinate_knots
        coefficients = self.table.ufl_spline_coefficients
        coordinate = self._coordinate_ufl(z)

        expr = _as_ufl_scalar(float(self.table.ufl_s_knots[-1]))
        for idx in range(len(coordinate_knots) - 2, -1, -1):
            coordinate0 = float(coordinate_knots[idx])
            coordinate1 = float(coordinate_knots[idx + 1])
            dz = coordinate - _as_ufl_scalar(coordinate0)
            segment = _as_ufl_scalar(float(coefficients[3, idx]))
            segment += _as_ufl_scalar(float(coefficients[2, idx])) * dz
            segment += _as_ufl_scalar(float(coefficients[1, idx])) * dz * dz
            segment += _as_ufl_scalar(float(coefficients[0, idx])) * dz * dz * dz
            expr = ufl.conditional(
                ufl.le(coordinate, _as_ufl_scalar(coordinate1)),
                segment,
                expr,
            )
        expr = ufl.conditional(
            ufl.le(z, _as_ufl_scalar(float(phi_knots[0]))),
            _as_ufl_scalar(float(self.table.ufl_s_knots[0])),
            expr,
        )
        expr = ufl.conditional(
            ufl.ge(z, _as_ufl_scalar(float(phi_knots[-1]))),
            _as_ufl_scalar(float(self.table.ufl_s_knots[-1])),
            expr,
        )
        return expr

    def _uses_log_coordinate(self) -> bool:
        return self.inverse_surrogate == "c2-spline" and self.cgw_gradient_model == "full"

    def _coordinate_numeric(self, values: np.ndarray) -> np.ndarray:
        if not self._uses_log_coordinate():
            return values
        phi_floor = float(self.table.phi_grid[0])
        phi_top = float(self.table.phi_grid[-1])
        span = phi_top - phi_floor
        normalized = (values - phi_floor) / span
        return np.log(normalized + self.log_coordinate_epsilon)

    def _coordinate_derivatives_numeric(
        self,
        values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._uses_log_coordinate():
            first = np.ones_like(values, dtype=float)
            second = np.zeros_like(values, dtype=float)
            return first, second
        phi_floor = float(self.table.phi_grid[0])
        phi_top = float(self.table.phi_grid[-1])
        span = phi_top - phi_floor
        normalized = (values - phi_floor) / span
        first = 1.0 / (span * (normalized + self.log_coordinate_epsilon))
        second = -(first * first)
        return first, second

    def _coordinate_ufl(self, z):
        if not self._uses_log_coordinate():
            return z
        phi_floor = _as_ufl_scalar(float(self.table.phi_grid[0]))
        phi_top = _as_ufl_scalar(float(self.table.phi_grid[-1]))
        span = phi_top - phi_floor
        normalized = (z - phi_floor) / span
        clipped = ufl.max_value(
            _as_ufl_scalar(0.0),
            ufl.min_value(_as_ufl_scalar(1.0), normalized),
        )
        return ufl.ln(clipped + _as_ufl_scalar(self.log_coordinate_epsilon))

    def _evaluate_spline(self, values: np.ndarray, *, derivative: int) -> np.ndarray:
        coordinate_knots = self.table.ufl_coordinate_knots
        coefficients = self.table.ufl_spline_coefficients
        interval = np.searchsorted(coordinate_knots, values, side="right") - 1
        interval = np.clip(interval, 0, len(coordinate_knots) - 2)
        dz = values - coordinate_knots[interval]
        c0 = coefficients[0, interval]
        c1 = coefficients[1, interval]
        c2 = coefficients[2, interval]
        c3 = coefficients[3, interval]
        if derivative == 0:
            return ((c0 * dz + c1) * dz + c2) * dz + c3
        if derivative == 1:
            return (3.0 * c0 * dz + 2.0 * c1) * dz + c2
        if derivative == 2:
            return 6.0 * c0 * dz + 2.0 * c1
        raise ValueError(f"unsupported spline derivative order: {derivative}")

    def _dense_saturation_grid(self) -> np.ndarray:
        n_low = max(64, self.table_size // 4)
        n_mid = max(64, self.table_size // 4)
        n_high = max(64, self.table_size - n_low - n_mid)
        low = np.geomspace(self.saturation_floor, 1.0e-2, n_low, endpoint=False)
        mid = np.linspace(1.0e-2, 0.9, n_mid, endpoint=False)
        high = 1.0 - np.geomspace(1.0e-12, 0.1, n_high)
        grid = np.unique(np.concatenate((low, mid, high, np.array([1.0]))))
        return np.clip(np.sort(grid), self.saturation_floor, 1.0)

    def _build_ufl_inverse_knots(
        self,
        unique_phi: np.ndarray,
        unique_s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(unique_phi) < 2:
            raise ValueError("Kirchhoff inverse table must contain at least two phi values")
        if not np.all(np.isfinite(unique_phi)):
            raise ValueError("Kirchhoff inverse table phi values must be finite")
        if not np.all(np.isfinite(unique_s)):
            raise ValueError("Kirchhoff inverse table saturation values must be finite")
        if np.any(np.diff(unique_phi) <= 0.0):
            raise ValueError("Kirchhoff inverse table phi values must be strictly increasing")

        if self.inverse_surrogate == "legacy-linear" and self.cgw_gradient_model == "neglected":
            t = np.linspace(0.0, 1.0, self.ufl_knot_count)
            chebyshev_s = 0.5 - 0.5 * np.cos(np.pi * t)
            s_knots = self.saturation_floor + (1.0 - self.saturation_floor) * chebyshev_s
            phi_knots = np.interp(s_knots, unique_s, unique_phi)
            coordinate_knots = phi_knots
        elif self._uses_log_coordinate():
            if self.log_coordinate_epsilon <= 0.0:
                raise ValueError("log_coordinate_epsilon must be positive")
            if not 0.0 < self.log_coordinate_split < 1.0:
                raise ValueError("log_coordinate_split must lie in (0, 1)")
            if not 0.0 < self.log_coordinate_low_fraction < 1.0:
                raise ValueError("log_coordinate_low_fraction must lie in (0, 1)")
            low_count = int(round(
                self.ufl_knot_count * self.log_coordinate_low_fraction
            ))
            low_count = min(max(low_count, 3), self.ufl_knot_count - 3)
            lower = np.log(self.log_coordinate_epsilon)
            split = np.log(self.log_coordinate_split + self.log_coordinate_epsilon)
            upper = np.log(1.0 + self.log_coordinate_epsilon)
            coordinate_knots = np.concatenate(
                (
                    np.linspace(lower, split, low_count, endpoint=False),
                    np.linspace(split, upper, self.ufl_knot_count - low_count),
                )
            )
            clustered = np.exp(coordinate_knots) - self.log_coordinate_epsilon
        else:
            t = np.linspace(0.0, 1.0, self.ufl_knot_count)
            clustered = 1.0 - (1.0 - t) ** self.z_cluster_power
            coordinate_knots = (
                unique_phi[0] + (unique_phi[-1] - unique_phi[0]) * clustered
            )

        if self.inverse_surrogate == "legacy-linear" and self.cgw_gradient_model == "neglected":
            pass
        elif self._uses_log_coordinate():
            clustered = np.clip(clustered, 0.0, 1.0)
            phi_knots = unique_phi[0] + (unique_phi[-1] - unique_phi[0]) * clustered
            s_knots = np.interp(phi_knots, unique_phi, unique_s)
        else:
            phi_knots = coordinate_knots
            s_knots = np.interp(phi_knots, unique_phi, unique_s)

        order = np.argsort(coordinate_knots, kind="mergesort")
        phi_knots = phi_knots[order]
        coordinate_knots = coordinate_knots[order]
        s_knots = s_knots[order]
        coordinate_knots, unique_index = np.unique(
            coordinate_knots,
            return_index=True,
        )
        phi_knots = phi_knots[unique_index]
        s_knots = s_knots[unique_index]
        if len(coordinate_knots) < 2:
            raise ValueError("Kirchhoff inverse spline needs at least two coordinate knots")
        if not np.all(np.isfinite(phi_knots)):
            raise ValueError("Kirchhoff inverse spline phi knots must be finite")
        if not np.all(np.isfinite(coordinate_knots)):
            raise ValueError("Kirchhoff inverse spline coordinate knots must be finite")
        if not np.all(np.isfinite(s_knots)):
            raise ValueError("Kirchhoff inverse spline saturation knots must be finite")
        return phi_knots, coordinate_knots, s_knots

    @staticmethod
    def _legacy_linear_certificate(
        phi_knots: np.ndarray,
        s_knots: np.ndarray,
    ) -> KirchhoffSplineCertificate:
        slopes = np.diff(s_knots) / np.diff(phi_knots)
        first_jumps = np.abs(np.diff(slopes)) if len(slopes) > 1 else np.array([0.0])
        return KirchhoffSplineCertificate(
            min_derivative=float(np.min(slopes)),
            min_saturation=float(np.min(s_knots)),
            max_saturation=float(np.max(s_knots)),
            max_value_jump=0.0,
            max_first_derivative_jump=float(np.max(first_jumps)),
            max_second_derivative_jump=float("nan"),
        )

    def _build_c2_inverse_spline(
        self,
        coordinate_knots: np.ndarray,
        s_knots: np.ndarray,
    ) -> np.ndarray:
        if len(coordinate_knots) < 2:
            raise ValueError("Kirchhoff inverse spline needs at least two coordinate knots")
        if not np.all(np.isfinite(coordinate_knots)):
            raise ValueError("Kirchhoff inverse spline coordinate knots must be finite")
        if not np.all(np.isfinite(s_knots)):
            raise ValueError("Kirchhoff inverse spline saturation knots must be finite")
        if np.any(np.diff(coordinate_knots) <= 0.0):
            raise ValueError("Kirchhoff inverse spline coordinate knots must be strictly increasing")
        spline = CubicSpline(coordinate_knots, s_knots, bc_type="not-a-knot")
        coefficients = np.asarray(spline.c, dtype=float)
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("Kirchhoff inverse spline coefficients must be finite")
        return coefficients

    @staticmethod
    def _evaluate_interval_polynomial(
        coefficients: np.ndarray,
        interval: int,
        dz: float,
        *,
        derivative: int,
    ) -> float:
        c0, c1, c2, c3 = coefficients[:, interval]
        if derivative == 0:
            return float(((c0 * dz + c1) * dz + c2) * dz + c3)
        if derivative == 1:
            return float((3.0 * c0 * dz + 2.0 * c1) * dz + c2)
        if derivative == 2:
            return float(6.0 * c0 * dz + 2.0 * c1)
        raise ValueError(f"unsupported spline derivative order: {derivative}")

    @classmethod
    def _certify_inverse_spline(
        cls,
        phi_knots: np.ndarray,
        coordinate_knots: np.ndarray,
        coefficients: np.ndarray,
        *,
        saturation_floor: float,
        tolerance: float,
    ) -> KirchhoffSplineCertificate:
        min_derivative = np.inf
        min_saturation = np.inf
        max_saturation = -np.inf
        max_value_jump = 0.0
        max_first_derivative_jump = 0.0
        max_second_derivative_jump = 0.0

        if not np.all(np.isfinite(phi_knots)):
            raise ValueError("Kirchhoff inverse spline phi knots must be finite")
        if not np.all(np.isfinite(coordinate_knots)):
            raise ValueError("Kirchhoff inverse spline coordinate knots must be finite")
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("Kirchhoff inverse spline coefficients must be finite")
        if len(phi_knots) != len(coordinate_knots):
            raise ValueError(
                "Kirchhoff inverse spline coordinate and phi knots must match"
            )
        if np.any(np.diff(phi_knots) <= 0.0):
            raise ValueError("Kirchhoff inverse spline phi knots must be strictly increasing")

        for interval, width in enumerate(np.diff(coordinate_knots)):
            if width <= 0.0:
                raise ValueError(
                    "Kirchhoff inverse spline coordinate knots must be strictly increasing"
                )
            c0, c1, c2, _ = coefficients[:, interval]
            derivative_points = [0.0, width]
            if c0 != 0.0:
                vertex = -c1 / (3.0 * c0)
                if 0.0 < vertex < width:
                    derivative_points.append(float(vertex))
            for dz in derivative_points:
                value = cls._evaluate_interval_polynomial(
                    coefficients,
                    interval,
                    dz,
                    derivative=1,
                )
                min_derivative = min(min_derivative, value)

            value_points = [0.0, width]
            roots = np.roots([3.0 * c0, 2.0 * c1, c2])
            for root in roots:
                if abs(root.imag) <= 1.0e-12 and 0.0 < root.real < width:
                    value_points.append(float(root.real))
            for dz in value_points:
                value = cls._evaluate_interval_polynomial(
                    coefficients,
                    interval,
                    dz,
                    derivative=0,
                )
                min_saturation = min(min_saturation, value)
                max_saturation = max(max_saturation, value)

        for knot_index in range(1, len(coordinate_knots) - 1):
            left = knot_index - 1
            right = knot_index
            left_width = float(
                coordinate_knots[knot_index] - coordinate_knots[knot_index - 1]
            )
            left_value = cls._evaluate_interval_polynomial(
                coefficients,
                left,
                left_width,
                derivative=0,
            )
            right_value = cls._evaluate_interval_polynomial(
                coefficients,
                right,
                0.0,
                derivative=0,
            )
            left_first = cls._evaluate_interval_polynomial(
                coefficients,
                left,
                left_width,
                derivative=1,
            )
            right_first = cls._evaluate_interval_polynomial(
                coefficients,
                right,
                0.0,
                derivative=1,
            )
            left_second = cls._evaluate_interval_polynomial(
                coefficients,
                left,
                left_width,
                derivative=2,
            )
            right_second = cls._evaluate_interval_polynomial(
                coefficients,
                right,
                0.0,
                derivative=2,
            )
            max_value_jump = max(max_value_jump, abs(left_value - right_value))
            max_first_derivative_jump = max(
                max_first_derivative_jump,
                abs(left_first - right_first),
            )
            max_second_derivative_jump = max(
                max_second_derivative_jump,
                abs(left_second - right_second),
            )

        certificate = KirchhoffSplineCertificate(
            min_derivative=float(min_derivative),
            min_saturation=float(min_saturation),
            max_saturation=float(max_saturation),
            max_value_jump=float(max_value_jump),
            max_first_derivative_jump=float(max_first_derivative_jump),
            max_second_derivative_jump=float(max_second_derivative_jump),
        )

        failures = []
        if certificate.min_derivative < -tolerance:
            failures.append(f"min derivative {certificate.min_derivative:.3e}")
        if certificate.min_saturation < saturation_floor - tolerance:
            failures.append(f"min saturation {certificate.min_saturation:.3e}")
        if certificate.max_saturation > 1.0 + tolerance:
            failures.append(f"max saturation {certificate.max_saturation:.3e}")
        if certificate.max_value_jump > tolerance:
            failures.append(f"value jump {certificate.max_value_jump:.3e}")
        if certificate.max_first_derivative_jump > tolerance:
            failures.append(
                f"first-derivative jump {certificate.max_first_derivative_jump:.3e}"
            )
        if certificate.max_second_derivative_jump > max(1.0, 1.0 / tolerance) * tolerance:
            failures.append(
                f"second-derivative jump {certificate.max_second_derivative_jump:.3e}"
            )
        if failures:
            details = ", ".join(failures)
            raise ValueError(
                "Kirchhoff inverse spline failed the pre-simulation "
                f"monotonicity/admissibility certificate: {details}"
            )
        return certificate

    def _build_inverse_table(self) -> KirchhoffInverseTable:
        saturation_grid = self._dense_saturation_grid()
        phi_prime = self.phi_derivative_numeric(saturation_grid)
        if not np.all(np.isfinite(phi_prime)):
            raise ValueError("Kirchhoff phi derivative table must be finite")
        phi_grid = _cumulative_trapezoid(phi_prime, saturation_grid)
        if not np.all(np.isfinite(phi_grid)):
            raise ValueError("Kirchhoff phi table must be finite before normalization")
        phi_grid -= phi_grid[-1]
        if not np.all(np.isfinite(phi_grid)):
            raise ValueError("Kirchhoff phi table must be finite")

        unique_phi, index = np.unique(phi_grid, return_index=True)
        unique_s = saturation_grid[index]

        phi_knots, coordinate_knots, s_knots = self._build_ufl_inverse_knots(
            unique_phi,
            unique_s,
        )
        coefficients = self._build_c2_inverse_spline(coordinate_knots, s_knots)

        return KirchhoffInverseTable(
            saturation_grid=unique_s,
            phi_grid=unique_phi,
            ufl_phi_knots=phi_knots,
            ufl_coordinate_knots=coordinate_knots,
            ufl_s_knots=s_knots,
            ufl_spline_coefficients=coefficients,
        )
