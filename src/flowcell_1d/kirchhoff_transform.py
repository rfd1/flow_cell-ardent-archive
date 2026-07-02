"""Manuscript-facing Kirchhoff transform helpers for the active 1D workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
import ufl

from flowcell_1d.constitutive_variants import (
    DEFAULT_CAPILLARY_BC_BETA,
    DEFAULT_GAS_POWER,
    DEFAULT_LIQUID_MOBILITY,
    DEFAULT_LIQUID_POWER,
    capped_raw_vgm_gas_mobility_numeric,
    normalize_capillary_model,
    normalize_liquid_mobility,
)
from flowcell_1d.legacy_1d_artifacts import normalize_gas_mobility
from flowcell_1d.van_genuchten_m import (
    VGM_Expressions,
    lm_l_below_cut,
    p_c_prime_below_cut,
)
from flowcell_1d.vgm_gas_regularization import DEFAULT_ALPHA, DEFAULT_CHI
from flowcell_1d.vgm_gas_tail import VGMGasTailSpec


MANUSCRIPT_GAS_MOBILITY = "capped-raw-vgm"
MANUSCRIPT_RAW_VGM_B = -0.18
MANUSCRIPT_RAW_VGM_CAP_S_C = 0.15
MANUSCRIPT_CGW_GRADIENT_MODEL = "full"
DENSE_TABLE_TANGENT_INVERSE_SURROGATE = "dense-table-tangent"
C2_SPLINE_INVERSE_SURROGATE = "c2-spline"
MANUSCRIPT_INVERSE_SURROGATE = DENSE_TABLE_TANGENT_INVERSE_SURROGATE
DEFAULT_DENSE_TABLE_SIZE = 32769


def _cumulative_trapezoid(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    deltas = np.diff(points)
    averages = 0.5 * (values[1:] + values[:-1])
    return np.concatenate(([0.0], np.cumsum(deltas * averages)))


def _as_ufl_scalar(value: float):
    return ufl.as_ufl(float(value))


@dataclass(frozen=True)
class KirchhoffInverseTable:
    """Precomputed table and spline data for the manuscript inverse map."""

    saturation_grid: np.ndarray
    phi_grid: np.ndarray
    ufl_phi_knots: np.ndarray
    ufl_coordinate_knots: np.ndarray
    ufl_s_knots: np.ndarray
    ufl_spline_coefficients: np.ndarray


@dataclass(frozen=True)
class KirchhoffSplineCertificate:
    """Intervalwise admissibility certificate for the inverse spline."""

    min_derivative: float
    min_saturation: float
    max_saturation: float
    max_value_jump: float
    max_first_derivative_jump: float
    max_second_derivative_jump: float


@dataclass(frozen=True)
class KirchhoffEndpointCertificate:
    """Low-saturation endpoint certificate for the exact manuscript map."""

    finite_endpoint_required: bool
    finite_endpoint: bool
    compact_surrogate_only: bool
    low_saturation_exponent: float
    gas_mobility_at_zero: float
    message: str


class KirchhoffTransform:
    """Build and certify the manuscript inverse Kirchhoff surrogate.

    The manuscript implementation has a single supported branch: the
    full-gradient Kirchhoff map with capped raw VGM gas mobility and a
    dense monotone table for the inverse.  The previous logarithmic-coordinate
    cubic spline is retained as an explicit comparison surrogate.  Historical
    experimental branches are rejected at construction so the solver-facing
    object remains small and auditable.
    """

    INVERSE_SURROGATES = (
        DENSE_TABLE_TANGENT_INVERSE_SURROGATE,
        C2_SPLINE_INVERSE_SURROGATE,
    )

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
        gas_mobility: str = MANUSCRIPT_GAS_MOBILITY,
        liquid_mobility: str = DEFAULT_LIQUID_MOBILITY,
        liquid_power: float = DEFAULT_LIQUID_POWER,
        gas_power: float = DEFAULT_GAS_POWER,
        raw_vgm_b: float = MANUSCRIPT_RAW_VGM_B,
        raw_vgm_cap_s_c: float = MANUSCRIPT_RAW_VGM_CAP_S_C,
        cgw_gradient_model: str = MANUSCRIPT_CGW_GRADIENT_MODEL,
        corey_b: float = -0.1,
        gas_tail_spec: VGMGasTailSpec | None = None,
        gas_alpha: float = DEFAULT_ALPHA,
        gas_chi: float = DEFAULT_CHI,
        capillary_model: str = "vgm",
        capillary_bc_beta: float = DEFAULT_CAPILLARY_BC_BETA,
        table_size: int = DEFAULT_DENSE_TABLE_SIZE,
        ufl_knot_count: int | None = None,
        z_cluster_power: int | None = None,
        log_coordinate_epsilon: float = 1.0e-10,
        log_coordinate_split: float = 0.3,
        log_coordinate_low_fraction: float = 0.75,
        spline_certificate_tolerance: float = 1.0e-10,
        require_finite_endpoint: bool | None = None,
        inverse_surrogate: str = MANUSCRIPT_INVERSE_SURROGATE,
        vgm_sc: float = 0.995,
        vgm_m1: float = 5000.0,
        vgm_m2: float = 10000.0,
    ) -> None:
        del z_cluster_power, gas_alpha, gas_chi, capillary_bc_beta

        if table_size < 257:
            raise ValueError("table_size must be at least 257")
        if inverse_surrogate not in self.INVERSE_SURROGATES:
            raise ValueError(
                "the manuscript Kirchhoff transform only supports "
                f"inverse_surrogate in {self.INVERSE_SURROGATES!r}; "
                f"got {inverse_surrogate!r}"
            )
        if ufl_knot_count is None:
            ufl_knot_count = 65
        if ufl_knot_count < 5:
            raise ValueError("ufl_knot_count must be at least 5")
        if not 0.0 < saturation_floor < 1.0:
            raise ValueError("saturation_floor must lie in (0, 1)")
        if not np.isfinite(float(R)) or float(R) <= 0.0:
            raise ValueError("R must be positive")
        if not np.isfinite(float(p_gw)) or float(p_gw) <= 0.0:
            raise ValueError("P_gw must be positive")
        if not np.isfinite(float(nu)) or float(nu) <= 0.0:
            raise ValueError("nu must be positive")
        if not np.isfinite(float(m)) or float(m) <= 0.0:
            raise ValueError("m must be positive")
        if not np.isfinite(float(raw_vgm_b)):
            raise ValueError("raw_vgm_b must be finite")
        if not 0.0 < float(raw_vgm_cap_s_c) < 1.0:
            raise ValueError("raw_vgm_cap_s_c must lie in (0, 1)")

        gas_mobility = normalize_gas_mobility(gas_mobility)
        if gas_mobility != MANUSCRIPT_GAS_MOBILITY:
            raise ValueError(
                "the manuscript Kirchhoff transform only supports "
                f"gas_mobility={MANUSCRIPT_GAS_MOBILITY!r}; got {gas_mobility!r}"
            )
        liquid_mobility = normalize_liquid_mobility(liquid_mobility)
        if liquid_mobility != "vgm":
            raise ValueError(
                "the manuscript Kirchhoff transform only supports "
                f"liquid_mobility='vgm'; got {liquid_mobility!r}"
            )
        capillary_model = normalize_capillary_model(capillary_model)
        if capillary_model != "vgm":
            raise ValueError(
                "the manuscript Kirchhoff transform only supports "
                f"capillary_model='vgm'; got {capillary_model!r}"
            )
        if cgw_gradient_model != MANUSCRIPT_CGW_GRADIENT_MODEL:
            raise ValueError(
                "the manuscript Kirchhoff transform only supports "
                f"cgw_gradient_model={MANUSCRIPT_CGW_GRADIENT_MODEL!r}; "
                f"got {cgw_gradient_model!r}"
            )
        if gas_tail_spec is not None:
            raise ValueError("gas_tail_spec is not used by the manuscript Kirchhoff transform")
        if not np.isfinite(float(liquid_power)) or float(liquid_power) <= 0.0:
            raise ValueError("liquid_power must be positive")
        if not np.isfinite(float(gas_power)) or float(gas_power) <= 0.0:
            raise ValueError("gas_power must be positive")
        if not np.isfinite(float(corey_b)):
            raise ValueError("corey_b must be finite")

        if not 0.0 < float(vgm_sc) < 1.0:
            raise ValueError("vgm_sc must lie in (0, 1)")
        if not np.isfinite(float(vgm_m1)) or not np.isfinite(float(vgm_m2)):
            raise ValueError("vgm_m1 and vgm_m2 must be finite")
        self.vgm = VGM_Expressions(
            a=a, b=b, m=m, R=R,
            sc=float(vgm_sc), M1=float(vgm_m1), M2=float(vgm_m2),
        )
        self.m_g = float(m if m_g is None else m_g)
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
        self.capillary_model = capillary_model
        self.table_size = int(table_size)
        self.ufl_knot_count = int(ufl_knot_count)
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
        self.spline_certificate = self._certify_inverse_spline(
            self.table.ufl_phi_knots,
            self.table.ufl_coordinate_knots,
            self.table.ufl_spline_coefficients,
            saturation_floor=self.saturation_floor,
            tolerance=self.spline_certificate_tolerance,
        )
        self.phi_floor = float(self.table.phi_grid[0])
        self.phi_top = 0.0
        self.phi_upper = float(self.phi_numeric(1.0 - self.saturation_floor))

    def _certify_endpoint(
        self,
        *,
        require_finite_endpoint: bool,
    ) -> KirchhoffEndpointCertificate:
        try:
            gas_mobility_at_zero = float(
                np.asarray(self.lambda_g_numeric(0.0), dtype=float).reshape(()).item()
            )
        except Exception:
            gas_mobility_at_zero = float("nan")

        low_saturation_exponent = (
            float("nan") if self.m == 0.0 else self.a + 1.0 / self.m
        )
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
        certificate = KirchhoffEndpointCertificate(
            finite_endpoint_required=require_finite_endpoint,
            finite_endpoint=finite_endpoint,
            compact_surrogate_only=False,
            low_saturation_exponent=float(low_saturation_exponent),
            gas_mobility_at_zero=float(gas_mobility_at_zero),
            message=(
                "finite full-gradient Kirchhoff endpoint certified"
                if finite_endpoint
                else "; ".join(failures)
            ),
        )
        if require_finite_endpoint and not finite_endpoint:
            raise ValueError(
                "Kirchhoff endpoint finiteness assumption failed: "
                f"{certificate.message}"
            )
        return certificate

    def lambda_l_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        values = np.asarray(saturation, dtype=float)
        output = np.empty_like(values)
        mask = values <= self.vgm.sc
        safe = np.maximum(values[mask], self.saturation_floor)
        output[mask] = lm_l_below_cut(safe, self.a, self.m)
        output[~mask] = self.vgm.ps(values[~mask])
        return output

    def diffusion_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        values = np.asarray(saturation, dtype=float)
        output = np.empty_like(values)
        mask = values <= self.vgm.sc
        safe = np.maximum(values[mask], self.saturation_floor)
        output[mask] = -lm_l_below_cut(safe, self.a, self.m) * p_c_prime_below_cut(
            safe,
            self.R,
            self.m,
        )
        output[~mask] = self.vgm.qs(values[~mask])
        return output

    def lambda_g_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        values = np.asarray(saturation, dtype=float)
        return np.asarray(
            capped_raw_vgm_gas_mobility_numeric(
                values,
                b=self.raw_vgm_b,
                m=self.m,
                s_c=self.raw_vgm_cap_s_c,
            ),
            dtype=float,
        )

    def water_mobility_numeric(self, saturation: np.ndarray | float) -> np.ndarray:
        saturation_values = np.asarray(saturation, dtype=float)
        return (
            self.p_gw * self.lambda_g_numeric(saturation_values)
            + self.nu * self.lambda_l_numeric(saturation_values)
        )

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

    def psi_table_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        values = np.asarray(transformed_gap, dtype=float)
        clipped = np.clip(values, self.phi_floor, self.phi_top)
        return np.interp(clipped, self.table.phi_grid, self.table.saturation_grid)

    def psi_prime_table_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        saturation = self.psi_table_numeric(transformed_gap)
        return 1.0 / self.phi_derivative_numeric(saturation)

    def psi_spline_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        values = np.asarray(transformed_gap, dtype=float)
        clipped = np.clip(values, self.phi_floor, self.phi_top)
        coordinate = self._coordinate_numeric(clipped)
        return self._evaluate_spline(coordinate, derivative=0)

    def psi_prime_spline_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        values = np.asarray(transformed_gap, dtype=float)
        clipped = np.clip(values, self.phi_floor, self.phi_top)
        coordinate = self._coordinate_numeric(clipped)
        first, _ = self._coordinate_derivatives_numeric(clipped)
        return self._evaluate_spline(coordinate, derivative=1) * first

    def psi_second_spline_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        values = np.asarray(transformed_gap, dtype=float)
        clipped = np.clip(values, self.phi_floor, self.phi_top)
        coordinate = self._coordinate_numeric(clipped)
        first, second = self._coordinate_derivatives_numeric(clipped)
        spline_first = self._evaluate_spline(coordinate, derivative=1)
        spline_second = self._evaluate_spline(coordinate, derivative=2)
        return spline_second * first * first + spline_first * second

    def psi_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        if self.inverse_surrogate == DENSE_TABLE_TANGENT_INVERSE_SURROGATE:
            return self.psi_table_numeric(transformed_gap)
        return self.psi_spline_numeric(transformed_gap)

    def psi_prime_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        if self.inverse_surrogate == DENSE_TABLE_TANGENT_INVERSE_SURROGATE:
            return self.psi_prime_table_numeric(transformed_gap)
        return self.psi_prime_spline_numeric(transformed_gap)

    def psi_second_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        if self.inverse_surrogate == DENSE_TABLE_TANGENT_INVERSE_SURROGATE:
            values = np.asarray(transformed_gap, dtype=float)
            clipped = np.clip(values, self.phi_floor, self.phi_top)
            span = max(self.phi_top - self.phi_floor, np.finfo(float).eps)
            eps = 1.0e-6 * span
            forward = self.psi_prime_table_numeric(np.minimum(clipped + eps, self.phi_top))
            backward = self.psi_prime_table_numeric(np.maximum(clipped - eps, self.phi_floor))
            return (forward - backward) / (
                np.minimum(clipped + eps, self.phi_top)
                - np.maximum(clipped - eps, self.phi_floor)
            )
        return self.psi_second_spline_numeric(transformed_gap)

    def psi_ufl(self, transformed_gap):
        z = transformed_gap
        phi_knots = self.table.ufl_phi_knots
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
        return True

    def _coordinate_numeric(self, values: np.ndarray) -> np.ndarray:
        phi_floor = float(self.table.phi_grid[0])
        phi_top = float(self.table.phi_grid[-1])
        span = phi_top - phi_floor
        normalized = (values - phi_floor) / span
        return np.log(normalized + self.log_coordinate_epsilon)

    def _coordinate_derivatives_numeric(
        self,
        values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        phi_floor = float(self.table.phi_grid[0])
        phi_top = float(self.table.phi_grid[-1])
        span = phi_top - phi_floor
        normalized = (values - phi_floor) / span
        first = 1.0 / (span * (normalized + self.log_coordinate_epsilon))
        second = -(first * first)
        return first, second

    def _coordinate_ufl(self, z):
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
        if self.log_coordinate_epsilon <= 0.0:
            raise ValueError("log_coordinate_epsilon must be positive")
        if not 0.0 < self.log_coordinate_split < 1.0:
            raise ValueError("log_coordinate_split must lie in (0, 1)")
        if not 0.0 < self.log_coordinate_low_fraction < 1.0:
            raise ValueError("log_coordinate_low_fraction must lie in (0, 1)")

        low_count = int(round(self.ufl_knot_count * self.log_coordinate_low_fraction))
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
        normalized = np.clip(np.exp(coordinate_knots) - self.log_coordinate_epsilon, 0.0, 1.0)
        phi_knots = unique_phi[0] + (unique_phi[-1] - unique_phi[0]) * normalized
        s_knots = np.interp(phi_knots, unique_phi, unique_s)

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
