"""Kirchhoff transform helpers for the active 1D flow-cell workflow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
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
    ufl_s_knots: np.ndarray


class KirchhoffTransform:
    """Build a dense inverse table and a compact UFL surrogate for ``Psi``."""

    def __init__(
        self,
        *,
        a: float,
        b: float,
        m: float,
        R: float,
        p_gw: float,
        nu: float,
        saturation_floor: float,
        gas_mobility: str = "rational",
        cgw_gradient_model: str = "full",
        corey_b: float = -0.1,
        table_size: int = 4097,
        ufl_knot_count: int = 97,
        z_cluster_power: int = 4,
    ) -> None:
        if table_size < 257:
            raise ValueError("table_size must be at least 257")
        if ufl_knot_count < 5:
            raise ValueError("ufl_knot_count must be at least 5")
        gas_mobility = normalize_gas_mobility(gas_mobility)
        if gas_mobility not in ("rational", "vgm", "vgm-tail"):
            raise ValueError(
                "gas_mobility must be 'rational', 'corey' (alias), "
                f"'vgm', or 'vgm-tail', got {gas_mobility!r}"
            )
        if cgw_gradient_model not in ("full", "neglected"):
            raise ValueError(
                "cgw_gradient_model must be 'full' or 'neglected', "
                f"got {cgw_gradient_model!r}"
            )
        if corey_b <= -1.0:
            raise ValueError("corey_b must be greater than -1 so rational gas mobility stays finite")

        if gas_mobility == "vgm-tail":
            self.vgm = VGM_Expressions(a=a, b=b, m=m, R=R, sc_g=VGM_TAIL_SC_G, q=VGM_TAIL_Q)
        else:
            self.vgm = VGM_Expressions(a=a, b=b, m=m, R=R)
        self.a = float(a)
        self.b = float(b)
        self.m = float(m)
        self.R = float(R)
        self.p_gw = float(p_gw)
        self.nu = float(nu)
        self.saturation_floor = float(saturation_floor)
        self.gas_mobility = gas_mobility
        self.cgw_gradient_model = cgw_gradient_model
        self.corey_b = float(corey_b)
        self.table_size = int(table_size)
        self.ufl_knot_count = int(ufl_knot_count)
        self.z_cluster_power = int(z_cluster_power)

        self.table = self._build_inverse_table()
        self.phi_floor = float(self.table.phi_grid[0])
        self.phi_top = 0.0
        self.phi_upper = float(self.phi_numeric(1.0 - self.saturation_floor))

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
        if self.gas_mobility == "vgm":
            return np.asarray(self.vgm.lm_g(values), dtype=float)
        if self.gas_mobility == "vgm-tail":
            return np.asarray(
                lm_g_vgm_tail(values, self.b, self.m, sc_g=self.vgm.sc_g, q=self.vgm.q),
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
        return np.interp(clipped, self.table.phi_grid, self.table.saturation_grid)

    def psi_prime_numeric(self, transformed_gap: np.ndarray | float) -> np.ndarray:
        saturation = self.psi_numeric(transformed_gap)
        return self.water_mobility_numeric(saturation) / self.transformed_diffusion_numeric(saturation)

    def psi_ufl(self, transformed_gap):
        z = transformed_gap
        phi_knots = self.table.ufl_phi_knots
        s_knots = self.table.ufl_s_knots

        expr = _as_ufl_scalar(float(s_knots[-1]))
        for idx in range(len(phi_knots) - 2, -1, -1):
            z0 = float(phi_knots[idx])
            z1 = float(phi_knots[idx + 1])
            s0 = float(s_knots[idx])
            s1 = float(s_knots[idx + 1])
            slope = (s1 - s0) / (z1 - z0)
            segment = _as_ufl_scalar(s0) + _as_ufl_scalar(slope) * (z - _as_ufl_scalar(z0))
            expr = ufl.conditional(ufl.le(z, _as_ufl_scalar(z1)), segment, expr)
        expr = ufl.conditional(ufl.le(z, _as_ufl_scalar(float(phi_knots[0]))), _as_ufl_scalar(float(s_knots[0])), expr)
        expr = ufl.conditional(ufl.ge(z, _as_ufl_scalar(float(phi_knots[-1]))), _as_ufl_scalar(float(s_knots[-1])), expr)
        return expr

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
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.cgw_gradient_model == "neglected":
            t = np.linspace(0.0, 1.0, self.ufl_knot_count)
            chebyshev_s = 0.5 - 0.5 * np.cos(np.pi * t)
            s_knots = self.saturation_floor + (1.0 - self.saturation_floor) * chebyshev_s
            phi_knots = np.interp(s_knots, unique_s, unique_phi)
        else:
            t = np.linspace(0.0, 1.0, self.ufl_knot_count)
            clustered = 1.0 - (1.0 - t) ** self.z_cluster_power
            phi_knots = unique_phi[0] + (unique_phi[-1] - unique_phi[0]) * clustered
            s_knots = np.interp(phi_knots, unique_phi, unique_s)

        order = np.argsort(phi_knots, kind="mergesort")
        phi_knots = phi_knots[order]
        s_knots = s_knots[order]
        phi_knots, unique_index = np.unique(phi_knots, return_index=True)
        s_knots = s_knots[unique_index]
        return phi_knots, s_knots

    def _build_inverse_table(self) -> KirchhoffInverseTable:
        saturation_grid = self._dense_saturation_grid()
        phi_prime = self.phi_derivative_numeric(saturation_grid)
        phi_grid = _cumulative_trapezoid(phi_prime, saturation_grid)
        phi_grid -= phi_grid[-1]

        unique_phi, index = np.unique(phi_grid, return_index=True)
        unique_s = saturation_grid[index]

        phi_knots, s_knots = self._build_ufl_inverse_knots(unique_phi, unique_s)

        return KirchhoffInverseTable(
            saturation_grid=unique_s,
            phi_grid=unique_phi,
            ufl_phi_knots=phi_knots,
            ufl_s_knots=s_knots,
        )
