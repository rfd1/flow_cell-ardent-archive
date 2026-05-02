"""Shared memo solver data containers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flowcell_2d.units import (
    GPU_to_SI,
    R_SI_UNITS,
    bar_to_Pa,
    celcius_to_kelvin,
    inches_to_meters,
    mil_to_meters,
    psig_to_Pa,
)


def get_p_wg(T: float) -> float:
    """Return the saturation pressure of water in Pa."""

    a1 = 875278.0
    a2 = -5958.08
    a3 = 10.18
    return a1 + a2 * T + a3 * T * T


@dataclass(frozen=True)
class QLayout:
    P: slice
    S: slice
    V_G: slice
    V_S: slice
    T: slice


@dataclass(frozen=True)
class WLayout:
    U_G: slice
    U_L: slice


@dataclass
class IterationParameters:
    theta: float
    mu: float
    nu: float


@dataclass
class ParameterEstimates:
    gamma_G: float
    gamma_S: float
    B_G: float
    B_S: float
    eta_T: float
    M_GP: float
    M_GS: float
    M_LS: float
    M_LG: float
    M_F: float
    M_Gamma: float
    C_Gdiv: float
    C_Ldiv: float
    C_LGamma: float
    C_Z0: float


@dataclass(frozen=True)
class LocalCellParameterEstimate:
    cell: int
    gamma_G: float
    gamma_S: float
    M_GP: float
    M_GS: float
    M_LS: float
    M_LG: float
    M_F: float


@dataclass(frozen=True)
class LocalOutletEdgeParameterEstimate:
    cell: int
    edge: int
    eta_T: float
    M_Gamma: float


@dataclass(frozen=True)
class LocalizedParameterEstimates:
    global_estimates: ParameterEstimates
    cells: tuple[LocalCellParameterEstimate, ...]
    outlet_edges: tuple[LocalOutletEdgeParameterEstimate, ...]

    def collapsed(self) -> ParameterEstimates:
        return self.global_estimates


@dataclass
class MemoState:
    """Discrete memo state in manuscript order.

    The storage order is

    .. math::

       (P_h, S_h, V_{G,h}, V_{S,h}, T_h, U_{G,h}, U_{L,h}).
    """

    P: np.ndarray
    S: np.ndarray
    V_G: np.ndarray
    V_S: np.ndarray
    T: np.ndarray
    U_G: np.ndarray
    U_L: np.ndarray


@dataclass
class CellData:
    vertices: np.ndarray
    detJ: float
    area: float
    invJT: np.ndarray
    rt_transform: np.ndarray
    scalar_values: np.ndarray
    scalar_gradients: np.ndarray
    rt_values: np.ndarray
    rt_divergence: np.ndarray
    volume_weights: np.ndarray
    outlet_rt_traces: dict[int, np.ndarray]
    inlet_rt_traces: dict[int, np.ndarray]
    outlet_trace_basis: dict[int, np.ndarray]
    trace_weights: dict[int, np.ndarray]


class MemoParameters:
    """Dimensionless parameter helper used by the memo solver."""

    def __init__(
        self,
        p_f__psig: float = 140.0,
        p_w__psig: float = 38.0,
        p_out__psig: float = 0.0,
        r_bar: float = 0.0990,
        m: float = 0.59,
        a: float = 0.5,
        b: float = 0.5,
        delta_s: float = 1.0e-2,
    ) -> None:
        self.l_x = inches_to_meters(3.0)
        self.l_y = inches_to_meters(30.0)
        self.h = 2.0 * mil_to_meters(12.0)
        self.k_l = np.array([[1.75e-10, 0.0], [0.0, 1.04e-10]], dtype=float)
        self.k_g = self.k_l.copy()
        self.mu_l = 1.0e-3
        self.mu_g = 1.81e-5
        self.d_l = 55300.0
        self.T = celcius_to_kelvin(20.0)
        self.r = bar_to_Pa(r_bar)
        self.pi = GPU_to_SI(131.3)
        self.m = float(m)
        self.a = float(a)
        self.b = float(b)
        self.delta_s = float(delta_s)

        self.p_f = psig_to_Pa(p_f__psig)
        self.p_w = psig_to_Pa(p_w__psig)
        self.p_out = psig_to_Pa(p_out__psig)
        self.p_gw = get_p_wg(self.T)
        self.is_scaled = False

    def scale(self) -> None:
        self.d_f = self.p_f / (R_SI_UNITS * self.T)
        L = np.array([[1.0 / self.l_x, 0.0], [0.0, 1.0 / self.l_y]], dtype=float)
        self.K_G = self.d_f * self.h * L @ self.k_g @ L / (self.mu_g * self.pi)
        self.K_L = self.d_l * self.h * L @ self.k_l @ L / (self.mu_l * self.pi)
        self.R = self.r / self.p_f
        self.P_in = self.p_w / self.p_f
        self.P_out = self.p_out / self.p_f
        self.P_gw = self.p_gw / self.p_f
        self.is_scaled = True

    def make_kwargs(self) -> dict[str, float | np.ndarray]:
        if not self.is_scaled:
            self.scale()
        return {
            "P_in": self.P_in,
            "P_out": self.P_out,
            "P_gw": self.P_gw,
            "K_G": self.K_G,
            "K_L": self.K_L,
            "R": self.R,
            "m": self.m,
            "a": self.a,
            "b": self.b,
            "delta_s": self.delta_s,
        }
