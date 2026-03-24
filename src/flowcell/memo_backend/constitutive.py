"""Constitutive laws and parameter estimates for the memo solver."""

from __future__ import annotations

import numpy as np

from flowcell.memo_backend.model import ParameterEstimates
from flowcell.van_genuchten_m import (
    lm_l_below_cut,
    lm_l_prime_below_cut,
    negative_lmlpcp_p_below_cut,
    p_c_prime_below_cut,
)


def lambda_g(solver, S: np.ndarray | float) -> np.ndarray:
    values = np.asarray(S, dtype=float)
    one_minus_s = 1.0 - values
    denom = 1.0 + solver.lambda_g_b * one_minus_s
    return (1.0 + solver.lambda_g_b) * one_minus_s / denom


def lambda_g_prime(solver, S: np.ndarray | float) -> np.ndarray:
    values = np.asarray(S, dtype=float)
    one_minus_s = 1.0 - values
    denom = 1.0 + solver.lambda_g_b * one_minus_s
    return -(1.0 + solver.lambda_g_b) / (denom * denom)


def lambda_l_and_s(solver, S: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(S, dtype=float)
    lambda_l = np.empty_like(values)
    lambda_s = np.empty_like(values)
    mask = values <= solver.vgm.sc
    safe = np.maximum(values[mask], solver.saturation_floor)
    lambda_l[mask] = lm_l_below_cut(safe, solver.a, solver.m)
    lambda_s[mask] = -lm_l_below_cut(safe, solver.a, solver.m) * p_c_prime_below_cut(safe, solver.R, solver.m)
    lambda_l[~mask] = solver.vgm.ps(values[~mask])
    lambda_s[~mask] = solver.vgm.qs(values[~mask])
    return lambda_l, lambda_s


def lambda_l_and_s_prime(solver, S: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(S, dtype=float)
    lambda_l_p = np.empty_like(values)
    lambda_s_p = np.empty_like(values)
    mask = values <= solver.vgm.sc
    safe = np.maximum(values[mask], solver.saturation_floor)
    lambda_l_p[mask] = lm_l_prime_below_cut(safe, solver.a, solver.m)
    lambda_s_p[mask] = negative_lmlpcp_p_below_cut(safe, solver.a, solver.m, solver.R)
    lambda_l_p[~mask] = np.polyder(solver.vgm.ps)(values[~mask])
    lambda_s_p[~mask] = np.polyder(solver.vgm.qs)(values[~mask])
    return lambda_l_p, lambda_s_p


def F_g(solver, P: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(P, dtype=float)
    denom = np.maximum(values - solver.P_gw, solver.pressure_floor)
    F = values / denom - values
    Fp = 1.0 / denom - values / (denom * denom) - 1.0
    return F, Fp


def F_l(solver, P: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(P, dtype=float)
    denom = np.maximum(values - solver.P_gw, solver.pressure_floor)
    F = solver.P_gw / denom - solver.P_gw
    Fp = -solver.P_gw / (denom * denom)
    return F, Fp


def compute_parameter_estimates(solver, q: np.ndarray) -> ParameterEstimates:
    P, S, V_G, V_S, T = solver.split_q(q)
    gamma_G = np.inf
    gamma_S = np.inf
    eta_T = 0.0
    M_GP = 0.0
    M_GS = 0.0
    M_LS = 0.0
    M_LG = 0.0
    M_F = 0.0
    M_Gamma = 0.0
    kG_min = float(np.min(np.linalg.eigvalsh(solver.K_G)))
    kL_min = float(np.min(np.linalg.eigvalsh(solver.K_L)))
    kL_norm = float(np.linalg.norm(solver.K_L, 2))

    for cell, data in enumerate(solver.cell_data):
        P_loc = P[solver.scalar_cell_dofs[cell]]
        S_loc = S[solver.s_cell_dofs[cell]]
        V_G_loc = solver.local_coeffs(V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)
        V_S_loc = V_S[solver.vector_cell_dofs[cell]]
        for q_idx in range(len(data.volume_weights)):
            phi = data.scalar_values[q_idx]
            rt_basis = data.rt_values[q_idx]
            P_q = float(phi @ P_loc)
            S_q = float(phi @ S_loc)
            V_G_q = rt_basis.T @ V_G_loc
            V_S_q = np.array(
                [
                    float(phi @ V_S_loc[: solver.scalar_dim]),
                    float(phi @ V_S_loc[solver.scalar_dim :]),
                ]
            )
            lambda_g_q = float(lambda_g(solver, S_q))
            lambda_g_p = float(lambda_g_prime(solver, S_q))
            lambda_l_q, lambda_s_q = lambda_l_and_s(solver, S_q)
            lambda_l_p, lambda_s_p = lambda_l_and_s_prime(solver, S_q)
            _, F_l_p = F_l(solver, P_q)
            gamma_G = min(gamma_G, kG_min * P_q * lambda_g_q)
            gamma_S = min(gamma_S, kL_min * lambda_s_q)
            M_GP = max(M_GP, np.linalg.norm(solver.K_G @ (lambda_g_q * V_G_q), 2))
            M_GS = max(M_GS, np.linalg.norm(solver.K_G @ (P_q * lambda_g_p * V_G_q), 2))
            M_LS = max(
                M_LS,
                np.linalg.norm(solver.K_L @ (lambda_l_p * V_G_q + lambda_s_p * V_S_q), 2),
            )
            M_LG = max(M_LG, kL_norm * abs(lambda_l_q))
            if solver.mesh.active_cells[cell]:
                M_F = max(M_F, abs(F_l_p))

        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            rt_trace = data.outlet_rt_traces[int(global_edge)]
            trace_basis = data.outlet_trace_basis[int(global_edge)]
            T_loc = T[solver.trace_local_dofs(int(global_edge))]
            for q_idx in range(len(trace_basis)):
                T_q = float(trace_basis[q_idx] @ T_loc)
                lambda_l_q = float(lambda_l_and_s(solver, T_q)[0])
                lambda_l_p = float(lambda_l_and_s_prime(solver, T_q)[0])
                V_G_q = float(rt_trace[q_idx] @ V_G_loc)
                coeff = solver.K_L[1, 1] * lambda_l_p * V_G_q
                eta_T = max(eta_T, max(0.0, -coeff))
                M_Gamma = max(M_Gamma, kL_norm * abs(lambda_l_q))

    B_G = (
        M_GP * solver.C_Gdiv
        + 0.5 * M_GS * solver.C_Ldiv
        + 0.5 * M_LG
        + 0.5 * M_F * solver.C_Gdiv * solver.C_Ldiv
    )
    B_S = (
        0.5 * M_GS * solver.C_Ldiv
        + M_LS * solver.C_Ldiv
        + 0.5 * M_LG
        + 0.5 * M_F * solver.C_Gdiv * solver.C_Ldiv
    )
    return ParameterEstimates(
        gamma_G=float(gamma_G),
        gamma_S=float(gamma_S),
        B_G=float(B_G),
        B_S=float(B_S),
        eta_T=float(eta_T),
        M_GP=float(M_GP),
        M_GS=float(M_GS),
        M_LS=float(M_LS),
        M_LG=float(M_LG),
        M_F=float(M_F),
        M_Gamma=float(M_Gamma),
        C_Gdiv=solver.C_Gdiv,
        C_Ldiv=solver.C_Ldiv,
        C_LGamma=solver.C_LGamma,
        C_Z0=solver.C_Z0,
    )
